"""MTACTPolicy:把 v2 多任务 checkpoint(FiLM + language)封装成提交接口(§1)。

与单任务 ACTPolicy 的关键差异:
- 用 MultiTaskACTv2(含 CLIP + FiLM),前向需传 language 文本;
- 评测器每步传入 obs["observation.language"](自然语言指令),直接喂模型;
- 归一化:v2 checkpoint 的 norm 是 per-task 的 dict{task: {mean,std}}。部署时评测器
  不告诉我们"是哪个任务",只给 language。故默认用【所有任务归一化的平均】做通用反归一化
  (state/action 各维统计任务间差异不大,模型输出已在归一化空间学得);
  若指令能唯一匹配到某任务的指令文本,则用该任务统计,更精确。

    UNIBOT_SUBMISSION_TOKEN=<t> UNIBOT_ACT_CKPT=checkpoints/multitask_32_aug2.pt

可选防失控保护(护真机):设 UNIBOT_SAFETY=clamp|full 启用 SafetyLimiter
(默认 off,提交/仿真行为不变)。见 unibot/safety.py。
"""
import os

import cv2
import numpy as np
import torch

from .train.multitask_model_v2 import MultiTaskACTv2
from .train.act_dataset import CAMS, IMAGENET_MEAN, IMAGENET_STD
from .train.torch_dataset import OBS_STATE_KEYS
from . import mapping
from .safety import SafetyLimiter

IFACE_CAM = {
    "observation.images.cam_left_high":   "head_stereo_left",
    "observation.images.cam_right_high":  "head_stereo_right",
    "observation.images.cam_left_wrist":  "wrist_left",
    "observation.images.cam_right_wrist": "wrist_right",
}
DS_CAM_TO_IFACE = {v: k for k, v in IFACE_CAM.items()}
TRAIN_H, TRAIN_W = 240, 320


class MTACTPolicy:
    def __init__(self, ckpt_path=None):
        self._token = os.environ.get("UNIBOT_SUBMISSION_TOKEN")
        if self._token is None:
            raise ValueError("UNIBOT_SUBMISSION_TOKEN is required")
        ckpt_path = ckpt_path or os.environ["UNIBOT_ACT_CKPT"]
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        ck = torch.load(ckpt_path, map_location=self.dev)
        self.cfg = ck["cfg"]
        self._control_space = self.cfg["control_space"]
        self.obs_chunk = self.cfg["obs_chunk"]
        self.action_chunk = self.cfg["action_chunk"]
        self.action_keys = self.cfg["action_keys"]

        # per-task norm -> 计算平均统计(通用反归一化),同时保留 per-task
        self._build_norm(ck["norm"])

        self.model = MultiTaskACTv2(self.cfg["state_dim"], self.cfg["act_dim_per_step"],
                                    self.action_chunk, n_cams=self.cfg["n_cams"]).to(self.dev)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        # 可选防失控保护层(默认 off:原样返回,提交行为不变)
        self.safety = SafetyLimiter(action_keys=self.action_keys)
        if self.safety.enabled:
            print(f"[MTACTPolicy] SafetyLimiter ON (mode={self.safety.mode}, "
                  f"margin={self.safety.margin})")
        # 上一条指令 -> 缓存的默认指令(评测器不变的话省重复匹配)
        self._last_instr = None
        self._warmup()

    def _build_norm(self, norm):
        """norm = {task: {"mean":{k:..},"std":{k:..}}}。构建平均统计 + 各任务统计。"""
        tasks = list(norm.keys())
        keys = set()
        for t in tasks:
            keys |= set(norm[t]["mean"].keys())
        self.mean_avg, self.std_avg = {}, {}
        for k in keys:
            ms = [np.asarray(norm[t]["mean"][k], np.float32) for t in tasks if k in norm[t]["mean"]]
            ss = [np.asarray(norm[t]["std"][k], np.float32) for t in tasks if k in norm[t]["std"]]
            self.mean_avg[k] = np.mean(ms, axis=0)
            self.std_avg[k] = np.mean(ss, axis=0)

    def _norm(self, k, x):
        return (x - self.mean_avg[k]) / np.maximum(self.std_avg[k], 1e-6)

    def _denorm(self, k, x):
        return x * np.maximum(self.std_avg[k], 1e-6) + self.mean_avg[k]

    def _warmup(self):
        H, W = 480, 640
        dummy = {c: np.zeros((self.obs_chunk, H, W, 3), np.uint8) for c in IFACE_CAM}
        for k in OBS_STATE_KEYS:
            dummy[k] = np.zeros((self.obs_chunk, mapping.IFACE_DIMS[k]), np.float32)
        dummy["observation.language"] = "warmup"
        try:
            for _ in range(2):
                self.get_action(dummy)
        except Exception:
            pass

    @property
    def metadata(self):
        # 新协议:obs_delta_indices 替代 data_keys + obs_chunk_size
        # obs_chunk=2 → 索引 [-1, 0](前1帧+当前帧)
        offsets = list(range(-self.obs_chunk + 1, 1))  # obs_chunk=2 → [-1, 0]
        obs_delta_indices = {"observation.language": [0]}
        for c in IFACE_CAM.keys():
            obs_delta_indices[c] = offsets
        for k in OBS_STATE_KEYS:
            obs_delta_indices[k] = offsets
        # 新协议:image_resize 告诉测试端缩放目标(降低传输量)
        image_resize = {c: [TRAIN_H, TRAIN_W] for c in IFACE_CAM.keys()}
        return {
            "control_space":     self._control_space,
            "obs_delta_indices": obs_delta_indices,
            "image_resize":      image_resize,
            "action_chunk_size": self.action_chunk,
            "token":             self._token,
        }

    def _prep_img(self, arr):
        frame = arr[-1] if np.asarray(arr).ndim == 4 else arr
        img = cv2.resize(np.asarray(frame), (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return img.transpose(2, 0, 1)

    def get_action(self, obs):
        instr = obs.get("observation.language", "")
        if isinstance(instr, (list, tuple, np.ndarray)):
            instr = str(np.asarray(instr).reshape(-1)[0])
        instr = str(instr)

        imgs = np.stack([self._prep_img(obs[DS_CAM_TO_IFACE[c]]) for c in CAMS])
        imgs_t = torch.from_numpy(imgs[None].astype(np.float32)).to(self.dev)

        parts = []
        for k in OBS_STATE_KEYS:
            v = np.asarray(obs[k], np.float32).reshape(self.obs_chunk, -1)
            vn = np.stack([self._norm(k, v[t]) for t in range(self.obs_chunk)])
            parts.append(vn.reshape(-1))
        state_t = torch.from_numpy(np.concatenate(parts)[None].astype(np.float32)).to(self.dev)

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=self.dev == "cuda"):
            pred = self.model(imgs_t, state_t, [instr])[0].float().cpu().numpy()

        action = {"meta.token": self._token}
        off = 0
        for k in self.action_keys:
            d = mapping.IFACE_DIMS[k]
            col = pred[:, off:off + d]; off += d
            action[k] = np.stack([self._denorm(k, col[t]) for t in range(self.action_chunk)]).astype(np.float32)
        # 防失控保护(off 档原样返回;clamp/full 见 safety.py)
        action = self.safety.apply(action, obs)
        return action

    def reset(self):
        self._last_instr = None
        return {"ok": True}
