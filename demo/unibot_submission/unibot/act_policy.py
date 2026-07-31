"""ACTPolicy:把训练好的 ACT checkpoint 封装成提交接口(§1)。

评测器每步传入接口命名的 obs(含 4 路 cam_* 图像 + 低维 state + language),
本类负责:相机 key 反映射 -> 预处理 -> 模型推理 -> 反归一化 -> 按 §3 组装动作 dict。

    UNIBOT_SUBMISSION_TOKEN=<t> UNIBOT_ACT_CKPT=checkpoints/act_hangcup.pt
"""
import os

import cv2
import numpy as np
import torch

from .train.act_model import ACTPolicyNet
from .train.act_dataset import CAMS, IMAGENET_MEAN, IMAGENET_STD
from .train.torch_dataset import OBS_STATE_KEYS
from . import mapping

# 接口相机 key -> 数据集相机名(与训练时 CAMS 对齐)
IFACE_CAM = {
    "observation.images.cam_left_high":   "head_stereo_left",
    "observation.images.cam_right_high":  "head_stereo_right",
    "observation.images.cam_left_wrist":  "wrist_left",
    "observation.images.cam_right_wrist": "wrist_right",
}
DS_CAM_TO_IFACE = {v: k for k, v in IFACE_CAM.items()}
TRAIN_H, TRAIN_W = 240, 320


class ACTPolicy:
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
        self.mean = {k: np.asarray(v, np.float32) for k, v in ck["norm"]["mean"].items()}
        self.std = {k: np.asarray(v, np.float32) for k, v in ck["norm"]["std"].items()}

        self.model = ACTPolicyNet(self.cfg["state_dim"], self.cfg["act_dim_per_step"],
                                  self.action_chunk, n_cams=self.cfg["n_cams"]).to(self.dev)
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self._hist = None  # obs_chunk 的 state 历史
        self._warmup()     # 预热,消除首次调用的 kernel 编译尖峰(手册 §7 关注时延平滑)

    def _warmup(self):
        H, W = 480, 640
        dummy = {c: np.zeros((self.obs_chunk, H, W, 3), np.uint8) for c in IFACE_CAM}
        for k in OBS_STATE_KEYS:
            d = mapping.IFACE_DIMS[k]
            dummy[k] = np.zeros((self.obs_chunk, d), np.float32)
        try:
            for _ in range(2):
                self.get_action(dummy)
        except Exception:
            pass

    @property
    def metadata(self):
        data_keys = ["observation.language"] + list(IFACE_CAM.keys()) + list(OBS_STATE_KEYS)
        return {
            "control_space":     self._control_space,
            "data_keys":         data_keys,
            "obs_chunk_size":    self.obs_chunk,
            "action_chunk_size": self.action_chunk,
            "token":             self._token,
        }

    def _norm(self, k, x):
        return (x - self.mean[k]) / np.maximum(self.std[k], 1e-6)

    def _denorm(self, k, x):
        return x * np.maximum(self.std[k], 1e-6) + self.mean[k]

    def _prep_img(self, arr):
        """接口图像 [T_o,480,640,3] uint8 -> 取最新帧, resize, ImageNet 归一化, CHW。"""
        frame = arr[-1] if arr.ndim == 4 else arr
        img = cv2.resize(frame, (TRAIN_W, TRAIN_H), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2RGB) if False else img  # 接口已是 RGB
        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return img.transpose(2, 0, 1)

    def get_action(self, obs):
        # 图像:按训练时 CAMS 顺序取 4 路
        imgs = np.stack([self._prep_img(np.asarray(obs[DS_CAM_TO_IFACE[c]])) for c in CAMS])
        imgs_t = torch.from_numpy(imgs[None].astype(np.float32)).to(self.dev)

        # state:obs_chunk 展平 + 归一化(与训练顺序一致)
        parts = []
        for k in OBS_STATE_KEYS:
            v = np.asarray(obs[k], np.float32)          # [T_o, d] 或 [T_o]
            v = v.reshape(self.obs_chunk, -1)
            vn = np.stack([self._norm(k, v[t]) for t in range(self.obs_chunk)])
            parts.append(vn.reshape(-1))
        state_t = torch.from_numpy(np.concatenate(parts)[None].astype(np.float32)).to(self.dev)

        with torch.no_grad(), torch.cuda.amp.autocast(enabled=self.dev == "cuda"):
            pred = self.model(imgs_t, state_t)[0].float().cpu().numpy()  # [chunk, act_dim]

        # 反归一化并切回各 action key
        action = {"meta.token": self._token}
        off = 0
        cols = {}
        for k in self.action_keys:
            d = mapping.IFACE_DIMS[k]
            cols[k] = pred[:, off:off + d]
            off += d
        for k in self.action_keys:
            arr = np.stack([self._denorm(k, cols[k][t]) for t in range(self.action_chunk)])
            action[k] = arr.astype(np.float32)
        return action

    def reset(self):
        self._hist = None
        return {"ok": True}
