"""优化版多任务 ACT 数据集:训练前预加载所有图片到内存(压缩字节),
大幅减少训练时随机磁盘读取,使 workers=0 也能高效运行。
"""
import io
import os
import sys
import time

import cv2
import numpy as np
import torch

from .multitask_dataset import MultiTaskACTDataset as BaseMultiTaskACTDataset
from ..dataset import make_obs_chunk, make_action_chunk
from .. import mapping
from .act_dataset import CAMS, IMAGENET_MEAN, IMAGENET_STD
from .torch_dataset import OBS_STATE_KEYS


class PreloadedMultiTaskACTDataset(BaseMultiTaskACTDataset):
    """在 init 中把所有图片以压缩 jpg 字节预加载到内存,

    训练时 __getitem__ 直接从内存解码,零磁盘 I/O。
    每个样本:4 路相机 × ~75KB jpg ≈ 300KB/sample。
    203k 样本 × 300KB ≈ 61GB → 超出 RAM(31GB)。
    因此支持 modes:
      "shrink": (默认)每任务限制 episode,单次内存 < 10GB
      "full":   (小心)装下全部,不保证成功
    """

    SHRINK_EPS = 8       # 每任务最多取多少 episode

    def __init__(self, task_roots, control_space="joint", obs_chunk=2, action_chunk=16,
                 episodes_per_task=None, frame_stride=1, preload_mode="shrink"):
        self.preload_mode = preload_mode
        self._image_bytes = {}  # {(task, ep, cam, t): bytes}

        # 先调父类 init,但不触发父类 image 相关逻辑
        self.control_space = control_space
        self.obs_chunk = obs_chunk
        self.action_chunk = action_chunk
        self.frame_stride = frame_stride
        self.action_keys = mapping.action_keys_for(control_space)
        self.state_dim = obs_chunk * sum(mapping.IFACE_DIMS[k] for k in OBS_STATE_KEYS)
        self.act_dim_per_step = sum(mapping.IFACE_DIMS[k] for k in self.action_keys)
        self._tasks = {}
        self._index = []

        t0 = time.time()
        for task, root in task_roots.items():
            frames = os.path.join(root, "frames")
            if not os.path.exists(frames):
                print(f"[WARNING] {task} frames not found at {frames}, skip")
                continue
            ds = self._lazy_import_dataset()
            from ..dataset import UniBotDataset
            ds = UniBotDataset(root)
            from .normalize import Normalizer
            norm = Normalizer(os.path.join(root, "meta", "stats.json"))
            raw_eps = [int(x) for x in open(os.path.join(frames, "episodes.txt")).read().split()]
            # shrink mode: 只取前 SHRINK_EPS 个 episode
            eps = raw_eps[:self.SHRINK_EPS] if preload_mode == "shrink" else raw_eps
            if episodes_per_task:
                eps = eps[:episodes_per_task]
            cache = {}
            for ep in eps:
                df = ds.episode(ep)
                state = {k: norm.normalize(k, ds.obs_state(df)[k]) for k in OBS_STATE_KEYS}
                act = {k: norm.normalize(k, ds.actions(df, control_space)[k]) for k in self.action_keys}
                n_df = len(df)
                jpg_dir = os.path.join(frames, f"ep{ep:04d}", CAMS[0])
                idxs = sorted(int(f[:-4]) for f in os.listdir(jpg_dir) if f.endswith(".jpg"))
                idxs = [t for t in idxs if t < n_df]
                cache[ep] = (state, act, n_df)
                # 预加载图片到内存(压缩字节)
                for t in idxs:
                    for cam in CAMS:
                        jpg_path = os.path.join(frames, f"ep{ep:04d}", cam, f"{t:04d}.jpg")
                        with open(jpg_path, "rb") as f:
                            self._image_bytes[(task, ep, cam, t)] = f.read()
                    self._index.append((task, ep, t))
                print(f"  {task} ep{ep:04d}: {len(idxs)} frames loaded ({len(self._image_bytes)//4} total)", end="\r")
            from .torch_dataset import load_instructions as li
            instrs = li(root)
            self._tasks[task] = {"root": root, "frames": frames, "cache": cache,
                                 "norm": norm, "instrs": instrs}
            n_s = len([x for x in self._index if x[0]==task])
            mb = n_s * 4 * sum(len(v) for k,v in self._image_bytes.items() if k[0]==task and k[3]==0) / (1024*1024) / n_s
            print(f"  {task}: {len(eps)} eps, {n_s} samples, ~{mb:.0f}KB/sample")
        total_mb = len(self._image_bytes) * 75 / 1024
        print(f"Preloaded {len(self._image_bytes)} images ({total_mb:.0f}MB) in {time.time()-t0:.0f}s")
        print(f"Total samples: {len(self._index)}")

    def _lazy_import_dataset(self):
        from ..dataset import UniBotDataset
        return UniBotDataset

    def _load_img(self, task, ep, cam, t):
        """从内存字节解码图片, resize 到 240×320 以匹配推理。"""
        buf = self._image_bytes[(task, ep, cam, t)]
        arr = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return img.transpose(2, 0, 1)

    def __getitem__(self, i):
        task, ep, t = self._index[i]
        state, act, n = self._tasks[task]["cache"][ep]
        imgs = np.stack([self._load_img(task, ep, cam, t) for cam in CAMS])
        oc = make_obs_chunk(state, t, self.obs_chunk)
        obs = np.concatenate([oc[k].reshape(-1) for k in OBS_STATE_KEYS])
        ac = make_action_chunk(act, t, self.action_chunk)
        action = np.stack([np.concatenate([ac[k][s] for k in self.action_keys])
                           for s in range(self.action_chunk)])
        instr = random.choice(self._tasks[task]["instrs"])
        return (torch.from_numpy(imgs.astype(np.float32)),
                torch.from_numpy(obs.astype(np.float32)),
                torch.from_numpy(action.astype(np.float32)),
                instr)
