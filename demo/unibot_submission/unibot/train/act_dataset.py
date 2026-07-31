"""ACT 训练数据集:读预提取的 4 路 jpg 帧 + 归一化 state -> 归一化 action chunk。

每个样本 = 某 episode 第 t 帧:
  imgs   [n_cams, 3, H, W]  (ImageNet 归一化)
  state  [state_dim]        (obs_chunk 展平, stats.json 归一化)
  action [action_chunk, act_dim_per_step]  (归一化)
"""
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..dataset import UniBotDataset, make_obs_chunk, make_action_chunk
from .. import mapping
from .normalize import Normalizer
from .torch_dataset import OBS_STATE_KEYS

CAMS = ["head_stereo_left", "head_stereo_right", "wrist_left", "wrist_right"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ACTDataset(Dataset):
    def __init__(self, root, control_space="joint", obs_chunk=2, action_chunk=16):
        self.root = root
        self.frames = os.path.join(root, "frames")
        self.ds = UniBotDataset(root)
        self.norm = Normalizer(os.path.join(root, "meta", "stats.json"))
        self.control_space = control_space
        self.obs_chunk = obs_chunk
        self.action_chunk = action_chunk
        self.action_keys = mapping.action_keys_for(control_space)
        self.state_dim = obs_chunk * sum(mapping.IFACE_DIMS[k] for k in OBS_STATE_KEYS)
        self.act_dim_per_step = sum(mapping.IFACE_DIMS[k] for k in self.action_keys)

        eps = [int(x) for x in open(os.path.join(self.frames, "episodes.txt")).read().split()]
        self._cache = {}
        self._index = []
        for ep in eps:
            df = self.ds.episode(ep)
            state = {k: self.norm.normalize(k, self.ds.obs_state(df)[k]) for k in OBS_STATE_KEYS}
            act = {k: self.norm.normalize(k, self.ds.actions(df, control_space)[k]) for k in self.action_keys}
            n_jpg = len(os.listdir(os.path.join(self.frames, f"ep{ep:04d}", CAMS[0])))
            n = min(len(df), n_jpg)
            self._cache[ep] = (state, act, n)
            for t in range(n):
                self._index.append((ep, t))

    def __len__(self):
        return len(self._index)

    def _load_img(self, ep, cam, t):
        p = os.path.join(self.frames, f"ep{ep:04d}", cam, f"{t:04d}.jpg")
        img = cv2.imread(p)                                  # BGR HWC uint8
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return img.transpose(2, 0, 1)                        # CHW

    def __getitem__(self, i):
        ep, t = self._index[i]
        state, act, n = self._cache[ep]
        imgs = np.stack([self._load_img(ep, cam, t) for cam in CAMS])  # [N,3,H,W]
        oc = make_obs_chunk(state, t, self.obs_chunk)
        obs = np.concatenate([oc[k].reshape(-1) for k in OBS_STATE_KEYS])
        ac = make_action_chunk(act, t, self.action_chunk)
        action = np.stack([np.concatenate([ac[k][s] for k in self.action_keys])
                           for s in range(self.action_chunk)])          # [chunk, act_dim]
        return (torch.from_numpy(imgs.astype(np.float32)),
                torch.from_numpy(obs.astype(np.float32)),
                torch.from_numpy(action.astype(np.float32)))
