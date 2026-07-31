"""PyTorch Dataset:把 UniBotDataset 的低维 state/action 转成
(obs_chunk 展平, action_chunk 展平) 的归一化样本。

先做 state-only(不含图像),用于快速验证训练管线端到端可跑通。
图像编码器是后续接入 ACT/Diffusion 时再加的,数据契约(chunk/归一化)保持不变。
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset

from ..dataset import UniBotDataset, make_obs_chunk, make_action_chunk
from .. import mapping
from .normalize import Normalizer

# state-only 观测(不含图像)
OBS_STATE_KEYS = [
    "observation.state.left_arm",
    "observation.state.right_arm",
    "observation.state.left_gripper",
    "observation.state.right_gripper",
    "observation.state.lower_body",
]


class UniBotTorchDataset(Dataset):
    def __init__(self, root, control_space="joint",
                 obs_chunk=2, action_chunk=8, max_episodes=None):
        self.ds = UniBotDataset(root)
        self.norm = Normalizer(os.path.join(root, "meta", "stats.json"))
        self.control_space = control_space
        self.obs_chunk = obs_chunk
        self.action_chunk = action_chunk
        self.action_keys = mapping.action_keys_for(control_space)

        eps = self.ds.episodes
        if max_episodes:
            eps = eps[:max_episodes]
        # 预取每条 episode 的归一化 state/action 数组,并建帧索引
        self._cache = {}
        self._index = []  # (ep, t)
        for ep in eps:
            df = self.ds.episode(ep)
            state = self.ds.obs_state(df)
            act = self.ds.actions(df, control_space)
            state = {k: self.norm.normalize(k, state[k]) for k in OBS_STATE_KEYS}
            act = {k: self.norm.normalize(k, act[k]) for k in self.action_keys}
            self._cache[ep] = (state, act)
            for t in range(len(df)):
                self._index.append((ep, t))

        self.obs_dim = obs_chunk * sum(mapping.IFACE_DIMS[k] for k in OBS_STATE_KEYS)
        self.act_dim = action_chunk * sum(mapping.IFACE_DIMS[k] for k in self.action_keys)

    def __len__(self):
        return len(self._index)

    def __getitem__(self, i):
        ep, t = self._index[i]
        state, act = self._cache[ep]
        oc = make_obs_chunk(state, t, self.obs_chunk)      # each (T_o, d)
        ac = make_action_chunk(act, t, self.action_chunk)  # each (T_a, d)
        obs = np.concatenate([oc[k].reshape(-1) for k in OBS_STATE_KEYS])
        action = np.concatenate([ac[k].reshape(-1) for k in self.action_keys])
        return torch.from_numpy(obs.astype(np.float32)), torch.from_numpy(action.astype(np.float32))
