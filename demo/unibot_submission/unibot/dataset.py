"""UniBot / LeRobot v3.0 数据集读取。

只处理低维 state/action (parquet);视频帧解码单独按需做 (见 read_video_frame)。
提供:按 episode 切片、取时序 chunk、字段名映射到提交接口。
"""
from __future__ import annotations
import glob
import json
import os
from functools import lru_cache

import numpy as np
import pandas as pd

from . import mapping


class UniBotDataset:
    """加载单个任务目录 (含 meta/ 与 data/)。"""

    def __init__(self, root: str):
        self.root = root
        with open(os.path.join(root, "meta", "info.json")) as f:
            self.info = json.load(f)
        self.fps = self.info["fps"]
        # 读取所有 data 分片并拼接 (小任务可全载入内存)
        files = sorted(glob.glob(os.path.join(root, "data", "chunk-*", "*.parquet")))
        if not files:
            raise FileNotFoundError(f"no data parquet under {root}/data")
        self._df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
        self.episodes = sorted(self._df["episode_index"].unique().tolist())

    def __len__(self):
        return len(self.episodes)

    def episode(self, ep_index: int) -> pd.DataFrame:
        """取一条 episode 的所有帧,按 frame_index 排序。"""
        df = self._df[self._df["episode_index"] == ep_index]
        return df.sort_values("frame_index").reset_index(drop=True)

    @staticmethod
    def _col(df: pd.DataFrame, name: str, dim: int) -> np.ndarray:
        """把某列取成 (n_frames, dim) 的 float32,标量列 reshape 到 [.,1]。"""
        vals = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in df[name]])
        assert vals.shape[1] == dim, f"{name}: got {vals.shape[1]} expected {dim}"
        return vals

    def obs_state(self, df: pd.DataFrame) -> dict:
        """返回接口命名的低维观测,值为 (n_frames, dim)。"""
        out = {}
        for iface, col in mapping.STATE_IFACE_TO_DATASET.items():
            out[iface] = self._col(df, col, mapping.IFACE_DIMS[iface])
        return out

    def actions(self, df: pd.DataFrame, control_space: str) -> dict:
        """返回接口命名的动作,值为 (n_frames, dim)。"""
        out = {}
        for iface in mapping.action_keys_for(control_space):
            col = mapping.ACTION_IFACE_TO_DATASET[iface]
            out[iface] = self._col(df, col, mapping.IFACE_DIMS[iface])
        return out

    def language(self, ep_index: int) -> str:
        """该 episode 的自然语言指令 (多改写以 @ 分隔,取第一个)。"""
        ti = int(self.episode(ep_index)["task_index"].iloc[0])
        tasks = pd.read_parquet(os.path.join(self.root, "meta", "tasks.parquet"))
        # tasks.parquet 以 task 文本为索引、task_index 为列
        task_text = tasks.index[tasks["task_index"] == ti][0]
        return task_text.split("@")[0]


def make_obs_chunk(state: dict, t: int, chunk: int) -> dict:
    """从帧 t 向前取 chunk 帧 (含 t),不足则重复首帧填充。索引 0=最旧。"""
    out = {}
    for k, arr in state.items():
        idx = [max(0, t - chunk + 1 + i) for i in range(chunk)]
        out[k] = arr[idx]
    return out


def make_action_chunk(actions: dict, t: int, chunk: int) -> dict:
    """从帧 t 起取 chunk 个动作,不足则重复末帧。索引 0=下一个执行。"""
    out = {}
    for k, arr in actions.items():
        n = len(arr)
        idx = [min(n - 1, t + i) for i in range(chunk)]
        out[k] = arr[idx]
    return out
