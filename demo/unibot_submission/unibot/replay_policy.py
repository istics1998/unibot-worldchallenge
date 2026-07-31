"""回放策略:按提交接口输出数据集里的真实动作 chunk。

用途:在接入模型前,验证 "数据集 -> 接口" 这条链在真实数据上格式无误、
可通过评测器 (run_client) 的逐步校验。它就是一个符合 §1 接口的合法 policy。

    UNIBOT_SUBMISSION_TOKEN=<token> UNIBOT_CONTROL_SPACE=joint|ee
    UNIBOT_DATASET=../datasets/G1_Dex1_HangCup   # 任务目录
"""
import os

import numpy as np

from .dataset import UniBotDataset, make_action_chunk
from . import mapping

CONTROL_SPACES = ("joint", "ee")


class ReplayPolicy:
    OBS_CHUNK_SIZE = 2
    ACTION_CHUNK_SIZE = 8
    DATA_KEYS = (
        "observation.language",
        "observation.images.cam_left_high",
        "observation.images.cam_right_high",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
        "observation.state.left_arm",
        "observation.state.right_arm",
        "observation.state.left_gripper",
        "observation.state.right_gripper",
        "observation.state.lower_body",
    )

    def __init__(self, dataset_root=None):
        self._token = os.environ.get("UNIBOT_SUBMISSION_TOKEN")
        self._control_space = os.environ.get("UNIBOT_CONTROL_SPACE")
        if self._token is None:
            raise ValueError("UNIBOT_SUBMISSION_TOKEN is required")
        if self._control_space not in CONTROL_SPACES:
            raise ValueError(f"unknown control_space {self._control_space!r}")
        root = dataset_root or os.environ["UNIBOT_DATASET"]
        self._ds = UniBotDataset(root)
        self._ep = self._ds.episodes[0]
        self._actions = self._ds.actions(self._ds.episode(self._ep), self._control_space)
        self._n = len(next(iter(self._actions.values())))
        self._t = 0

    @property
    def metadata(self):
        return {
            "control_space":     self._control_space,
            "data_keys":         list(self.DATA_KEYS),
            "obs_chunk_size":    self.OBS_CHUNK_SIZE,
            "action_chunk_size": self.ACTION_CHUNK_SIZE,
            "token":             self._token,
        }

    def get_action(self, obs):
        """回放当前帧起的动作 chunk,并推进播放头。"""
        chunk = make_action_chunk(self._actions, self._t, self.ACTION_CHUNK_SIZE)
        self._t = min(self._n - 1, self._t + self.ACTION_CHUNK_SIZE)
        action = {"meta.token": self._token}
        for k in mapping.action_keys_for(self._control_space):
            action[k] = chunk[k].astype(np.float32)
        return action

    def reset(self):
        self._t = 0
        return {"ok": True}
