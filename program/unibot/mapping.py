"""数据集字段 <-> 提交接口字段的映射。

数据集 (LeRobot v3.0, unitreerobotics/G1_Dex1_*) 与提交接口 (program/README.zh.md)
在相机命名上不一致,且 gripper 在数据中是标量、接口要求 [1]。本模块集中处理这些差异。
"""

# 相机:数据集 key -> 提交接口 obs key
# 已用 G1_Dex1_HangCup episode 0 抽帧四宫格肉眼核对 (2026-07-19):
# 上排头部双目 left/right 对应两个 high 位,下排 wrist_left/right 左右手无接反。
CAM_DATASET_TO_IFACE = {
    "observation.images.head_stereo_left":  "observation.images.cam_left_high",
    "observation.images.head_stereo_right": "observation.images.cam_right_high",
    "observation.images.wrist_left":        "observation.images.cam_left_wrist",
    "observation.images.wrist_right":       "observation.images.cam_right_wrist",
}
CAM_IFACE_TO_DATASET = {v: k for k, v in CAM_DATASET_TO_IFACE.items()}

# 低维状态:接口 key -> 数据集列名 (此处一致,列出以备将来差异)
STATE_IFACE_TO_DATASET = {
    "observation.state.left_arm":                    "observation.state.left_arm",
    "observation.state.right_arm":                   "observation.state.right_arm",
    "observation.state.left_ee_pose_gripper_base":   "observation.state.left_ee_pose_gripper_base",
    "observation.state.right_ee_pose_gripper_base":  "observation.state.right_ee_pose_gripper_base",
    "observation.state.left_gripper":                "observation.state.left_gripper",
    "observation.state.right_gripper":               "observation.state.right_gripper",
    "observation.state.lower_body":                  "observation.state.lower_body",
}

# 动作:接口 key -> 数据集列名
ACTION_IFACE_TO_DATASET = {
    "action.left_arm":                   "action.left_arm",
    "action.right_arm":                  "action.right_arm",
    "action.left_ee_pose_gripper_base":  "action.left_ee_pose_gripper_base",
    "action.right_ee_pose_gripper_base": "action.right_ee_pose_gripper_base",
    "action.left_gripper":               "action.left_gripper",
    "action.right_gripper":              "action.right_gripper",
    "action.pivot":                      "action.pivot",
}

# 各 key 的单帧展平维度 (标量 gripper 归一到 1)
IFACE_DIMS = {
    "observation.state.left_arm": 7,
    "observation.state.right_arm": 7,
    "observation.state.left_ee_pose_gripper_base": 6,
    "observation.state.right_ee_pose_gripper_base": 6,
    "observation.state.left_gripper": 1,
    "observation.state.right_gripper": 1,
    "observation.state.lower_body": 15,
    "action.left_arm": 7,
    "action.right_arm": 7,
    "action.left_ee_pose_gripper_base": 6,
    "action.right_ee_pose_gripper_base": 6,
    "action.left_gripper": 1,
    "action.right_gripper": 1,
    "action.pivot": 7,
}


def action_keys_for(control_space: str):
    """返回给定控制空间下需要输出的动作 key (含公共 key)。"""
    common = ["action.left_gripper", "action.right_gripper", "action.pivot"]
    if control_space == "joint":
        return common + ["action.left_arm", "action.right_arm"]
    if control_space == "ee":
        return common + ["action.left_ee_pose_gripper_base",
                         "action.right_ee_pose_gripper_base"]
    raise ValueError(f"unknown control_space {control_space!r}")
