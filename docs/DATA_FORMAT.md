# 数据格式说明 (LeRobot v3.0)

以 `G1_Dex1_HangCup` 为例,所有 UniBot-V1 数据集结构一致。

## 元信息 (info.json)

| 字段 | 值 |
|---|---|
| codebase_version | v3.0 |
| robot_type | unitree_g1 |
| fps | 30 |
| total_episodes | 1043 (示例) |
| total_frames | 194564 (示例) |
| data_path | `data/chunk-{chunk:03d}/file-{file:03d}.parquet` |
| video_path | `videos/{video_key}/chunk-{chunk:03d}/file-{file:03d}.mp4` |

## 目录结构

```
<dataset>/
├── meta/
│   ├── info.json              数据集元信息与 feature schema
│   ├── stats.json             各特征的统计量 (mean/std/min/max)
│   ├── tasks.parquet          任务描述
│   └── episodes/              每条 episode 的元数据
├── data/chunk-000/*.parquet   低维状态与动作 (state/action)
└── videos/<camera>/chunk-000/*.mp4   多路相机视频
```

## 观测 (observation)

**图像 (4 路相机, 480×640×3, video)**
- `observation.images.head_stereo_left` / `head_stereo_right` — 头部双目
- `observation.images.wrist_left` / `wrist_right` — 左右腕部

**低维状态 (float32)**
- `observation.state.left_arm` / `right_arm` — 双臂关节 [7]
- `observation.state.left_gripper` / `right_gripper` — 夹爪 [1]
- `observation.state.lower_body` [15], `left_leg` / `right_leg` [6]
- `observation.state.left_ee_pose_gripper_base` / `_torso` — 末端位姿 [6]
- `observation.state.waist_state_joint` [3], `state_torso` [6], `state_d435` [6]

## 动作 (action, float32)

- `action.left_arm` / `right_arm` [7]
- `action.left_gripper` / `right_gripper` [1]
- `action.lower_body` [15], `action.pivot` [7], `action.gripper_controls` [4]
- `action.base_command` [4], `action.waist_action_joint` [3]
- `action.left_ee_pose_gripper_base` / `_torso` — 末端位姿目标 [6]

## 加载方式

```python
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("unitreerobotics/G1_Dex1_HangCup")
print(ds[0].keys())
```

或直接用 pandas 读 parquet:

```python
import pandas as pd
df = pd.read_parquet("datasets/G1_Dex1_HangCup/data/chunk-000/file-000.parquet")
```
