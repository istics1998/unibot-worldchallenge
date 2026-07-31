#!/usr/bin/env python3
"""核对全部已下载任务的 feature schema 是否一致 —— 决定能否用统一 pipeline。"""
import glob, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "datasets"

# 训练关心的 key(joint 控制空间)
KEYS = [
    "observation.images.head_stereo_left", "observation.images.head_stereo_right",
    "observation.images.wrist_left", "observation.images.wrist_right",
    "observation.state.left_arm", "observation.state.right_arm",
    "observation.state.left_gripper", "observation.state.right_gripper",
    "observation.state.lower_body",
    "action.left_arm", "action.right_arm",
    "action.left_gripper", "action.right_gripper", "action.pivot",
]

infos = sorted(glob.glob(str(ROOT / "*" / "meta" / "info.json")))
print(f"找到 {len(infos)} 个任务的 info.json\n")

ref = None
mismatch = 0
totals = {"episodes": 0, "frames": 0}
for info_path in infos:
    task = Path(info_path).parent.parent.name
    info = json.load(open(info_path))
    feats = info.get("features", {})
    sig = {k: (feats[k]["dtype"], tuple(feats[k].get("shape", ()))) for k in KEYS if k in feats}
    missing = [k for k in KEYS if k not in feats]
    totals["episodes"] += info.get("total_episodes", 0)
    totals["frames"] += info.get("total_frames", 0)
    if ref is None:
        ref = sig
        ref_task = task
        print(f"基准任务 {task}: robot={info.get('robot_type')} fps={info.get('fps')} v={info.get('codebase_version')}")
        for k, v in sig.items():
            print(f"  {k}: {v}")
        print()
    diff = {k: (sig.get(k), ref.get(k)) for k in set(sig) | set(ref) if sig.get(k) != ref.get(k)}
    tag = "OK" if not diff and not missing else "DIFF"
    if diff or missing:
        mismatch += 1
        print(f"[{tag}] {task}  eps={info.get('total_episodes')} frames={info.get('total_frames')}")
        if missing: print(f"     缺失 key: {missing}")
        for k, (a, b) in diff.items(): print(f"     {k}: 本任务={a} vs 基准={b}")
    else:
        print(f"[OK]   {task}  eps={info.get('total_episodes')} frames={info.get('total_frames')}")

print(f"\n共 {len(infos)} 任务, schema 不一致 {mismatch} 个")
print(f"合计 episodes={totals['episodes']}, frames={totals['frames']}")
if mismatch == 0:
    print("=> 所有任务 schema 一致,可用统一 pipeline 训通才模型。")
