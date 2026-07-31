#!/usr/bin/env python3
"""视角核对:从 4 路相机视频同一时刻各抽一帧存图,并给出客观相似度指标,
用于确认 数据集相机 key -> 提交接口 key 的映射是否合理。

输出:datasets/<task>/_view_check/ 下的 png,以及终端的分辨率/相似度报告。
"""
import os
import sys
from pathlib import Path

import av
import cv2
import numpy as np

TASK = sys.argv[1] if len(sys.argv) > 1 else "G1_Dex1_HangCup"
ROOT = Path(__file__).resolve().parent.parent / "datasets" / TASK
VID = ROOT / "videos"
OUT = ROOT / "_view_check"
OUT.mkdir(exist_ok=True)

CAMS = {
    "head_stereo_left":  "observation.images.head_stereo_left",
    "head_stereo_right": "observation.images.head_stereo_right",
    "wrist_left":        "observation.images.wrist_left",
    "wrist_right":       "observation.images.wrist_right",
}
# 提交接口映射假设 (mapping.py)
IFACE = {
    "head_stereo_left":  "cam_left_high",
    "head_stereo_right": "cam_right_high",
    "wrist_left":        "cam_left_wrist",
    "wrist_right":       "cam_right_wrist",
}


def grab(path, frame_idx):
    """用 PyAV 解码 (支持 AV1),取绝对第 frame_idx 帧,返回 BGR。
    视频为多 episode 拼接;调用方须传入 episode 内对齐后的绝对帧号。"""
    container = av.open(str(path))
    stream = container.streams.video[0]
    n = stream.frames or 0
    fps = float(stream.average_rate) if stream.average_rate else 0.0
    frame_bgr = None
    for i, frame in enumerate(container.decode(video=0)):
        if i >= frame_idx:
            frame_bgr = frame.to_ndarray(format="bgr24")
            break
    container.close()
    return frame_bgr, (n, fps, frame_idx)


# 用 episode 0 的元数据对齐:每路视频取 episode 内中点帧 (绝对帧号)
import pandas as pd
ep_meta = pd.read_parquet(ROOT / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
row0 = ep_meta.iloc[0]
ep_len = int(row0["length"])
fps_meta = 30
abs_idx = {}
for name, sub in CAMS.items():
    from_ts = float(row0[f"videos/{sub}/from_timestamp"])
    abs_idx[name] = int(round(from_ts * fps_meta)) + ep_len // 2  # episode 中点
print(f"episode 0: length={ep_len} 帧, 各路取 episode 内中点帧 (绝对帧号见下)\n")

frames = {}
print(f"{'camera':20s} {'->iface':16s} {'frames':>7s} {'fps':>5s} {'WxH':>10s} {'@idx':>7s}")
for name, sub in CAMS.items():
    mp4 = VID / sub / "chunk-000" / "file-000.mp4"
    if not mp4.exists():
        print(f"{name:20s} {IFACE[name]:16s}  MISSING ({mp4})")
        continue
    f, (n, fps, idx) = grab(mp4, abs_idx[name])
    if f is None:
        print(f"{name:20s} {IFACE[name]:16s}  decode-failed")
        continue
    frames[name] = f
    cv2.imwrite(str(OUT / f"{name}__{IFACE[name]}.png"), f)
    print(f"{name:20s} {IFACE[name]:16s} {n:7d} {fps:5.0f} {f.shape[1]}x{f.shape[0]} {idx:7d}")


def sim(a, b):
    """归一化灰度的相关系数 (1=完全一致)。"""
    ga = cv2.cvtColor(cv2.resize(a, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(cv2.resize(b, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    ga -= ga.mean(); gb -= gb.mean()
    d = np.sqrt((ga**2).sum() * (gb**2).sum())
    return float((ga * gb).sum() / d) if d else 0.0


print("\n=== 相似度 (相关系数, 1=一致) ===")
pairs = [("head_stereo_left", "head_stereo_right"),
         ("wrist_left", "wrist_right"),
         ("head_stereo_left", "wrist_left")]
for a, b in pairs:
    if a in frames and b in frames:
        print(f"  {a:20s} vs {b:20s} : {sim(frames[a], frames[b]):.3f}")

print("\n预期: 头部双目 (left/right) 相似度应很高(仅水平视差);")
print("      双目 vs 腕部 相似度应明显偏低(视角完全不同)。")

# 拼四宫格总览图,便于肉眼核对
order = ["head_stereo_left", "head_stereo_right", "wrist_left", "wrist_right"]
tiles = []
for name in order:
    if name in frames:
        img = cv2.resize(frames[name], (640, 480))
        cv2.putText(img, f"{name} -> {IFACE[name]}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        tiles.append(img)
if len(tiles) == 4:
    top = np.hstack([tiles[0], tiles[1]])
    bot = np.hstack([tiles[2], tiles[3]])
    grid = np.vstack([top, bot])
    cv2.imwrite(str(OUT / "_grid.png"), grid)
    print(f"\n四宫格总览: {OUT / '_grid.png'}")
print(f"抽帧已存到: {OUT}")
