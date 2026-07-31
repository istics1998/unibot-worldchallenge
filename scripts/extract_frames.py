#!/usr/bin/env python3
"""把已下载视频里 96 个齐全 episode 的四路相机帧,解码为低分辨率 jpg 存盘。
训练时直接读 jpg,避免实时解 AV1(太慢)。

存到 datasets/<task>/frames/ep{eee}/{cam}/{fff}.jpg
"""
import os
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

TASK = sys.argv[1] if len(sys.argv) > 1 else "G1_Dex1_HangCup"
H, W = 240, 320  # 训练分辨率(原 480x640 的一半)
ROOT = Path(__file__).resolve().parent.parent / "datasets" / TASK
VID = ROOT / "videos"
OUT = ROOT / "frames"
CAMS = ["head_stereo_left", "head_stereo_right", "wrist_left", "wrist_right"]
FPS = 30


def common_episodes(em, data_eps):
    sets = []
    for cam in CAMS:
        c = f"videos/observation.images.{cam}"
        sub = em[(em[f"{c}/chunk_index"] == 0) & (em[f"{c}/file_index"] == 0)]
        sets.append(set(sub["episode_index"].tolist()))
    return sorted(set.intersection(*sets) & set(data_eps))


def extract_cam(cam, eps, em):
    """线性解码一路视频,把目标 episode 的帧按 episode 内序号存盘。"""
    c = f"videos/observation.images.{cam}"
    # 绝对帧号 -> (ep, local_idx)
    frame_map = {}
    for ep in eps:
        row = em[em["episode_index"] == ep].iloc[0]
        base = int(round(float(row[f"{c}/from_timestamp"]) * FPS))
        length = int(row["length"])
        for j in range(length):
            frame_map[base + j] = (ep, j)
    stride = int(os.environ.get("STRIDE", "1"))
    mp4 = VID / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
    container = av.open(str(mp4))
    saved = 0
    for i, frame in enumerate(container.decode(video=0)):
        if i in frame_map:
            ep, j = frame_map[i]
            if stride > 1 and (j % stride) != 0:
                continue  # 抽帧:每 stride 帧存 1 帧(文件名保留原始帧号 j)
            img = frame.to_ndarray(format="bgr24")
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            d = OUT / f"ep{ep:04d}" / cam
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{j:04d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved += 1
    container.close()
    print(f"  {cam}: saved {saved} frames", flush=True)


def main():
    em = pd.read_parquet(ROOT / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    d = pd.read_parquet(ROOT / "data" / "chunk-000" / "file-000.parquet")
    eps = common_episodes(em, d["episode_index"].unique())
    cap = int(os.environ.get("MAX_EPS", "0"))
    if cap > 0:
        eps = eps[:cap]
    print(f"提取 {len(eps)} episodes ({eps[0]}..{eps[-1]}), 分辨率 {W}x{H}", flush=True)
    for cam in CAMS:
        print(f"[{cam}]", flush=True)
        extract_cam(cam, eps, em)
    (OUT / "episodes.txt").write_text("\n".join(map(str, eps)))
    print(f"DONE -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
