#!/usr/bin/env python3
"""下载单个任务的一个 data 分片 + 每路相机一个视频,用于本地探查。"""
import os, sys
# 强制走镜像(必须在 import huggingface_hub 前设置)
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HUGGING_FACE_HUB_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import hf_hub_download
from pathlib import Path

TASK = sys.argv[1] if len(sys.argv) > 1 else "G1_Dex1_HangCup"
REPO = f"unitreerobotics/{TASK}"
DEST = Path(__file__).resolve().parent.parent / "datasets" / TASK

files = [
    "data/chunk-000/file-000.parquet",
    "videos/observation.images.head_stereo_left/chunk-000/file-000.mp4",
    "videos/observation.images.head_stereo_right/chunk-000/file-000.mp4",
    "videos/observation.images.wrist_left/chunk-000/file-000.mp4",
    "videos/observation.images.wrist_right/chunk-000/file-000.mp4",
]
for f in files:
    print(">>", f)
    hf_hub_download(repo_id=REPO, repo_type="dataset", filename=f,
                    local_dir=str(DEST))
print("done ->", DEST)
