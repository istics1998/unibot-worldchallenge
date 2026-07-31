#!/usr/bin/env python3
"""只下载全部 32 个任务的 meta/ (info/stats/tasks/episodes),体积极小,
用于核对 feature schema 是否一致(能否用统一 pipeline 训通才模型)。"""
import json, os, sys
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from pathlib import Path
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
coll = json.load(open(ROOT / "hf_api.json"))
ids = [it["id"] for it in coll["items"] if it["type"] == "dataset"]

for i, did in enumerate(ids, 1):
    name = did.split("/")[-1]
    dest = ROOT / "datasets" / name
    print(f"[{i}/{len(ids)}] {name}", flush=True)
    snapshot_download(repo_id=did, repo_type="dataset",
                      local_dir=str(dest), allow_patterns=["meta/*"],
                      max_workers=4)
print("ALL META DONE", flush=True)
