#!/usr/bin/env python3
"""
UniBot-V1 Challenge 数据集下载器 (走 hf-mirror 镜像)。

用法:
  python3 scripts/download.py --list                  列出全部数据集及大小
  python3 scripts/download.py G1_Dex1_HangCup         下载指定任务
  python3 scripts/download.py G1_Dex1_HangCup --meta-only   仅下载 meta/ (极小)
  python3 scripts/download.py G1_Dex1_HangCup G1_Dex1_ZipUp 下载多个
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "manifest.json"
DEST = ROOT / "datasets"
ORG = "unitreerobotics"


def load_manifest():
    if not MANIFEST.exists():
        sys.exit(f"未找到 {MANIFEST},请先运行 build_manifest.py")
    return json.load(open(MANIFEST))


def cmd_list():
    m = load_manifest()
    rows = sorted(m["datasets"], key=lambda r: -(r["gb"] or 0))
    print(f"{'任务':40s} {'大小':>10s} {'文件':>6s}")
    print("-" * 60)
    for r in rows:
        name = r["id"].split("/")[-1]
        print(f"{name:40s} {str(r['gb'])+' GB':>10s} {str(r['files']):>6s}")
    print("-" * 60)
    print(f"合计约 {m['total_gb']} GB / {len(rows)} 个数据集")


def download(task, meta_only):
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        sys.exit("缺少 huggingface_hub,请先运行: bash scripts/setup_env.sh")

    repo_id = task if "/" in task else f"{ORG}/{task}"
    name = repo_id.split("/")[-1]
    local_dir = DEST / name
    allow = ["meta/*"] if meta_only else None
    print(f">> 下载 {repo_id} -> {local_dir}"
          + (" (仅 meta)" if meta_only else ""))
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        allow_patterns=allow,
        max_workers=8,
    )
    print(f">> 完成: {local_dir}")


def main():
    ap = argparse.ArgumentParser(description="UniBot-V1 数据集下载器")
    ap.add_argument("tasks", nargs="*", help="任务名, 如 G1_Dex1_HangCup")
    ap.add_argument("--list", action="store_true", help="列出全部数据集")
    ap.add_argument("--meta-only", action="store_true", help="仅下载 meta/")
    args = ap.parse_args()

    if args.list or not args.tasks:
        cmd_list()
        return
    for t in args.tasks:
        download(t, args.meta_only)


if __name__ == "__main__":
    main()
