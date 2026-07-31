#!/usr/bin/env bash
# 逐任务:下载最小训练集 -> 提取 MAX_EPS 个 episode 的帧 -> 删 mp4 回收磁盘。
# 每任务净占用 ~0.3-0.5G(仅 jpg 帧 + parquet),29 任务约 12-15G。
# 用法: MAX_EPS=25 bash scripts/build_all_tasks.sh <task1> <task2> ...
set -u
cd "$(dirname "$0")/.."
source "${CONDA_HOME:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME:-unibot}"
export MAX_EPS="${MAX_EPS:-25}"

for TASK in "$@"; do
  echo "############ ${TASK} ############"
  if [ -f "datasets/${TASK}/frames/episodes.txt" ]; then
    echo "已有帧,跳过"; continue
  fi
  bash scripts/fetch_task.sh "${TASK}" || { echo "下载失败,跳过 ${TASK}"; continue; }
  # 校验 4 路视频齐全
  ok=1
  for cam in head_stereo_left head_stereo_right wrist_left wrist_right; do
    f="datasets/${TASK}/videos/observation.images.${cam}/chunk-000/file-000.mp4"
    [ "$(stat -c%s "$f" 2>/dev/null || echo 0)" -gt 1048576 ] || ok=0
  done
  [ "$ok" = 1 ] || { echo "视频不全,跳过 ${TASK}"; continue; }
  # 提帧
  python scripts/extract_frames.py "${TASK}" || { echo "提帧失败 ${TASK}"; continue; }
  # 回收磁盘:删除原始 mp4
  rm -rf "datasets/${TASK}/videos"
  echo ">> ${TASK} 完成, 剩余磁盘: $(df -h . | tail -1 | awk '{print $4}')"
done
echo "===== 全部任务处理完毕 ====="
