#!/usr/bin/env bash
# 健壮下载单个任务的最小训练集:meta + data parquet + 4 路 file-000.mp4
# 用法: bash scripts/fetch_task.sh G1_Dex1_FoldTowel
# 镜像连接不稳,故每个文件带断点续传(-C -)+ 多次重试。
set -u
TASK="$1"
BASE="https://hf-mirror.com/datasets/unitreerobotics/${TASK}/resolve/main"
DEST="datasets/${TASK}"
CAMS=(head_stereo_left head_stereo_right wrist_left wrist_right)

dl() {  # dl <url> <out>
  local url="$1" out="$2" tries=0
  mkdir -p "$(dirname "$out")"
  while [ $tries -lt 12 ]; do
    if curl -sL --fail -C - -o "$out" "$url" 2>/dev/null; then
      # 校验非 HTML 错误页(>1KB 视为有效二进制/parquet)
      if [ "$(stat -c%s "$out" 2>/dev/null || echo 0)" -gt 1024 ]; then return 0; fi
    fi
    tries=$((tries+1)); sleep 2
  done
  echo "  FAIL: $out"; return 1
}

echo "== ${TASK} =="
dl "${BASE}/meta/info.json"                              "${DEST}/meta/info.json"
dl "${BASE}/meta/stats.json"                             "${DEST}/meta/stats.json"
dl "${BASE}/meta/episodes/chunk-000/file-000.parquet"    "${DEST}/meta/episodes/chunk-000/file-000.parquet"
dl "${BASE}/meta/tasks.parquet"                          "${DEST}/meta/tasks.parquet"
dl "${BASE}/data/chunk-000/file-000.parquet"             "${DEST}/data/chunk-000/file-000.parquet"
for cam in "${CAMS[@]}"; do
  dl "${BASE}/videos/observation.images.${cam}/chunk-000/file-000.mp4" \
     "${DEST}/videos/observation.images.${cam}/chunk-000/file-000.mp4" \
     && echo "  ok ${cam}"
done
echo "== ${TASK} 下载完成 =="
