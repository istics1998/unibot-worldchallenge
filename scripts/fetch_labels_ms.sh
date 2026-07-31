#!/usr/bin/env bash
# 从 ModelScope 下载各任务 data/chunk-000/file-000.parquet(state/action 标签)。
# 本地各任务只有低序号 episode,全部落在 file-000 内,故仅需下这一片。
set -uo pipefail
BASE="$(cd "$(dirname "$0")/.." && pwd)/datasets"
MS="https://www.modelscope.cn/api/v1/datasets/unitreerobotics"
ok=0; skip=0; fail=0
for d in "$BASE"/G1_Dex1_*; do
  t=$(basename "$d")
  out="$d/data/chunk-000/file-000.parquet"
  if [ -f "$out" ]; then
    echo "SKIP $t (exists)"; skip=$((skip+1)); continue
  fi
  mkdir -p "$d/data/chunk-000"
  url="$MS/$t/repo?Revision=master&FilePath=data/chunk-000/file-000.parquet"
  echo "GET  $t ..."
  if curl -sL --fail --max-time 600 "$url" -o "$out.tmp"; then
    sz=$(stat -c%s "$out.tmp" 2>/dev/null || echo 0)
    if [ "$sz" -gt 1000000 ]; then
      mv "$out.tmp" "$out"; echo "OK   $t ($((sz/1024/1024)) MB)"; ok=$((ok+1))
    else
      echo "FAIL $t (too small: $sz bytes)"; rm -f "$out.tmp"; fail=$((fail+1))
    fi
  else
    echo "FAIL $t (curl error)"; rm -f "$out.tmp"; fail=$((fail+1))
  fi
done
echo "=== done: ok=$ok skip=$skip fail=$fail ==="
