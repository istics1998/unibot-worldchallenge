#!/usr/bin/env bash
# N 端口部署(手册 §3.5 方案一:每端口独立进程,各加载一份模型,最稳)。
# 用法: UNIBOT_SUBMISSION_TOKEN=<正式token> N=5 CKPT=checkpoints/multitask_32.pt \
#        bash run_mt_ports.sh
# 端口从 8765 起连续 N 个:8765 .. 8765+N-1
set -u
cd "$(dirname "$0")"
N="${N:-1}"
CKPT="${CKPT:-checkpoints/multitask_32.pt}"
: "${UNIBOT_SUBMISSION_TOKEN:?需要设置 UNIBOT_SUBMISSION_TOKEN}"

mkdir -p logs
pids=()
for i in $(seq 0 $((N-1))); do
  port=$((8765 + i))
  echo ">> 启动端口 $port"
  UNIBOT_SUBMISSION_TOKEN="$UNIBOT_SUBMISSION_TOKEN" \
  UNIBOT_ACT_CKPT="$CKPT" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python run_mt_server.py "$port" > "logs/mt_$port.log" 2>&1 &
  pids+=($!)
  sleep 3
done
echo "已启动 $N 个服务 (端口 8765..$((8765+N-1))), pids: ${pids[*]}"
echo "日志: logs/mt_<port>.log ; 停止: kill ${pids[*]}"
wait
