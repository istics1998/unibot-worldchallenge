#!/usr/bin/env bash
# 监控训练进度：GPU内存、进程状态、checkpoint更新时间
set -u
cd /home/ist/桌面/unitree/program
PID=$(cat train_aug.pid 2>/dev/null || echo "")
if [ -z "$PID" ] || ! ps -p "$PID" >/dev/null 2>&1; then
  echo "Training process not running"
  exit 1
fi

echo "=== Training Monitor (PID $PID) ==="
ps -p "$PID" -o pid,etime,%cpu,%mem,cmd | tail -1
echo ""
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
echo ""
if [ -f checkpoints/multitask_32_aug.pt ]; then
  echo "Checkpoint exists:"
  ls -lh checkpoints/multitask_32_aug.pt | awk '{print $6,$7,$8,$9,$5}'
else
  echo "No checkpoint yet (will appear after first epoch with val improvement)"
fi
echo ""
echo "Estimated progress: $(ps -p $PID -o etime=) elapsed"
echo "(Expected ~20-25min/epoch × 24 epochs ≈ 8-10 hours total)"
