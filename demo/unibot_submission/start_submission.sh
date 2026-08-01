#!/usr/bin/env bash
# 评测当天一键启动:传入 N + token → 起 N 个连续端口(共享一份模型)→ 自检 → 保持运行。
#
#   ./start_submission.sh <N> <UNIBOT_SUBMISSION_TOKEN>
#   ./start_submission.sh 10 abc123...           # 主办给的 N 和本次 token
#   UNIBOT_SUBMISSION_TOKEN=abc123 ./start_submission.sh 10   # token 也可走环境变量
#
# 手册约束:N≤10;端口从 8765 起连续 N 个(8765..8765+N-1);远程接入,主办连你这 N 个端口。
# 方案二(run_shared.py):单进程一份模型服务全部端口,显存 ~2.8GB 恒定,N=10 单卡也够。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

# ---- 参数 ----
N="${1:-}"
TOKEN="${2:-${UNIBOT_SUBMISSION_TOKEN:-}}"
CKPT="${UNIBOT_ACT_CKPT:-checkpoints/multitask_32_aug2.pt}"   # 默认用 round2 增强微调权重(best val 0.0468,三者最优);round1 为 multitask_32_aug.pt,base 为 multitask_32.pt
CONDA_ENV="${CONDA_ENV:-isaaclab45}"
BASE_PORT=8765

die() { echo "[start] 错误: $*" >&2; exit 1; }

[[ -n "$N" ]] || die "缺少 N。用法: ./start_submission.sh <N> <token>"
[[ "$N" =~ ^[0-9]+$ ]] || die "N 必须是整数,收到 '$N'"
(( N >= 1 && N <= 10 )) || die "N 必须在 1..10(手册 N<=10),收到 $N"
[[ -n "$TOKEN" ]] || die "缺少 token。作为第二个参数传入,或设 UNIBOT_SUBMISSION_TOKEN"
[[ -f "$CKPT" ]] || die "找不到 checkpoint: $CKPT"

# ---- conda 环境 ----
for c in "$HOME/miniconda3" "$HOME/anaconda3"; do
  [[ -f "$c/etc/profile.d/conda.sh" ]] && source "$c/etc/profile.d/conda.sh" && break
done
conda activate "$CONDA_ENV" 2>/dev/null || die "无法激活 conda 环境 '$CONDA_ENV'"

export UNIBOT_SUBMISSION_TOKEN="$TOKEN"
export UNIBOT_ACT_CKPT="$CKPT"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

LAST_PORT=$(( BASE_PORT + N - 1 ))
mkdir -p logs
LOG="logs/submission.log"
: > "$LOG"

# ---- 网络检查提示 ----
EVAL_IP="183.247.175.198"
echo "[start] N=$N  端口 $BASE_PORT..$LAST_PORT  ckpt=$CKPT  env=$CONDA_ENV"
echo "[start] 评测方 IP: $EVAL_IP — 确保防火墙已放行该 IP 访问这些端口。"
if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -qi "Status: active"; then
  for (( p=BASE_PORT; p<=LAST_PORT; p++ )); do
    if ! ufw status | grep -qE "^$p.*ALLOW.*$EVAL_IP"; then
      echo "[start] 提示:ufw 防火墙已启用,但未见明确放行 $EVAL_IP → $p 的规则。需要时运行:"
      echo "          sudo ufw allow from $EVAL_IP to any port $BASE_PORT:$LAST_PORT proto tcp"
      break
    fi
  done
fi
echo "[start] 启动共享模型服务(日志: $LOG)..."

# ---- 后台起服务,退出时清理 ----
python run_shared.py "$N" >> "$LOG" 2>&1 &
SERVER_PID=$!
cleanup() { echo; echo "[start] 关闭服务 (pid $SERVER_PID)..."; kill "$SERVER_PID" 2>/dev/null || true; }
trap cleanup INT TERM EXIT

# ---- 等待 N 个端口全部监听就绪(最多 120s,含模型加载)----
echo -n "[start] 等待模型加载与端口监听 "
for _ in $(seq 1 120); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo; echo "[start] 服务进程已退出,日志尾部:" >&2; tail -20 "$LOG" >&2; exit 1
  fi
  up=0
  for (( p=BASE_PORT; p<=LAST_PORT; p++ )); do
    (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null && { exec 3>&- 3<&-; up=$((up+1)); }
  done
  if (( up == N )); then echo " 就绪 ($up/$N)"; break; fi
  echo -n "."; sleep 1
done
up=0
for (( p=BASE_PORT; p<=LAST_PORT; p++ )); do
  (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null && { exec 3>&- 3<&-; up=$((up+1)); }
done
(( up == N )) || { echo; die "端口未全部就绪 ($up/$N),日志: $LOG"; }

# ---- 自检:官方客户端逐端口跑协议校验 ----
echo "[start] 自检:官方 run_client 校验每个端口..."
ok=0
for (( p=BASE_PORT; p<=LAST_PORT; p++ )); do
  if python example/run_client.py "ws://127.0.0.1:$p" > "logs/selfcheck_$p.log" 2>&1 \
       && grep -q "All steps passed validation" "logs/selfcheck_$p.log"; then
    cs=$(grep -m1 "control_space" "logs/selfcheck_$p.log" | sed 's/^ *//')
    echo "  [OK] 端口 $p — $cs"
    ok=$((ok+1))
  else
    echo "  [FAIL] 端口 $p — 见 logs/selfcheck_$p.log" >&2
    tail -5 "logs/selfcheck_$p.log" >&2
  fi
done

MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | tail -1 || echo "n/a")
echo "[start] 自检通过 $ok/$N 端口  |  GPU 显存: $MEM"
(( ok == N )) || die "有端口自检未通过,先排查再让主办接入。"

echo
echo "======================================================================"
echo "  就绪:$N 个端口 ($BASE_PORT..$LAST_PORT) 全部通过校验,可让主办接入。"
echo "  评测 IP: $EVAL_IP (防火墙需已放行)"
echo "  服务在前台保持运行 —— 评测全程请勿关闭此终端 / 勿断网 / 勿休眠。"
echo "  结束评测:在此按 Ctrl+C 停止。"
echo "======================================================================"

# ---- 转前台守护:阻塞直到服务退出或用户 Ctrl+C ----
wait "$SERVER_PID"
