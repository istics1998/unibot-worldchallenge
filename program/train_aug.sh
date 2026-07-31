#!/usr/bin/env bash
# 增强微调:从已收敛的 multitask_32.pt 暖启动,开启图像增强,新余弦调度。
# 架构/接口完全不变,只改善泛化。产出写到新文件,验证通过再替换提交包。
set -uo pipefail
cd /home/ist/桌面/unitree/program
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab45
export UNIBOT_ACT_CKPT=checkpoints/multitask_32.pt
TASKS=$(python - <<'PY'
import os
print(" ".join(sorted(d for d in os.listdir("../datasets") if d.startswith("G1_Dex1_"))))
PY
)
python train_multitask.py \
  --tasks $TASKS \
  --model v2 --control joint --chunk 16 --obs-chunk 2 \
  --batch 8 --lr 6e-5 --epochs 24 --stride 2 --lang-drop 0.15 \
  --augment \
  --init-weights checkpoints/multitask_32.pt \
  --out checkpoints/multitask_32_aug.pt \
  2>&1 | tee training_32_aug.log
