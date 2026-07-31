#!/usr/bin/env bash
# ============================================================================
# UniBot-V1 Challenge — 一键复现脚本
# clone 本仓库后运行本脚本即可从零复现「32 任务通才模型」。
#
# 复现全链路:
#   1) 建 conda 环境 + 装依赖
#   2) 从 hf-mirror 逐任务下载最小训练集(4 路视频 + 标签),提帧为 jpg,删 mp4
#   3) 训练 base 模型(multitask_32.pt)
#   4) 增强微调(multitask_32_aug.pt / _aug2.pt),提升泛化
#
# 用法:
#   bash reproduce.sh env      # 只建环境装依赖
#   bash reproduce.sh data     # 只下载 + 提帧(约 18G,耗时取决于镜像带宽)
#   bash reproduce.sh train    # 只训练(需先完成 data)
#   bash reproduce.sh all      # 依次执行 env -> data -> train
#
# 环境变量(可选):
#   CONDA_HOME   conda 安装路径,默认 $HOME/miniconda3
#   ENV_NAME     conda 环境名,默认 unibot
#   MAX_EPS      每任务提取的最大 episode 数,默认 25(与原始训练一致的上限)
# ============================================================================
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

CONDA_HOME="${CONDA_HOME:-$HOME/miniconda3}"
ENV_NAME="${ENV_NAME:-unibot}"
export MAX_EPS="${MAX_EPS:-25}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# 32 个任务(通才模型的完整任务集)
TASKS=(
  G1_Dex1_ArrangePlates G1_Dex1_ArrangeTestTubes G1_Dex1_ColorArrangement
  G1_Dex1_ConveyorSorting G1_Dex1_DisconnectEthernet G1_Dex1_FoldTowel
  G1_Dex1_FruitCollection G1_Dex1_FruitSorting G1_Dex1_HangCup
  G1_Dex1_OrganizeBookshelf G1_Dex1_OrganizePencilCase G1_Dex1_OrganizeStationery
  G1_Dex1_OrganizeTools G1_Dex1_PackBag G1_Dex1_PackDoll G1_Dex1_PackPhone
  G1_Dex1_PaperCupStacking G1_Dex1_PickOutBatteries G1_Dex1_PlacePhotoFrame
  G1_Dex1_PlugCharger G1_Dex1_PlugInEthernet G1_Dex1_PourOutMedicine
  G1_Dex1_RemovePinnedNote G1_Dex1_SpellRobot G1_Dex1_StackBowls
  G1_Dex1_StoreCups G1_Dex1_StoreEarphones G1_Dex1_StorePaddle
  G1_Dex1_SyringeWaterTransfer G1_Dex1_ToolboxStorage G1_Dex1_Unlock
  G1_Dex1_ZipUp
)

activate_env() {
  # shellcheck disable=SC1091
  source "$CONDA_HOME/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME"
}

do_env() {
  echo ">>> [env] 创建 conda 环境 '$ENV_NAME' (python 3.10)"
  # shellcheck disable=SC1091
  source "$CONDA_HOME/etc/profile.d/conda.sh"
  conda env list | grep -q "^$ENV_NAME " || conda create -y -n "$ENV_NAME" python=3.10
  conda activate "$ENV_NAME"
  echo ">>> [env] 安装训练依赖"
  pip install -r program/requirements-train.txt
  echo ">>> [env] 完成"
}

do_data() {
  activate_env
  echo ">>> [data] 逐任务下载 + 提帧 (MAX_EPS=$MAX_EPS, 镜像=$HF_ENDPOINT)"
  for TASK in "${TASKS[@]}"; do
    echo "############ ${TASK} ############"
    if [ -f "datasets/${TASK}/frames/episodes.txt" ]; then
      echo "已有帧,跳过"; continue
    fi
    bash scripts/fetch_task.sh "${TASK}" || { echo "下载失败,跳过"; continue; }
    ok=1
    for cam in head_stereo_left head_stereo_right wrist_left wrist_right; do
      f="datasets/${TASK}/videos/observation.images.${cam}/chunk-000/file-000.mp4"
      [ "$(stat -c%s "$f" 2>/dev/null || echo 0)" -gt 1048576 ] || ok=0
    done
    [ "$ok" = 1 ] || { echo "视频不全,跳过"; continue; }
    python scripts/extract_frames.py "${TASK}" || { echo "提帧失败"; continue; }
    rm -rf "datasets/${TASK}/videos"   # 回收磁盘,只留 jpg
    echo ">> ${TASK} 完成,剩余磁盘: $(df -h . | tail -1 | awk '{print $4}')"
  done
  echo ">>> [data] 全部任务完成"
}

do_train() {
  activate_env
  cd program
  echo ">>> [train] 阶段 1/2: base 模型 -> checkpoints/multitask_32.pt"
  python -u train_multitask.py \
    --tasks "${TASKS[@]}" \
    --model v2 --control joint --chunk 16 --obs-chunk 2 \
    --batch 8 --lr 1e-4 --epochs 40 --stride 2 --lang-drop 0.15 \
    --out checkpoints/multitask_32.pt 2>&1 | tee training_32.log

  echo ">>> [train] 阶段 2/2: 增强微调 -> checkpoints/multitask_32_aug.pt"
  export UNIBOT_ACT_CKPT=checkpoints/multitask_32.pt
  python -u train_multitask.py \
    --tasks "${TASKS[@]}" \
    --model v2 --control joint --chunk 16 --obs-chunk 2 \
    --batch 8 --lr 6e-5 --epochs 24 --stride 2 --lang-drop 0.15 \
    --augment --init-weights checkpoints/multitask_32.pt \
    --out checkpoints/multitask_32_aug.pt 2>&1 | tee training_32_aug.log
  cd "$ROOT"
  echo ">>> [train] 完成。提交默认权重见 README。"
}

case "${1:-all}" in
  env)   do_env ;;
  data)  do_data ;;
  train) do_train ;;
  all)   do_env && do_data && do_train ;;
  *) echo "用法: bash reproduce.sh [env|data|train|all]"; exit 1 ;;
esac
