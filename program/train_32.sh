#!/usr/bin/env bash
# 全 32 任务训练（手动批次加载，无 DataLoader）
set -e
cd "$(dirname "$0")"
source /home/ist/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab45

TASKS=(
  G1_Dex1_ArrangePlates        G1_Dex1_ArrangeTestTubes     G1_Dex1_ColorArrangement
  G1_Dex1_ConveyorSorting      G1_Dex1_DisconnectEthernet   G1_Dex1_FoldTowel
  G1_Dex1_FruitCollection      G1_Dex1_FruitSorting         G1_Dex1_HangCup
  G1_Dex1_OrganizeBookshelf    G1_Dex1_OrganizePencilCase   G1_Dex1_OrganizeStationery
  G1_Dex1_OrganizeTools        G1_Dex1_PackBag              G1_Dex1_PackDoll
  G1_Dex1_PackPhone            G1_Dex1_PaperCupStacking     G1_Dex1_PickOutBatteries
  G1_Dex1_PlacePhotoFrame      G1_Dex1_PlugCharger          G1_Dex1_PlugInEthernet
  G1_Dex1_PourOutMedicine      G1_Dex1_RemovePinnedNote     G1_Dex1_SpellRobot
  G1_Dex1_StackBowls           G1_Dex1_StoreCups            G1_Dex1_StoreEarphones
  G1_Dex1_StorePaddle          G1_Dex1_SyringeWaterTransfer G1_Dex1_ToolboxStorage
  G1_Dex1_Unlock               G1_Dex1_ZipUp
)

echo "=== 全 32 任务通才训练(手动批次) ==="
echo "Tasks: ${#TASKS[@]}"
echo ""

python train_multitask.py \
  --tasks "${TASKS[@]}" \
  --epochs 40 --batch 8 --model v2 \
  --lang-drop 0.15 --stride 2 \
  "$@" \
  --out checkpoints/multitask_32.pt
