#!/usr/bin/env bash
# 验证增强训练后的checkpoint：加载测试、接口完整性、推理正确性
set -euo pipefail
cd /home/ist/桌面/unitree/program
source ~/miniconda3/etc/profile.d/conda.sh
conda activate isaaclab45

CKPT_ABS="${CKPT_ABS:-/home/ist/桌面/unitree/program/checkpoints/multitask_32_aug.pt}"
if [ ! -f "$CKPT_ABS" ]; then
  echo "ERROR: $CKPT_ABS not found"; exit 1
fi

echo "=== 1. Checkpoint metadata ==="
python - <<PY
import torch
ck=torch.load("$CKPT_ABS", map_location="cpu", weights_only=False)
print("keys:", list(ck.keys()))
print("epoch:", ck.get("epoch"))
print("best val:", ck.get("best"))
print("cfg control_space:", ck["cfg"]["control_space"])
print("cfg n_cams:", ck["cfg"]["n_cams"])
print("cfg obs_chunk:", ck["cfg"]["obs_chunk"])
print("cfg action_chunk:", ck["cfg"]["action_chunk"])
print("norm tasks:", len(ck["norm"]))
PY

echo ""
echo "=== 2. Load into MTACTPolicy + inference ==="
cd /home/ist/桌面/unitree/demo/unibot_submission
export UNIBOT_ACT_CKPT="$CKPT_ABS"
export UNIBOT_SUBMISSION_TOKEN="test-token-12345"
python - <<'PY'
import sys, numpy as np
sys.path.insert(0, ".")
from unibot.mt_act_policy import MTACTPolicy, IFACE_CAM, OBS_STATE_KEYS
p = MTACTPolicy()
meta = p.metadata  # @property, no parens
print("metadata keys:", list(meta.keys()))
assert set(meta.keys()) == {"control_space","obs_delta_indices","image_resize","action_chunk_size","token"}, "metadata field mismatch"
print("  control_space:", meta["control_space"])
print("  obs_delta_indices count:", len(meta["obs_delta_indices"]))
print("  image_resize count:", len(meta["image_resize"]))
print("  action_chunk_size:", meta["action_chunk_size"])
print("  token:", meta["token"])
assert meta["token"] == "test-token-12345"

# 构造真实观测(相机用IFACE_CAM键, state用OBS_STATE_KEYS, obs_chunk=2帧)
# 新协议:从 obs_delta_indices 推断 obs_chunk(时间轴长度)
sample_key = list(meta["obs_delta_indices"].keys())[1]  # 跳过 language
oc = len(meta["obs_delta_indices"][sample_key])
obs = {"observation.language": "test instruction"}
for cam in IFACE_CAM:
    obs[cam] = np.zeros((oc, 480, 640, 3), dtype=np.uint8)
import unibot.mapping as mapping
for k in OBS_STATE_KEYS:
    obs[k] = np.zeros((oc, mapping.IFACE_DIMS[k]), dtype=np.float32)

act = p.get_action(obs)
print("action keys:", list(act.keys()))
assert "meta.token" in act and act["meta.token"] == "test-token-12345", "token not echoed"
for k in act:
    if k == "meta.token": continue
    arr = np.asarray(act[k])
    assert np.isfinite(arr).all(), f"{k} has nan/inf"
    print(f"  {k}: shape {arr.shape}")
print("MTACTPolicy loads, metadata compliant, inference OK, token echoed, no nan/inf")

# reset check
r = p.reset()
print("reset:", r)
PY

echo ""
echo "=== 3. Size comparison ==="
cd /home/ist/桌面/unitree/program
ls -lh checkpoints/multitask_32.pt checkpoints/multitask_32_aug.pt checkpoints/multitask_32_aug2.pt 2>/dev/null | awk '{print $9, $5}'

echo ""
echo "=== ALL CHECKS PASSED ==="
