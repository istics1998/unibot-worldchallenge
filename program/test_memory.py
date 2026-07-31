"""快速验证多任务训练能否在 8GB 显存跑通。
逐步增大 batch 测 forward + backward,找到最大可用 batch。
"""
import os, sys, time, gc
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from unibot.train.multitask_model_v2 import MultiTaskACTv2
from unibot.train.act_dataset import CAMS
from unibot import mapping
from unibot.train.torch_dataset import OBS_STATE_KEYS

# 采样一些数据集,计算实际 state_dim / act_dim
ROOT_TEMPLATE = "../datasets/{}"
TASKS_32 = [
    "G1_Dex1_HangCup", "G1_Dex1_StoreCups", "G1_Dex1_PlugCharger",
    "G1_Dex1_StackBowls", "G1_Dex1_DisconnectEthernet", "G1_Dex1_PlacePhotoFrame",
    "G1_Dex1_FruitSorting", "G1_Dex1_FruitCollection", "G1_Dex1_OrganizeBookshelf",
    "G1_Dex1_ZipUp", "G1_Dex1_PackBag", "G1_Dex1_Unlock",
    "G1_Dex1_PlugInEthernet", "G1_Dex1_PaperCupStacking", "G1_Dex1_StoreEarphones",
    "G1_Dex1_PourOutMedicine", "G1_Dex1_SyringeWaterTransfer", "G1_Dex1_StorePaddle",
    "G1_Dex1_RemovePinnedNote", "G1_Dex1_SpellRobot", "G1_Dex1_PickOutBatteries",
    "G1_Dex1_PackPhone", "G1_Dex1_PackDoll", "G1_Dex1_ConveyorSorting",
    "G1_Dex1_FoldTowel", "G1_Dex1_OrganizePencilCase", "G1_Dex1_OrganizeStationery",
    "G1_Dex1_OrganizeTools", "G1_Dex1_ToolboxStorage", "G1_Dex1_ArrangePlates",
    "G1_Dex1_ArrangeTestTubes", "G1_Dex1_ColorArrangement",
]

obs_chunk, action_chunk = 2, 16
obs_state_keys = OBS_STATE_KEYS
action_keys = mapping.action_keys_for("joint")
state_dim = obs_chunk * sum(mapping.IFACE_DIMS[k] for k in obs_state_keys)
act_dim_per_step = sum(mapping.IFACE_DIMS[k] for k in action_keys)

print(f"state_dim={state_dim} | act_dim_per_step={act_dim_per_step} | chunk={action_chunk}")
print(f"Tasks: {len(TASKS_32)}")
print()

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {dev}")
if dev == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")

# 构建模型
model = MultiTaskACTv2(state_dim, act_dim_per_step, action_chunk, n_cams=4).to(dev)
nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Trainable params: {nparam/1e6:.1f}M")
print(f"CLIP (frozen): ~150M")

# 生成 batch
def make_batch(B, H=240, W=320):
    imgs = torch.randn(B, 4, 3, H, W, device=dev)
    obs = torch.randn(B, state_dim, device=dev)
    act = torch.randn(B, action_chunk, act_dim_per_step, device=dev)
    tasks = [TASKS_32[i % len(TASKS_32)] for i in range(B)]
    return imgs, obs, act, tasks

# 逐步增大 batch,测 forward + backward
loss_fn = torch.nn.L1Loss()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

for B in [1, 2, 4, 6, 8]:
    gc.collect(); torch.cuda.empty_cache()
    try:
        t0 = time.time()
        imgs, obs, act, tasks = make_batch(B)
        pred = model(imgs, obs, tasks)
        loss = loss_fn(pred, act)
        loss.backward()
        opt.step(); opt.zero_grad()
        elapsed = time.time() - t0
        used = torch.cuda.max_memory_allocated(dev) / 1e9
        t_free = torch.cuda.mem_get_info(dev)[0] / 1e9
        print(f"  batch={B:2d} | forward+backward {elapsed:.2f}s | peak={used:.2f}GB | free={t_free:.2f}GB | OK")
    except torch.cuda.OutOfMemoryError as e:
        print(f"  batch={B:2d} | OOM ❌")
        break
    except Exception as e:
        print(f"  batch={B:2d} | error: {e}")
        break
    del imgs, obs, act, pred, loss

max_b = 0
try:
    max_b = B if 'e' not in dir() or 'OOM' not in str(e) else B - 1
except:
    max_b = B
print(f"\nMax batch size for 8GB VRAM: {max_b}")

# 也测下推理(inference,no grad)
print("\n--- Inference only ---")
for B in [1, 2, 4, 8, 16, 32]:
    gc.collect(); torch.cuda.empty_cache()
    try:
        torch.cuda.reset_peak_memory_stats()
        imgs, obs, act, tasks = make_batch(B)
        with torch.no_grad(), torch.amp.autocast("cuda"):
            pred = model(imgs, obs, tasks)
        used = torch.cuda.max_memory_allocated(dev) / 1e9
        t_free = torch.cuda.mem_get_info(dev)[0] / 1e9
        print(f"  batch={B:2d} inference | peak={used:.2f}GB | free={t_free:.2f}GB | OK")
    except torch.cuda.OutOfMemoryError:
        print(f"  batch={B:2d} inference | OOM ❌")
        break
    except Exception as e:
        print(f"  batch={B:2d} inference | error: {e}")
        break

print("\nDone.")
