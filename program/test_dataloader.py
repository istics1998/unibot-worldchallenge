"""诊断:测试 DataLoader 能否正常迭代第一批数据。"""
import os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from torch.utils.data import DataLoader, random_split
from unibot.train.multitask_dataset import MultiTaskACTDataset

TASKS_3 = ["G1_Dex1_HangCup", "G1_Dex1_StoreCups", "G1_Dex1_PlugCharger"]
ROOT_TEMPLATE = "../datasets/{}"
task_roots = {t: ROOT_TEMPLATE.format(t) for t in TASKS_3}
ds = MultiTaskACTDataset(task_roots, control_space="joint",
                         obs_chunk=2, action_chunk=16, episodes_per_task=2)
print(f"Dataset size: {len(ds)}")

for nw in [0, 1, 2]:
    print(f"\n--- Testing workers={nw} ---")
    dl = DataLoader(ds, batch_size=4, shuffle=True, drop_last=True,
                    num_workers=nw, pin_memory=False, persistent_workers=nw>0)
    t0 = time.time()
    try:
        for i, (imgs, obs, act, tasks) in enumerate(dl):
            elapsed = time.time() - t0
            print(f"  batch {i}: shape imgs={imgs.shape} obs={obs.shape} act={act.shape} | {elapsed:.1f}s")
            if i >= 3:
                break
        print(f"  ✅ workers={nw} OK, {elapsed:.1f}s for first 4 batches")
    except Exception as e:
        print(f"  ❌ workers={nw} FAILED: {e}")
    finally:
        # cleanup workers
        if nw > 0:
            del dl
