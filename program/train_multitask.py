"""训练多任务 ACT(含 language 条件) — 纯手动批次加载(无 DataLoader)。

避免 DataLoader 的 multiprocess 导致系统卡死。手动管理 shuffle + batching。

用法:
    python train_multitask.py [--tasks task1 task2 ...] [--eps-per-task N] \
        --epochs 40 --batch 8 --out checkpoints/multitask_32.pt
"""
import argparse
import os
import random
import time

import numpy as np
import torch

from unibot.train.multitask_dataset import MultiTaskACTDataset
from unibot.train.multitask_model import MultiTaskACT
from unibot.train.multitask_model_v2 import MultiTaskACTv2


TASKS_3 = ["G1_Dex1_HangCup", "G1_Dex1_StoreCups", "G1_Dex1_PlugCharger"]
ROOT_TEMPLATE = "../datasets/{}"


def manual_batches(indices, batch_size):
    """手动生成批次:shuffle + collate 成 batch tensor。
    Yields (imgs, obs, act, tasks_text) 各一个 batch。
    """
    random.shuffle(indices)
    for i in range(0, len(indices) - batch_size + 1, batch_size):
        batch_idx = indices[i:i + batch_size]
        yield batch_idx


def collate(samples, device):
    """把 list of (imgs, obs, act, task_text) collate 成 batch tensors。"""
    imgs = torch.stack([s[0] for s in samples]).to(device)
    obs = torch.stack([s[1] for s in samples]).to(device)
    act = torch.stack([s[2] for s in samples]).to(device)
    tasks = [s[3] for s in samples]
    return imgs, obs, act, tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=TASKS_3)
    ap.add_argument("--eps-per-task", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--obs-chunk", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--control", default="joint", choices=["joint", "ee"])
    ap.add_argument("--out", default="checkpoints/multitask_32.pt")
    ap.add_argument("--model", default="v2", choices=["v1", "v2"])
    ap.add_argument("--lang-drop", type=float, default=0.15)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--init-weights", type=str, default=None,
                    help="仅加载模型权重做暖启动(不恢复 opt/sched),用于换配方微调")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--augment", action="store_true",
                    help="训练时开启图像增强(色彩/亮度/平移缩放/噪声),提升泛化")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    task_roots = {t: ROOT_TEMPLATE.format(t) for t in args.tasks}
    ds = MultiTaskACTDataset(task_roots, control_space=args.control,
                             obs_chunk=args.obs_chunk, action_chunk=args.chunk,
                             episodes_per_task=args.eps_per_task, frame_stride=args.stride,
                             augment=args.augment)
    if len(ds) == 0:
        print("ERROR: no samples loaded."); return

    # 手动切 train/val
    n_val = max(1, int(len(ds) * 0.05))
    rng = random.Random(0)
    all_idx = list(range(len(ds)))
    rng.shuffle(all_idx)
    train_idx = all_idx[n_val:]
    val_idx = all_idx[:n_val]

    print(f"tasks={args.tasks} | samples={len(ds)} train={len(train_idx)} val={len(val_idx)} | "
          f"state_dim={ds.state_dim} act/step={ds.act_dim_per_step} chunk={args.chunk} | dev={dev}")

    Model = MultiTaskACTv2 if args.model == "v2" else MultiTaskACT
    model = Model(ds.state_dim, ds.act_dim_per_step, args.chunk, n_cams=4).to(dev)
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model={args.model} lang_drop={args.lang_drop} | trainable params: {nparam/1e6:.1f}M (CLIP frozen)")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    lossf = torch.nn.L1Loss()

    start_epoch = 0
    best = 1e9
    if args.init_weights:
        ck = torch.load(args.init_weights, map_location=dev)
        model.load_state_dict(ck["model"])
        print(f"Warm-started weights from {args.init_weights} "
              f"(prev best val {ck.get('best', float('nan')):.4f}); fresh opt/sched")
    if args.resume:
        ck = torch.load(args.resume, map_location=dev)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        best = ck.get("best", 1e9)
        print(f"Resumed from epoch {ck['epoch']} (best val {best:.4f})")

    for ep in range(start_epoch, args.epochs):
        model.train(); t0 = time.time(); tot = 0; nb = 0
        for batch_idx in manual_batches(train_idx, args.batch):
            samples = [ds[i] for i in batch_idx]
            imgs, obs, act, tasks_text = collate(samples, dev)

            opt.zero_grad()
            with torch.amp.autocast("cuda"):
                if args.model == "v2" and args.lang_drop > 0:
                    dm = torch.rand(imgs.shape[0], device=dev) < args.lang_drop
                    pred = model(imgs, obs, tasks_text, lang_drop_mask=dm)
                else:
                    pred = model(imgs, obs, tasks_text)
                loss = lossf(pred, act)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += loss.item(); nb += 1

            # 每 1000 batch 打印进度
            if nb % 1000 == 0:
                elapsed = time.time() - t0
                print(f"  epoch {ep+1} batch {nb}/{len(train_idx)//args.batch} | loss {tot/nb:.4f} | {elapsed:.0f}s", flush=True)

        sched.step()

        # val(关闭增强,评估干净数据上的真实泛化)
        model.eval(); vtot = 0; vnb = 0
        ds.augment = False
        with torch.no_grad():
            for i in range(0, len(val_idx), args.batch):
                batch = val_idx[i:i + args.batch]
                samples = [ds[j] for j in batch]
                imgs, obs, act, tasks_text = collate(samples, dev)
                with torch.amp.autocast("cuda"):
                    vtot += lossf(model(imgs, obs, tasks_text), act).item()
                vnb += 1
        vl = vtot / max(1, vnb)
        ds.augment = args.augment
        print(f"epoch {ep+1:3d}/{args.epochs} | train {tot/nb:.4f} | val {vl:.4f} | {time.time()-t0:.0f}s", flush=True)

        if vl < best:
            best = vl
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save({
                "model": model.state_dict(),
                "base": model.base.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep, "best": best,
                "cfg": {"state_dim": ds.state_dim, "act_dim_per_step": ds.act_dim_per_step,
                        "action_chunk": args.chunk, "obs_chunk": args.obs_chunk,
                        "control_space": args.control, "n_cams": 4,
                        "obs_state_keys": list(next(iter(ds._tasks.values()))["norm"].mean.keys()),
                        "action_keys": list(ds.action_keys), "tasks": args.tasks,
                        "model_type": args.model},
                "norm": {t: {"mean": {k: ds._tasks[t]["norm"].mean[k].tolist()
                                      for k in ds._tasks[t]["norm"].mean},
                             "std": {k: ds._tasks[t]["norm"].std[k].tolist()
                                     for k in ds._tasks[t]["norm"].std}}
                         for t in ds._tasks},
            }, args.out)
    print(f"best val {best:.4f} -> saved {args.out}")


if __name__ == "__main__":
    main()
