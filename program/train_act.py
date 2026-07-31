"""训练 ACT 单任务策略,存 checkpoint(权重 + 归一化 + 配置)。

    python train_act.py [task_dir] --epochs 40 --chunk 16 --batch 16 --control joint
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from unibot.train.act_dataset import ACTDataset, OBS_STATE_KEYS, CAMS
from unibot.train.act_model import ACTPolicyNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="?", default="../datasets/G1_Dex1_HangCup")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--obs-chunk", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--control", default="joint", choices=["joint", "ee"])
    ap.add_argument("--out", default="checkpoints/act_hangcup.pt")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = ACTDataset(args.task, control_space=args.control,
                    obs_chunk=args.obs_chunk, action_chunk=args.chunk)
    n_val = max(1, int(len(ds) * 0.05))
    tr, va = random_split(ds, [len(ds) - n_val, n_val],
                          generator=torch.Generator().manual_seed(0))
    dl = DataLoader(tr, batch_size=args.batch, shuffle=True, drop_last=True,
                    num_workers=args.workers, pin_memory=True, persistent_workers=True)
    vdl = DataLoader(va, batch_size=args.batch, num_workers=2)
    print(f"samples={len(ds)} train={len(tr)} val={len(va)} | "
          f"state_dim={ds.state_dim} act/step={ds.act_dim_per_step} chunk={args.chunk} | dev={dev}")

    model = ACTPolicyNet(ds.state_dim, ds.act_dim_per_step, args.chunk, n_cams=len(CAMS)).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"model params: {nparam/1e6:.1f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    scaler = torch.cuda.amp.GradScaler()
    lossf = torch.nn.L1Loss()

    best = 1e9
    for ep in range(args.epochs):
        model.train(); t0 = time.time(); tot = 0; nb = 0
        for imgs, obs, act in dl:
            imgs, obs, act = imgs.to(dev), obs.to(dev), act.to(dev)
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                pred = model(imgs, obs)
                loss = lossf(pred, act)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += loss.item(); nb += 1
        sched.step()
        # val
        model.eval(); vtot = 0; vnb = 0
        with torch.no_grad():
            for imgs, obs, act in vdl:
                imgs, obs, act = imgs.to(dev), obs.to(dev), act.to(dev)
                with torch.cuda.amp.autocast():
                    vtot += lossf(model(imgs, obs), act).item(); vnb += 1
        vl = vtot / max(1, vnb)
        print(f"epoch {ep+1:3d}/{args.epochs} | train {tot/nb:.4f} | val {vl:.4f} | {time.time()-t0:.0f}s", flush=True)
        if vl < best:
            best = vl
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save({
                "model": model.state_dict(),
                "cfg": {"state_dim": ds.state_dim, "act_dim_per_step": ds.act_dim_per_step,
                        "action_chunk": args.chunk, "obs_chunk": args.obs_chunk,
                        "control_space": args.control, "n_cams": len(CAMS),
                        "obs_state_keys": OBS_STATE_KEYS, "action_keys": ds.action_keys,
                        "cams": CAMS},
                "norm": {"mean": {k: ds.norm.mean[k].tolist() for k in ds.norm.mean},
                         "std": {k: ds.norm.std[k].tolist() for k in ds.norm.std}},
            }, args.out)
    print(f"best val {best:.4f} -> saved {args.out}")


if __name__ == "__main__":
    main()
