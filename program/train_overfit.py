"""端到端管线验证:在少量 episode 上过拟合,确认 数据->归一化->训练 全链路可跑。

    python train_overfit.py [task_dir] [--episodes N] [--steps S] [--control joint|ee]
"""
import argparse
import sys

import torch
from torch.utils.data import DataLoader

from unibot.train.torch_dataset import UniBotTorchDataset, OBS_STATE_KEYS
from unibot.train.model import MLPPolicy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", nargs="?", default="../datasets/G1_Dex1_HangCup")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--control", default="joint", choices=["joint", "ee"])
    ap.add_argument("--batch", type=int, default=256)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = UniBotTorchDataset(args.task, control_space=args.control, max_episodes=args.episodes)
    print(f"dataset: {len(ds)} samples from {args.episodes} episodes | "
          f"obs_dim={ds.obs_dim} act_dim={ds.act_dim} | device={dev}")
    print(f"obs keys={OBS_STATE_KEYS}")
    print(f"action keys={ds.action_keys}")

    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True)
    model = MLPPolicy(ds.obs_dim, ds.act_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    lossf = torch.nn.SmoothL1Loss()

    model.train()
    step = 0
    first = None
    while step < args.steps:
        for obs, act in dl:
            obs, act = obs.to(dev), act.to(dev)
            pred = model(obs)
            loss = lossf(pred, act)
            opt.zero_grad(); loss.backward(); opt.step()
            if first is None:
                first = loss.item()
            step += 1
            if step % 50 == 0 or step == 1:
                print(f"step {step:4d} | loss {loss.item():.5f}")
            if step >= args.steps:
                break
    print(f"\nfirst loss {first:.5f} -> final {loss.item():.5f} "
          f"({'DOWN, pipeline OK' if loss.item() < first * 0.5 else 'check: loss not dropping'})")


if __name__ == "__main__":
    main()
