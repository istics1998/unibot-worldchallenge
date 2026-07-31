"""验证多任务 language 条件是否真正起作用。

关键测试:用【完全相同的图像+state】,只改 task_text(language),
看模型输出的动作是否随之改变。若不同 → language 条件生效;若相同 → 模型忽略了 language。

同时用各任务真实数据做一次动作重建误差检查(喂对应 task_text 应误差最小)。
"""
import os
import sys

import numpy as np
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from unibot.train.multitask_model_v2 import MultiTaskACTv2 as MultiTaskACT
from unibot.train.multitask_dataset import MultiTaskACTDataset

CKPT = "checkpoints/multitask_3_v2.pt"
ROOT_TEMPLATE = "../datasets/{}"


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(CKPT, map_location=dev)
    cfg = ck["cfg"]
    tasks = cfg["tasks"]
    print("tasks:", tasks)

    model = MultiTaskACT(cfg["state_dim"], cfg["act_dim_per_step"],
                         cfg["action_chunk"], n_cams=cfg["n_cams"]).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    # 取一个真实样本(来自 HangCup)
    task_roots = {t: ROOT_TEMPLATE.format(t) for t in tasks}
    ds = MultiTaskACTDataset(task_roots, control_space=cfg["control_space"],
                             obs_chunk=cfg["obs_chunk"], action_chunk=cfg["action_chunk"],
                             episodes_per_task=5)
    imgs, obs, act_gt, real_task = ds[0]
    imgs = imgs[None].to(dev); obs = obs[None].to(dev)
    print(f"\n样本来自: {real_task}")

    # 测试1:同一观测,不同 language,看输出差异
    print("\n=== 测试1:固定观测,改变 language 指令 ===")
    outs = {}
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for t in tasks:
            outs[t] = model(imgs, obs, [t])[0].float().cpu().numpy()
    for i, ta in enumerate(tasks):
        for tb in tasks[i+1:]:
            diff = np.abs(outs[ta] - outs[tb]).mean()
            print(f"  {ta[8:]:20s} vs {tb[8:]:20s} 动作平均差异 = {diff:.4f}")
    print("  (差异明显>0 说明 language 条件生效,模型据指令产生不同动作)")

    # 测试2:喂对应 task_text,重建误差应最小
    print("\n=== 测试2:各任务真实样本,喂不同 language 的重建误差 ===")
    for real in tasks:
        # 找该任务的一个样本
        idx = next(i for i in range(len(ds)) if ds._index[i][0] == real)
        im, ob, gt, _ = ds[idx]
        im = im[None].to(dev); ob = ob[None].to(dev); gt = gt.numpy()
        errs = {}
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for t in tasks:
                pred = model(im, ob, [t])[0].float().cpu().numpy()
                errs[t] = np.abs(pred - gt).mean()
        best = min(errs, key=errs.get)
        mark = "✓" if best == real else "✗"
        print(f"  真实={real[8:]:18s} -> 最小误差 language={best[8:]:18s} {mark}")
        for t in tasks:
            print(f"      喂 {t[8:]:18s}: L1={errs[t]:.4f}")

    print("\n验证完成。")


if __name__ == "__main__":
    main()
