"""扫描全部 32 个任务的示教数据,生成关节/夹爪的物理限位表 action_limits.json。

用于部署侧的 SafetyLimiter(防失控/护真机):
  - min/max/q01/q99 : 各动作维度的物理取值范围(跨任务取并集)
  - max_step        : 相邻控制步的 |动作增量| 的 q99(跨任务)—— 数据驱动的速率上限

checkpoint 的 norm 只存 mean/std,没有 min/max,故单独产出此表并随提交包发布
(datasets/ 被 gitignore,部署时不可依赖)。

用法:
    cd program && python scripts/build_action_limits.py
    # 输出: program/action_limits.json + 复制到 demo/unibot_submission/action_limits.json
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM = os.path.dirname(HERE)
REPO = os.path.dirname(PROGRAM)
sys.path.insert(0, PROGRAM)

from unibot import mapping
from unibot.dataset import UniBotDataset

ACTION_KEYS = mapping.action_keys_for("joint")  # grippers + pivot + arms
EPS_PER_TASK = 3          # 每任务采样几个 episode 估相邻步增量
DATASETS = os.path.join(REPO, "datasets")


def main():
    tasks = sorted(glob.glob(os.path.join(DATASETS, "*", "meta", "stats.json")))
    if not tasks:
        print(f"ERROR: no stats.json under {DATASETS}")
        sys.exit(1)

    lo = {k: [] for k in ACTION_KEYS}
    hi = {k: [] for k in ACTION_KEYS}
    q01 = {k: [] for k in ACTION_KEYS}
    q99 = {k: [] for k in ACTION_KEYS}
    step = {k: [] for k in ACTION_KEYS}  # 相邻步 |diff| 的 q99

    n = 0
    for statp in tasks:
        root = os.path.dirname(os.path.dirname(statp))
        s = json.load(open(statp))
        n += 1
        for k in ACTION_KEYS:
            if k in s:
                lo[k].append(np.asarray(s[k]["min"], float).reshape(-1))
                hi[k].append(np.asarray(s[k]["max"], float).reshape(-1))
                q01[k].append(np.asarray(s[k]["q01"], float).reshape(-1))
                q99[k].append(np.asarray(s[k]["q99"], float).reshape(-1))
        # 相邻步增量:采样若干 episode
        try:
            ds = UniBotDataset(root)
            eps_file = os.path.join(root, "frames", "episodes.txt")
            eps = ([int(x) for x in open(eps_file).read().split()][:EPS_PER_TASK]
                   if os.path.exists(eps_file) else list(range(EPS_PER_TASK)))
            for ep in eps:
                df = ds.episode(ep)
                acts = ds.actions(df, "joint")
                for k in ACTION_KEYS:
                    a = acts[k]
                    if len(a) > 1:
                        d = np.abs(np.diff(a, axis=0))
                        step[k].append(np.percentile(d, 99, axis=0))
        except Exception as e:
            print(f"  [warn] {os.path.basename(root)} diff sample failed: {e}")

    out = {}
    for k in ACTION_KEYS:
        if not lo[k]:
            continue
        out[k] = {
            "min":  np.min(lo[k], axis=0).tolist(),
            "max":  np.max(hi[k], axis=0).tolist(),
            "q01":  np.min(q01[k], axis=0).tolist(),
            "q99":  np.max(q99[k], axis=0).tolist(),
            "max_step": (np.max(step[k], axis=0).tolist() if step[k]
                         else (np.max(hi[k], axis=0) - np.min(lo[k], axis=0)).tolist()),
            "dim": int(np.asarray(lo[k][0]).size),
        }

    meta = {"_note": "physical action limits (union over all tasks); "
                     "max_step = q99 of |consecutive-step delta|. Used by SafetyLimiter.",
            "_tasks_scanned": n, "_eps_per_task": EPS_PER_TASK}
    payload = {"meta": meta, "limits": out}

    for dst in [os.path.join(PROGRAM, "action_limits.json"),
                os.path.join(REPO, "demo", "unibot_submission", "action_limits.json")]:
        with open(dst, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"wrote {dst}")

    print(f"\nscanned {n} tasks. limits:")
    for k in out:
        print(f"  {k:22s} dim={out[k]['dim']}  "
              f"min={np.round(out[k]['min'],3)}  max={np.round(out[k]['max'],3)}  "
              f"max_step={np.round(out[k]['max_step'],3)}")


if __name__ == "__main__":
    main()
