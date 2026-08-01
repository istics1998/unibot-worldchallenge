"""跨全部 32 任务的开环单步动作 MAE 汇总(CPU,不占显存)。

对每个任务取 1 个 episode、按 stride 抽帧,喂真实观测给模型,统计各动作维度
MAE(物理单位),按 arm 误差排名 —— 找出模型最弱/最强的任务,给出比聚合
val 损失更细的信心评估。注意仍是开环(不回灌),衡量单步预测质量。

用法:
    cd program && CUDA_VISIBLE_DEVICES="" \
        UNIBOT_ACT_CKPT=checkpoints/multitask_32_aug2.pt \
        python scripts/eval_all_tasks.py [STRIDE] [OUT.json]
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

os.environ.setdefault("UNIBOT_SUBMISSION_TOKEN", "eval-token")
os.environ.setdefault("UNIBOT_ACT_CKPT", "checkpoints/multitask_32_aug2.pt")
os.environ["UNIBOT_SAFETY"] = "off"  # 评估裸模型质量

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM = os.path.dirname(HERE)
REPO = os.path.dirname(PROGRAM)
sys.path.insert(0, PROGRAM)

from unibot.mt_act_policy import MTACTPolicy, CAMS, DS_CAM_TO_IFACE
from unibot.train.torch_dataset import OBS_STATE_KEYS
from unibot.dataset import UniBotDataset, make_obs_chunk


def load_rgb(ep_dir, cam, t):
    p = os.path.join(ep_dir, cam, f"{t:04d}.jpg")
    img = cv2.imread(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None


def eval_task(p, task, stride):
    root = os.path.join(REPO, "datasets", task)
    fdir = os.path.join(root, "frames")
    eps_file = os.path.join(fdir, "episodes.txt")
    if not os.path.exists(eps_file):
        return None
    ep = [int(x) for x in open(eps_file).read().split()][0]
    ep_dir = os.path.join(fdir, f"ep{ep:04d}")
    ds = UniBotDataset(root)
    df = ds.episode(ep)
    n_df = len(df)
    state_phys = ds.obs_state(df)
    act_phys = ds.actions(df, p._control_space)
    instr = ds.language(ep)
    oc = p.obs_chunk

    idxs = sorted(int(f[:-4]) for f in os.listdir(os.path.join(ep_dir, CAMS[0]))
                  if f.endswith(".jpg"))
    idxs = [t for t in idxs if t < n_df][::stride]

    err = {k: [] for k in p.action_keys}
    rng = {k: None for k in p.action_keys}
    for t in idxs:
        obs = {"observation.language": instr}
        cidx = [max(0, t - oc + 1 + i) for i in range(oc)]
        for cam in CAMS:
            fr = [load_rgb(ep_dir, cam, ci) for ci in cidx]
            fr = [f if f is not None else np.zeros((240, 320, 3), np.uint8) for f in fr]
            obs[DS_CAM_TO_IFACE[cam]] = np.stack(fr).astype(np.uint8)
        sc = make_obs_chunk(state_phys, t, oc)
        for k in OBS_STATE_KEYS:
            obs[k] = sc[k].astype(np.float32)
        act = p.get_action(obs)
        for k in p.action_keys:
            gt = act_phys[k][min(t, n_df - 1)]
            err[k].append(np.abs(np.asarray(act[k])[0] - gt).mean())
    return {k: float(np.mean(v)) for k, v in err.items()}, instr, len(idxs)


def main():
    stride = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/eval_all_tasks.json"

    print(f"[load] ckpt={os.environ['UNIBOT_ACT_CKPT']} (CPU, stride={stride})")
    p = MTACTPolicy()
    tasks = sorted(os.path.basename(os.path.dirname(os.path.dirname(x)))
                   for x in glob.glob(os.path.join(REPO, "datasets", "*", "meta", "stats.json")))

    results = {}
    for i, task in enumerate(tasks, 1):
        try:
            r = eval_task(p, task, stride)
            if r is None:
                print(f"  [{i:2d}/{len(tasks)}] {task:34s} SKIP (no frames)")
                continue
            mae, instr, nf = r
            arm = (mae["action.left_arm"] + mae["action.right_arm"]) / 2
            grip = (mae["action.left_gripper"] + mae["action.right_gripper"]) / 2
            results[task] = {"arm_mae": arm, "grip_mae": grip, "n_frames": nf,
                             "per_key": mae}
            print(f"  [{i:2d}/{len(tasks)}] {task:34s} arm={arm:.4f} grip={grip:.3f} ({nf}f)")
        except Exception as e:
            print(f"  [{i:2d}/{len(tasks)}] {task:34s} ERROR {e}")

    json.dump(results, open(out, "w"), indent=2)
    print(f"\n[saved] {out}")

    ranked = sorted(results.items(), key=lambda kv: kv[1]["arm_mae"])
    arms = [v["arm_mae"] for v in results.values()]
    print(f"\n=== 汇总({len(results)} 任务)|| arm MAE 均值 {np.mean(arms):.4f} "
          f"中位 {np.median(arms):.4f} 最差 {np.max(arms):.4f} ===")
    print("最好 5:", ", ".join(f"{t.replace('G1_Dex1_','')}={v['arm_mae']:.3f}"
                               for t, v in ranked[:5]))
    print("最差 5:", ", ".join(f"{t.replace('G1_Dex1_','')}={v['arm_mae']:.3f}"
                               for t, v in ranked[-5:]))


if __name__ == "__main__":
    main()
