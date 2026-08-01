"""开环模型验证:把真实 episode 的观测逐帧喂给训练好的 MTACTPolicy,
把模型预测的动作(chunk 第 0 步 = 下一步要执行的动作)与数据集真值叠在一起画图。

这是本地唯一能实测"模型对真实观测反应是否合理"的方式 —— 注意仍是开环
(每步都用真值观测,不把预测动作回灌仿真),所以它衡量的是"单步动作预测
质量",不等于闭环任务成功率(闭环只有主办方仿真能测)。

用法:
    python compare_pred_vs_gt.py <TASK> [EP] [OUT.png]
    UNIBOT_ACT_CKPT=checkpoints/multitask_32_aug2.pt \
        python compare_pred_vs_gt.py G1_Dex1_HangCup ep0000 /tmp/cmp.png
"""
import os
import sys
import cv2
import numpy as np

os.environ.setdefault("UNIBOT_SUBMISSION_TOKEN", "cmp-token")
os.environ.setdefault("UNIBOT_ACT_CKPT", "checkpoints/multitask_32_aug2.pt")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from unibot.mt_act_policy import MTACTPolicy, CAMS, DS_CAM_TO_IFACE
from unibot.train.torch_dataset import OBS_STATE_KEYS
from unibot.dataset import UniBotDataset, make_obs_chunk
from unibot import mapping

REPO = os.path.dirname(os.path.abspath(__file__))
# datasets/ 在仓库根(program 的上一级);兼容两种放置
DATA_ROOT = REPO if os.path.isdir(os.path.join(REPO, "datasets")) \
    else os.path.dirname(REPO)


def load_rgb(ep_dir, cam, t):
    p = os.path.join(ep_dir, cam, f"{t:04d}.jpg")
    img = cv2.imread(p)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 部署侧假设 RGB


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "G1_Dex1_HangCup"
    ep_s = sys.argv[2] if len(sys.argv) > 2 else "ep0000"
    out = sys.argv[3] if len(sys.argv) > 3 else f"/tmp/cmp_{task}_{ep_s}.png"
    ep = int(ep_s.replace("ep", ""))

    root = os.path.join(DATA_ROOT, "datasets", task)
    ep_dir = os.path.join(root, "frames", ep_s)
    assert os.path.isdir(ep_dir), f"not found {ep_dir}"

    print(f"[load] policy ckpt={os.environ['UNIBOT_ACT_CKPT']}")
    p = MTACTPolicy()
    oc = p.obs_chunk
    akeys = p.action_keys  # [left_gripper, right_gripper, pivot, left_arm, right_arm]
    control_space = p._control_space

    # 真值:物理单位的 state / action
    ds = UniBotDataset(root)
    df = ds.episode(ep)
    n_df = len(df)
    state_phys = ds.obs_state(df)                 # {k:(n,dim)} 物理单位
    act_phys = ds.actions(df, control_space)      # {k:(n,dim)} 物理单位
    instr = ds.language(ep)
    print(f"[data] {task} {ep_s}: {n_df} frames | instr='{instr}'")

    # 有 jpg 的帧号(与训练一致地按文件名索引)
    idxs = sorted(int(f[:-4]) for f in os.listdir(os.path.join(ep_dir, CAMS[0]))
                  if f.endswith(".jpg"))
    idxs = [t for t in idxs if t < n_df]

    pred_seq = {k: [] for k in akeys}
    gt_seq = {k: [] for k in akeys}
    ts = []

    for t in idxs:
        # 构造接口观测:图像取 obs_chunk 帧(policy 只用最后一帧),state 取 obs_chunk 帧
        obs = {"observation.language": instr}
        chunk_idx = [max(0, t - oc + 1 + i) for i in range(oc)]
        for cam in CAMS:
            frames = [load_rgb(ep_dir, cam, ci) for ci in chunk_idx]
            frames = [f if f is not None else np.zeros((240, 320, 3), np.uint8) for f in frames]
            obs[DS_CAM_TO_IFACE[cam]] = np.stack(frames).astype(np.uint8)
        sc = make_obs_chunk(state_phys, t, oc)
        for k in OBS_STATE_KEYS:
            obs[k] = sc[k].astype(np.float32)

        act = p.get_action(obs)  # 物理单位,chunk 第 0 步 = 下一步执行
        for k in akeys:
            pred_seq[k].append(np.asarray(act[k])[0])   # 预测的下一步
            gt_seq[k].append(act_phys[k][min(t, n_df - 1)])  # 真值下一步
        ts.append(t)

    ts = np.array(ts)
    # 汇总 MAE(物理单位)
    print("\n[单步动作预测 MAE(物理单位,越小越贴合真值)]")
    for k in akeys:
        P = np.array(pred_seq[k]); G = np.array(gt_seq[k])
        print(f"  {k:22s} dim={P.shape[1]}  MAE={np.abs(P-G).mean():.4f}  "
              f"(真值范围 [{G.min():.3f},{G.max():.3f}])")

    # 画图:左臂7 + 右臂7 + 双夹爪 = 16 面板(跳过 pivot 下半身,通常近常数)
    panels = []
    for k in ["action.left_arm", "action.right_arm"]:
        for j in range(mapping.IFACE_DIMS[k]):
            panels.append((k, j))
    for k in ["action.left_gripper", "action.right_gripper"]:
        panels.append((k, 0))

    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 3.2, nrow * 2.2))
    axes = np.array(axes).reshape(-1)
    for ax, (k, j) in zip(axes, panels):
        G = np.array(gt_seq[k])[:, j]
        P = np.array(pred_seq[k])[:, j]
        ax.plot(ts, G, color="#1f77b4", lw=1.6, label="GT (ground truth)")
        ax.plot(ts, P, color="#d62728", lw=1.2, ls="--", label="Pred (model)")
        short = k.replace("action.", "")
        ax.set_title(f"{short}[{j}]", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[len(panels):]:
        ax.axis("off")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle(f"{task} {ep_s}  open-loop next-step action: GT vs Pred  "
                 f"(ckpt={os.path.basename(os.environ['UNIBOT_ACT_CKPT'])})",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=110)
    print(f"\nOK -> {out}")


if __name__ == "__main__":
    main()
