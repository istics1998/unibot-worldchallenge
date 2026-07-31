"""多任务 ACT 数据集:跨任务目录加载,均衡采样,输出含 language 的样本。

每个样本 = (imgs, state, action, task_name)
  task_name 字符串如 "G1_Dex1_HangCup",送给 language 编码器
"""
import os
import random

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_instructions(root):
    """读取 meta/tasks.parquet 的自然语言指令,返回 @ 分隔的改写版本列表。
    找不到则回退到任务目录名转成的粗略英文。"""
    p = os.path.join(root, "meta", "tasks.parquet")
    try:
        df = pd.read_parquet(p)
        raw = str(df.index[0])
        variants = [s.strip() for s in raw.split("@") if s.strip()]
        if variants:
            return variants
    except Exception as e:
        print(f"[WARNING] load_instructions({root}) failed: {e}")
    name = os.path.basename(root.rstrip("/")).replace("G1_Dex1_", "")
    return [name]

from ..dataset import UniBotDataset, make_obs_chunk, make_action_chunk
from .. import mapping
from .normalize import Normalizer
from .torch_dataset import OBS_STATE_KEYS
from .act_dataset import CAMS, IMAGENET_MEAN, IMAGENET_STD


class MultiTaskACTDataset(Dataset):
    def __init__(self, task_roots, control_space="joint", obs_chunk=2, action_chunk=16,
                 episodes_per_task=None, frame_stride=1, augment=False):
        """
        task_roots: {task_name: data_root} 字典,如 {"G1_Dex1_HangCup": "../datasets/G1_Dex1_HangCup"}
        episodes_per_task: 每个任务取多少 episode(None=全部),用于均衡/快速验证
        frame_stride: episode 内起始帧的采样步长(>1 降低相邻帧冗余、加速训练)
        augment: 训练时对图像做数据增强(色彩/亮度/平移缩放/噪声),提升 5 类泛化。
                 仅在 __getitem__ 生效,不改变部署侧(mt_act_policy)预处理。
        """
        self.control_space = control_space
        self.obs_chunk = obs_chunk
        self.action_chunk = action_chunk
        self.frame_stride = frame_stride
        self.augment = augment
        self.action_keys = mapping.action_keys_for(control_space)
        self.state_dim = obs_chunk * sum(mapping.IFACE_DIMS[k] for k in OBS_STATE_KEYS)
        self.act_dim_per_step = sum(mapping.IFACE_DIMS[k] for k in self.action_keys)

        self._tasks = {}
        self._index = []
        for task, root in task_roots.items():
            frames = os.path.join(root, "frames")
            if not os.path.exists(frames):
                print(f"[WARNING] {task} frames not found at {frames}, skip")
                continue
            ds = UniBotDataset(root)
            norm = Normalizer(os.path.join(root, "meta", "stats.json"))
            eps = [int(x) for x in open(os.path.join(frames, "episodes.txt")).read().split()]
            if episodes_per_task:
                eps = eps[:episodes_per_task]
            cache = {}
            for ep in eps:
                df = ds.episode(ep)
                state = {k: norm.normalize(k, ds.obs_state(df)[k]) for k in OBS_STATE_KEYS}
                act = {k: norm.normalize(k, ds.actions(df, control_space)[k]) for k in self.action_keys}
                n_df = len(df)
                # 按实际存在的 jpg 文件名(=原始帧号 t)建索引,兼容抽帧(稀疏)存储
                jpg_dir = os.path.join(frames, f"ep{ep:04d}", CAMS[0])
                idxs = sorted(int(f[:-4]) for f in os.listdir(jpg_dir) if f.endswith(".jpg"))
                idxs = [t for t in idxs if t < n_df]  # 防越界
                cache[ep] = (state, act, n_df)
                for t in idxs[::self.frame_stride]:
                    self._index.append((task, ep, t))
            instrs = load_instructions(root)
            self._tasks[task] = {"root": root, "frames": frames, "cache": cache,
                                 "norm": norm, "instrs": instrs}
            print(f"  {task}: {len(eps)} episodes, {len([x for x in self._index if x[0]==task])} samples")

    def __len__(self):
        return len(self._index)

    def _augment_img(self, img):
        """对单张 HWC RGB float[0,1] 图做增强(在归一化前)。
        涵盖 5 类泛化:光照(亮度/对比/色相/饱和)、位置(平移+缩放)、
        传感/背景扰动(高斯噪声、轻微模糊)。不做水平翻转(会破坏左右臂语义)。
        """
        h, w = img.shape[:2]
        # --- 几何:随机平移 + 缩放(仿射,反射填充避免黑边)---
        if random.random() < 0.9:
            max_t = 0.06                      # 最大平移比例
            tx = random.uniform(-max_t, max_t) * w
            ty = random.uniform(-max_t, max_t) * h
            scale = random.uniform(0.92, 1.08)
            cx, cy = w / 2.0, h / 2.0
            M = np.array([[scale, 0, tx + cx - scale * cx],
                          [0, scale, ty + cy - scale * cy]], dtype=np.float32)
            img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT_101)
        # --- 光照:亮度 / 对比度 ---
        if random.random() < 0.8:
            bright = random.uniform(0.7, 1.3)
            contrast = random.uniform(0.8, 1.2)
            mean = img.mean()
            img = (img - mean) * contrast + mean * bright
        # --- 色彩:色相 / 饱和度(HSV 空间)---
        if random.random() < 0.6:
            img = np.clip(img, 0, 1)
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-10, 10)) % 360.0
            hsv[..., 1] = hsv[..., 1] * random.uniform(0.7, 1.3)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        # --- 传感器噪声 ---
        if random.random() < 0.3:
            img = img + np.random.randn(*img.shape).astype(np.float32) * random.uniform(0.01, 0.04)
        # --- 轻微模糊(运动/失焦)---
        if random.random() < 0.2:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        return np.clip(img, 0.0, 1.0)

    def _load_img(self, task, ep, cam, t):
        frames = self._tasks[task]["frames"]
        p = os.path.join(frames, f"ep{ep:04d}", cam, f"{t:04d}.jpg")
        img = cv2.imread(p)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
        if self.augment:
            img = self._augment_img(img)
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        return img.transpose(2, 0, 1)

    def __getitem__(self, i):
        task, ep, t = self._index[i]
        state, act, n = self._tasks[task]["cache"][ep]
        imgs = np.stack([self._load_img(task, ep, cam, t) for cam in CAMS])
        oc = make_obs_chunk(state, t, self.obs_chunk)
        obs = np.concatenate([oc[k].reshape(-1) for k in OBS_STATE_KEYS])
        ac = make_action_chunk(act, t, self.action_chunk)
        action = np.stack([np.concatenate([ac[k][s] for k in self.action_keys])
                           for s in range(self.action_chunk)])
        # 训练时随机采样一个指令改写版本(数据增强,强制学语义而非记单一句子)
        instr = random.choice(self._tasks[task]["instrs"])
        return (torch.from_numpy(imgs.astype(np.float32)),
                torch.from_numpy(obs.astype(np.float32)),
                torch.from_numpy(action.astype(np.float32)),
                instr)
