"""从 meta/stats.json 读取统计量,做 (x-mean)/std 归一化与反归一化。

std 为 0 的维度(如桌面任务下几乎不动的 pivot/lower_body 分量)用 eps 兜底,
避免除零;反归一化时这些维度会还原到常量 mean。
"""
import json
import os

import numpy as np

EPS = 1e-6


class Normalizer:
    def __init__(self, stats_path):
        with open(stats_path) as f:
            self._raw = json.load(f)
        self.mean, self.std = {}, {}
        for k, st in self._raw.items():
            if "mean" in st and "std" in st:
                self.mean[k] = np.asarray(st["mean"], dtype=np.float32).reshape(-1)
                self.std[k] = np.asarray(st["std"], dtype=np.float32).reshape(-1)

    def normalize(self, key, x):
        m, s = self.mean[key], self.std[key]
        return (x - m) / np.maximum(s, EPS)

    def denormalize(self, key, x):
        m, s = self.mean[key], self.std[key]
        return x * np.maximum(s, EPS) + m
