#!/usr/bin/env python3
"""立体视差核对:对头部双目两帧做水平平移互相关,峰值位移证明是真双目对,
位移方向可辅助判断左右相机几何。同时检查腕部相机的差异性。
"""
import sys
from pathlib import Path

import cv2
import numpy as np

TASK = sys.argv[1] if len(sys.argv) > 1 else "G1_Dex1_HangCup"
OUT = Path(__file__).resolve().parent.parent / "datasets" / TASK / "_view_check"


def load_gray(name):
    p = next(OUT.glob(f"{name}__*.png"))
    img = cv2.imread(str(p))
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / d) if d else 0.0


def best_shift(ref, mov, max_shift=60):
    """在 [-max_shift, max_shift] 水平平移 mov,找与 ref 相关最高的位移。"""
    h, w = ref.shape
    best, best_s = -2, 0
    for s in range(-max_shift, max_shift + 1):
        if s >= 0:
            r = ref[:, s:]; m = mov[:, :w - s]
        else:
            r = ref[:, :w + s]; m = mov[:, -s:]
        c = ncc(r, m)
        if c > best:
            best, best_s = c, s
    return best_s, best


L = load_gray("head_stereo_left")
R = load_gray("head_stereo_right")
s, c = best_shift(L, R)
print("=== 头部双目视差 ===")
print(f"最佳水平位移 = {s} px, 对齐后相关 = {c:.3f} (未移位相关 = {ncc(L, R):.3f})")
if abs(s) >= 2 and c > 0.75:
    print("判定: 存在稳定水平视差且对齐后高度相关 -> 确为同一头部的双目对(left/right)。")
    print("      映射 head_stereo_left->cam_left_high, head_stereo_right->cam_right_high 合理。")
else:
    print("判定: 未见明显单一水平视差,需人工看 _grid.png 确认。")

WL = load_gray("wrist_left")
WR = load_gray("wrist_right")
print("\n=== 腕部相机 ===")
print(f"wrist_left vs wrist_right 相关 = {ncc(WL, WR):.3f} (低/负值符合预期:两腕视角独立)")
print(f"\n请同时肉眼查看: {OUT/'_grid.png'} (左上/右上=头部双目, 左下/右下=左右腕)")
