"""SafetyLimiter:部署侧的防失控/护真机保护层。

三档模式,由环境变量 UNIBOT_SAFETY 选择(默认 off,提交/仿真行为完全不变):
  off   (默认): 不做任何处理,返回原动作 —— 保证已验证的提交逐字节不变。
  clamp        : NaN/Inf 兜底 + 把每个关节钳到示教物理范围 [min,max](±margin)。
  full         : 在 clamp 基础上再做速率限制 —— 相邻控制步的关节增量不超过
                 数据驱动的 max_step;首步还相对【当前实测关节位置】限幅,
                 杜绝"突跳"这类最危险的失控。

限位表来自 action_limits.json(scripts/build_action_limits.py 扫描全部任务生成),
随提交包发布(datasets/ 被 gitignore,部署不可依赖)。

真机建议:UNIBOT_SAFETY=full。比赛/仿真:不设(=off)。
可选:UNIBOT_SAFETY_MARGIN(范围外扩比例,默认 0.0)。
"""
import json
import os

import numpy as np


class SafetyLimiter:
    # 动作 key -> 用于"首步相对实测限幅"的观测状态 key(无对应者不 seed)
    ACT_TO_STATE = {
        "action.left_arm":      "observation.state.left_arm",
        "action.right_arm":     "observation.state.right_arm",
        "action.left_gripper":  "observation.state.left_gripper",
        "action.right_gripper": "observation.state.right_gripper",
    }

    def __init__(self, limits_path=None, action_keys=None):
        self.mode = os.environ.get("UNIBOT_SAFETY", "off").strip().lower()
        self.margin = float(os.environ.get("UNIBOT_SAFETY_MARGIN", "0.0"))
        self.action_keys = action_keys or []
        self.limits = {}
        self.enabled = self.mode in ("clamp", "full")
        if not self.enabled:
            return
        # 定位限位表
        if limits_path is None:
            here = os.path.dirname(os.path.abspath(__file__))
            for cand in (os.path.join(here, "..", "action_limits.json"),
                         os.path.join(here, "..", "..", "action_limits.json")):
                if os.path.exists(cand):
                    limits_path = cand
                    break
        if limits_path and os.path.exists(limits_path):
            payload = json.load(open(limits_path))
            raw = payload.get("limits", payload)
            for k, v in raw.items():
                self.limits[k] = {kk: np.asarray(v[kk], np.float32)
                                  for kk in ("min", "max", "max_step") if kk in v}
        else:
            # 找不到表:降级为仅 NaN/Inf 兜底,避免误伤
            print("[SafetyLimiter] action_limits.json not found -> only NaN/Inf guard active")

    def _finite(self, arr, fallback):
        """把 NaN/Inf 换成 fallback(逐元素);fallback 为标量或同形数组。"""
        bad = ~np.isfinite(arr)
        if bad.any():
            fb = np.broadcast_to(np.asarray(fallback, arr.dtype), arr.shape)
            arr = np.where(bad, fb, arr)
        return arr

    def apply(self, action, obs=None):
        """对 get_action 组装好的动作字典就地保护;off 档原样返回。
        action[k]: (chunk, dim) 物理单位;obs 提供当前实测状态(可选,用于首步限幅)。
        """
        if not self.enabled:
            return action

        for k in self.action_keys:
            if k not in action:
                continue
            a = np.asarray(action[k], np.float32)
            lim = self.limits.get(k)

            # 1) NaN/Inf 兜底:优先回退到实测状态,否则回退到范围中点/0
            if lim is not None:
                mid = (lim["min"] + lim["max"]) / 2.0
            else:
                mid = 0.0
            a = self._finite(a, mid)

            if lim is not None:
                lo = lim["min"] - self.margin * (lim["max"] - lim["min"])
                hi = lim["max"] + self.margin * (lim["max"] - lim["min"])
                # 2) 位置钳位到物理范围
                a = np.clip(a, lo, hi)

                # 3) full:速率限制(相邻步 + 首步相对实测)
                if self.mode == "full" and "max_step" in lim:
                    ms = np.maximum(lim["max_step"], 1e-6)
                    seed = None
                    sk = self.ACT_TO_STATE.get(k)
                    if obs is not None and sk in (obs or {}):
                        v = np.asarray(obs[sk], np.float32).reshape(-1, a.shape[1])
                        seed = v[-1]  # 当前实测(obs chunk 最后一帧)
                    prev = seed if seed is not None else a[0]
                    for t in range(a.shape[0]):
                        a[t] = np.clip(a[t], prev - ms, prev + ms)
                        prev = a[t]

            action[k] = a.astype(np.float32)
        return action
