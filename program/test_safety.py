"""SafetyLimiter 单元测试:验证 off/clamp/full 三档行为。
运行:cd program && python test_safety.py
"""
import os
import numpy as np

CHUNK = 16
AKEYS = ["action.left_gripper", "action.right_gripper", "action.pivot",
         "action.left_arm", "action.right_arm"]
DIMS = {"action.left_gripper": 1, "action.right_gripper": 1, "action.pivot": 7,
        "action.left_arm": 7, "action.right_arm": 7}


def make_action(fill):
    a = {"meta.token": "t"}
    for k in AKEYS:
        a[k] = np.full((CHUNK, DIMS[k]), fill, np.float32)
    return a


def reload_limiter():
    # SafetyLimiter 在 __init__ 读环境变量,需重新 import
    import importlib
    import unibot.safety as S
    importlib.reload(S)
    return S.SafetyLimiter(action_keys=AKEYS)


def test_off():
    os.environ["UNIBOT_SAFETY"] = "off"
    lim = reload_limiter()
    a = make_action(999.0)  # 明显越界
    before = {k: a[k].copy() for k in AKEYS}
    out = lim.apply(a, None)
    for k in AKEYS:
        assert np.array_equal(out[k], before[k]), f"off 档不应改动 {k}"
    print("[PASS] off: 越界/极端值原样返回(提交行为不变)")


def test_clamp():
    os.environ["UNIBOT_SAFETY"] = "clamp"
    lim = reload_limiter()
    assert lim.limits, "限位表应已加载"
    # 越界 + NaN/Inf
    a = make_action(999.0)
    a["action.left_arm"][3, 0] = np.nan
    a["action.right_arm"][5, 2] = np.inf
    out = lim.apply(a, None)
    for k in AKEYS:
        assert np.isfinite(out[k]).all(), f"{k} 仍有 NaN/Inf"
        lo = lim.limits[k]["min"]; hi = lim.limits[k]["max"]
        assert (out[k] >= lo - 1e-4).all() and (out[k] <= hi + 1e-4).all(), \
            f"{k} 未钳进物理范围"
    # 夹爪 999 应被钳到 max=4.5
    assert abs(out["action.left_gripper"].max() - 4.5) < 1e-3
    print("[PASS] clamp: NaN/Inf 兜底 + 越界钳进物理范围([夹爪→4.5])")


def test_full_rate():
    os.environ["UNIBOT_SAFETY"] = "full"
    lim = reload_limiter()
    # 构造一个在范围内但"突跳"的轨迹:第0步就远离实测位置
    a = make_action(0.0)
    a["action.left_arm"][:, 0] = 1.0  # 目标 1.0,实测 0.0,单步 max_step≈0.1
    obs = {"observation.state.left_arm": np.zeros((2, 7), np.float32)}  # 实测=0
    out = lim.apply(a, obs)
    ms = lim.limits["action.left_arm"]["max_step"][0]
    # 首步相对实测(0)不得超过 max_step
    assert out["action.left_arm"][0, 0] <= ms + 1e-4, \
        f"首步 {out['action.left_arm'][0,0]:.3f} 超过 max_step {ms:.3f}"
    # 相邻步增量不得超过 max_step
    d = np.abs(np.diff(out["action.left_arm"][:, 0]))
    assert (d <= ms + 1e-4).all(), f"相邻步增量超限: max={d.max():.3f} > {ms:.3f}"
    # 应逐步逼近目标(单调上升)
    assert out["action.left_arm"][-1, 0] > out["action.left_arm"][0, 0]
    print(f"[PASS] full: 速率限制生效(单步≤{ms:.3f} rad,突跳被拉成平滑逼近)")


if __name__ == "__main__":
    test_off()
    test_clamp()
    test_full_rate()
    print("\n=== ALL SAFETY TESTS PASSED ===")
