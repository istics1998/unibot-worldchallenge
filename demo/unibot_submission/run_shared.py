"""方案二(手册 §3.5):N 个连续端口共享同一份模型,省显存。

单进程加载一份 MTACTPolicy,在 8765..8765+N-1 各起一个 PolicyService,全部指向
同一个 policy 对象。适用于 N≥3、单卡显存放不下 N 份模型的情况(实测单份 ~3.3GB/8GB)。

    UNIBOT_SUBMISSION_TOKEN=<正式token> UNIBOT_ACT_CKPT=checkpoints/multitask_32_aug2.pt \
        python run_mt_shared.py [N]        # N 默认 1

并发/隔离说明(手册要求):
- 并发:多个端口可能被评测器同时调用。GPU 前向用一把 asyncio.Lock 串行化——
  单卡本就一次只能跑一个前向,串行化避免协程交错进 PyTorch 导致的显存抖动。
- 状态隔离:MTACTPolicy 的 get_action 是无状态的(输出只依赖本次 obs),唯一的
  per-episode 字段 _last_instr 不参与推理,故各端口共享同一 policy 无串用风险。
  reset 仅清该字段,幂等,不影响其它端口。
"""
import asyncio
import logging
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from unibot.mt_act_policy import MTACTPolicy
from policy.web_policy import PolicyService

BASE_PORT = 8765


class _LockedPolicy:
    """把一份 policy 包成"GPU 前向串行化"的代理,供多个 PolicyService 共享。

    PolicyService 的 handler 是 `await socket.send(freeze(route(req)))`,即 route
    必须返回**真实结果**(不能是协程)。故这里用线程锁同步串行化 CUDA 前向,对
    框架完全透明,无需改动 web_policy.py。单卡一次只能跑一个前向,锁不损失吞吐。
    """

    def __init__(self, policy):
        self._policy = policy
        self._lock = threading.Lock()
        self.metadata = policy.metadata

    def get_action(self, obs):
        with self._lock:
            return self._policy.get_action(obs)

    def reset(self):
        with self._lock:
            return self._policy.reset()


async def _serve_all(n):
    policy = MTACTPolicy()
    shared = _LockedPolicy(policy)

    servers = []
    for i in range(n):
        port = BASE_PORT + i
        svc = PolicyService(shared, host="0.0.0.0", port=port)
        servers.append(svc._serve())
        logging.info("port %d -> shared MTACTPolicy", port)
    logging.info("serving %d ports (%d..%d) on ONE shared model",
                 n, BASE_PORT, BASE_PORT + n - 1)
    await asyncio.gather(*servers)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [mt-shared] %(message)s")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    if not os.environ.get("UNIBOT_SUBMISSION_TOKEN"):
        raise SystemExit("需要设置 UNIBOT_SUBMISSION_TOKEN")
    asyncio.run(_serve_all(n))


if __name__ == "__main__":
    main()
