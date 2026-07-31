"""用训练好的 MTACTPolicy(V2 FiLM + language)托管服务。

    UNIBOT_SUBMISSION_TOKEN=<t> UNIBOT_ACT_CKPT=checkpoints/multitask_32.pt \
    python run_mt_server.py [port]
"""
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from unibot.mt_act_policy import MTACTPolicy
from policy.web_policy import PolicyService


def main(host="0.0.0.0", port=8765):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [mtact] %(message)s")
    policy = MTACTPolicy()
    safe = {k: v for k, v in policy.metadata.items() if k != "token"}
    print(f"Serving MTACTPolicy on ws://{host}:{port}")
    print("  metadata =", safe)
    PolicyService(policy, host=host, port=port).run_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    main(port=port)
