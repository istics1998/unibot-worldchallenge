"""用 ReplayPolicy 托管服务,验证数据集->接口链路。

    UNIBOT_SUBMISSION_TOKEN=<t> UNIBOT_CONTROL_SPACE=joint|ee \
    UNIBOT_DATASET=datasets/G1_Dex1_HangCup python run_replay_server.py [port]
"""
import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from unibot.replay_policy import ReplayPolicy
from policy.web_policy import PolicyService


def main(host="0.0.0.0", port=8765):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [replay] %(message)s")
    policy = ReplayPolicy()
    safe = {k: v for k, v in policy.metadata.items() if k != "token"}
    print(f"Serving ReplayPolicy on ws://{host}:{port}")
    print("  metadata =", safe)
    PolicyService(policy, host=host, port=port).run_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    main(port=port)
