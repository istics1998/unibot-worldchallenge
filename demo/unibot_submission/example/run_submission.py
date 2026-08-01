"""Serve the submission policy (MTACTPolicy) over websocket for the evaluator.

    UNIBOT_SUBMISSION_TOKEN=<token> UNIBOT_ACT_CKPT=checkpoints/multitask_32_aug2.pt \
        python example/run_submission.py [port]

Single-port entry point (README §6, deployment scheme 1: one process per port,
each loading its own model). For running N ports off ONE shared model
(scheme 2 — recommended when N copies don't fit VRAM), use run_shared.py.

The official example_policy.py / run_server.py are left untouched for protocol
reference; this entry point serves the real submission model, mirroring the
structure of run_server.py exactly (only ExamplePolicy -> MTACTPolicy).
"""

import logging
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)  # repo root: `policy` and `unibot` packages
sys.path.insert(0, HERE)  # this dir: sibling example modules

from unibot.mt_act_policy import MTACTPolicy
from policy.web_policy import PolicyService


def main(host: str = "0.0.0.0", port: int = 8765) -> None:
    """Build the submission policy and serve it on host:port."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [server] %(message)s")
    policy = MTACTPolicy()
    safe_meta = {k: v for k, v in policy.metadata.items() if k != "token"}
    print(f"Serving MTACTPolicy on ws://{host}:{port}")
    print("  metadata =", safe_meta)
    PolicyService(policy, host=host, port=port).run_forever()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    main(port=port)
