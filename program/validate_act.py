"""在一个进程里起 ACTPolicy server(CPU)+ 评测器 client,做端到端验证。
CPU 运行,避免与 GPU 训练争显存。"""
import os, sys, time, threading

if os.environ.get("UNIBOT_VAL_GPU") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 默认 CPU;UNIBOT_VAL_GPU=1 用 GPU
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from policy.web_policy import PolicyService, RemotePolicy
from unibot.act_policy import ACTPolicy
from example.example_env import ActionError, ExampleEnv

PORT = 8799


def serve():
    ACTPolicy.__module__  # ensure import
    PolicyService(ACTPolicy(), host="127.0.0.1", port=PORT).run_forever()


def main():
    t = threading.Thread(target=serve, daemon=True)
    t.start()
    time.sleep(4)
    client = RemotePolicy(host=f"ws://127.0.0.1:{PORT}")
    meta = client.metadata
    print("[metadata] control_space=", meta["control_space"],
          "| obs_chunk=", meta["obs_chunk_size"], "| action_chunk=", meta["action_chunk_size"])
    env = ExampleEnv(meta)
    client.reset(); obs = env.reset()
    lat = []
    for i in range(5):
        t0 = time.time()
        action = client.get_action(obs)
        lat.append(time.time() - t0)
        try:
            obs = env.step(action)
        except ActionError as e:
            print(f"[step {i}] ACTION REJECTED: {e}"); sys.exit(1)
        ks = [k for k in action if not k.startswith("meta.")]
        print(f"[step {i}] OK — {len(ks)} action keys, latency {lat[-1]*1000:.0f} ms")
    print(f"\nAll steps passed. mean latency {sum(lat)/len(lat)*1000:.0f} ms (CPU)")


if __name__ == "__main__":
    main()
