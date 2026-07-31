"""32 任务部署端到端自测:真实启动 run_mt_server.py(GPU)+ run_client.py 连入。
验证正式部署入口(MTACTPolicy + language)可用。

    UNIBOT_ACT_CKPT=checkpoints/multitask_32.pt python selftest_mt.py
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = "8765"
CKPT = os.environ.get("UNIBOT_ACT_CKPT", "checkpoints/multitask_32.pt")
ENV = dict(os.environ,
           UNIBOT_SUBMISSION_TOKEN="dev-token",
           UNIBOT_ACT_CKPT=CKPT,
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

srv = subprocess.Popen([sys.executable, "run_mt_server.py", PORT],
                       cwd=HERE, env=ENV,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    t0 = time.time()
    while time.time() - t0 < 120:
        line = srv.stdout.readline()
        if line:
            print("[server]", line.rstrip())
        if "listening" in line or "Serving" in line:
            break
        if srv.poll() is not None:
            print("server exited early"); sys.exit(1)
    time.sleep(3)
    print("\n--- running client ---")
    cli = subprocess.run([sys.executable, "example/run_client.py", f"ws://127.0.0.1:{PORT}"],
                         cwd=HERE, env=ENV, capture_output=True, text=True, timeout=120)
    print(cli.stdout)
    if cli.stderr:
        print("[client stderr]", cli.stderr[-500:])
    sys.exit(cli.returncode)
finally:
    srv.terminate()
    try:
        srv.wait(timeout=5)
    except Exception:
        srv.kill()
