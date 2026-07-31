"""本地自测:真实启动 run_act_server.py 子进程(GPU) + run_client.py 连入。
验证正式部署入口本身可用,而非合一脚本。"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = "8765"
ENV = dict(os.environ,
           UNIBOT_SUBMISSION_TOKEN="dev-token",
           UNIBOT_ACT_CKPT="checkpoints/act_hangcup.pt",
           UNIBOT_VAL_GPU="1",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")

srv = subprocess.Popen([sys.executable, "run_act_server.py", PORT],
                       cwd=HERE, env=ENV,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    # 等 server 起来(打印 listening)
    t0 = time.time()
    while time.time() - t0 < 60:
        line = srv.stdout.readline()
        if line:
            print("[server]", line.rstrip())
        if "listening" in line or "Serving" in line:
            break
        if srv.poll() is not None:
            print("server exited early"); sys.exit(1)
    time.sleep(2)
    print("\n--- running client ---")
    cli = subprocess.run([sys.executable, "example/run_client.py",
                          f"ws://127.0.0.1:{PORT}"],
                         cwd=HERE, env=ENV, capture_output=True, text=True, timeout=90)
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
