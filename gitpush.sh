#!/usr/bin/env bash
# 通过 GitHub API (api.github.com) 推送 git-tracked 文件。
# 用途:本机 github.com 的 git 传输端口不稳定(TLS 中断),但 api.github.com 通。
# 因此用 Git Data API(blobs->tree->commit->ref)推送,绕开 git-over-https 传输。
#
# 用法: ./gitpush.sh ["commit message"]
#   - 会先本地 git add -A + commit(若有改动),再把最新提交的完整快照推到远程 main。
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

REPO="istics1998/unibot-worldchallenge"
BRANCH="main"
TOKEN=$(tr -d '[:space:]' < .git_push_token)
MSG="${1:-update $(date '+%Y-%m-%d %H:%M:%S')}"

# 1) 本地提交(如有改动)
git add -A
if ! git diff --cached --quiet; then
  git commit -q -m "$MSG"
  echo "[local] committed: $MSG"
else
  echo "[local] no staged changes; pushing current HEAD snapshot"
fi

export GH_TOKEN="$TOKEN" GH_REPO="$REPO" GH_BRANCH="$BRANCH" GH_MSG="$MSG"
python3 - <<'PY'
import os, sys, json, base64, subprocess, urllib.request, urllib.error, time

TOKEN=os.environ["GH_TOKEN"]; REPO=os.environ["GH_REPO"]
BRANCH=os.environ["GH_BRANCH"]; MSG=os.environ["GH_MSG"]
API=f"https://api.github.com/repos/{REPO}"

def api(method, path, body=None):
    url = path if path.startswith("http") else API+path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"token {TOKEN}")
    req.add_header("Accept", "application/vnd.github+json")
    if data: req.add_header("Content-Type", "application/json")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read() or "{}")
        except urllib.error.HTTPError as e:
            msg = e.read().decode()[:300]
            if e.code in (409,) and "empty" in msg.lower():
                return {"_empty": True}
            print(f"  HTTP {e.code} {method} {path}: {msg}", file=sys.stderr)
            raise
        except Exception as e:
            if attempt < 3:
                time.sleep(2*(attempt+1)); continue
            raise
    raise RuntimeError("unreachable")

# tracked 文件列表(最新提交快照)
files = subprocess.check_output(["git","ls-files"]).decode().splitlines()
files = [f for f in files if f and os.path.isfile(f)]
print(f"[api] pushing {len(files)} files to {REPO}@{BRANCH}")

# 空仓库需先用 Contents API 初始化(Git Data API 不能在空库建 blob)
try:
    api("GET",f"/git/ref/heads/{BRANCH}")
except urllib.error.HTTPError as e:
    if e.code==404 and files:
        with open(files[0],"rb") as fh: seed=base64.b64encode(fh.read()).decode()
        api("PUT",f"/contents/{files[0]}",
            {"message":"seed: initialize repo","content":seed,"branch":BRANCH})
        print(f"  seeded empty repo with {files[0]}")

# 1) 逐文件建 blob
tree=[]
for i,f in enumerate(files):
    with open(f,"rb") as fh: raw=fh.read()
    b = api("POST","/git/blobs",{"content":base64.b64encode(raw).decode(),"encoding":"base64"})
    tree.append({"path":f,"mode":"100644","type":"blob","sha":b["sha"]})
    if (i+1)%20==0: print(f"  blobs {i+1}/{len(files)}")
print(f"  blobs {len(files)}/{len(files)}")

# 2) 当前分支 head(可能为空仓库)
parents=[]; base_tree=None
try:
    ref=api("GET",f"/git/ref/heads/{BRANCH}")
    head=ref["object"]["sha"]; parents=[head]
    commit=api("GET",f"/git/commits/{head}")
    base_tree=commit["tree"]["sha"]
    print(f"  parent commit {head[:8]}")
except urllib.error.HTTPError as e:
    if e.code==404: print("  empty repo / new branch")
    else: raise

# 3) 建 tree(全量快照,不基于 base_tree 以确保删除也生效)
t = api("POST","/git/trees",{"tree":tree})
# 4) 建 commit
c = api("POST","/git/commits",{"message":MSG,"tree":t["sha"],"parents":parents})
# 5) 更新/创建 ref
if parents:
    api("PATCH",f"/git/refs/heads/{BRANCH}",{"sha":c["sha"],"force":True})
else:
    api("POST","/git/refs",{"ref":f"refs/heads/{BRANCH}","sha":c["sha"]})
print(f"[api] pushed commit {c['sha'][:8]} -> {REPO}@{BRANCH}")
PY
echo "[done] https://github.com/$REPO"
