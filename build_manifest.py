#!/usr/bin/env python3
"""Query hf-mirror for each dataset in the collection and build a manifest."""
import json, urllib.request, ssl

MIRROR = "https://hf-mirror.com"
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
        return json.load(r)

coll = json.load(open("hf_api.json"))
ids = [it["id"] for it in coll["items"] if it["type"] == "dataset"]

rows = []
total = 0
for i, did in enumerate(ids, 1):
    try:
        d = get(f"{MIRROR}/api/datasets/{did}?full=true")
        used = d.get("usedStorage") or 0
        nfiles = len(d.get("siblings", []))
        dls = d.get("downloads", 0)
        total += used
        rows.append({"id": did, "gb": round(used/1e9, 2), "files": nfiles, "downloads": dls})
        print(f"[{i}/{len(ids)}] {did:50s} {used/1e9:7.2f} GB  {nfiles} files")
    except Exception as e:
        print(f"[{i}/{len(ids)}] {did} ERROR {e}")
        rows.append({"id": did, "gb": None, "files": None, "downloads": None})

print(f"\nTOTAL: {total/1e9:.2f} GB across {len(rows)} datasets")
json.dump({"total_gb": round(total/1e9, 2), "datasets": rows},
          open("manifest.json", "w"), indent=2, ensure_ascii=False)
