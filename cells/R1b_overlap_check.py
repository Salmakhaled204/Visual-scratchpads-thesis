# =============================================================
# R1b — WHICH EARLY RUNS TOUCHED LOCKED TEST QUESTIONS, AND WHEN? (no model)  [CPU, ~1 min]   Order: N0 -> R1b
# R1 only searched files named records.jsonl; this searches every .jsonl/.json result file.
# =============================================================
import os, sys, json, datetime, importlib
from pathlib import Path
assert os.path.ismount("/content/drive"), "Run N0 first"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
m = json.load(open(K.DATA / "final_test_manifest.json")); e = json.load(open(K.DATA / "final_test_ext_manifest.json"))
CNT = {i["id"] for i in m["items"] if i["dataset"] == "fsc147_count"}; EXT = {i["id"] for i in e["items"]}
SP = {i["id"]: i for i in m["items"] if i["dataset"] == "spatialmm_two_obj"}
def ids_in(p):
    s = set()
    try:
        if p.suffix == ".jsonl":
            for l in open(p):
                try:
                    d = json.loads(l); s.add(d.get("id"))
                except Exception: pass
        else:
            d = json.load(open(p))
            rows = d if isinstance(d, list) else d.get("rows") or d.get("items") or []
            for r in rows:
                if isinstance(r, dict) and "id" in r: s.add(r["id"])
    except Exception: pass
    s.discard(None); return s
hits = []
for p in list(K.RESULTS.rglob("*.jsonl")) + list(K.RESULTS.rglob("*.json")):
    if "final_test" in p.parts: continue
    s = ids_in(p); a, b, c = len(s & CNT), len(s & EXT), len(s & set(SP))
    if a or b or c:
        hits.append((datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"), str(p.relative_to(K.RESULTS)), len(s), a, b, c))
print("last written      | file                                                         |   ids | test count 725 | test count 1000 | test spatial 674")
for h in sorted(hits): print(f"{h[0]} | {h[1]:60s} | {h[2]:5d} | {h[3]:14d} | {h[4]:15d} | {h[5]:16d}")
if not hits: print("none found")
print(f"\nlocked spatial questions from the camera's perspective: "
      f"{sum(1 for i in SP.values() if 'camera' in str(i.get('perspective', i.get('type', ''))).lower())} of {len(SP)} (if the manifest has a perspective field)")
