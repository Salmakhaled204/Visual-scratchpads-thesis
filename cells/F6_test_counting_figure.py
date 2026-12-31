# =============================================================
# F6 — THESIS FIGURE: THE FINAL PROPOSED COUNTING MODEL ON LOCKED TEST PHOTOS (no model)  [CPU, ~1 min]
# Order: N0 -> F6.   Reads saved test records only. Changes nothing.
# Draws, for 4 test photos: red = first pointing pass, blue = added by the self-check,
# orange box = object-finder box with no dot inside (added by the fill layer).
# Writes: figures/test_counting_final_3b.jpg  (send this file to Claude)
# =============================================================
import os, sys, json, math, statistics, importlib, random
from pathlib import Path
import torch, torchvision
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as mp
from PIL import Image
assert os.path.ismount("/content/drive"), "Run N0 first"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
FT = K.RESULTS / "final_test"; SIZE = "3b"; THR, IOU = 0.35, 0.5
m = json.load(open(K.DATA / "final_test_manifest.json")); e = json.load(open(K.DATA / "final_test_ext_manifest.json"))
ALLC = {i["id"]: i for i in m["items"] if i["dataset"] == "fsc147_count"}; ALLC.update({i["id"]: i for i in e["items"]})
def load(p): return {(d := json.loads(l))["id"]: d for l in open(p)}
co = load(FT / SIZE / "count_ours" / "records.jsonl"); det = load(FT / "tools" / "detector" / "records.jsonl")
def merge(pts, ratio=0.5):
    pts = [list(p) for p in pts]
    if len(pts) < 4: return pts
    nn = [min(math.dist(p, q) for j, q in enumerate(pts) if j != i) for i, p in enumerate(pts)]
    thr = ratio * statistics.median(nn); ch = True
    while ch and len(pts) > 1:
        ch = False; best = None
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = math.dist(pts[i], pts[j])
                if d < thr and (best is None or d < best[0]): best = (d, i, j)
        if best:
            _, i, j = best; mm = [(pts[i][0] + pts[j][0]) / 2, (pts[i][1] + pts[j][1]) / 2]
            pts = [p for k, p in enumerate(pts) if k not in (i, j)] + [mm]; ch = True
    return pts
def boxes(rec, W, H):
    s = torch.tensor(rec["scores"]); b = torch.tensor(rec["boxes"]).reshape(-1, 4); k = s > THR
    if k.sum() == 0: return []
    s, b = s[k], b[k]
    xyxy = torch.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H, (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], 1)
    return xyxy[torchvision.ops.nms(xyxy, s, IOU)].tolist()
def combine(c, a):
    c = c if c >= 2 else None
    if c is None or a is None: return a if a is not None else (c or 0)
    return a if c > 2 * a else max(c, a)

cands = []
for i, r in co.items():
    it = ALLC[i]; img = Image.open(it["image"]); W, H = img.size
    dots = merge([p for rr in r["rounds"][:2] for p in rr]); bx = boxes(det[i], W, H)
    extra = [b for b in bx if not any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for p in dots)]
    final = combine(len(dots) + len(extra), r["direct"])
    if final == it["answer"] and r["direct"] != it["answer"] and len(r["rounds"]) > 1 and len(r["rounds"][1]) > 0 and len(extra) > 0:
        cands.append((i, dots, extra, final))
random.Random(7).shuffle(cands); pick = cands[:4]
print(f"{len(cands)} test photos where all three layers took part and the final count was exact; drawing 4: {[p[0] for p in pick]}")

fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
for ax, (i, dots, extra, final) in zip(axes.flat, pick):
    it = ALLC[i]; r = co[i]; img = Image.open(it["image"]).convert("RGB"); ax.imshow(img); ax.axis("off")
    first = r["rounds"][0]; second = r["rounds"][1]
    for p in first: ax.add_patch(mp.Circle(p, 9, color="red", ec="white", lw=1.5))
    for p in second: ax.add_patch(mp.Circle(p, 9, color="deepskyblue", ec="white", lw=1.5))
    for b in extra: ax.add_patch(mp.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="orange", lw=2.5))
    ax.set_title(f"{it.get('class', it.get('object', 'objects'))}: true {it['answer']} | model alone {r['direct']} | proposed {final}", fontsize=11)
fig.text(0.5, 0.01, "red = pointing   blue = added by the self-check   orange box = added by the object finder", ha="center", fontsize=11)
plt.tight_layout(rect=(0, 0.03, 1, 1))
out = K.ROOT / "figures" if hasattr(K, "ROOT") else K.RESULTS.parent / "figures"
out.mkdir(parents=True, exist_ok=True); f = out / "test_counting_final_3b.jpg"
fig.savefig(f, dpi=150, bbox_inches="tight"); plt.close(fig)
print("Saved:", f)
