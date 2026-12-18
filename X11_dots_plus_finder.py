# =============================================================
# X11 — MARKS + OBJECT-FINDER: add the finder's boxes that have NO dot inside (no model, uses saved results)  [CPU, ~1 min]
# Order: N0 -> X11.   Needs: S3/C3d (3B), M4 (7B) dots; X4 boxes (results/x4_detector_only).   Dev only.
# Idea: the model's dots miss objects (they count too low). GroundingDINO finds many objects but adds false ones.
#   Fused count = (our merged dots) + (finder boxes above threshold t, after NMS, that contain NO dot).
#   Then the SAME frozen combiner as ours: larger of (fused count, direct answer), unless fused > 2 x direct.
#   t in {0.25, 0.30, 0.35, 0.40, 0.45, 0.50}.  Training-free (GroundingDINO is a general detector, not trained on FSC-147).
# FAIR RULE (fixed before running): choose t on one half, score on the other (both ways).
#   ADOPT only if this honest estimate beats the CURRENT method (3B Mix C 26.7%, 7B ours 30.0%). Otherwise stop.
# =============================================================
import os, sys, json, math, statistics, importlib
import torch, torchvision
from PIL import Image
assert os.path.ismount("/content/drive"), "Run N0 first"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
items = {i["id"]: i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"}
gt = {i: it["answer"] for i, it in items.items()}; ids = sorted(gt); halves = [ids[0::2], ids[1::2]]
size_wh = {i: Image.open(items[i]["image"]).size for i in ids}
x4 = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "x4_detector_only" / "records.jsonl")}

def merge_close_pairs(pts, ratio=0.5):                       # frozen, same as P1 / X1
    pts = [list(p) for p in pts]
    if len(pts) < 4: return pts
    nn = [min(math.dist(p, q) for j, q in enumerate(pts) if j != i) for i, p in enumerate(pts)]
    thr = ratio * statistics.median(nn); changed = True
    while changed and len(pts) > 1:
        changed = False; best = None
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = math.dist(pts[i], pts[j])
                if d < thr and (best is None or d < best[0]): best = (d, i, j)
        if best:
            _, i, j = best; m = [(pts[i][0] + pts[j][0]) / 2, (pts[i][1] + pts[j][1]) / 2]
            pts = [p for k, p in enumerate(pts) if k not in (i, j)] + [m]; changed = True
    return pts

def boxes_px(i, t, iou=0.5):                                 # finder boxes above t, NMS, in original pixels (x1,y1,x2,y2)
    W, H = size_wh[i]; r = x4[i]
    s = torch.tensor(r["scores"]); b = torch.tensor(r["boxes"]).reshape(-1, 4)
    k = s > t
    if k.sum() == 0: return []
    s, b = s[k], b[k]
    xyxy = torch.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H, (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], 1)
    return xyxy[torchvision.ops.nms(xyxy, s, iou)].tolist()

def ex(p, sub): return 100 * sum(p[i] == gt[i] for i in sub) / len(sub)
def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, x) for x in range(min(b, c) + 1)) / 2 ** n)
T = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

for size in ("3B", "7B"):
    if size == "3B":
        direct = {}
        for l in open(K.RESULTS / "s3_baselines_3b" / "predictions.jsonl"):
            r = json.loads(l)
            if r["dataset"] == "fsc147_count" and r["cond"] == "direct": direct[r["id"]] = r["pred"]
        dotsR = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "c3d_selfcheck_3b" / "rounds.jsonl")}
        lv = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "p1_lvlmcount_3b" / "records.jsonl")}
    else:
        dotsR = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "m4_count_7b" / "records.jsonl")}
        direct = {i: dotsR[i]["direct"] for i in dotsR}
        lv = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "p1_lvlmcount_7b" / "records.jsonl")}
    dots = {i: merge_close_pairs([p for rr in dotsR[i]["rounds"][:2] for p in rr], 0.5) for i in ids}
    def combine(c, i):                                       # frozen combiner (safety rule + larger-of + cap 2)
        a = direct[i]; c = c if c >= 2 else None
        if c is None or a is None: return a if a is not None else (c or 0)
        return a if c > 2 * a else max(c, a)
    def fused_count(i, t):
        extra = [b for b in boxes_px(i, t) if not any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for p in dots[i])]
        return len(dots[i]) + len(extra)
    def mixc(O):
        return {i: (O[i] if any(c in (10, 15, 20) for c in lv[i]["sub_counts"]) else lv[i]["total"]) for i in ids}
    ours = {i: combine(len(dots[i]), i) for i in ids}
    current_name = "Mix C (current 3B)" if size == "3B" else "ours (current 7B)"
    current = mixc(ours) if size == "3B" else ours
    print(f"\n=== {size}: dots + finder boxes without a dot (120 dev photos) ===")
    print(f"  dots alone (merged): bias {statistics.mean(len(dots[i]) - gt[i] for i in ids):+.2f} | "
          f"photos where dots < true count: {sum(len(dots[i]) < gt[i] for i in ids)}/120   <- how often the model MISSES objects")
    print(f"  {current_name:22s} exact {ex(current, ids):5.1f}%")
    cands = {"current": current}
    for t in T:
        F = {i: fused_count(i, t) for i in ids}
        Fc = {i: combine(F[i], i) for i in ids}
        cands[f"fused t={t}"] = Fc
        if size == "3B": cands[f"Mix C with fused t={t}"] = mixc(Fc)
        e = [Fc[i] - gt[i] for i in ids]
        b = sum(Fc[i] == gt[i] and current[i] != gt[i] for i in ids); c = sum(Fc[i] != gt[i] and current[i] == gt[i] for i in ids)
        print(f"  fused t={t:.2f}: raw bias {statistics.mean(F[i] - gt[i] for i in ids):+5.2f} | after combiner exact {ex(Fc, ids):5.1f}% "
              f"| ±1 {100 * sum(abs(x) <= 1 for x in e) / 120:5.1f}% | MAE {statistics.mean(map(abs, e)):4.2f} | vs current +{b}/-{c} p={mcnemar(b, c):.3f}"
              + (f" | in Mix C {ex(cands[f'Mix C with fused t={t}'], ids):5.1f}%" if size == "3B" else ""))
    right = 0; picks = []
    for a, bh in ((0, 1), (1, 0)):
        pick = max(cands, key=lambda k: (ex(cands[k], halves[a]), k == "current")); picks.append(pick)
        right += sum(cands[pick][i] == gt[i] for i in halves[bh])
    honest = 100 * right / 120
    print(f"  HONEST estimate (choose on one half, score on the other): {honest:.1f}%  picks: {picks}")
    print(f"  DECISION: " + ("ADOPT " + max(cands, key=lambda k: ex(cands[k], ids)) if honest > ex(current, ids) else f"KEEP {current_name}"))
