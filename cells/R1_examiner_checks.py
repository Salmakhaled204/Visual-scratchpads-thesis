# =============================================================
# R1 — EXTRA CHECKS FOR DR. MAGGIE'S QUESTIONS (no model; reads saved records)  [CPU, ~3-5 min]
# Order: N0 -> R1.   Changes nothing in the method and writes no new answers.
# Uses the same frozen rules as TEST-SCORE. Paste the whole printout back to Claude.
# Writes: results/final_test/EXAMINER_CHECKS.txt
# =============================================================
import os, sys, json, math, statistics, importlib, io, datetime
from collections import Counter, defaultdict
from pathlib import Path
import torch, torchvision
from PIL import Image
assert os.path.ismount("/content/drive"), "Run N0 first"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
FT = K.RESULTS / "final_test"
out = io.StringIO()
def P(*a): print(*a); print(*a, file=out)

m = json.load(open(K.DATA / "final_test_manifest.json")); e = json.load(open(K.DATA / "final_test_ext_manifest.json"))
CNT = {i["id"]: i for i in m["items"] if i["dataset"] == "fsc147_count"}; EXT = {i["id"]: i for i in e["items"]}
SP = {i["id"]: i for i in m["items"] if i["dataset"] == "spatialmm_two_obj"}
ALLC = {**CNT, **EXT}; GT = {i: it["answer"] for i, it in ALLC.items()}
THR, IOU, SHIFT = 0.35, 0.5, {"3B": 2, "7B": 0}

def load(p): return {(d := json.loads(l))["id"]: d for l in open(p)} if Path(p).exists() else {}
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
def combine(c, a, safety=True, cap=True):
    if safety: c = c if c >= 2 else None
    if c is None or a is None: return a if a is not None else (c or 0)
    if cap and c > 2 * a: return a
    return max(c, a)
def boxes(rec, W, H):
    s = torch.tensor(rec["scores"]); b = torch.tensor(rec["boxes"]).reshape(-1, 4); k = s > THR
    if k.sum() == 0: return []
    s, b = s[k], b[k]
    xyxy = torch.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H, (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], 1)
    return xyxy[torchvision.ops.nms(xyxy, s, IOU)].tolist()
def fill(dots, bx): return len(dots) + sum(not any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] for p in dots) for b in bx)
def line(name, pred, base, ids):
    err = [(pred[i] or 0) - GT[i] for i in ids]; n = len(ids); k = sum(x == 0 for x in err)
    w = sum(pred[i] == GT[i] and base[i] != GT[i] for i in ids); l = sum(pred[i] != GT[i] and base[i] == GT[i] for i in ids)
    P(f"  {name:44s} exact {100*k/n:5.1f}% | ±1 {100*sum(abs(x)<=1 for x in err)/n:5.1f}% | MAE {statistics.mean(map(abs,err)):5.2f} "
      f"| bias {statistics.mean(err):+5.2f} | vs frozen +{w}/-{l} p={K.mcnemar(w, l):.3f}")
def paired(name, a, b, ids):
    w = sum(a[i] == GT[i] and b[i] != GT[i] for i in ids); l = sum(a[i] != GT[i] and b[i] == GT[i] for i in ids)
    P(f"  {name:60s} +{w}/-{l}  p={K.mcnemar(w, l):.3f}")

det = load(FT / "tools" / "detector" / "records.jsonl")
WH = {i: Image.open(ALLC[i]["image"]).size for i in ALLC}
BX = {i: boxes(det[i], *WH[i]) for i in ALLC}
IDS = sorted(ALLC)

# ---------- A. COUNTING: ablations and baselines on the locked test ----------
for size in ("3B", "7B"):
    co = load(FT / size.lower() / "count_ours" / "records.jsonl"); assert len(co) == 1725, size
    a = {i: co[i]["direct"] for i in IDS}
    d2 = {i: merge([p for r in co[i]["rounds"][:2] for p in r]) for i in IDS}        # frozen dots (pointing + self-check, merged)
    d1 = {i: merge([p for r in co[i]["rounds"][:1] for p in r]) for i in IDS}        # pointing only (no self-check)
    raw = {i: [p for r in co[i]["rounds"][:2] for p in r] for i in IDS}              # no merge
    frozen = {i: combine(fill(d2[i], BX[i]), a[i]) for i in IDS}
    P(f"\n=== A. COUNTING {size}, all 1,725 locked test photos ===")
    line("frozen method (check: 3B 32.4 / 7B 34.4)", frozen, frozen, IDS)
    line("without the self-check (pointing only)", {i: combine(fill(d1[i], BX[i]), a[i]) for i in IDS}, frozen, IDS)
    line("without the merge", {i: combine(fill(raw[i], BX[i]), a[i]) for i in IDS}, frozen, IDS)
    line("without the safety rule", {i: combine(fill(d2[i], BX[i]), a[i], safety=False) for i in IDS}, frozen, IDS)
    line("without the cap", {i: combine(fill(d2[i], BX[i]), a[i], cap=False) for i in IDS}, frozen, IDS)
    fd = {i: combine(len(BX[i]), a[i]) for i in IDS}
    line("NO DOTS: larger of (finder count, direct answer)", fd, frozen, IDS)
    nofill = {i: combine(len(d2[i]), a[i]) for i in IDS}
    shift = {i: (a[i] or 0) + SHIFT[size] for i in IDS}
    paired(f"without the finder vs direct+{SHIFT[size]} (shift)", nofill, shift, IDS)
    paired("frozen vs larger of (finder, direct) [no dots]", frozen, fd, IDS)
    lower = sum((frozen[i] or 0) < (a[i] or 0) for i in IDS)
    capped = sum((c := fill(d2[i], BX[i])) >= 2 and a[i] is not None and c > 2 * a[i] for i in IDS)
    P(f"  final count LOWER than the direct answer: {lower}/1725 | cap returned the direct answer: {capped}/1725")
    over = [i for i in IDS if a[i] is not None and a[i] > GT[i]]
    P(f"  photos where the direct answer OVERcounts: {len(over)} | frozen exact there: {100*sum(frozen[i]==GT[i] for i in over)/max(1,len(over)):.1f}%"
      f" | direct exact there: 0.0%")
    for nm, dd in (("with self-check", d2), ("pointing only", d1)):
        c = {i: fill(dd[i], BX[i]) for i in IDS}
        P(f"  {nm:16s}: mean dots+fill {statistics.mean(c.values()):.2f} | cap triggers {sum(c[i]>=2 and a[i] is not None and c[i]>2*a[i] for i in IDS)}")
    P(f"  true counts in the test: min {min(GT.values())}, max {max(GT.values())}")
    secs = [v for i in IDS for k, v in co[i].items() if k in ("sec", "secs", "seconds", "time", "t") and isinstance(v, (int, float))]
    if secs: P(f"  measured run time per photo (count_ours): mean {statistics.mean(secs):.1f} s over {len(secs)} records")
    else: P(f"  run-time field not found; record keys: {sorted(co[IDS[0]].keys())}")

# ---------- B. SPATIAL: two-option reversal, rule breakdown, test ablations ----------
for size in ("3B", "7B"):
    sd = json.load(open(FT / size.lower() / "spatial_decide" / "summary.json")); rows = {r["id"]: r for r in sd["rows"]}
    P(f"\n=== B. SPATIAL {size}, 674 locked test questions ===")
    if size == "3B": P(f"  row keys: {sorted(rows[next(iter(rows))].keys())}")
    rk = next((k for k in ("rule", "how", "decided_by", "branch") if k in rows[next(iter(rows))]), None)
    def opts(i):
        it = SP[i]
        for k in ("options", "choices", "opts"):
            if k in it: return it[k]
        return None
    other = [i for i in rows if rows[i]["type"].startswith("other")]
    two = [i for i in other if (o := opts(i)) is not None and len(o) == 2]
    P(f"  other-perspective questions: {len(other)} | with only two options: {len(two)}")
    if two:
        def rev(i):
            o = opts(i); d = rows[i]["direct"]
            keys = list(o.keys()) if isinstance(o, dict) else ["A", "B"]
            return keys[1] if d == keys[0] else keys[0] if d == keys[1] else None
        P(f"   on the two-option ones: direct {100*sum(rows[i]['direct']==rows[i]['gt'] for i in two)/len(two):.1f}% | "
          f"REVERSED direct {100*sum(rev(i)==rows[i]['gt'] for i in two)/len(two):.1f}% | proposed {100*sum(rows[i]['ours']==rows[i]['gt'] for i in two)/len(two):.1f}%")
        P(f"   example option format: {opts(two[0])} | direct: {rows[two[0]]['direct']} | gt: {rows[two[0]]['gt']}")
    if rk:
        g = defaultdict(list)
        for i in rows: g[rows[i][rk]].append(i)
        P(f"  accuracy by rule (all 674):")
        for r_, ids in sorted(g.items(), key=lambda kv: -len(kv[1])):
            P(f"   {r_:34s} n={len(ids):3d} | proposed {100*sum(rows[i]['ours']==rows[i]['gt'] for i in ids)/len(ids):5.1f} | direct {100*sum(rows[i]['direct']==rows[i]['gt'] for i in ids)/len(ids):5.1f}")
        base = sum(rows[i]["ours"] == rows[i]["gt"] for i in rows) / len(rows)
        for nm, test in (("without the grids (camera grid + yes/no grid)", lambda r: r.startswith("camera grid") or r.startswith("camera yes/no")),
                         ("without the camera-frame closer rule", lambda r: r == "camera depth"),
                         ("without the facing table (all person rules)", lambda r: r.startswith("person") and "AI" not in r)):
            acc = sum((rows[i]["direct"] if test(rows[i][rk]) else rows[i]["ours"]) == rows[i]["gt"] for i in rows) / len(rows)
            P(f"  TEST ABLATION {nm:46s} {100*acc:5.1f}%  (frozen {100*base:.1f}%)")
    else: P("  no rule field in the rows; ablation skipped")

# ---------- C. WHEN WERE TEST QUESTIONS FIRST TOUCHED? ----------
P("\n=== C. Overlap of earlier runs with the locked test set (files outside final_test) ===")
def ids_of(p):
    s = set()
    try:
        for l in open(p):
            try: s.add(json.loads(l)["id"])
            except Exception: pass
    except Exception: pass
    return s
rows_ = []
for p in K.RESULTS.rglob("records.jsonl"):
    if "final_test" in p.parts: continue
    s = ids_of(p); oc, os_ = len(s & set(CNT)), len(s & set(SP))
    if oc or os_:
        rows_.append((datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"), str(p.relative_to(K.RESULTS)), len(s), oc, os_))
for r in sorted(rows_): P(f"  {r[0]} | {r[1]:60s} n={r[2]:4d} | in locked counting: {r[3]:3d} | in locked spatial: {r[4]:3d}")
if not rows_: P("  none found")
first = min((p.stat().st_mtime for p in FT.rglob("*") if p.is_file()), default=None)
if first: P(f"  oldest file inside final_test/: {datetime.datetime.fromtimestamp(first).strftime('%Y-%m-%d %H:%M')}")
for nm in ("final_test_manifest.json", "final_test_ext_manifest.json"):
    p = K.DATA / nm
    if p.exists(): P(f"  {nm} last written: {datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime('%Y-%m-%d %H:%M')}")

# ---------- D. DEV: finder fill at the frozen threshold 0.35 (Table 4.10 shows a range for 7B) ----------
P("\n=== D. Development set, finder fill at t = 0.35 exactly ===")
items = {i["id"]: i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"}
dgt = {i: it["answer"] for i, it in items.items()}; dids = sorted(dgt)
x4 = load(K.RESULTS / "x4_detector_only" / "records.jsonl")
for size in ("3B", "7B"):
    if size == "3B":
        direct = {}
        for l in open(K.RESULTS / "s3_baselines_3b" / "predictions.jsonl"):
            r = json.loads(l)
            if r["dataset"] == "fsc147_count" and r["cond"] == "direct": direct[r["id"]] = r["pred"]
        dR = load(K.RESULTS / "c3d_selfcheck_3b" / "rounds.jsonl")
    else:
        dR = load(K.RESULTS / "m4_count_7b" / "records.jsonl"); direct = {i: dR[i]["direct"] for i in dR}
    for t in (0.30, 0.35, 0.40):
        THR = t
        pr = {i: combine(fill(merge([p for rr in dR[i]["rounds"][:2] for p in rr]), boxes(x4[i], *Image.open(items[i]["image"]).size)), direct[i]) for i in dids}
        P(f"  {size} fill t={t:.2f}: exact {100*sum(pr[i]==dgt[i] for i in dids)/len(dids):5.1f}%")
THR = 0.35

(FT / "EXAMINER_CHECKS.txt").write_text(out.getvalue())
print(f"\nSaved: {FT / 'EXAMINER_CHECKS.txt'}")
