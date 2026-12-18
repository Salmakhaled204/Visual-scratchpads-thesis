# #############################################################################################
# NEW CELLS FOR THE "MAKE IT STRONGER" PLAN  (all on PRACTICE / dev data — the locked test stays closed)
# Put them at the END of the notebook, in this order. Each one starts with: what it needs, CPU or GPU, time.
#   X1  CPU   Where does "+2" break? (photos grouped by how many objects)        ~5 s
#   X2  CPU   Are our settings fragile? (change each setting a little)            ~1-2 min
#   X3  GPU   Same-effort baseline: ask 5 times, take the vote / middle answer    3B ~15 min | 7B ~25 min
#   X4  GPU   Detector only: count with GroundingDINO alone (no Qwen)             ~5-10 min
#   X5  GPU   Set-of-Mark: tool draws numbered marks, Qwen picks the right ones   ~25-40 min per model
#   X6  GPU   Thinking in words (CoT) on the 300 spatial practice questions       3B ~40 min | 7B ~60 min
#   X7  CPU   Second person's facing labels vs yours (agreement, Cohen's kappa)   ~2 s
#   X8  CPU   Spatial ablation + sensitivity (run right after K2 / K2-3B)         ~10 s
# #############################################################################################


# =============================================================
# X1 — WHERE DOES "+2" BREAK?  Photos grouped by how many objects (no model)  [CPU, ~5 s]
# Order: N0 -> X1.   Dev only.   Reads saved S3 + C3d (3B), M4 (7B), P1 (LVLM-Count, if run for that size).
# Prints exact / ±1 / MAE / bias per group (up to 10, 11-15, 16-20; empty groups skipped) for: just answer, answer+2, ours, LVLM-Count, Mix C.
# Also: ours vs "+2" head to head (McNemar), and how many photos "+2" broke.
# =============================================================
import os, sys, json, math, statistics, importlib
assert os.path.ismount("/content/drive"), "Run N0 first"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
items = [i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"]
gt = {i["id"]: i["answer"] for i in items}; ids = list(gt)

def merge_close_pairs(pts, ratio=0.5):                 # frozen, same as P1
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

def load(size):
    if size == "3B":
        direct = {}
        for l in open(K.RESULTS / "s3_baselines_3b" / "predictions.jsonl"):
            r = json.loads(l)
            if r["dataset"] == "fsc147_count" and r["cond"] == "direct": direct[r["id"]] = r["pred"]
        dotsR = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "c3d_selfcheck_3b" / "rounds.jsonl")}
    else:
        dotsR = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "m4_count_7b" / "records.jsonl")}
        direct = {i: dotsR[i]["direct"] for i in dotsR}
    f = K.RESULTS / f"p1_lvlmcount_{size.lower()}" / "records.jsonl"
    lvlm = {(d := json.loads(l))["id"]: d for l in open(f)} if f.exists() else {}
    return direct, dotsR, lvlm

def ours_fn(direct, dotsR, rounds=2, ratio=0.5, cap=2.0):
    def f(i):
        pts = merge_close_pairs([p for rr in dotsR[i]["rounds"][:rounds] for p in rr], ratio)
        c, a = (len(pts) if len(pts) >= 2 else None), direct[i]
        if c is None or a is None: return a if a is not None else (c or 0)
        if cap is not None and c > cap * a: return a
        return max(c, a)
    return f

def mcnemar(b, c):                                     # exact two-sided
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, x) for x in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)

GROUPS = [("up to 10", 0, 10), ("11-15", 11, 15), ("16-20", 16, 20), ("over 20", 21, 10**6)]
print(f"true counts in these 120 photos: smallest {min(gt.values())}, largest {max(gt.values())}"
      f" (FSC-147 photos usually have 7 or more objects, so there may be no very small counts)")
def line(name, pred, sub):
    e = [(pred[i] if pred[i] is not None else 0) - gt[i] for i in sub]
    return (f"  {name:22s} n={len(sub):3d} | exact {100 * sum(x == 0 for x in e) / len(e):5.1f}% | ±1 {100 * sum(abs(x) <= 1 for x in e) / len(e):5.1f}%"
            f" | MAE {statistics.mean(map(abs, e)):5.2f} | bias {statistics.mean(e):+5.2f}")

for size in ("3B", "7B"):
    direct, dotsR, lvlm = load(size)
    f = ours_fn(direct, dotsR)
    P = {"just answer": {i: direct[i] for i in ids},
         "answer + 2": {i: (direct[i] or 0) + 2 for i in ids},
         "OURS (frozen)": {i: f(i) for i in ids}}
    if len(lvlm) == len(ids):
        P["LVLM-Count"] = {i: lvlm[i]["total"] for i in ids}
        P["Mix C"] = {i: (f(i) if any(c in (10, 15, 20) for c in lvlm[i]["sub_counts"]) else lvlm[i]["total"]) for i in ids}
    else:
        print(f"(note: LVLM-Count {size} not run yet — {len(lvlm)}/{len(ids)} photos — skipped)")
    print(f"\n=================== {size}: 120 dev counting photos ===================")
    for gname, lo, hi in [("ALL", 0, 10**6)] + GROUPS:
        sub = [i for i in ids if lo <= gt[i] <= hi]
        if not sub: continue
        print(f"--- true count {gname} ---")
        for name, pred in P.items(): print(line(name, pred, sub))
    o, p2, d = P["OURS (frozen)"], P["answer + 2"], P["just answer"]
    b = sum(o[i] == gt[i] and p2[i] != gt[i] for i in ids); c = sum(o[i] != gt[i] and p2[i] == gt[i] for i in ids)
    print(f"\nOURS vs answer+2: ours right & +2 wrong {b} | +2 right & ours wrong {c} | McNemar p={mcnemar(b, c):.3f}")
    print(f"photos where the plain answer was RIGHT and +2 made it WRONG: {sum(d[i] == gt[i] for i in ids)}"
          f" | where OURS made a right answer wrong: {sum(d[i] == gt[i] and o[i] != gt[i] for i in ids)}")
    for gname, lo, hi in GROUPS:
        sub = [i for i in ids if lo <= gt[i] <= hi]
        if not sub: continue
        b = sum(o[i] == gt[i] and p2[i] != gt[i] for i in sub); c = sum(o[i] != gt[i] and p2[i] == gt[i] for i in sub)
        print(f"   {gname:6s}: ours-only right {b:2d} | +2-only right {c:2d}")


# =============================================================
# X2 — ARE OUR SETTINGS FRAGILE?  Change each counting setting a little (no model)  [CPU, ~1-2 min]
# Order: N0 -> X2.   Dev only.   Same saved records as X1 (X1 does NOT need to run first; this cell is self-contained).
# Part 1 (ablation): build the method up one piece at a time.
# Part 2 (sensitivity): merge ratio (frozen 0.5) x cap κ (frozen 2), self-check on/off.  [*] = the frozen choice.
# If the numbers next to [*] stay close, the method is NOT fragile. (Settings were chosen on dev: say so in the thesis.)
# =============================================================
import os, sys, json, math, statistics, importlib
assert os.path.ismount("/content/drive"), "Run N0 first"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
items = [i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"]
gt = {i["id"]: i["answer"] for i in items}; ids = list(gt)

def merge_close_pairs(pts, ratio=0.5):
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

def load(size):
    if size == "3B":
        direct = {}
        for l in open(K.RESULTS / "s3_baselines_3b" / "predictions.jsonl"):
            r = json.loads(l)
            if r["dataset"] == "fsc147_count" and r["cond"] == "direct": direct[r["id"]] = r["pred"]
        dotsR = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "c3d_selfcheck_3b" / "rounds.jsonl")}
    else:
        dotsR = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "m4_count_7b" / "records.jsonl")}
        direct = {i: dotsR[i]["direct"] for i in dotsR}
    return direct, dotsR

def score(direct, dotsR, rounds, ratio, cap):
    pred = {}
    for i in ids:
        pts = merge_close_pairs([p for rr in dotsR[i]["rounds"][:rounds] for p in rr], ratio) if ratio else \
              [p for rr in dotsR[i]["rounds"][:rounds] for p in rr]
        c, a = (len(pts) if len(pts) >= 2 else None), direct[i]
        if c is None or a is None: pred[i] = a if a is not None else (c or 0)
        elif cap is not None and c > cap * a: pred[i] = a
        else: pred[i] = max(c, a)
    e = [pred[i] - gt[i] for i in ids]
    return 100 * sum(x == 0 for x in e) / len(e), statistics.mean(map(abs, e))

def ladder(direct, dotsR):
    """build the method up one piece at a time (ablation)"""
    def dots_only(rounds, ratio):
        p = {}
        for i in ids:
            pts = [q for rr in dotsR[i]["rounds"][:rounds] for q in rr]
            if ratio: pts = merge_close_pairs(pts, ratio)
            p[i] = len(pts) if len(pts) >= 2 else (direct[i] or 0)      # safety rule: <2 dots -> own answer
        return p
    def comb(p, cap):
        return {i: (direct[i] or 0) if (direct[i] is None or (cap and p[i] > cap * direct[i])) else max(p[i], direct[i]) for i in ids}
    d1, d2, d2m = dots_only(1, None), dots_only(2, None), dots_only(2, 0.5)
    steps = [("1 just answer", {i: direct[i] or 0 for i in ids}),
             ("2 just answer + 2", {i: (direct[i] or 0) + 2 for i in ids}),
             ("3 first dots only", d1),
             ("4 dots + self-check", d2),
             ("5 dots + self-check + merge", d2m),
             ("6 + combine with answer (LARGER)", comb(d2m, None)),
             ("7 + cap κ=2  = FULL METHOD", comb(d2m, 2.0))]
    for name, p in steps:
        e = [p[i] - gt[i] for i in ids]
        print(f"   {name:34s} exact {100 * sum(x == 0 for x in e) / len(e):5.1f}% | ±1 {100 * sum(abs(x) <= 1 for x in e) / len(e):5.1f}%"
              f" | MAE {statistics.mean(map(abs, e)):5.2f} | bias {statistics.mean(e):+5.2f}")

RATIOS = [None, 0.3, 0.4, 0.5, 0.6, 0.7]               # None = no merging at all
CAPS = [None, 1.5, 1.75, 2.0, 2.5, 3.0]                # None = no cap
for size in ("3B", "7B"):
    direct, dotsR = load(size)
    print(f"\n=== {size}: ABLATION — the method built up one piece at a time ===")
    ladder(direct, dotsR)
    print(f"\n=== {size}: exact % (MAE) — rows = merge ratio, columns = cap κ — self-check ON ===")
    print("ratio \\ cap " + "".join(f"{str(c):>14s}" for c in CAPS))
    for r in RATIOS:
        cells = []
        for c in CAPS:
            ex, mae = score(direct, dotsR, 2, r, c)
            cells.append(f"{ex:5.1f} ({mae:4.2f}){'*' if (r == 0.5 and c == 2.0) else ' '}")
        print(f"{str(r):>11s} " + "".join(f"{x:>14s}" for x in cells))
    ex1, m1 = score(direct, dotsR, 1, 0.5, 2.0); ex2, m2 = score(direct, dotsR, 2, 0.5, 2.0)
    print(f"self-check OFF (first dots only): exact {ex1:.1f}% MAE {m1:.2f}   |   self-check ON [*]: exact {ex2:.1f}% MAE {m2:.2f}")
    allex = [score(direct, dotsR, 2, r, c)[0] for r in RATIOS[1:] for c in CAPS[1:]]
    print(f"range over all non-extreme settings: {min(allex):.1f}% - {max(allex):.1f}%  (frozen: {ex2:.1f}%)")


# =============================================================
# X3 — SAME-EFFORT BASELINE: ask the plain question 5 times (a little randomness), then VOTE or take the MIDDLE
# [GPU: L4, 3B ~15 min | 7B ~25 min]   Order (fresh GPU runtime): N0 -> X3.   Resumable.   Dev only.
# Why: ours uses 3 model calls (answer + dots + self-check). This gives the plain answer the same number of calls.
# Prompt = exactly the S3 "direct" prompt (question + "Answer with a single number only.") on the plain photo.
# Sampling (our choice, written in the thesis): temperature 0.7, top-p 0.9, seed fixed per photo and try.
# Scores: vote of first 3 (tie -> middle), middle (median) of first 3, middle of all 5, vote of all 5.
# Also saves cost: seconds, input/output tokens, peak GPU memory. (Same number of calls is not the same cost: report both.)
# Writes: results/x3_samevote_<size>/records.jsonl
# =============================================================
SIZE = "3B"          # run once with "3B", then a fresh runtime with "7B"
N_SAMPLES = 5
import os, sys, json, math, statistics, importlib, time, zlib
from collections import Counter
import torch
from PIL import Image
assert os.path.ismount("/content/drive"), "Run N0 first"
assert torch.cuda.is_available(), "No GPU: start an L4 (or A100) runtime"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
K.load_model(SIZE); print(f"PASS {SIZE} loaded")
items = [i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"]
OUT = K.RESULTS / f"x3_samevote_{SIZE.lower()}"; OUT.mkdir(parents=True, exist_ok=True); F = OUT / "records.jsonl"

@torch.inference_mode()
def ask_sampled(img, text, seed, max_new=16):
    model, proc = K.M["model"], K.M["processor"]
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[prompt], images=[img], return_tensors="pt").to(model.device)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.9, top_k=None)
    gen = out[0, inp.input_ids.shape[1]:]
    return proc.decode(gen, skip_special_tokens=True).strip(), int(gen.shape[0]), int(inp.input_ids.shape[1])

done = {}
if F.exists(): done = {d["id"]: d for d in map(json.loads, F.read_text().splitlines())}
print(f"photos: {len(items)} | already done: {len(done)}"); t0 = time.time()
for n, it in enumerate(items, 1):
    if it["id"] in done: continue
    img = Image.open(it["image"]).convert("RGB"); ts = time.time()
    text = f"{it['question']} {K.COUNT_TAIL}"
    outs = [ask_sampled(img, text, seed=zlib.crc32(f"{it['id']}|{k}".encode())) for k in range(N_SAMPLES)]
    raws = [o[0] for o in outs]; nums = [K.parse_num(r) for r in raws]
    rec = {"id": it["id"], "gt": it["answer"], "raw": raws, "nums": nums, "gen_tokens": [o[1] for o in outs],
           "input_tokens": outs[0][2], "sec": round(time.time() - ts, 2),
           "peak_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)}
    with open(F, "a") as f: f.write(json.dumps(rec) + "\n")
    done[it["id"]] = rec
    if n % 10 == 0: print(f"[{n}/{len(items)}] {(time.time() - t0) / 60:.1f} min")

def vote(xs):
    xs = [x for x in xs if x is not None]
    if not xs: return 0
    c = Counter(xs).most_common(); top = [v for v, k in c if k == c[0][1]]
    return top[0] if len(top) == 1 else int(round(statistics.median(xs)))
def mid(xs):
    xs = [x for x in xs if x is not None]
    return int(round(statistics.median(xs))) if xs else 0
gt = {i["id"]: i["answer"] for i in items}; ids = list(gt)
def report(name, pred):
    e = [pred[i] - gt[i] for i in ids]
    print(f"  {name:34s} exact {100 * sum(x == 0 for x in e) / len(e):5.1f}% | ±1 {100 * sum(abs(x) <= 1 for x in e) / len(e):5.1f}% "
          f"| MAE {statistics.mean(map(abs, e)):5.2f} | bias {statistics.mean(e):+5.2f}")
print(f"\n=== SAME-EFFORT BASELINE, {SIZE}, 120 dev photos ===")
report("vote of 3 tries", {i: vote(done[i]["nums"][:3]) for i in ids})
report("middle of 3 tries", {i: mid(done[i]["nums"][:3]) for i in ids})
report("middle of 5 tries", {i: mid(done[i]["nums"]) for i in ids})
report("vote of 5 tries", {i: vote(done[i]["nums"]) for i in ids})
print(f"(compare: OURS {SIZE} = {'21.7%' if SIZE == '3B' else '30.0%'} exact on the same photos; just answer = {'10.8%' if SIZE == '3B' else '25.0%'})")
print(f"cost per photo (all 5 tries): {statistics.mean(done[i]['sec'] for i in ids):.1f} s | image tokens in: "
      f"{statistics.mean(done[i]['input_tokens'] for i in ids):.0f} per call | tokens out: {statistics.mean(sum(done[i]['gen_tokens']) for i in ids):.1f} "
      f"| peak GPU {max(done[i]['peak_gb'] for i in ids):.1f} GB")
print("(3 tries ≈ 3/5 of this time. OUR method's time, tokens and memory get measured the same way in the final test.)")
print(f"Saved: {OUT}")


# =============================================================
# X4 — DETECTOR ONLY: count with GroundingDINO alone (no Qwen at all)
# [GPU: any (T4 is fine), ~5-10 min]   Order (fresh runtime): N0 -> X4.   Needs P1 to have run once (weights on Drive).
# Same detector and same Hugging Face weights as our LVLM-Count rebuild (Swin-B). Text = the object class.
# Saves EVERY box with score > 0.10, so the threshold can be chosen on dev without re-running.
# The threshold is CHOSEN ON DEV here (best exact %) and then FROZEN for the locked test — say so in the thesis.
# Writes: results/x4_detector_only/records.jsonl
# =============================================================
import os, sys, json, statistics, importlib, time
import torch, torchvision
from PIL import Image
assert os.path.ismount("/content/drive"), "Run N0 first"
assert torch.cuda.is_available(), "No GPU: start a GPU runtime (T4 is enough)"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
GDINO_DIR = K.ROOT / "models" / "lvlm-count" / "grounding-dino-base"
assert (GDINO_DIR / "config.json").exists(), "GroundingDINO weights missing: run P1 once first"
proc = AutoProcessor.from_pretrained(str(GDINO_DIR))
det = AutoModelForZeroShotObjectDetection.from_pretrained(str(GDINO_DIR)).to("cuda").eval()
print("PASS GroundingDINO Swin-B loaded")
items = [i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"]
OUT = K.RESULTS / "x4_detector_only"; OUT.mkdir(parents=True, exist_ok=True); F = OUT / "records.jsonl"

done = {}
if F.exists(): done = {d["id"]: d for d in map(json.loads, F.read_text().splitlines())}
print(f"photos: {len(items)} | already done: {len(done)}")
for n, it in enumerate(items, 1):
    if it["id"] in done: continue
    img = Image.open(it["image"]).convert("RGB"); ts = time.time()
    cap = it["class"].lower().strip().rstrip(".") + "."
    inp = proc(images=img, text=cap, return_tensors="pt").to("cuda")
    with torch.no_grad(): out = det(**inp)
    sc = out.logits.sigmoid()[0].max(dim=1)[0].float().cpu(); bx = out.pred_boxes[0].float().cpu()   # (cx, cy, w, h) 0-1
    keep = sc > 0.10
    rec = {"id": it["id"], "gt": it["answer"], "class": it["class"], "scores": [round(float(s), 4) for s in sc[keep]],
           "boxes": [[round(float(v), 5) for v in b] for b in bx[keep]], "sec": round(time.time() - ts, 2)}
    with open(F, "a") as f: f.write(json.dumps(rec) + "\n")
    done[it["id"]] = rec

def count(rec, thr, iou=0.5):
    s = torch.tensor(rec["scores"]); b = torch.tensor(rec["boxes"]).reshape(-1, 4)
    k = s > thr
    if k.sum() == 0: return 0
    s, b = s[k], b[k]
    xyxy = torch.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    return int(len(torchvision.ops.nms(xyxy, s, iou)))
gt = {i["id"]: i["answer"] for i in items}; ids = list(gt)
print("\n=== DETECTOR ONLY (GroundingDINO Swin-B, no language model), 120 dev photos ===")
res = []
for thr in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
    e = [count(done[i], thr) - gt[i] for i in ids]
    ex = 100 * sum(x == 0 for x in e) / len(e); res.append((ex, -statistics.mean(map(abs, e)), thr))
    print(f"  threshold {thr:.2f}: exact {ex:5.1f}% | ±1 {100 * sum(abs(x) <= 1 for x in e) / len(e):5.1f}% | "
          f"MAE {statistics.mean(map(abs, e)):5.2f} | bias {statistics.mean(e):+5.2f}")
best = max(res)[2]
print(f"\nBEST ON DEV: threshold {best:.2f}  -> FREEZE this value for the locked test (write it in the thesis).")
json.dump({"chosen_threshold": best, "nms_iou": 0.5}, open(OUT / "frozen.json", "w"))
print("Saved:", OUT)


# =============================================================
# X5 — SET-OF-MARK (Yang et al., 2023) FOR COUNTING: a TOOL (SAM) draws numbered marks, Qwen says which marks are the object
# [GPU: L4, ~25-40 min per model]   Order (fresh runtime): N0 -> X5.   Needs P1 once (SAM weights on Drive). Resumable. Dev only.
# Phase A (once, shared by 3B and 7B): SAM ViT-H automatic masks -> keep regions 0.03%-20% of the photo, max 99, largest first
#          -> number written at the "most inside" point of each region -> marked picture saved to Drive. Then SAM is freed.
# Phase B: Qwen sees the marked picture: "Which numbers are on <class>?" -> count = how many valid numbers it lists.
# Difference from OURS: here a tool places the marks and the model only picks; in ours the model places the marks itself.
# Call it a "Set-of-Mark-inspired counting baseline" in the thesis: SoM was made for GPT-4V; we use the idea with SAM + Qwen, numbers only.
# Writes: results/x5_som/marks/<id>.png + marks.json ;  results/x5_som_<size>/records.jsonl
# =============================================================
SIZE = "3B"          # run with "3B", then a fresh runtime with "7B" (Phase A is skipped the second time)
import os, sys, json, re, gc, statistics, importlib, subprocess, time
import numpy as np, torch, cv2
from PIL import Image, ImageDraw, ImageFont
assert os.path.ismount("/content/drive"), "Run N0 first"
assert torch.cuda.is_available(), "No GPU: start an L4 (or A100) runtime"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
items = [i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"]
MK = K.RESULTS / "x5_som" / "marks"; MK.mkdir(parents=True, exist_ok=True); MJ = K.RESULTS / "x5_som" / "marks.json"
marks = json.load(open(MJ)) if MJ.exists() else {}

# ---------- Phase A: marks (SAM) ----------
todo = [it for it in items if it["id"] not in marks]
if todo:
    try:
        import segment_anything
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/facebookresearch/segment-anything.git"], check=True)
        import segment_anything
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    SAM_CKPT = K.ROOT / "models" / "lvlm-count" / "sam_vit_h_4b8939.pth"
    assert SAM_CKPT.exists(), "SAM weights missing: run P1 once first"
    sam = sam_model_registry["vit_h"](checkpoint=str(SAM_CKPT)).to("cuda")
    gen = SamAutomaticMaskGenerator(sam)                # SAM's own default settings
    print(f"Phase A: marking {len(todo)} photos with SAM ...")
    for n, it in enumerate(todo, 1):
        img = Image.open(it["image"]).convert("RGB"); W, H = img.size; A = W * H; ts = time.time()
        ms = [m for m in gen.generate(np.array(img)) if 0.0003 * A <= m["area"] <= 0.20 * A]
        ms = sorted(ms, key=lambda m: -m["area"])[:99]
        small = [m["segmentation"][::4, ::4] for m in ms]                       # overlap check (quarter size)
        nested = sum(1 for a in range(len(small)) for b in range(len(small)) if a != b and small[a].sum() > 0
                     and (small[a] & small[b]).sum() / small[a].sum() > 0.8)  # region mostly inside another region
        draw = ImageDraw.Draw(img); fs = max(12, int(0.025 * max(W, H)))
        font = ImageFont.truetype(K.FONT_PATH, fs); centers = []
        for k, m in enumerate(ms, 1):
            seg = m["segmentation"].astype(np.uint8)
            cnts, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts: draw.line([tuple(p[0]) for p in c] + [tuple(c[0][0])], fill=(255, 255, 0), width=1)
            dist = cv2.distanceTransform(seg, cv2.DIST_L2, 3); y, x = np.unravel_index(int(dist.argmax()), dist.shape)
            t = str(k); tw, th = draw.textbbox((0, 0), t, font=font)[2:]
            draw.rectangle([x - tw / 2 - 2, y - th / 2 - 2, x + tw / 2 + 2, y + th / 2 + 2], fill=(0, 0, 0))
            draw.text((x - tw / 2, y - th / 2), t, fill=(255, 255, 255), font=font); centers.append([int(x), int(y)])
        img.save(MK / f"{it['id']}.png")
        marks[it["id"]] = {"n_marks": len(ms), "centers": centers, "nested": nested, "sam_sec": round(time.time() - ts, 2)}
        if n % 10 == 0:
            json.dump(marks, open(MJ, "w")); print(f"  [{n}/{len(todo)}]")
    json.dump(marks, open(MJ, "w"))
    del gen, sam; gc.collect(); torch.cuda.empty_cache()
print(f"PASS marks ready for {len(marks)} photos | median marks per photo: {statistics.median(m['n_marks'] for m in marks.values())}")

# ---------- Phase B: Qwen picks the marks ----------
K.load_model(SIZE); print(f"PASS {SIZE} loaded")
OUT = K.RESULTS / f"x5_som_{SIZE.lower()}"; OUT.mkdir(parents=True, exist_ok=True); F = OUT / "records.jsonl"
P_SOM = ("Each region in this image is marked with a number. Which numbers are on {c}? "
         "Answer only with the numbers, separated by commas. If none, answer none.")
done = {}
if F.exists(): done = {d["id"]: d for d in map(json.loads, F.read_text().splitlines())}
for n, it in enumerate(items, 1):
    if it["id"] in done: continue
    ts = time.time(); nm = marks[it["id"]]["n_marks"]
    out, meta = K.ask(Image.open(MK / f"{it['id']}.png").convert("RGB"), P_SOM.format(c=it["class"]), max_new=400)
    picked = sorted({int(x) for x in re.findall(r"\b(\d{1,2})\b", out) if 1 <= int(x) <= nm})
    rec = {"id": it["id"], "gt": it["answer"], "n_marks": nm, "picked": picked, "count": len(picked),
           "raw": out[:500], "sec": round(time.time() - ts, 2)}
    with open(F, "a") as f: f.write(json.dumps(rec) + "\n")
    done[it["id"]] = rec
    if n % 20 == 0: print(f"  [{n}/{len(items)}]")
gt = {i["id"]: i["answer"] for i in items}; ids = list(gt)
e = [done[i]["count"] - gt[i] for i in ids]
print(f"\n=== SET-OF-MARK (SAM marks + {SIZE} picks), 120 dev photos ===")
print(f"  exact {100 * sum(x == 0 for x in e) / len(e):5.1f}% | ±1 {100 * sum(abs(x) <= 1 for x in e) / len(e):5.1f}% | "
      f"MAE {statistics.mean(map(abs, e)):5.2f} | bias {statistics.mean(e):+5.2f}")
print(f"  photos where SAM made FEWER marks than true objects (SoM cannot be right there): {sum(marks[i]['n_marks'] < gt[i] for i in ids)}")
print(f"  photos with regions inside other regions (one object may carry 2+ numbers): "
      f"{sum(marks[i].get('nested', 0) > 0 for i in ids)}  -> if SoM over-counts, check these before blaming Qwen")
print(f"time per photo: SAM {statistics.mean(marks[i].get('sam_sec', float('nan')) for i in ids):.1f} s + Qwen "
      f"{statistics.mean(done[i]['sec'] for i in ids):.1f} s | Saved: {OUT}")


# =============================================================
# X6 — THINKING IN WORDS (CoT) ON THE 300 SPATIAL PRACTICE QUESTIONS   (the "visual vs text" comparison)
# [GPU: L4, 3B ~40 min | 7B ~60 min]   Order (fresh runtime): N0 -> X6.   Resumable.   Dev only (extra_dev_manifest).
# Prompt = exactly S3's "cot" condition: question + options + "Let's think step by step. End your response with 'Answer: <letter>'."
# No system prompt, up to 512 new tokens, plain photo (no grid). Same answer reader as everywhere (K.parse_choice).
# Writes: results/x6_cot_spatial_<size>/records.jsonl
# =============================================================
SIZE = "3B"          # run with "3B", then a fresh runtime with "7B"
import os, sys, json, statistics, importlib, time
from collections import defaultdict
import torch
from PIL import Image
assert os.path.ismount("/content/drive"), "Run N0 first"
assert torch.cuda.is_available(), "No GPU: start an L4 (or A100) runtime"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
K.load_model(SIZE); print(f"PASS {SIZE} loaded")
items = json.load(open(K.DATA / "extra_dev_manifest.json"))["items"]
OUT = K.RESULTS / f"x6_cot_spatial_{SIZE.lower()}"; OUT.mkdir(parents=True, exist_ok=True); F = OUT / "records.jsonl"
COT, END_LET = "Let's think step by step.", "End your response with 'Answer: <letter>'."
done = {}
if F.exists(): done = {d["id"]: d for d in map(json.loads, F.read_text().splitlines())}
print(f"questions: {len(items)} | already done: {len(done)}"); t0 = time.time()
for n, it in enumerate(items, 1):
    if it["id"] in done: continue
    ts = time.time(); img = Image.open(it["image"]).convert("RGB")
    opts = "\n".join(f"{o['letter']}. {o['text']}" for o in it["options"])
    out, meta = K.ask(img, f"{it['question']}\n{opts}\n{COT} {END_LET}", max_new=512)
    rec = {"id": it["id"], "type": it["type"], "gt": it["answer"], "pred": K.parse_choice(out, it["options"]),
           "raw": out[-600:], "hit_limit": meta["hit_limit"], "sec": round(time.time() - ts, 2)}
    with open(F, "a") as f: f.write(json.dumps(rec) + "\n")
    done[it["id"]] = rec
    if n % 25 == 0: print(f"[{n}/{len(items)}] {(time.time() - t0) / 60:.1f} min")
k2 = K.RESULTS / f"k2_spatial_{SIZE.lower()}" / "summary.json"
assert k2.exists(), f"Run K2 for {SIZE} once first (it saves {k2})"
k2rows = {x["id"]: x for x in json.load(open(k2))["rows"]}
direct = {i: x["direct"] for i, x in k2rows.items()}; viser = {i: x["viser"] for i, x in k2rows.items()}
ours = {i: x["ours"] for i, x in k2rows.items()}
ids = [i["id"] for i in items]
def acc(pred, sub): return 100 * sum(pred.get(i) == done[i]["gt"] for i in sub) / len(sub)
cot = {i: done[i]["pred"] for i in ids}
print(f"\n=== THINKING IN WORDS (CoT), {SIZE}, {len(ids)} spatial practice questions ===")
print(f"  just answer {acc(direct, ids):.1f}% | thinking in words (CoT) {acc(cot, ids):.1f}% | VISER {acc(viser, ids):.1f}%"
      f" | OURS {acc(ours, ids):.1f}%   (OURS = K2's saved answers)")
print(f"  unreadable CoT answers: {sum(cot[i] is None for i in ids)} | hit 512-token limit: {sum(done[i]['hit_limit'] for i in ids)}")
by = defaultdict(list)
for i in ids: by[done[i]["type"]].append(i)
for t, sub in sorted(by.items()):
    print(f"   {t:28s} n={len(sub):3d} | answer {acc(direct, sub):5.1f} | CoT {acc(cot, sub):5.1f} | VISER {acc(viser, sub):5.1f} | OURS {acc(ours, sub):5.1f}")
by = defaultdict(list)
for i in ids: by[k2rows[i]["group"]].append(i)
print("  by kind of correct answer:")
for t, sub in sorted(by.items(), key=lambda kv: -len(kv[1])):
    print(f"   {t:28s} n={len(sub):3d} | answer {acc(direct, sub):5.1f} | CoT {acc(cot, sub):5.1f} | VISER {acc(viser, sub):5.1f} | OURS {acc(ours, sub):5.1f}")
for name, base in (("CoT vs just answer", direct), ("OURS vs CoT", cot)):
    a_ = ours if name.startswith("OURS") else cot
    b = sum(a_[i] == done[i]["gt"] and base.get(i) != done[i]["gt"] for i in ids)
    c = sum(a_[i] != done[i]["gt"] and base.get(i) == done[i]["gt"] for i in ids)
    print(f"  {name}: +{b}/-{c}  McNemar p={K.mcnemar(b, c):.3f}")
print(f"time per question: {statistics.mean(done[i]['sec'] for i in ids):.1f} s | Saved: {OUT}")


# =============================================================
# X7 — DO TWO PEOPLE AGREE ON "WHICH WAY IS THE VIEWER FACING"?  (agreement + Cohen's kappa)  [CPU, ~2 s]
# Before running: give a friend ALL 4 pictures (all 80 viewers) in  results/h1_facing_labels/page_1.png ... page_4.png
#   Do NOT show them your labels. They write one letter per V-number:
#   C = facing camera | A = facing away | L = facing photo-left | R = facing photo-right | ? = can't tell
# Paste their answers into FRIEND below (same layout as yours). YOURS = your labels, copied from cell H3.
# =============================================================
import re
from collections import Counter
YOURS = """
V1 L   V2 C   V3 A   V4 C   V5 C   V6 L   V7 R   V8 C   V9 L   V10 L
V11 C  V12 R  V13 C  V14 R  V15 R  V16 L  V17 C  V18 R  V19 C  V20 C
V21 L  V22 C  V23 C  V24 C  V25 A  V26 ?  V27 R  V28 C  V29 C  V30 L
V31 C  V32 ?  V33 C  V34 R  V35 L  V36 R  V37 C  V38 R  V39 L  V40 L
V41 L  V42 C  V43 L  V44 C  V45 L  V46 L  V47 L  V48 R  V49 R  V50 ?
V51 L  V52 ?  V53 ?  V54 L  V55 L  V56 L  V57 A  V58 L  V59 L  V60 L
V61 A  V62 L  V63 C  V64 L  V65 ?  V66 L  V67 L  V68 L  V69 A  V70 A
V71 ?  V72 C  V73 ?  V74 C  V75 R  V76 ?  V77 C  V78 L  V79 C  V80 C
"""
FRIEND = """
PASTE YOUR FRIEND'S LABELS HERE, e.g.  V1 L   V2 C   V3 A ...
"""
a = {int(k): v for k, v in re.findall(r"V(\d+)\s+([CALR?])", YOURS)}
b = {int(k): v for k, v in re.findall(r"V(\d+)\s+([CALR?])", FRIEND)}
assert b, "Paste your friend's labels into FRIEND first"
both = [k for k in a if k in b and a[k] != "?" and b[k] != "?"]
agree = sum(a[k] == b[k] for k in both) / len(both)
ca, cb = Counter(a[k] for k in both), Counter(b[k] for k in both)
chance = sum(ca[c] * cb[c] for c in "CALR") / len(both) ** 2
kappa = (agree - chance) / (1 - chance)
allv = sorted(set(a) | set(b))
print(f"viewers shown: {len(allv)} | labelled by you: {sum(a.get(k, '?') != '?' for k in allv)} | by friend: "
      f"{sum(b.get(k, '?') != '?' for k in allv)} | by BOTH (used for kappa): {len(both)} = coverage {100 * len(both) / len(allv):.0f}%")
print(f"same label: {100 * agree:.1f}% | Cohen's kappa: {kappa:.2f}   (report coverage next to kappa: '?' cases are left out)")
print("(kappa guide: 0.61-0.80 = substantial agreement, above 0.80 = almost perfect)")
print("disagreements (V: yours / friend's):", ", ".join(f"V{k}: {a[k]}/{b[k]}" for k in both if a[k] != b[k]) or "none")
print(f"'?' only by you: {sum(a.get(k) == '?' and b.get(k, '?') != '?' for k in b)} | only by friend: {sum(b[k] == '?' and a.get(k, '?') != '?' for k in b)}")


# =============================================================
# X8 — SPATIAL ABLATION + SENSITIVITY (no model)  [CPU, ~10 s]
# Order (SAME runtime): N0 -> K2 (for 7B)  or  N0 -> K2-3B (for 3B)  -> X8.   Uses K2's own functions and records,
# so the rules are exactly the frozen ones (nothing copied).  Dev only.
# Part 1 ABLATION: switch off one family of rules at a time (those questions fall back to the model's own answer).
# Part 2 SENSITIVITY: nudge each frozen threshold a little and re-decide every question.
# =============================================================
import json, statistics
assert "decide" in globals() and "recs" in globals() and "rows" in globals(), "Run K2 (or K2-3B) first in this runtime"
SIZE_X8 = "7B" if str(OUT).lower().endswith("k2_spatial_7b") else "3B"     # OUT was set by K2 / K2-3B
gold = {x["id"]: x["gt"] for x in rows}; ids = list(gold)
def acc(pred): return 100 * sum(pred[i] == gold[i] for i in ids) / len(ids)
base = {x["id"]: x for x in rows}

FAMILIES = {"camera grid (left/right/up/down)": ("camera grid", "camera yes/no grid"),
            "camera depth (which is closer)":   ("camera depth",),
            "other person's view (facing table)": ("person",)}
print(f"=== {SIZE_X8} SPATIAL ABLATION, {len(ids)} practice questions ===")
print(f"  just answer                                  {acc({i: base[i]['direct'] for i in ids}):5.1f}%")
print(f"  VISER                                        {acc({i: base[i]['viser'] for i in ids}):5.1f}%")
full = {i: base[i]["ours"] for i in ids}
print(f"  FULL METHOD                                  {acc(full):5.1f}%")
for name, keys in FAMILIES.items():
    p = {i: (base[i]["direct"] if base[i]["dec"] and base[i]["rule"].startswith(keys) else base[i]["ours"]) for i in ids}
    n = sum(base[i]["dec"] and base[i]["rule"].startswith(keys) for i in ids)
    print(f"  without {name:37s} {acc(p):5.1f}%   ({n} questions go back to the model; change {acc(p) - acc(full):+.1f})")
only = {i: (base[i]["ours"] if base[i]["dec"] and base[i]["rule"].startswith(("camera grid", "camera yes/no grid")) else base[i]["direct"]) for i in ids}
print(f"  ONLY the camera grid (everything else = model) {acc(only):5.1f}%")

def run():
    out = {}
    for iid, it in items.items():
        L, _ = decide(it, recs[iid]); out[iid] = L or recs[iid]["direct"]
    return acc(out)
frozen = dict(INSIDE_MAX=INSIDE_MAX, MIN_MARGIN=MIN_MARGIN, GAP=GAP, MARGIN=MARGIN, CUT=CUT)
print(f"\n=== {SIZE_X8} SPATIAL SENSITIVITY (frozen value marked *) — re-decided now: {run():.1f}% ===")
TRY = {"MIN_MARGIN": [0.1, 0.15, 0.2, 0.25, 0.3], "MARGIN": [0.05, 0.10, 0.15, 0.20],
       "GAP": [0.02, 0.05, 0.08, 0.10], "CUT": [0.10, 0.15, 0.20, 0.25], "INSIDE_MAX": [0.4, 0.5, 0.6]}
for name, vals in TRY.items():
    cells = []
    for v in vals:
        globals()[name] = v; cells.append(f"{v}{'*' if v == frozen[name] else ''}: {run():.1f}%")
        globals()[name] = frozen[name]
    print(f"  {name:11s} " + " | ".join(cells))
print("(If the numbers stay within a few points of the frozen value, the spatial rules are not fragile.)")


# =============================================================
# X5b — SET-OF-MARK, "CLEAN" VERSION: no region inside another region  (fairer competitor)
# [GPU: L4]  Phase A (SAM, once, ~10 min) + Phase B (Qwen, ~5-10 min per model).  Resumable.  Dev only.
# Order: same session after X5 is fine (free Qwen first if the other size is loaded), or fresh: N0 -> X5b.
# Why: in X5, SAM gave ~66 marks per photo and 119/120 photos had regions inside other regions
#      (e.g. a strawberry AND its leaf both numbered), so one object could carry 2+ numbers.
# Rule (decided on dev BEFORE the freeze, same for every photo): SAM default masks -> keep 0.03%-20% of the photo
#      -> go from LARGEST to smallest -> DROP a region if more than half of it is already covered by regions kept before.
#      So each object keeps one whole-object number; parts inside it are dropped. Max 99 marks. Same drawing + prompt as X5.
# Writes: results/x5b_som_clean/marks/<id>.png + marks.json ;  results/x5b_som_clean_<size>/records.jsonl
# =============================================================
SIZE = "3B"          # run "3B", then "7B" (Phase A is skipped the second time)
import os, sys, json, re, gc, statistics, importlib, subprocess, time
import numpy as np, torch, cv2
from PIL import Image, ImageDraw, ImageFont
assert os.path.ismount("/content/drive"), "Run N0 first"
assert torch.cuda.is_available(), "No GPU: start an L4 runtime"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
items = [i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"]
MK = K.RESULTS / "x5b_som_clean" / "marks"; MK.mkdir(parents=True, exist_ok=True); MJ = K.RESULTS / "x5b_som_clean" / "marks.json"
marks = json.load(open(MJ)) if MJ.exists() else {}

todo = [it for it in items if it["id"] not in marks]
if todo:
    try:
        import segment_anything
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/facebookresearch/segment-anything.git"], check=True)
    from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    sam = sam_model_registry["vit_h"](checkpoint=str(K.ROOT / "models" / "lvlm-count" / "sam_vit_h_4b8939.pth")).to("cuda")
    gen = SamAutomaticMaskGenerator(sam)
    print(f"Phase A: clean marks for {len(todo)} photos ...")
    for n, it in enumerate(todo, 1):
        img = Image.open(it["image"]).convert("RGB"); W, H = img.size; A = W * H; ts = time.time()
        ms = sorted([m for m in gen.generate(np.array(img)) if 0.0003 * A <= m["area"] <= 0.20 * A], key=lambda m: -m["area"])
        covered = np.zeros((H, W), bool); kept = []
        for m in ms:
            seg = m["segmentation"]
            if (seg & covered).sum() > 0.5 * seg.sum(): continue          # mostly inside an already-kept region -> drop
            kept.append(m); covered |= seg
            if len(kept) == 99: break
        draw = ImageDraw.Draw(img); fs = max(12, int(0.025 * max(W, H))); font = ImageFont.truetype(K.FONT_PATH, fs)
        for k, m in enumerate(kept, 1):
            seg = m["segmentation"].astype(np.uint8)
            cnts, _ = cv2.findContours(seg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts: draw.line([tuple(p[0]) for p in c] + [tuple(c[0][0])], fill=(255, 255, 0), width=1)
            dist = cv2.distanceTransform(seg, cv2.DIST_L2, 3); y, x = np.unravel_index(int(dist.argmax()), dist.shape)
            t = str(k); tw, th = draw.textbbox((0, 0), t, font=font)[2:]
            draw.rectangle([x - tw / 2 - 2, y - th / 2 - 2, x + tw / 2 + 2, y + th / 2 + 2], fill=(0, 0, 0))
            draw.text((x - tw / 2, y - th / 2), t, fill=(255, 255, 255), font=font)
        img.save(MK / f"{it['id']}.png")
        marks[it["id"]] = {"n_marks": len(kept), "n_before": len(ms), "sam_sec": round(time.time() - ts, 2)}
        if n % 10 == 0: json.dump(marks, open(MJ, "w")); print(f"  [{n}/{len(todo)}]")
    json.dump(marks, open(MJ, "w")); del gen, sam; gc.collect(); torch.cuda.empty_cache()
gt = {i["id"]: i["answer"] for i in items}; ids = list(gt)
print(f"PASS clean marks: median {statistics.median(marks[i]['n_marks'] for i in ids)} per photo "
      f"(before cleaning: {statistics.median(marks[i]['n_before'] for i in ids)}) | "
      f"photos with FEWER marks than true objects: {sum(marks[i]['n_marks'] < gt[i] for i in ids)}")

K.load_model(SIZE); print(f"PASS {SIZE} loaded")
OUT = K.RESULTS / f"x5b_som_clean_{SIZE.lower()}"; OUT.mkdir(parents=True, exist_ok=True); F = OUT / "records.jsonl"
P_SOM = ("Each region in this image is marked with a number. Which numbers are on {c}? "
         "Answer only with the numbers, separated by commas. If none, answer none.")     # identical to X5
done = {}
if F.exists(): done = {d["id"]: d for d in map(json.loads, F.read_text().splitlines())}
for n, it in enumerate(items, 1):
    if it["id"] in done: continue
    ts = time.time(); nm = marks[it["id"]]["n_marks"]
    out, meta = K.ask(Image.open(MK / f"{it['id']}.png").convert("RGB"), P_SOM.format(c=it["class"]), max_new=400)
    picked = sorted({int(x) for x in re.findall(r"\b(\d{1,2})\b", out) if 1 <= int(x) <= nm})
    rec = {"id": it["id"], "gt": it["answer"], "n_marks": nm, "picked": picked, "count": len(picked), "raw": out[:500], "sec": round(time.time() - ts, 2)}
    with open(F, "a") as f: f.write(json.dumps(rec) + "\n")
    done[it["id"]] = rec
    if n % 20 == 0: print(f"  [{n}/{len(items)}]")
e = [done[i]["count"] - gt[i] for i in ids]
print(f"\n=== SET-OF-MARK CLEAN (whole-object marks + {SIZE} picks), 120 dev photos ===")
print(f"  exact {100 * sum(x == 0 for x in e) / len(e):5.1f}% | ±1 {100 * sum(abs(x) <= 1 for x in e) / len(e):5.1f}% | "
      f"MAE {statistics.mean(map(abs, e)):5.2f} | bias {statistics.mean(e):+5.2f}")
print(f"  (compare X5 original: 3B 2.5% / 7B 5.0% exact)")
print(f"time per photo: SAM {statistics.mean(marks[i]['sam_sec'] for i in ids):.1f} s + Qwen {statistics.mean(done[i]['sec'] for i in ids):.1f} s | Saved: {OUT}")


# =============================================================
# X9 — THE PICKER (no model)  [CPU, ~5 s]   Order: N0 -> X9.   Dev only.
# Needs saved results: S3/C3d (3B) + M4 (7B) counting, X3 (both), P1-3B (LVLM-Count), K2 summary.json (both), X6 (both).
# Decided with Salma (14 Dec): goal = accuracy AND time; depth route to CoT tested fairly; LVLM-Count (Mix C) for 3B only.
#
# COUNTING rule ("cheap first"):  ask the plain question (1 greedy call) + 5 quick tries (X3) as a confidence signal.
#     If at least t of the 5 tries agree AND the plain answer is not a round number (10/15/20/25/30) -> keep the plain answer (fast).
#     Otherwise -> the slow path: OURS (both models) or Mix C (3B only).  t in {2,3,4,5}; "always slow" = the current method.
# SPATIAL rule: if the question is about depth (words front/behind/closer/farther/nearer in the question or options —
#     taken from the QUESTION, never from the answer) -> use thinking in words (CoT); otherwise OURS.
# FAIRNESS: every choice is made on one half of the dev questions and scored on the other half (both ways) = honest estimate.
#     Then the final setting is chosen on ALL dev questions and FROZEN for the locked test (saved to frozen.json).
#     "Perfect picker" = right if ANY available method is right (upper limit, not a real method).
# Writes: results/x9_picker/frozen.json
# =============================================================
import os, sys, json, math, statistics, importlib
from collections import Counter
assert os.path.ismount("/content/drive"), "Run N0 first"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
OUT = K.RESULTS / "x9_picker"; OUT.mkdir(parents=True, exist_ok=True)
citems = [i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"]
gt = {i["id"]: i["answer"] for i in citems}; cids = sorted(gt)
ROUND = {10, 15, 20, 25, 30}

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

def load_count(size):
    if size == "3B":
        direct = {}
        for l in open(K.RESULTS / "s3_baselines_3b" / "predictions.jsonl"):
            r = json.loads(l)
            if r["dataset"] == "fsc147_count" and r["cond"] == "direct": direct[r["id"]] = r["pred"]
        dotsR = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "c3d_selfcheck_3b" / "rounds.jsonl")}
    else:
        dotsR = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "m4_count_7b" / "records.jsonl")}
        direct = {i: dotsR[i]["direct"] for i in dotsR}
    def ours(i):
        pts = merge_close_pairs([p for rr in dotsR[i]["rounds"][:2] for p in rr], 0.5)
        c, a = (len(pts) if len(pts) >= 2 else None), direct[i]
        if c is None or a is None: return a if a is not None else (c or 0)
        return a if c > 2 * a else max(c, a)
    x3 = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / f"x3_samevote_{size.lower()}" / "records.jsonl")}
    D = {i: direct[i] or 0 for i in cids}; O = {i: ours(i) for i in cids}
    agree = {i: Counter([x for x in x3[i]["nums"] if x is not None]).most_common(1)[0][1] if any(x is not None for x in x3[i]["nums"]) else 0 for i in cids}
    L5 = {i: max([x for x in x3[i]["nums"] if x is not None] or [0]) for i in cids}
    heavy = {"OURS": O}
    if size == "3B":
        lv = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / "p1_lvlmcount_3b" / "records.jsonl")}
        heavy["Mix C"] = {i: (O[i] if any(c in (10, 15, 20) for c in lv[i]["sub_counts"]) else lv[i]["total"]) for i in cids}
    return D, heavy, agree, L5

def c_policy(D, H, agree, t, ids):
    """t = minimum agreement to keep the fast answer; t = 6 means always slow (the current method)"""
    pred, slow = {}, 0
    for i in ids:
        if agree[i] >= t and D[i] not in ROUND: pred[i] = D[i]
        else: pred[i] = H[i]; slow += 1
    return pred, slow

def ex(pred, ids, g): return 100 * sum(pred[i] == g[i] for i in ids) / len(ids)
def mae(pred, ids, g): return statistics.mean(abs(pred[i] - g[i]) for i in ids)
halves = [cids[0::2], cids[1::2]]; T = [2, 3, 4, 5, 6]
frozen = {}

for size in ("3B", "7B"):
    D, heavy, agree, L5 = load_count(size)
    print(f"\n=================== {size} COUNTING PICKER (120 dev photos) ===================")
    print("  curve on all dev photos (t = how many of the 5 quick tries must agree to keep the fast answer):")
    for hname, H in heavy.items():
        for t in T:
            p, s = c_policy(D, H, agree, t, cids)
            lab = "always slow (= current method)" if t == 6 else f"t={t}"
            print(f"   slow={hname:6s} {lab:32s} exact {ex(p, cids, gt):5.1f}% | MAE {mae(p, cids, gt):5.2f} | sent to slow path: {100 * s / len(cids):5.1f}%")
    # honest 2-fold estimate
    cv_right = 0; picks = []
    for a, b in ((0, 1), (1, 0)):
        best = max(((ex(c_policy(D, H, agree, t, halves[a])[0], halves[a], gt), -c_policy(D, H, agree, t, halves[a])[1], hn, t)
                    for hn, H in heavy.items() for t in T))
        _, _, hn, t = best; picks.append((hn, t))
        p, _ = c_policy(D, heavy[hn], agree, t, halves[b]); cv_right += sum(p[i] == gt[i] for i in halves[b])
    print(f"  HONEST estimate (choose on one half, score on the other): exact {100 * cv_right / len(cids):.1f}%   picks per half: {picks}")
    best = max(((ex(c_policy(D, H, agree, t, cids)[0], cids, gt), -c_policy(D, H, agree, t, cids)[1], hn, t) for hn, H in heavy.items() for t in T))
    _, negslow, hn, t = best
    print(f"  FROZEN for the locked test: slow path = {hn}, t = {t if t < 6 else 'always slow'} "
          f"(exact {best[0]:.1f}% on all dev, slow path used for {100 * -negslow / len(cids):.1f}% of photos)")
    allm = {"direct": D, "largest of 5": L5, **heavy}
    print(f"  perfect picker (any of {list(allm)} right): {100 * sum(any(m[i] == gt[i] for m in allm.values()) for i in cids) / len(cids):.1f}%  <- upper limit only")
    frozen[f"count_{size}"] = {"slow_path": hn, "t": t, "round_numbers": sorted(ROUND)}

# ---------------- spatial ----------------
sitems = {i["id"]: i for i in json.load(open(K.DATA / "extra_dev_manifest.json"))["items"]}
DEPTH_WORDS = ("front", "behind", "closer", "farther", "further", "nearer")
def is_depth(it):
    txt = (it["question"] + " " + " ".join(o["text"] for o in it["options"])).lower()
    return any(w in txt for w in DEPTH_WORDS)
for size in ("3B", "7B"):
    rows = {x["id"]: x for x in json.load(open(K.RESULTS / f"k2_spatial_{size.lower()}" / "summary.json"))["rows"]}
    cot = {(d := json.loads(l))["id"]: d["pred"] for l in open(K.RESULTS / f"x6_cot_spatial_{size.lower()}" / "records.jsonl")}
    sids = sorted(rows); g = {i: rows[i]["gt"] for i in sids}
    O = {i: rows[i]["ours"] for i in sids}
    R = {i: (cot[i] if is_depth(sitems[i]) else rows[i]["ours"]) for i in sids}
    dep = [i for i in sids if is_depth(sitems[i])]
    print(f"\n=================== {size} SPATIAL PICKER (300 dev questions) ===================")
    print(f"  depth questions found from the question text: {len(dep)} | on them: OURS {ex(O, dep, g):.1f}% vs CoT {ex(R, dep, g):.1f}%")
    print(f"  all questions: OURS everywhere {ex(O, sids, g):.1f}% | depth -> CoT, rest OURS {ex(R, sids, g):.1f}%")
    sh = [sids[0::2], sids[1::2]]; cv = 0; picks = []
    for a, b in ((0, 1), (1, 0)):
        use = ex(R, sh[a], g) > ex(O, sh[a], g); picks.append(use)
        cv += sum((R if use else O)[i] == g[i] for i in sh[b])
    print(f"  HONEST estimate (choose on one half, score on the other): {100 * cv / len(sids):.1f}%   route chosen per half: {picks}")
    use = ex(R, sids, g) > ex(O, sids, g)
    print(f"  FROZEN for the locked test: depth questions -> {'CoT' if use else 'OURS (no change)'}")
    allm = {"direct": {i: rows[i]['direct'] for i in sids}, "VISER": {i: rows[i]['viser'] for i in sids}, "OURS": O, "CoT": cot}
    print(f"  perfect picker (any of {list(allm)} right): {100 * sum(any(m.get(i) == g[i] for m in allm.values()) for i in sids) / len(sids):.1f}%  <- upper limit only")
    frozen[f"spatial_{size}"] = {"depth_to_cot": use, "depth_words": list(DEPTH_WORDS)}

json.dump(frozen, open(OUT / "frozen.json", "w"), indent=1)
print(f"\nFROZEN PICKER saved: {OUT / 'frozen.json'}\n{json.dumps(frozen, indent=1)}")


# =============================================================
# X10 — LAST COUNTING IDEA: add the quick tries to OUR "take the larger" rule  (no model)  [CPU, ~5 s]
# Order: N0 -> X10.   Needs: S3/C3d (3B), M4 (7B), X3 (both), P1-3B.   Dev only.
# Idea: ours = larger of (dots, plain answer), unless dots > 2 x plain answer.  New: replace "plain answer" by
#       "largest of (plain answer + first n quick tries)", n = 3 or 5.  Same merge, same safety rule, same cap.
#       For the 3B the same change is also tried inside Mix C.
# FAIR RULE (decided before running): choose on one half, score on the other (both ways).
#       ADOPT only if this honest estimate beats the CURRENT method on all dev photos. Otherwise keep the current method. STOP after this.
# =============================================================
import os, sys, json, math, statistics, importlib
assert os.path.ismount("/content/drive"), "Run N0 first"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
items = [i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"]
gt = {i["id"]: i["answer"] for i in items}; ids = sorted(gt); halves = [ids[0::2], ids[1::2]]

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

def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, x) for x in range(min(b, c) + 1)) / 2 ** n)
def ex(p, sub): return 100 * sum(p[i] == gt[i] for i in sub) / len(sub)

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
        direct = {i: dotsR[i]["direct"] for i in dotsR}; lv = None
    x3 = {(d := json.loads(l))["id"]: d for l in open(K.RESULTS / f"x3_samevote_{size.lower()}" / "records.jsonl")}
    def ours(i, n):
        a = max([x for x in [direct[i]] + x3[i]["nums"][:n] if x is not None] or [0])
        pts = merge_close_pairs([p for rr in dotsR[i]["rounds"][:2] for p in rr], 0.5)
        c = len(pts) if len(pts) >= 2 else None
        if c is None: return a
        return a if (a > 0 and c > 2 * a) else max(c, a)
    cands = {f"ours (n={n})": {i: ours(i, n) for i in ids} for n in (0, 3, 5)}
    if lv is not None:
        for n in (0, 3, 5):
            O = cands[f"ours (n={n})"]
            cands[f"Mix C (n={n})"] = {i: (O[i] if any(c in (10, 15, 20) for c in lv[i]["sub_counts"]) else lv[i]["total"]) for i in ids}
    current = "Mix C (n=0)" if lv is not None else "ours (n=0)"
    print(f"\n=== {size}: adding the quick tries to our rule (120 dev photos) — n=0 is the current method ===")
    for name, p in cands.items():
        e = [p[i] - gt[i] for i in ids]
        b = sum(p[i] == gt[i] and cands[current][i] != gt[i] for i in ids); c = sum(p[i] != gt[i] and cands[current][i] == gt[i] for i in ids)
        print(f"   {name:14s} exact {ex(p, ids):5.1f}% | ±1 {100 * sum(abs(x) <= 1 for x in e) / len(e):5.1f}% | MAE {statistics.mean(map(abs, e)):5.2f}"
              f" | bias {statistics.mean(e):+5.2f}" + ("" if name == current else f" | vs current +{b}/-{c} p={mcnemar(b, c):.3f}"))
    right = 0; picks = []
    for a, b in ((0, 1), (1, 0)):
        pick = max(cands, key=lambda k: (ex(cands[k], halves[a]), k == current)); picks.append(pick)
        right += sum(cands[pick][i] == gt[i] for i in halves[b])
    honest = 100 * right / len(ids); cur = ex(cands[current], ids)
    print(f"   HONEST estimate (choose on one half, score on the other): {honest:.1f}%  picks: {picks}")
    print(f"   current method ({current}): {cur:.1f}%")
    print(f"   DECISION: {'ADOPT ' + max(cands, key=lambda k: ex(cands[k], ids)) if honest > cur else 'KEEP the current method (' + current + ')'}")
