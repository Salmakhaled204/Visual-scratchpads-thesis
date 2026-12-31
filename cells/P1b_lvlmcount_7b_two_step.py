# =============================================================
# P1b — LVLM-COUNT ON THE 7B IN TWO STEPS (fits on an L4)  — 120 DEV counting photos   [GPU: L4, ~1.5-2 h]  Resumable.  Dev only.
# Order (fresh L4 server):  N0 -> P3-FIX (#67) -> P1 (#99) with SIZE = "7B" and LIMIT = -1000 -> P1b
#   (LIMIT = -1000 makes P1 load all tools + the 7B but count NO photo. Its score part at the end then errors on 0 photos: ignore that.)
# SAME METHOD as P1 (same tools, same fixes, same prompts, same records). Only the ORDER changes, so the 7B and SAM + GroundingDINO
# are never on the GPU together (the one-step P1 ran out of memory on the L4 on 13 Dec):
#   Step 1  7B on GPU: singular form of each class name (text only, seconds)
#   Step 2  7B moved to CPU memory -> their divider cuts every photo into pieces -> pieces saved to Drive (survives a disconnect)
#   Step 3  divider moved off the GPU, 7B back on the GPU -> their two counting questions on every piece
# Writes the SAME file as P1: results/p1_lvlmcount_7b/records.jsonl (+ pieces/ and pieces_meta.json)
# Afterwards: run P1 (#99) once more with LIMIT = None. It skips every photo and prints the scores.
# =============================================================
assert "divider" in globals() and "object_counter" in globals() and "singular" in globals() and SIZE == "7B", \
    "Run P3-FIX, then P1 (#99) with SIZE='7B' and LIMIT=-1000 first, in this runtime"
import gc, glob, shutil, os, json, time
from pathlib import Path
from PIL import Image
import torch

def move_modules(obj, device, seen=None, depth=0):            # same helper as P3
    seen = seen if seen is not None else set()
    if id(obj) in seen or depth > 5: return
    seen.add(id(obj))
    if isinstance(obj, torch.nn.Module): obj.to(device); return
    if isinstance(obj, (list, tuple)):
        for x in obj: move_modules(x, device, seen, depth + 1)
        return
    if hasattr(obj, "__dict__"):
        for v in list(vars(obj).values()): move_modules(v, device, seen, depth + 1)
def free_gpu(label):
    gc.collect(); torch.cuda.empty_cache()
    print(f"   [{label}] GPU memory in use: {torch.cuda.memory_allocated() / 2**30:.1f} GB")

PIECES = OUT / "pieces"; PIECES.mkdir(exist_ok=True); META = OUT / "pieces_meta.json"
meta = json.load(open(META)) if META.exists() else {}
done = {}
if F.exists(): done = {d["id"]: d for d in map(json.loads, F.read_text().splitlines())}
todo = [it for it in items if it["id"] not in done]
need_cut = [it for it in todo if it["id"] not in meta]
print(f"photos: {len(items)} | counted already: {len(done)} | still to cut: {len(need_cut)} | still to count: {len(todo)}")

# ---------- Step 1: singular forms (7B on GPU, text only) ----------
sing = {it["id"]: singular(it["class"]) for it in need_cut}
print(f"PASS step 1: singular forms for {len(sing)} photos")

# ---------- Step 2: cut into pieces (7B off the GPU) ----------
if need_cut:
    K.M["model"].to("cpu"); free_gpu("7B moved to CPU")
    move_modules(divider, "cuda")
    WORK = Path("/content/lvlm_work"); t0 = time.time()
    for n, it in enumerate(need_cut, 1):
        ts = time.time(); wd = WORK / it["id"]; shutil.rmtree(wd, ignore_errors=True); wd.mkdir(parents=True)
        obj = it["class"]; s = sing[it["id"]]; fallbacks = 0
        divider.detect_area(image_path=it["image"], gdino_prompt=f"{obj}.", output_folder=str(wd))
        areas = sorted(glob.glob(f"{wd}/**_crops/*_crop_*.png"))
        for a in areas:                                                    # identical to P1
            od = os.path.splitext(a)[0]; os.makedirs(od)
            try:
                divider.divide_by_prompt(image_path=a, prompt=f"{s}.", output_folder=od,
                                         vertical_divides=-1, horizontal_divides=0, equi_size_div=False)
            except Exception as e:                                         # FIX 4 (same as P1)
                fallbacks += 1; name = Path(a).stem; sub = Path(od) / f"{name}_subimages"; sub.mkdir(exist_ok=True)
                shutil.copy(a, sub / f"{name}_subimage_0.png")
        subs = sorted(glob.glob(f"{wd}/**/**_subimages/*.png", recursive=True))   # same order as P1
        dest = PIECES / it["id"]; shutil.rmtree(dest, ignore_errors=True); dest.mkdir(parents=True)
        saved = []
        for k, p in enumerate(subs):
            q = dest / f"{k:03d}.png"; shutil.copy(p, q); saved.append(str(q))
        if len(meta) < 3:                                                  # keep their pictures for the thesis (as P1)
            for pat in ("**/gdino_area.png", "**/division_lines.png", "**/original_with_paths.png", "**/*_subimage_*.png"):
                for p in glob.glob(str(wd / pat), recursive=True)[:8]:
                    shutil.copy(p, EX / f"{it['id']}__{Path(p).parent.name}__{Path(p).name}")
        meta[it["id"]] = {"singular": s, "n_areas": len(areas), "pieces": saved, "fallbacks": fallbacks, "cut_sec": round(time.time() - ts, 1)}
        json.dump(meta, open(META, "w"))
        print(f"[cut {n}/{len(need_cut)}] {it['id']}: areas {len(areas)} | pieces {len(saved)}"
              + (f" | {fallbacks} fallback(s)" if fallbacks else "") + f" | {(time.time() - t0) / 60:.1f} min")
    move_modules(divider, "cpu"); free_gpu("divider moved off the GPU")
    K.M["model"].to("cuda"); free_gpu("7B back on the GPU")
print(f"PASS step 2: pieces ready for {sum(it['id'] in meta for it in items)} photos")

# ---------- Step 3: count every piece (their two questions, 7B on GPU) ----------
t0 = time.time()
for n, it in enumerate(todo, 1):
    m = meta[it["id"]]; ts = time.time(); counts, raws = [], []
    for p in m["pieces"]:
        c, r = object_counter(it["question"], it["class"], Image.open(p).convert("RGB")); counts.append(c); raws.append(r)
    rec = {"id": it["id"], "gt": it["answer"], "class": it["class"], "singular": m["singular"], "n_areas": m["n_areas"],
           "n_subimages": len(m["pieces"]), "sub_counts": counts, "total": int(sum(counts)), "fallbacks": m["fallbacks"],
           "sec": round(m["cut_sec"] + time.time() - ts, 1), "raw": [[x[:300] for x in r] for r in raws], "two_step": True}
    with open(F, "a") as f: f.write(json.dumps(rec) + "\n")
    done[it["id"]] = rec
    print(f"[count {n}/{len(todo)}] {it['id']}: true {it['answer']:2d} | pieces {len(counts)} | counts {counts} -> {sum(counts)}"
          f" | {(time.time() - t0) / 60:.1f} min")
print("PASS P1b done -> now run P1 (#99) once more with LIMIT = None: it skips all photos and prints the scores")
