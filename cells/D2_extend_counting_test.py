# =============================================================
# D2 — EXTEND THE FINAL TEST: 1,000 NEW COUNTING PHOTOS from FSC-147's unused TRAIN part, then LOCK them  [CPU, ~5-10 min]
# Order: N0 -> D2.   Writes NEW files only (the 30 Nov lock and its manifest are untouched).   No model is used.
# Same rules as D1 (cell #22): <= 20 objects, a class name exists, not already used anywhere; seeded random choice.
# Why train: our method needs no training, so FSC-147 train photos are fresh, unseen data for it.
#   CountGD WAS trained on them -> CountGD is scored on the original 725 photos only.
# Writes: data/final_test_ext_manifest.json + data/FINAL_TEST_LOCK_EXT.txt (fingerprint)
# =============================================================
import os, sys, json, random, shutil, zipfile, hashlib, datetime, importlib
from pathlib import Path
from PIL import Image
assert os.path.ismount("/content/drive"), "Run N0 first"
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser")
import viserkit as K; importlib.reload(K)
DATA, EXT = K.DATA, K.VR / "external"; SEED = 2028; N_NEW = 1000
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LOCK = DATA / "FINAL_TEST_LOCK_EXT.txt"; MAN = DATA / "final_test_ext_manifest.json"

L2C = EXT / "LearningToCountEverything" / "data"
ann = json.load(open(L2C / "annotation_FSC147_384.json")); splits = json.load(open(L2C / "Train_Test_Val_FSC_147.json"))
classes = dict(l.rstrip("\n").split("\t", 1) for l in open(L2C / "ImageClasses_FSC147.txt") if "\t" in l)
used = set()
for f in ("manifest.json", "final_test_manifest.json"):
    m = json.load(open(DATA / f))
    used |= {Path(i["image"]).name for i in m.get("items", []) if i.get("dataset") == "fsc147_count"}
print(f"counting photos already used (dev + locked test): {len(used)}")
pool = sorted({f for f in splits["train"] if f in ann and f in classes and len(ann[f]["points"]) <= 20} - used,
              key=lambda s: int(Path(s).stem) if Path(s).stem.isdigit() else s)
print(f"unused FSC-147 TRAIN photos with <= 20 objects: {len(pool)}")
random.Random(SEED).shuffle(pool); chosen = sorted(pool[:N_NEW], key=lambda s: int(Path(s).stem) if Path(s).stem.isdigit() else s)
print(f"chosen for the extended test: {len(chosen)}")

need = [f for f in chosen if not (DATA / "fsc_images" / f).exists()]
if need:
    with zipfile.ZipFile(DATA / "raw" / "fsc147_images.zip") as z:
        by_name = {Path(n).name: n for n in z.namelist() if Path(n).suffix.lower() in IMG_EXT}
        for f in need:
            with z.open(by_name[f]) as s, open(DATA / "fsc_images" / f, "wb") as d: shutil.copyfileobj(s, d)
items = []
for f in chosen:                                               # same item format as D1
    iid = f"count_{Path(f).stem}"; p = DATA / "fsc_images" / f; vp = DATA / "viser_images" / f"{iid}.png"
    if not vp.exists(): K.draw_viser(Image.open(p)).save(vp)
    items.append({"id": iid, "dataset": "fsc147_count", "split": "final_test_ext", "image": str(p), "viser_image": str(vp),
                  "question": f"How many {classes[f]} are there in the image?", "class": classes[f],
                  "answer": len(ann[f]["points"]), "fsc_split": "train"})
ids = sorted(i["id"] for i in items)
fp = hashlib.sha256("\n".join(ids).encode()).hexdigest()
stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
if not LOCK.exists():
    MAN.write_text(json.dumps({"stage": "D2", "seed": SEED, "note": "extended final test: FSC-147 train photos (<=20 objects); "
                               "CountGD is not scored on these (trained on them)", "fingerprint_sha256": fp, "items": items}, indent=1))
    LOCK.write_text(f"Extended counting test locked on {stamp} (UTC)\nphotos: {len(items)} (FSC-147 train, <=20 objects, seed {SEED})\n"
                    f"sha256 of sorted ids: {fp}\n")
assert fp in LOCK.read_text(), "Extended test changed since locking: stop and tell me"
print(LOCK.read_text()); print("PASS D2 — do NOT look at results on these photos until the final test")
