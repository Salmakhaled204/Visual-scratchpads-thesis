# =============================================================
# CG0 — SET UP COUNTGD (official repo, NeurIPS 2024)  [GPU: L4 or T4, ~15-30 min the first time]   Order: N0 -> CG0
# Follows the official README: requirements, build GroundingDINO ops, BERT, GroundingDINO Swin-B, SAM, CountGD weights.
# Code is kept on the runtime disk; weights are saved ONCE to Drive (models/countgd/) and copied back on later runs.
# Torch is NOT reinstalled (Colab's own torch is kept); if the ops build fails, stop and send the error.
# =============================================================
import os, sys, re, subprocess, shutil, glob
from pathlib import Path
assert os.path.ismount("/content/drive"), "Run N0 first"
def sh(cmd, cwd=None):
    print("$", cmd); r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:]); assert r.returncode == 0, f"FAILED: {cmd}"
CG = Path("/content/CountGD"); W = Path("/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/models/countgd"); W.mkdir(parents=True, exist_ok=True)
if not CG.exists():
    sh("git clone https://github.com/niki-amini-naieni/CountGD.git /content/CountGD")
sh("git rev-parse HEAD > /content/countgd_commit.txt", cwd=CG); print("CountGD commit:", open("/content/countgd_commit.txt").read().strip())
# requirements without torch/torchvision (keep Colab's CUDA build)
req = [l for l in (CG / "requirements.txt").read_text().splitlines() if l.strip() and not re.match(r"^\s*(torch|torchvision|torchaudio)\b", l)]
(CG / "req_no_torch.txt").write_text("\n".join(req)); sh(f"{sys.executable} -m pip install -q -r req_no_torch.txt", cwd=CG)
sh(f"{sys.executable} -m pip install -q git+https://github.com/facebookresearch/segment-anything.git gdown")
# GroundingDINO deformable-attention ops (README step 4)
sh(f"{sys.executable} setup.py build install", cwd=CG / "models/GroundingDINO/ops")
sh(f"{sys.executable} test.py", cwd=CG / "models/GroundingDINO/ops")
# checkpoints (README step 5) — stored on Drive once
CK = CG / "checkpoints"; CK.mkdir(exist_ok=True)
if not (W / "bert-base-uncased").exists():
    sh(f"{sys.executable} download_bert.py", cwd=CG); shutil.copytree(CK / "bert-base-uncased", W / "bert-base-uncased")
if not (W / "groundingdino_swinb_cogcoor.pth").exists():
    sh(f"wget -q -P {W} https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth")
sam_drive = Path("/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/models/lvlm-count/sam_vit_h_4b8939.pth")   # already on Drive (P1)
if not (W / "checkpoint_fsc147_best.pth").exists():
    readme = (CG / "README.md").read_text()
    ids = re.findall(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?id=)([\w-]{20,})", readme)
    print("Google Drive file ids found in the README:", ids)
    assert ids, "No Drive link found in the README: open the README, download checkpoint_fsc147_best.pth by hand into models/countgd/ on Drive"
    sh(f"{sys.executable} -m gdown {ids[0]} -O {W / 'checkpoint_fsc147_best.pth'}")
for f in ("groundingdino_swinb_cogcoor.pth", "checkpoint_fsc147_best.pth"):
    if not (CK / f).exists(): shutil.copy(W / f, CK / f)
if not (CK / "bert-base-uncased").exists(): shutil.copytree(W / "bert-base-uncased", CK / "bert-base-uncased")
if not (CK / "sam_vit_h_4b8939.pth").exists(): shutil.copy(sam_drive, CK / "sam_vit_h_4b8939.pth")
print("sizes (GB):", {p.name: round(p.stat().st_size / 2**30, 2) for p in CK.glob("*.pth")})
# smoke test on one of OUR dev photos (their single-image script; text only)
import json
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser"); import viserkit as K
it = next(i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev")
sh(f'MPLBACKEND=Agg {sys.executable} single_image_inference.py --image_path "{it["image"]}" --text "{it["class"]}" '
   f'--output_image_name /content/cg_test.png --pretrain_model_path checkpoints/checkpoint_fsc147_best.pth '
   f'--options text_encoder_type=checkpoints/bert-base-uncased', cwd=CG)
print(f"PASS CG0 — expected count for that photo: {it['answer']} (compare with 'Count:' above)")


# =============================================================
# CG1 — COUNTGD, TEXT ONLY, ON THE 120 DEV COUNTING PHOTOS  [GPU, same runtime as CG0]   Resumable.  Dev only.
# Input = the photo + the class name (the same information our method gets). NO exemplar boxes.
# Settings = the official single_image_inference.py defaults (config, confidence_thresh 0.23); the model is loaded ONCE.
# Writes: results/cg1_countgd_dev/records.jsonl
# =============================================================
import os, sys, json, time, statistics, importlib
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import torch
from PIL import Image
CG = Path("/content/CountGD"); os.chdir(CG); sys.path.insert(0, str(CG))
sys.path.insert(0, "/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser"); import viserkit as K; importlib.reload(K)
import single_image_inference as SII                       # their script, imported (its main block does not run on import)
args = SII.get_args_parser().parse_args(["--image_path", "x", "--output_image_name", "x", "--text", "x",
                                          "--pretrain_model_path", "checkpoints/checkpoint_fsc147_best.pth",
                                          "--options", "text_encoder_type=checkpoints/bert-base-uncased"])
built = SII.build_model_and_transforms(args)              # their function: model (+ transform)
print("build_model_and_transforms returned:", type(built), (len(built) if isinstance(built, tuple) else ""))
model, transform = built if isinstance(built, tuple) else (built, None)
assert transform is not None, "Their function returned no transform: send me this line (CG1 needs a small fix)"

@torch.no_grad()
def countgd_count(img, text, thr=args.confidence_thresh):  # same steps as their script: text-only, empty exemplars, sigmoid, max logit > thr
    x, tgt = transform(img, {"exemplars": torch.tensor([])})
    out = model(x.unsqueeze(0).to(args.device), [tgt["exemplars"].to(args.device)], [torch.tensor([0]).to(args.device)],
                captions=[text + " ."])
    logits = out["pred_logits"].sigmoid()[0]
    return int((logits.max(dim=-1).values > thr).sum().item())

items = [i for i in json.load(open(K.DATA / "manifest.json"))["items"] if i["dataset"] == "fsc147_count" and i["split"] == "dev"]
OUT = K.RESULTS / "cg1_countgd_dev"; OUT.mkdir(parents=True, exist_ok=True); F = OUT / "records.jsonl"
done = {d["id"]: d for d in map(json.loads, F.read_text().splitlines())} if F.exists() else {}
for n, it in enumerate(items, 1):
    if it["id"] in done: continue
    ts = time.time()
    try: c, err = countgd_count(Image.open(it["image"]).convert("RGB"), it["class"]), None
    except Exception as e: c, err = None, repr(e)[:200]
    rec = {"id": it["id"], "gt": it["answer"], "class": it["class"], "count": c, "sec": round(time.time() - ts, 2), "error": err}
    with open(F, "a") as f: f.write(json.dumps(rec) + "\n")
    done[it["id"]] = rec
    if n % 20 == 0: print(f"  [{n}/{len(items)}]")
ids = [i["id"] for i in items]; errs = sum(done[i]["error"] is not None for i in ids)
e = [(done[i]["count"] or 0) - done[i]["gt"] for i in ids]
print(f"\n=== COUNTGD (trained on FSC-147 train), text only, 120 dev photos | settings: {args.config}, thr {args.confidence_thresh} ===")
print(f"  exact {100 * sum(x == 0 for x in e) / len(e):5.1f}% | ±1 {100 * sum(abs(x) <= 1 for x in e) / len(e):5.1f}% | "
      f"MAE {statistics.mean(map(abs, e)):5.2f} | bias {statistics.mean(e):+5.2f} | errors {errs} | {statistics.mean(done[i]['sec'] for i in ids):.1f} s/photo")
print("  (training-free, same photos: ours 3B 21.7% | Mix C 3B 26.7% | ours 7B 30.0% exact; MAE 2.23 / 1.98 / 2.02)")
