# viserkit.py — shared helpers for the VISER-based experiments (written by cell K0, version 1)
import re, math, shutil
from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/content/drive/MyDrive/Visual_Scratchpads_ZoomEye")
VR = ROOT / "viser"; DATA = VR / "data"; RESULTS = VR / "results"
MIN_PIX, MAX_PIX = 256 * 28 * 28, 1280 * 28 * 28            # same as S3 / R1
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# VISER sentences copied verbatim from the paper (+ our vertical variant)
SCAN_H = "Scan the image sequentially based on horizontal lines exist in the image."
SCAN_V = "Scan the image sequentially based on vertical lines exist in the image."
GRID = "The grid lines are added to help you compare the objects better."
SYS_SPATIAL = ("You are a helpful assistant. Just provide the complete text of appropriate choice "
               "without any additional text.")
COUNT_TAIL = "Answer with a single number only."

M = {"model": None, "processor": None, "name": None}

def load_model(size="3B"):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    name = f"Qwen2.5-VL-{size}-Instruct"
    if M["name"] == name:
        return M["model"], M["processor"]
    assert M["name"] is None, "Another model is loaded: Runtime -> Restart session first"
    src = ROOT / "models" / name
    local = Path("/content/models") / name
    assert (src / "config.json").exists(), f"model not on Drive: {src}"
    if not (local / "config.json").exists():
        print(f"Copying {name} to local disk ...")
        shutil.copytree(src, local, dirs_exist_ok=True)
    model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(local), torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map="cuda", output_loading_info=True)
    bad = {k: [x for x in v if "lm_head" not in x] for k, v in info.items()
           if k in ("missing_keys", "unexpected_keys", "mismatched_keys") and v}
    bad = {k: v for k, v in bad.items() if v}
    assert not bad, f"weights did not load cleanly: {bad}"
    model.eval()
    proc = AutoProcessor.from_pretrained(str(local), min_pixels=MIN_PIX, max_pixels=MAX_PIX)
    M.update(model=model, processor=proc, name=name)
    return model, proc

@torch.inference_mode()
def ask(img, text, system=None, max_new=16):
    model, proc = M["model"], M["processor"]
    msgs = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else [])
    msgs += [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[prompt], images=[img], return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False,
                         temperature=None, top_p=None, top_k=None)
    gen = out[0, inp.input_ids.shape[1]:]
    _, gh, gw = inp["image_grid_thw"][0].tolist()
    meta = {"gen_tokens": int(gen.shape[0]), "input_tokens": int(inp.input_ids.shape[1]),
            "resized_wh": [int(gw * 14), int(gh * 14)], "hit_limit": int(gen.shape[0]) >= max_new}
    return proc.decode(gen, skip_special_tokens=True).strip(), meta

WORDS = {w: i for i, w in enumerate(("zero one two three four five six seven eight nine ten eleven "
         "twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty").split())}

def parse_num(s):
    m = re.findall(r"answer\s*[:：]\s*\**\s*(\d+|[a-zA-Z]+)", s, re.I)
    c = m[-1] if m else None
    if c is None:
        nums = re.findall(r"\b(\d+)\b", s)
        c = nums[-1] if nums else next((w for w in reversed(re.findall(r"[a-z]+", s.lower()))
                                        if w in WORDS), None)
    if c is None:
        return None
    return int(c) if c.isdigit() else WORDS.get(c.lower())

def parse_choice(s, opts):
    L = [o["letter"] for o in opts]
    m = re.findall(r"answer\s*[:：]\s*\**\s*\(?([A-H])\b", s, re.I)
    if m and m[-1].upper() in L:
        return m[-1].upper()
    m = re.match(r"^\s*\(?([A-H])\s*[\.\):]", s)
    if m and m.group(1) in L:
        return m.group(1)
    if s.strip().strip(".") in L:
        return s.strip().strip(".")
    low = s.lower().strip()
    for o in opts:
        if low.strip(" .") == o["text"].lower():
            return o["letter"]
    hits = [(low.rfind(o["text"].lower()) + len(o["text"]), len(o["text"]), o["letter"])
            for o in opts if o["text"].lower() in low]
    return max(hits)[2] if hits else None

def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - h), 1), round(100 * (c + h), 1))

def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(b, c) + 1)) / 2 ** n)

def _font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()

def fixed_positions(L, n=3):
    return [round(L * (i + 1) / (n + 1)) for i in range(n)]

def draw_lines(img, positions, orient="h", color=(255, 0, 0)):
    """Lines + numbered strips. orient 'h' = horizontal lines (rows), 'v' = vertical lines (columns)."""
    img = img.convert("RGB").copy(); W, H = img.size
    t = max(1, round(H / 384)); d = ImageDraw.Draw(img); font = _font(max(10, H // 22))
    for p in positions:
        if orient == "h":
            d.rectangle([0, p - t // 2, W, p - t // 2 + t - 1], fill=color)
        else:
            d.rectangle([p - t // 2, 0, p - t // 2 + t - 1, H], fill=color)
    for i, s0 in enumerate([0] + list(positions)):
        lab = str(i + 1); bx = d.textbbox((0, 0), lab, font=font)
        tw, th = bx[2] - bx[0], bx[3] - bx[1]; pad = max(2, th // 4)
        x, y = (pad, s0 + pad + t) if orient == "h" else (s0 + pad + t, pad)
        d.rectangle([x - pad // 2, y - pad // 2, x + tw + pad, y + th + pad * 2], fill=(255, 255, 255))
        d.text((x, y - bx[1] + pad // 2), lab, fill=color, font=font)
    return img

def draw_viser(img):
    """VISER default: 3 equidistant horizontal lines (identical to S2)."""
    return draw_lines(img, fixed_positions(img.size[1]), "h")

BOX_RE = re.compile(r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,'
                    r'\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')

def ground(img, name, max_new=1536):
    """Ask the model to locate every <name>; returns boxes in ORIGINAL image pixels (x1,y1,x2,y2)."""
    text = f"Locate every {name} in the image, and output their bbox coordinates in JSON format."
    out, meta = ask(img, text, max_new=max_new)
    Wr, Hr = meta["resized_wh"]; W, H = img.size
    boxes = []
    for m in BOX_RE.finditer(out):
        x1, y1, x2, y2 = map(float, m.groups())
        b = [max(0.0, min(W, x1 * W / Wr)), max(0.0, min(H, y1 * H / Hr)),
             max(0.0, min(W, x2 * W / Wr)), max(0.0, min(H, y2 * H / Hr))]
        b = [round(v, 1) for v in b]
        if b[2] - b[0] > 1 and b[3] - b[1] > 1 and b not in boxes:
            boxes.append(b)
    return boxes, out, meta

def place_lines(boxes, W, H, orient="h", n=3, window=0.12):
    """Near each default position, slide the line (within +/-window) to where it crosses the fewest boxes."""
    L = H if orient == "h" else W
    spans = [(b[1], b[3]) if orient == "h" else (b[0], b[2]) for b in boxes]
    cost = lambda p: sum(1 for a, c in spans if a < p < c)
    pos = []
    for i in range(n):
        tgt = L * (i + 1) / (n + 1)
        lo = max(1, int(tgt - window * L)); hi = min(L - 1, int(tgt + window * L))
        pos.append(min(range(lo, hi + 1), key=lambda p: (cost(p), abs(p - tgt))))
    pos = sorted(pos)
    return pos, sum(cost(p) for p in pos)

def smart_lines(boxes, W, H, n=3):
    """Pick orientation + positions that cut the fewest detected objects (fallback: VISER default)."""
    if not boxes:
        return "h", fixed_positions(H, n), None
    ph, ch = place_lines(boxes, W, H, "h", n)
    pv, cv = place_lines(boxes, W, H, "v", n)
    return ("h", ph, ch) if ch <= cv else ("v", pv, cv)
