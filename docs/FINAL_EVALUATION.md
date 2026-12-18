# FINAL EVALUATION PLAN (frozen before the locked test)

**Thesis:** *Visual Scratchpads for Multimodal Reasoning*, by Salma Khaled (GIU), supervised by Dr. Maggie Shammaa
**Written:** 14 Dec 2026, updated 18 Dec 2026 (counting method X11, CountGD baseline, counting CoT and LVLM-Count dropped), before the locked test was opened.
**Rule:** this plan is committed to GitHub and tagged `frozen-before-test` **before** any test question is run. Nothing in it changes after the test starts.

---

## 1. The locked test sets (created 30 Nov 2026, never opened since)
| Part | Questions | File | Fingerprint (sha256 of sorted ids) |
|---|---|---|---|
| Counting (FSC-147, ≤20 objects) | 725 | `data/final_test_manifest.json` | main lock: `06aa8a9b88f904280f7c89554d422704a2bf5eee4f7a3425222e30d422cd6da2` (counting + spatial = 1,399) |
| Spatial (Spatial-MM, two objects) | 674 (514 camera / 160 other's perspective) | same file | same main lock |
| V* Bench | 115 | same file (added by D1b) | V* lock: `ff7e1e5f654a21644e1a7000bae3ceea16feb6bd44379c4dbbb1b52b641ea1ed` |
| **Counting, extended (locked 18 Dec 2026 by D2)** | **1,000** (FSC-147 train, ≤20 objects, seed 2028) | `data/final_test_ext_manifest.json` | extended lock: `5814433c9229471478f52d16c42ebf59a5da04fd6d2e06ed0855bee4b5b98b0b` |
| **Total** | **2,514** (1,725 counting + 674 spatial + 115 V*) | | |

Before running, each test cell recomputes all three fingerprints and **stops if any one differs**.

Spatial-MM has no unused two-object questions left (D1 used all 854 usable ones: 300 dev, 554 test, plus 120 earlier), so the spatial test stays at 674.

**Results are reported for three counting sets:** the original 725 (FSC-147 val + test), the extended 1,000 (FSC-147 train) and all 1,725 together. **CountGD is reported on the original 725 only**, because it was trained on FSC-147 train.

## 2. Models and settings (same as on dev)
- Qwen2.5-VL-3B-Instruct and Qwen2.5-VL-7B-Instruct (7B revision `cc594898`; the 3B revision is recorded at run time), bf16, greedy decoding (except the sampled baseline), the same image size limits as dev (`K.load_model`).
- GPU: **NVIDIA L4 for everything**, one model per server.
- At the start of each run, the cell records: Python, PyTorch and transformers versions, the GPU name, and the date.

## 3. What runs on the test (decided 14 Dec 2026)
Frozen code = the cells of `VISER.ipynb` at tag `frozen-before-test`, reused **unchanged** (same prompts, parsers and settings).

### Counting (725 photos)
**Frozen counting method (both models, decided 18 Dec 2026 from X11):** the model's dots + one self-check + merge (ρ = 0.5)
**+ Grounding DINO boxes above 0.35 (after NMS 0.5) that contain none of the model's dots** (objects the model missed), then the same combiner:
the larger of (this count, the direct answer), unless it is more than 2 × the direct answer (cap κ = 2). The same threshold (0.35, already frozen in X4) for both models.
Dev: 3B 35.8% exact (honest half/half estimate 31.7%), 7B 32.5% (honest 31.7%). Grounding DINO is a general detector, not trained on FSC-147.

| Method | 3B | 7B | Frozen code |
|---|---|---|---|
| Direct answer | ✅ | ✅ | M4 (S3 "direct" prompt) |
| VISER (lines + scanning sentence), direct | ✅ | ✅ | M4 (S2 overlay + S3 "viser_direct") |
| **OURS: dots + self-check + merge + finder fill (0.35) + larger-of + cap 2** | ✅ | ✅ | M4 dots + X4 boxes, X11 rule |
| 5 sampled answers (T = 0.7, top-p 0.9, fixed seeds) | ✅ | ✅ | X3 |
| Grounding DINO only (threshold **0.35**, NMS 0.5) | (no Qwen, run once) | | X4 |
| **CountGD, text only (trained on FSC-147 train; reference for a trained specialist)** | (no Qwen, run once) | | CG1 |

**Computed afterwards from saved answers (no extra GPU):**
- Direct + best dev shift: **+2 for the 3B, +0 for the 7B** (+0 = the direct answer itself)
- Vote, median and **largest of 3 / of 5** sampled answers
- **OURS without the finder fill** (the earlier version), as a comparison row
- **The picker (frozen):** counting → **OURS (with finder fill)** for both models, spatial → **OURS**
- Ablation rows: first dots only / + self-check / + merge / + finder fill / + larger-of / + cap

**Not on the test (decided 14 and 18 Dec, reported as dev results only):**
- Counting chain-of-thought and VISER + CoT: they lowered accuracy on dev; dropped to save about 4.5 GPU hours
- Set-of-Mark-inspired baseline, original and clean (X5/X5b): it clearly lost on dev (2.5–8.3%) and costs about 12.5 s per photo
- LVLM-Count (both models) and Mix C: dev only (3B 23.3% / Mix C 26.7%, 7B 25.8%); dropped on 18 Dec because of their cost (about 30–40 s per photo, about 6 GPU hours) and because OURS no longer uses them
- "Fast first" picker (X9) and "ours + quick tries" (X10): neither beat the current method in the honest half/half check

**Note on CountGD:** our counting photos come from FSC-147 **val and test**, never from train (notebook cells #3 and #22). CountGD may have used the val split for model selection. This is reported as a limitation.

### Spatial (674 questions)
| Method | 3B | 7B | Frozen code |
|---|---|---|---|
| Direct answer | ✅ | ✅ | K1 / S3 |
| CoT | ✅ | ✅ | X6 prompt |
| VISER | ✅ | ✅ | K1 / S3 |
| **OURS: boxes + nine-zone grid + debiased "which is closer?" (colour swap × mirror) + facing table** | ✅ | ✅ | K1 (collect) + K2 (decide); the **same rules for both models** (version B) |

### V* (115 questions)
| Method | 3B | 7B |
|---|---|---|
| Direct answer | ✅ | ✅ |
| VISER | ✅ | ✅ |
| CoT | ✅ | ✅ |

There is no scratchpad method for V*. It shows where the method does not apply.

## 4. What gets reported
- **Counting:** exact accuracy, ±1 accuracy, MAE and bias; results by true count (≤10, 11–15, 16–20)
- **Spatial and V\*:** accuracy, overall and by question type (camera / other's perspective) and answer kind
- **Uncertainty:** 95% Wilson intervals
- **Paired tests:** exact McNemar, OURS against each of direct, VISER, CoT (spatial), the best shift, largest of 3, Grounding DINO only, CountGD and OURS without the finder fill
- **Cost:** seconds per question, model calls, generated tokens and peak GPU memory, per method
- **Failures:** a question that crashes, or gets no readable answer, is **counted as wrong** and listed. It is never dropped.

## 5. How it runs (4 cells)
| Cell | Runtime | Content |
|---|---|---|
| TEST-3B | L4 | All 3B jobs, most important first: counting (direct + VISER + dots) → spatial collect → spatial CoT → 5 samples → V* |
| TEST-7B | L4 (new server) | The same for the 7B |
| TEST-TOOLS | L4 | Grounding DINO boxes (also used by OURS) + CountGD |
| TEST-SCORE | CPU | Scores everything, makes every table, and runs all statistics |

- Each cell first checks the fingerprints, then runs a **3-question smoke test**, then the full run.
- Answers are saved after **every question**. A disconnected run is restarted with the same cell and continues where it stopped.
- Results go to `results/final_test/<size>/<job>.jsonl` (new folders; nothing from dev is touched).

## 6. Rules during and after the test
1. Run each job **once**. No re-runs because of the numbers.
2. **No changes** to prompts, settings or code after the tag. A crash fix (path, memory, import) is allowed only if it does not change any answer logic. It is logged with `# FIX (test):` and mentioned in the thesis.
3. **Every result is reported**, including ones that are worse than on dev or that go against our method.
4. Dev numbers and test numbers are reported side by side, clearly labelled.

## 7. Before starting (checklist)
- [ ] This file + `VISER.ipynb` + `docs/` committed and pushed
- [ ] Git tag `frozen-before-test` created and pushed
- [ ] Test cells written, checked on 3 **dev** questions (never test questions) for crashes
- [ ] Enough compute units for about 24 L4 hours (original sets about 14 h, plus about 10 h for the 1,000 extra counting photos; measured from dev timings), all on the same GPU type
