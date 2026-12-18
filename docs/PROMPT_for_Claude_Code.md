# Instructions for Claude Code: thesis experiments

Hi Claude. You'll help me run the last practice (dev) experiments for my bachelor thesis. I'll be studying, so you do the running and I check in. Please read all of this before you do anything.

## 1. Who I am and what the thesis is
- I'm Salma Khaled, a final-year CS (Data Science) student at GIU. My supervisor is Dr. Maggie Shammaa.
- The title is **"Visual Scratchpads for Multimodal Reasoning"**.
- **The idea, simply:** small open vision-language models (Qwen2.5-VL **3B** and **7B**) are bad at **counting** and at **spatial questions** (left/right, above/below, closer/farther, another person's point of view). Instead of training them, we let the model **mark the picture** (dots or boxes), and **plain code does the math**. I call this "point, then compute". No training is involved.
- It builds on **VISER** (NeurIPS 2025), which draws lines or grids on the image.
- **The counting method (frozen):**
  1. The model puts a dot on each object (`P_FIRST`).
  2. One self-check round adds missed objects (`P_CHECK`). New dots within 2% of the longer image side of an existing dot are dropped.
  3. Dots that sit very close together are merged (`merge_close_pairs`, ratio 0.5 × the median nearest-neighbour distance, only when there are 4 or more dots).
  4. Safety rule: with fewer than 2 dots, use the model's own direct answer.
  5. Combiner: take the LARGER of (dot count, direct answer), unless dots > 2 × direct (cap κ = 2). Then keep the direct answer.
- **The spatial method (frozen):** the model draws boxes, and code decides with a nine-zone grid around the reference object. "Which is closer?" uses red/blue boxes, a number swap and a mirror image, with the probabilities averaged. For another person's point of view, a facing classifier (camera / away / left / right) feeds a direction table. The rules are in cells **K2** (7B) and **K2-3B**.
- **Comparisons so far:** direct answer, direct answer + 2, chain-of-thought (CoT), VISER, VISER + CoT, and **LVLM-Count** (rebuilt with Qwen, cell P1), plus "Mix C" (LVLM-Count, switching to our method when a piece answers 10, 15 or 20).
- **Data:**
  - Counting: 120 dev photos (FSC-147, 20 objects or fewer).
  - Spatial: 300 extra dev questions (`extra_dev_manifest.json`).
  - 80 "viewer" crops, of which I labelled 71.
  - **Locked test:** 1,514 questions (725 counting + 674 spatial + 115 V\*), locked on 30 Nov 2026 with fingerprints `06aa8a9b…` and `ff7e1e5f…`.

## 2. Where things are
- **Notebook:** `VISER.ipynb`, run on **Google Colab** through the VS Code Colab extension. Results live on Google Drive under `/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/`.
- **Shared helpers:** `viserkit.py` on Drive, imported as `K`, written by cell **K0**.
  - `K.load_model(size)`
  - `K.ask(img, text, system=None, max_new=16)` returns `(text, meta)`
  - `K.parse_num` and `K.parse_choice`
  - Paths: `K.DATA`, `K.RESULTS`, `K.ROOT`
  - `K.wilson`, `K.mcnemar`
- **Every new runtime starts with cell N0** (it mounts Drive).
- **Saved results the new cells read:**
  - `s3_baselines_3b/predictions.jsonl`: 3B direct, CoT and VISER answers.
  - `c3d_selfcheck_3b/rounds.jsonl`: 3B dots (`rounds` = [first dots, self-check dots]).
  - `m4_count_7b/records.jsonl`: 7B dots and the direct answer.
  - `p1_lvlmcount_3b/records.jsonl`: LVLM-Count 3B. The 7B version isn't run yet.
  - `k1_spatial_<size>/records.jsonl` and `k2_spatial_<size>/summary.json`: spatial practice results.
  - `h1_facing_labels/page_1..4.png` and `viewers.json`: the 80 viewer crops.
- **Practice results already known** (use these to spot anything strange):
  - Counting 3B: direct 10.8%, ours 21.7%, ours without self-check 19.2%, direct+2 22.5%, LVLM-Count 23.3%, Mix C 26.7%.
  - Counting 7B: direct 25.0%, ours 30.0%.
  - Spatial 7B: direct 60.3%, VISER 56.0%, ours 72.3%.
  - Spatial 3B: direct 54.0%, VISER 55.3%, ours 66.3% (v3).

## 3. Your first job: read before running
1. Read `VISER.ipynb` from top to bottom. Get to know N0, K0, S3, C3d, M4, P1, K1, K2 and K2-3B. **Don't run anything yet.**
2. Read `RUNBOOK.md` and `X_cells_stronger_thesis.py` (cells X1–X8).
3. Write me a short summary (10 lines at most) of what you understood. List anything in X1–X8 that doesn't match the notebook (a wrong file name, a wrong field name, and so on). **Then wait for my "go".**

## 4. Rules (always)
1. **NEVER open, load or score the locked test.** That means `final_test*` files and anything with `split == "test"`. It runs once, at the very end, only when I approve.
2. **Do NOT change any method, prompt, threshold, setting or scoring**, whether in old cells or in X1–X8. If you think one is wrong, stop and tell me why.
3. **You MAY fix crashes** (paths, imports, typos, memory) as long as the experiment stays the same. Mark every fix with `# FIX (Claude Code): <what and why>`, and tell me.
4. **Never re-run a finished experiment and never delete results.** All X cells resume where they stopped.
5. **Never start an A100 without asking me.** Use L4 for Qwen, T4 for X4 and CPU for everything else.
6. **Runtime switch:** if you can't switch it yourself, stop and write exactly:
   `>>> SALMA: switch runtime to <CPU | T4 | L4>, then reply "done" <<<`
7. **Edit nothing above the new cells**, except to add the X cells at the end.
8. If a cell fails twice with the same error, stop and show me the error.

## 5. The work: ONE cell at a time
For **each** step below, do this:
- **(a)** Add that one cell (copied from `X_cells_stronger_thesis.py`) to the **end** of the notebook, with its header comment.
- **(b)** Tell me the runtime it needs. Switch it, or ask me to.
- **(c)** Run N0, then the cell (plus K2 or K2-3B first, where the step says so).
- **(d)** Paste the **full output** into `RESULTS_LOG.md`, with the date, runtime and step number.
- **(e)** Write me 3–5 plain sentences:
  - Did it work?
  - What do the numbers say?
  - Is anything strange compared with the known results above?
- **(f)** **Wait for my "ok"** before the next step. I want to check each result in case we need to debug.

| Step | Cell | Runtime | What it tests |
|---|---|---|---|
| 1 | X1 | CPU | Where "+2" breaks, with photos grouped by true count. Also prints the smallest and largest count. |
| 2 | X2 | CPU | Counting ablation (adding one piece at a time) and sensitivity (merge ratio × cap, self-check on/off). |
| 3 | K2, then X8 | CPU | 7B spatial ablation and sensitivity. X8 must run in the SAME runtime right after K2. |
| 4 | K2-3B, then X8 | CPU | The same for the 3B. Use a fresh CPU runtime, or re-run N0 first. |
| 5 | X3 with SIZE="3B" | L4 | Same-effort baseline: ask 5 times, then vote or take the middle answer. |
| 6 | X3 with SIZE="7B" | L4, new runtime | The same for the 7B. |
| 7 | X6 with SIZE="3B" | L4, new runtime | Thinking in words (CoT) on the 300 spatial questions. Needs `k2_spatial_3b/summary.json` from step 4. |
| 8 | X6 with SIZE="7B" | L4, new runtime | The same for the 7B. |
| 9 | X4 | T4 | Object finder alone (GroundingDINO). The threshold is chosen on dev, then frozen. |
| 10 | X5 with SIZE="3B" | L4 | Set-of-Mark-inspired baseline. Phase A (SAM marks) runs only once. |
| 11 | X5 with SIZE="7B" | L4, new runtime | The same for the 7B. Phase A is skipped. |
| 12 | P1 with SIZE="7B", LIMIT=None | **Ask me first** (L4 or A100) | LVLM-Count on the 7B, about 1.5 h. Afterwards, re-run X1 on CPU. |
| 13 | X7 | CPU | Only after I paste my friend's labels into FRIEND. Agreement and Cohen's kappa. |

"New runtime" means one model per runtime. A second model in the same runtime can run out of memory.

## 6. When everything is done
- Make a short table in `RESULTS_LOG.md` with every method, for both models: exact %, ±1 %, MAE, bias, and time per question.
- **Don't split the notebook into files yet.** We do that after the final test.
- **Don't** start the final test.

Thank you!
