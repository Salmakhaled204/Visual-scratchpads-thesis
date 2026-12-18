# Prompt for Claude Code: build and run the final test (v2, replaces PROMPT_build_final_test.md and PROMPT_add_countgd.md)

Read `FINAL_EVALUATION.md` (updated 18 Dec 2026) first. It is the frozen plan and wins over anything else.
**Never open, score or print results of any test set until I say "go".** Before that, only the dev checks below may run.

## The three locked sets (check all three fingerprints in every runner; stop if one differs)
| Set | File | Fingerprint |
|---|---|---|
| Counting 725 + spatial 674 | `data/final_test_manifest.json` (items) | `06aa8a9b88f904280f7c89554d422704a2bf5eee4f7a3425222e30d422cd6da2` |
| V* 115 | `data/final_test_manifest.json` (`vstar_test_ids`) | `ff7e1e5f654a21644e1a7000bae3ceea16feb6bd44379c4dbbb1b52b641ea1ed` |
| Counting extended 1,000 | `data/final_test_ext_manifest.json` | `5814433c9229471478f52d16c42ebf59a5da04fd6d2e06ed0855bee4b5b98b0b` |

Use the same fingerprint rule each lock cell used (sha256 of the sorted ids joined by newlines; the main lock also includes `vstar:<id>` entries, so copy D1's exact rule from cell #22).

## Step 1: CountGD (dev only)
Add the cells **CG0** and **CG1** from `CountGD_cells.py` and run **N0 → CG0 → CG1** on an **L4**. If CG0's ops build fails, show me the error and don't guess a fix.

## Step 2: write the job files (cell T0) by COPYING frozen cells
Same method as before: each job = a copy of a frozen cell where only the model size, the question list and the folders change. A check script proves it.
| Job file | Copied from | Runs on |
|---|---|---|
| `count_ours.py` | #60 M4 (direct + VISER + dots + self-check) | counting **725 + 1,000** |
| `spatial_collect_7b.py` / `spatial_collect_3b.py` | #47 K1 / #51 K1-3B | spatial 674 |
| `spatial_decide_7b.py` / `spatial_decide_3b.py` | #48 K2 / #52 K2-3B (CPU) | spatial 674 |
| `spatial_cot.py` | #91 X6 | spatial 674 |
| `count_samples.py` | #87 X3 (sampling part only) | counting 725 + 1,000 |
| `detector.py` | #95 X4 (saves all boxes; no threshold sweep) | counting 725 + 1,000 (OURS needs these boxes) |
| `countgd.py` | CG1 | counting **725 only** (it trained on the other 1,000) |
| `vstar.py` | **not yet**: see step 4 | V* 115 |

**Dropped, don't build:** `count_cot.py` (counting CoT / VISER+CoT), `lvlm_count_3b.py` (LVLM-Count), Set-of-Mark.
**Check the cell numbers against the notebook first.** The notebook has grown, so use each cell's title (M4, K1, K1-3B, K2, K2-3B, X6, X3, X4, CG1), not only its number.

## Step 3: check script + runner cells
- `tools/check_frozen_jobs.py`: per job, list every changed or removed line (old → new). Anything outside the allowed changes (model size, question list, folders, removed dev-only prints or references) → STOP and show me.
- Runners (each job runs in its own fresh namespace; resumable; a crashed question is saved with `"error"` and counted wrong later):
  - **TEST-3B** [L4]: fingerprints → env.json → `count_ours → spatial_collect_3b → spatial_cot → count_samples → vstar`
  - **TEST-7B** [new L4 server]: the same with the 7B jobs
  - **TEST-TOOLS** [L4]: `detector` (725 + 1,000) → `countgd` (725 only)
  - **TEST-SCORE** [CPU]: I will write it. Leave a placeholder cell.

## Step 4: V* (needs a look first)
Find the V* data (`/content/drive/MyDrive/Visual_Scratchpads_ZoomEye/data/vstar_split.json` + the V* Bench images and annotations from the old ZoomEye work). Show me **one DEV row only** (never a test row): the fields for question, options, answer letter and image path. Then stop; I will give the V* prompt.

## Step 5: smoke test (DEV only)
**T-SMOKE:** every job on the **first 3 dev questions** of each type, `FT_OUT = K.RESULTS / "final_test_smoke" / "<size>"`. Run it on an L4 and show me the outputs. It's only a crash check.

## Step 6: wait for "go"
Show me: the check script output, the CountGD dev result, the smoke output and the time estimate.
After my "go": commit + push, tag `frozen-before-test`, push the tag. Then I run TEST-3B, TEST-7B and TEST-TOOLS.

## GPU rules (to save compute units, about 230 left)
1. **Before every step**, tell me in one line which runtime it needs, using exactly:
   `>>> SALMA: connect <CPU | L4> now (needed for: <step>, about <minutes>) <<<`. Then wait for my "done".
2. **The moment a GPU step finishes**, tell me, using exactly:
   `>>> SALMA: GPU work finished, turn the L4 OFF now (Ctrl+Shift+P → Colab: Remove Server) <<<`.
   Do this even if the next step needs a GPU later, unless the next GPU step starts within about 10 minutes.
3. **Never leave a GPU idle.** Building files, writing code, checks and waiting for me need no GPU. Do them with the GPU off.
4. **Group GPU work:** if two GPU steps are back to back (for example CountGD, then the smoke test), say so, and run them in one session.
5. **Before each long run** (TEST-3B, TEST-7B), tell me the estimated hours and units (L4 ≈ 2.5–3 units/hour), and wait for my OK.
6. **Use only L4** (never A100 or T4) unless I say otherwise. After connecting, check the panel shows about 22.5 GB of GPU memory. If it shows 15 GB (a T4), stop and tell me.
