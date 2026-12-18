# Prompt for Claude Code: organise the repo WITHOUT losing any work

Hi Claude. I want my repo organised, but **no work may be lost, changed or dropped**. Please follow these rules exactly.

## The golden rules
1. **`VISER.ipynb` stays exactly as it is.** Don't edit, reorder, delete, clear outputs from, or re-save it. It's the notebook I actually run, and it stays the master copy.
2. **The organised notebooks are COPIES.** Every one of the 102 cells (index 0 to 101) must appear in **exactly one** organised notebook. Copy cell code **word for word**: no "cleaning up", no merging cells, no fixing typos, no removing duplicates, no removing failed or old attempts.
3. **Keep the outputs.** Copy each cell's saved outputs too, because they are the evidence of what ran.
4. **Keep the order.** Inside each organised notebook, cells stay in their original order. Above each copied cell, add a small markdown line: `Original cell #<index> in VISER.ipynb`.
5. **Duplicates and failed attempts stay.** Some cells appear twice (for example two X3, two X6, two X5, two X8, two M1, two H2q, three F2-CHECK). Each copy is kept, because they hold different runs or outputs. The same goes for P1 (#65 for the 3B and #99 for the 7B, which failed) and the helper cells #92 and #93.
6. **If you're unsure where a cell belongs, put it in `99_helpers_and_misc.ipynb`.** Never drop it.

## Where each cell goes (by index in VISER.ipynb)
| Organised notebook | Original cells |
|---|---|
| `notebooks/00_setup.ipynb` | 0 (N0), 1 (GPU check), 10 (K0: writes viserkit.py) |
| `notebooks/01_data_and_splits.ipynb` | 2 (S1), 3 (S2), 5 (R0), 22 (D1: locked test), 23 (D1b: V* lock) |
| `notebooks/02_viser_reproduction_and_baselines.ipynb` | 4 (S3), 6 (R1), 7 (R2a), 8 (R2b), 9 (R2c) |
| `notebooks/03_counting.ipynb` | 11, 12, 13, 14, 15, 16, 17 (C1–C3e), 54, 55, 56, 57, 58, 59, 60, 61, 62, 63 (M1–M7) |
| `notebooks/04_spatial.ipynb` | 18, 19, 20, 21 (C4–C5a), 24–53 (D2 … K4-3B, including H facing, J1, K1, K2, L0, K3, K1-3B, K2-3B) |
| `notebooks/05_lvlm_count.ipynb` | 64, 65, 66, 67, 68, 69, 70 (P0–P3-B), 79 (P3-S), 99 (P1 for the 7B) |
| `notebooks/06_figures.ipynb` | 71–78 (F1, F0, F2-CHECK ×3, F2, F3, F4), 80 (GRID_PICK), 81 (F5) |
| `notebooks/07_extra_experiments.ipynb` | 82–91 (X1, X1b, X2, X8 ×2, X3 ×2, X3b, X6 ×2), 94–98 (X4, X5 ×2, X5b-3B, X5b-7B), 100 (X9), 101 (X10) |
| `notebooks/99_helpers_and_misc.ipynb` | 92 (FREE GPU + CHECK), 93 (nvidia-smi) |

Note: cell #32 ("F1 — DEPTH FIX") is a **spatial** cell and goes to 04_spatial. Cell #71 ("F1 — THESIS FIGURES") goes to 06_figures. They share a name, but they are different cells.

If the notebook has changed since this list was made (for example, new cells added), **stop and show me the new cells** before placing them.

## Other files to keep (copy, don't move or change)
- `viserkit.py` (from Drive, if reachable; otherwise tell me)
- Put these under `docs/`: `RESULTS_LOG.md`, `RUNBOOK.md`, `PROMPT_for_Claude_Code.md`, `X_cells_stronger_thesis.py`, and also `THESIS_CHANGELOG.md` and `IDEAS_BACKLOG.md` if they're in the folder
- Do not delete or rename anything that's already in the repo

## Proof that nothing was lost (required before any commit)
Write and run a small check script, `tools/check_split.py`, that:
1. Reads `VISER.ipynb` and every notebook in `notebooks/`.
2. For each original cell, makes a fingerprint (a hash of its source + its outputs).
3. Checks that **every one of the 102 fingerprints appears exactly once** across the organised notebooks: none missing, none copied twice.
4. Prints: `original cells: 102 | found: 102 | missing: 0 | extra: 0`, plus a list of anything missing or extra.

**Show me this output.** If anything is missing or extra, fix it and run the check again. Don't commit until it says `missing: 0 | extra: 0`.

## README and .gitignore
- `README.md`: the project in 2–3 sentences, the table above (which notebook has which cells and what they do), and "VISER.ipynb is the master notebook that was actually run; notebooks/ are organised copies." No results.
- `.gitignore`: exclude model weights, dataset images, the `results/` folder, `.env`, and any key or token files.
- Before committing, search all files for passwords, API keys or tokens (e.g. `hf_`, `sk-`, `token`, `api_key`). If you find any, **tell me** and don't commit them.

## Before pushing
1. Show me the full file list and the check-script output.
2. **Wait for my "OK".**
3. Commit with the message: `Organised copies of VISER.ipynb (no code changes)`.
4. Push to the **private** GitHub repo.
