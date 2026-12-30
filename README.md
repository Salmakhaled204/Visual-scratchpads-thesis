# Visual Scratchpads for Multimodal Reasoning

Bachelor thesis code (Salma Khaled, GIU; supervisor Dr. Maggie Shammaa). Small open vision-language models
(Qwen2.5-VL 3B and 7B) are asked to mark the picture (dots or boxes) and plain code does the counting or the spatial
reasoning ("point, then compute"), with no training. The work builds on VISER (NeurIPS 2025) and compares against
direct answers, chain-of-thought, VISER, LVLM-Count and other baselines.

**`VISER.ipynb` is the master notebook that was actually run (on Google Colab); `notebooks/` are organised copies.**
Every master cell appears exactly once in `notebooks/`, copied word for word with its saved outputs and marked
`Original cell #<index> in VISER.ipynb`. Standalone D2 and X11 sources have separate added-file markers.
`python tools/check_split.py` checks the master copies and those source cells without executing notebook code.
It reports code cell counts, missing or repeated markers, and repeated code. Matching code can belong to
different runs. The integrity check compares each copy with its own original, including saved outputs.

## Organised notebooks

| Notebook | Original cells (zero-based index in `VISER.ipynb`) | What they do |
|---|---|---|
| `notebooks/00_setup.ipynb` | 0 (N0), 1 (GPU check) | Mount Google Drive and check the GPU |
| `notebooks/01_data_and_splits.ipynb` | 2 (S1), 3 (S2), 22 (D1), 23 (D1b), 105 (D2) + D2 source | Get the datasets, build the dev/test split and lock the final test and V* questions |
| `notebooks/02_viser_reproduction_and_baselines.ipynb` | 4 (S3), 5 (R0), 6 (R1), 7 (R2a), 8 (R2b), 9 (R2c) | Run dev baselines, download the 7B model and reproduce VISER |
| `notebooks/03_counting.ipynb` | 11–17 (C1–C3e), 54–63 (M1–M7) | Development of the counting method (dots, self-check, merging, combiner, cap) |
| `notebooks/04_spatial.ipynb` | 18–21 (C4–C5a), 24–53 (D2 … K4-3B) | Development of the spatial method (nine-zone grid, depth, facing / another person's view, K1/K2 full runs) |
| `notebooks/05_lvlm_count.ipynb` | 64-70 (P0-P3-B), 79 (P3-S), 99 (P1), 102-103 (P1/P1b) | LVLM-Count rebuilt with Qwen, and the mixes with our method |
| `notebooks/06_figures.ipynb` | 71–78 (F1, F0, F2-CHECK ×3, F2, F3, F4), 80 (GRID_PICK), 81 (F5) | Thesis figures |
| `notebooks/07_extra_experiments.ipynb` | 82–91 (X1, X1b, X2, X8 ×2, X3 ×2, X3b, X6 ×2), 94–98 (X4, X5 ×2, X5b-3B, X5b-7B), 100 (X9), 101 (X10), 104 (X11) + X11 source, 106–107 (CG0/CG1) | Dev ablations, sensitivity, baselines, picker and CountGD |
| `notebooks/99_helpers_and_misc.ipynb` | 10 (K0), 92 (FREE GPU + CHECK), 93 (nvidia-smi) | Write the shared helpers in `viserkit.py`, free GPU memory and check the runtime |

The master now has 108 cells. Cells 102-107 are copied into their topic notebooks with outputs intact. D2 and X11 standalone sources are included beside their master-cell copies; P1b is already represented by cell 103.

## Final evaluation

`FINAL_EVALUATION.ipynb` groups the work by Colab session. Each row gives the cell order for that session.
The CountGD cells here differ from the development cells in notebook 07 and the standalone `CountGD_cells.py`.

| Session | Cell order | Purpose |
|---|---|---|
| 0 | N0 → T0 → T-RUN | Prepare the frozen jobs and runner |
| 1a | N0 → CG0 → CG1 | Set up CountGD and run the dev check |
| 1b | N0 → T0 → T-RUN → T-SMOKE | Check the jobs on dev questions |
| 2 | N0 → T0 → T-RUN → TEST-DETECTOR | Collect detector boxes |
| 3 | N0 → CG0 → T0 → T-RUN → TEST-COUNTGD | Run CountGD on the original 725 photos |
| 4 | N0 → T0 → T-RUN → TEST-3B | Evaluate the 3B model |
| 5 | N0 → T0 → T-RUN → TEST-7B | Evaluate the 7B model |
| 6 | Skipped | The V* questions were locked but not evaluated |
| 7 | N0 → TEST-SCORE → TEST-OUTLIERS | Score saved records and list direct counting answers above 40 on CPU |
| 8 | N0 → R1 | Run the examiner checks on saved records on CPU |

Session 8 uses the full text of `R1_examiner_checks.py` and writes `results/final_test/EXAMINER_CHECKS.txt` when run.
The R1 cell in notebook 02 is a separate VISER reproduction experiment.

## Other files
- `viserkit.py`: the shared helpers, the same text that cell K0 writes to Drive.
- `docs/`: the run log (`RESULTS_LOG.md`), the runbook, the instructions for the experiment runs and the X-cell source file.
- `tools/check_split.py`: run `python tools/check_split.py` from the repo root to check all master cells and the supplementary D2/X11 source cells.

Results, model weights and datasets live on Google Drive and are not part of this repository.
