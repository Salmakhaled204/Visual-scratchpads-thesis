# Runbook: strengthening experiments (dev data only)

Thesis: *Visual Scratchpads for Multimodal Reasoning*, by Salma Khaled. The notebook is VISER.ipynb (Colab). The cells to add are in `X_cells_stronger_thesis.py` (X1–X8).

## Hard rules (never break these)
1. **Never touch the locked test.** Do not open, load or score `final_test` / `final_test_manifest.json`, or anything with `split == "test"`. The final test runs once, later, only with Salma's written approval.
2. **Do not change methods, prompts, settings or scoring** in existing cells or in X1–X8. If something looks wrong, stop and report it. Crashes are the only exception (see rule 3).
3. **Fixing crashes is allowed** (paths, imports, memory) as long as the experiment stays the same. Write every fix in a comment that starts with `# FIX (agent):`, and tell Salma.
4. **Never re-run a finished experiment, and never delete results.** All cells are resumable, so a restart continues where it stopped.
5. **Never start an A100 without asking.** Use L4 for Qwen and T4 for X4. Use CPU for everything else.
6. **Runtime switches:** if you can't switch the runtime yourself, STOP and post a line in exactly this form:
   `>>> SALMA: switch runtime to <CPU | T4 | L4>, then reply "done" <<<`
   Then wait.
7. **The first cell after every new runtime is N0** (it mounts Drive).
8. **After each cell, paste its full printed output** into `RESULTS_LOG.md`, with the date and the runtime used.

## Order
| # | Runtime | Cells (in this order) | Time | Notes |
|---|---|---|---|---|
| 1 | CPU | N0 → X1 → X2 | 3 min | |
| 2 | CPU | N0 → K2 → X8 | 1 min | 7B spatial ablation |
| 3 | CPU | N0 → K2-3B → X8 | 1 min | 3B spatial ablation |
| 4 | **L4** | N0 → X3 (SIZE="3B") | 15 min | |
| 5 | **L4** (new runtime) | N0 → X3 (SIZE="7B") | 25 min | |
| 6 | **L4** (new runtime) | N0 → X6 (SIZE="3B") | 40 min | |
| 7 | **L4** (new runtime) | N0 → X6 (SIZE="7B") | 60 min | |
| 8 | **T4** | N0 → X4 | 10 min | |
| 9 | **L4** | N0 → X5 (SIZE="3B") | 30–40 min | Phase A (SAM) runs once |
| 10 | **L4** (new runtime) | N0 → X5 (SIZE="7B") | 20 min | |
| 11 | **L4 / A100 (ask)** | N0 → P1 (SIZE="7B", LIMIT=None) | about 1.5 h | Then run X1 again on CPU |
| 12 | CPU | N0 → X7 | 1 min | Only after the friend's labels are pasted into FRIEND |

"New runtime" means one model per runtime: disconnect, then start a fresh runtime of the same type.

## Stop and tell Salma if
- Any cell fails twice with the same error.
- A result looks impossible: 0% or 100%, every answer unreadable, or a count far from the numbers in `RESULTS_LOG.md`.
- A cell would need a change to a prompt, a threshold or the scoring.
- Colab says the compute units are low.
