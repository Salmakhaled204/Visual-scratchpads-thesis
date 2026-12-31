# Visual Scratchpads for Multimodal Reasoning

Code and experiment record for the bachelor thesis *Visual Scratchpads for Multimodal Reasoning*
by **Salma Khaled Zaki**, German International University (GIU), supervised by **Dr. Maggie Shammaa**.

## What the thesis does

Small open vision-language models (Qwen2.5-VL 3B and 7B) are weak at counting objects and at spatial
questions (left or right, above or below, closer or farther, and another person's point of view).
The proposed model does not train them. It has the model mark the picture with dots or boxes, and then
plain code does the counting or the spatial reasoning: "point, then compute". The work builds on
VISER (NeurIPS 2025).

- **Counting** (FSC-147): the model points at each object, runs one self-check, close dots are merged,
  Grounding DINO boxes with no dot inside are added, and the result is combined with the model's own answer.
- **Spatial** (Spatial-MM, two-object questions): the model draws boxes; code answers with a nine-zone grid,
  a "which is closer?" question asked with swapped colours and a mirrored photo, and a facing table for
  another person's point of view.

## Main results on the locked test set

Exact-match accuracy (%). Counting: 1,725 photos. Spatial: 674 questions.

| | Model alone 3B | Proposed 3B | Model alone 7B | Proposed 7B |
|---|---|---|---|---|
| Counting | 11.3 | **32.4** | 29.0 | **34.4** |
| Spatial | 58.6 | **69.0** | 62.2 | **73.9** |
| Spatial, another person's view | 31.9 | **56.2** | 31.9 | **65.0** |

For comparison: VISER counts 12.2 (3B) and 24.5 (7B); thinking in words (CoT) on spatial gives 56.5 (3B)
and 64.7 (7B). CountGD, a counter trained on FSC-147, reaches 59.6 on the original 725 photos, where the
proposed model reaches 28.8 (3B) and 31.7 (7B). All numbers, confidence intervals and paired tests are in
Chapter 4 of the thesis and in `results/SCORES.txt`.

## How the test was kept fair

1. The method was developed only on development data: 120 counting photos and 300 spatial questions.
2. The test set was fixed and locked before testing. The main lists were written on 30 Nov 2026,
   and 1,000 extra FSC-147 training photos were added on 18 Dec 2026. The method needs no training,
   so these photos are new to it.
   - Main lock (725 counting + 674 spatial): `06aa8a9b88f904280f7c89554d422704a2bf5eee4f7a3425222e30d422cd6da2`
   - Extra 1,000 counting photos: `5814433c9229471478f52d16c42ebf59a5da04fd6d2e06ed0855bee4b5b98b0b`
   - Each fingerprint is the SHA-256 of the sorted question ids joined by newlines. Every test job
     recomputes it and stops if it differs.
3. The code was frozen and tagged `frozen-before-test` before the first test run. The oldest file in the
   test results is dated 19 Dec 2026. The test jobs are copies of frozen development cells; the only
   changes are the model size, the question list and the output folder. `cells/FROZEN_JOBS_CHECK.txt`
   lists every changed line.
4. One early 7B baseline run (29 Nov 2026, before the lock) contains 180 of the test counting photos and
   120 of the test spatial questions. No method choice was made on it. Check R1b in `FINAL_EVALUATION.ipynb`
   finds this.
5. Every result is reported, including the ones that go against the proposed model.

## Repository layout

| Path | What it is |
|---|---|
| `VISER.ipynb` | The master development notebook, exactly as it was run on Google Colab (108 cells, with outputs) |
| `notebooks/` | Organised copies of the master cells by topic, with saved outputs (see the table below) |
| `FINAL_EVALUATION.ipynb` | The locked-test run, one Colab session per section, with outputs |
| `cells/` | Standalone cell scripts: final-test jobs and runner, CountGD, the extra test photos (D2), the finder fill (X11), LVLM-Count on the 7B (P1b), examiner checks (R1, R1b) and the test figure (F6) |
| `viserkit.py` | Shared helpers (model loading, prompts, answer reading, Wilson interval, McNemar test) |
| `docs/` | Frozen test plan (`FINAL_EVALUATION.md`), development results log, runbook, changelog and the instructions used for the coding assistant |
| `tools/check_split.py` | Proves that every master cell appears exactly once in `notebooks/`, unchanged and with its outputs |
| `results/` | `SCORES.txt` (final numbers) and `EXAMINER_CHECKS.txt` (extra checks). The raw records stay on Google Drive |

### Organised notebooks

| Notebook | Master cells (zero-based index in `VISER.ipynb`) | Content |
|---|---|---|
| `00_setup` | 0, 1 | Mount Google Drive, check the GPU |
| `01_data_and_splits` | 2, 3, 22, 23, 105 | Datasets, development/test split, test lock |
| `02_viser_reproduction_and_baselines` | 4–9 | Baselines and the VISER reproduction |
| `03_counting` | 11–17, 54–63 | Development of the counting method |
| `04_spatial` | 18–21, 24–53 | Development of the spatial method |
| `05_lvlm_count` | 64–70, 79, 99, 102, 103 | LVLM-Count rebuilt with Qwen |
| `06_figures` | 71–78, 80, 81 | Thesis figures |
| `07_extra_experiments` | 82–91, 94–98, 100, 101, 104, 106, 107 | Ablations, sensitivity, extra baselines, CountGD |
| `99_helpers_and_misc` | 10, 92, 93 | Writes `viserkit.py`, frees GPU memory |

Check it from the repo root: `python tools/check_split.py` (it should end with `other problems: 0`).

## How to run

The code runs on Google Colab with one NVIDIA L4 GPU and Google Drive mounted. Every session starts with cell N0.

1. Models: Qwen2.5-VL-3B-Instruct and Qwen2.5-VL-7B-Instruct from Hugging Face, bf16, greedy decoding.
2. Data: FSC-147 and Spatial-MM, downloaded by cells S1 and S2.
3. Final test: open `FINAL_EVALUATION.ipynb` and run the sessions in order (the table at the top gives
   the order and the runtime for each). Runs can be resumed: a disconnected run continues where it stopped.
4. Scores only: Session 7 (CPU) recomputes every table from the saved records.

Model weights, datasets and raw result records are not in this repository because of their size and licences.

## Licence and citation

Please cite the thesis if you use this code. The datasets and models keep their own licences.
