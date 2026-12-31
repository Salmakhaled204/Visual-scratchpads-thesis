# Thesis changelog: the "make it stronger" additions

Each entry lists what changed in the thesis and which experiment it comes from. All items listed here are done.

## 13 Dec 2026: from X1, X1b, X2 and X8 (7B)

**Chapter 2 (background.tex)**
- Textual reasoning: added self-consistency (Wang et al., ICLR 2023) as the reference point for asking the model several times.
- Visual prompting: added that open models struggle with Set-of-Mark marks unless trained for them (Yan et al., COLM 2024).
- Counting: added Molmo (Deitke et al., CVPR 2025) as evidence that pointing helps counting. It needs training, and its numbers are not comparable with FSC-147, so none are quoted.
- 3 new entries in references.bib: `wang2023selfconsistency`, `yan2024listitems`, `deitke2025molmo`.

**Chapter 3 (Methodology.tex)**
- Baselines: the "+2" shift is now chosen per model on dev (3B +2, 7B +0) and cross-checked on two halves.
- New paragraph "Additional baselines":
  - repeated answers (vote, median and largest of 3 and of 5, plus cost)
  - Grounding DINO only
  - Set-of-Mark-inspired counting
  - CoT on the 300 extra spatial questions
- New paragraphs in the experiment design: Sensitivity, Counting by crowding, Annotation agreement (second annotator, Cohen's kappa, coverage).

**Chapter 4 (results.tex)**
- Rewrote the paragraph "Comparison with a constant shift". New Table 4.5 shows shifts +0 to +4 for both models. Key finding: on the 7B no shift helps, so the gain depends on the photograph.
- New Table 4.6 and paragraph "Results by crowding" (from X1).
- New paragraph "Sensitivity" for counting, from X2: 3B stays at 18.3–22.5%, 7B at 29.2–30.8%. Dots alone are not the gain; the gain comes from combining the dots with the direct answer.
- RQ2 closing sentence updated.
- New subsection "Ablation and Sensitivity" for spatial, with Table 4.10 (7B filled, 3B pending). The facing table adds 8.7 points, the grid 3.3 and depth 0.0. The 7B stays at 71.7–72.7% under all threshold changes.
- New section 4.5 "Additional Baselines and Checks" with placeholders for X3, X4, X5, X6 and X7.
- Locked-test table: added rows for the dev shift, largest of 3 samples, CoT, Set-of-Mark-inspired and Grounding DINO only.
- Limitations: second annotator (pending), crowded photos (every method below 17%), depth rule with no net effect.

**Chapter 5 (conclusion.tex)**
- Shift sentence updated (3B tie, 7B no shift helps) and a robustness sentence added.

## 13 Dec 2026: from X8 (3B)
**Chapter 4:** filled the 3B columns of Table 4.10 (same rules as the 7B) and wrote the 3B ablation paragraph.
- 3B: the grid adds the most (-7.3 without it) and the facing table -5.3. Depth: removing it changes 66.3% to 66.7% (1 question).
- Thresholds: the 3B stays at 65.7-66.7%.

## 13 Dec 2026: decision B (one spatial method for both models)
- Ch3: the special 3B facing and depth rules are removed. Both models use the same rules. The dropped 3B variant (67.0%) is mentioned once as a development step.
- Abstract, Ch1, Ch4 and Ch5: the 3B spatial result is now 66.3% (60.8, 71.4); vs direct +52/-15, vs VISER +62/-29.
- Ch4: removed the old "nine-zone grid only 59.3%" row (an earlier version). The ablation table now covers it (61.3%).
- Ch4: the 3B facing and depth sentences were rewritten for the shared rules (other perspective 28.8% -> 56.1%).
- **For the locked test:** the 3B spatial method = K1-3B + K2-3B (the same rules as the 7B).

## 18 Dec — final-test code built by hand (Claude Code limit reached)
- FINAL_TEST_cells.py: T0 (writes frozen job copies), T-RUN (runner + 3 lock checks), T-SMOKE, TEST-3B, TEST-7B, TEST-TOOLS.
- Every job is a frozen dev cell with only model size, question list and output folder changed; dev-only scoring removed. Full list of changed lines: FROZEN_JOBS_CHECK.txt.
- Still to write: TEST-SCORE (CPU, after the runs) and the V* job.

- 19 Dec: CG0 (setup only) installs CountGD requirements one by one; if a pinned old version (e.g. scipy) cannot install on Colab's Python, Colab's version is kept. Log saved as models/countgd/countgd_install_log.txt. No method change.
- 19 Dec: CG0 (setup only) updates 3 old C++ API calls in GroundingDINO's ops so they build on Colab's new torch (same maths). CountGD runs in its own runtime because its install pins transformers 4.39.1, which would break Qwen2.5-VL and the HF object finder.
- 19 Dec: CG0 keeps Colab's numpy, scipy and opencv (CountGD's old pins numpy 1.26.4 / opencv 4.9 break cv2 on Python 3.13). Logged in countgd_install_log.txt.
- 19 Dec: CG0 sets TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 so torch 2.6+ can load CountGD's official checkpoint (old default behaviour; CountGD runtime only).
- 19 Dec: CG1 and the countgd job load only the top part of CountGD's single_image_inference.py (it runs everything at import). Counting steps unchanged.

## 21 Dec 2026 — thesis text updated to the final results
- All chapters now use the locked-test numbers (counting 1,725 photos, spatial 674 questions).
- ZoomEye, ICoT and V*Bench removed from the text.
- New abstract (supervisor's 6-part order, no abbreviations).
- Conclusion rewritten; future work updated.
- Appendix: repo link added; second fingerprint now for the 1,000 added counting photos.
- Captions shortened; every table and figure is now referenced in the text.
- 21 Dec (evening): added "Why a Training-Free Method" (Method chapter), "Training-free versus trained models" and "Why depth added almost nothing" (Results), and a future-work line on training the pointing step with automatic marks.
- 21 Dec (night): checked every chapter against Dr. Maggie's chapter emails. Added a literature table with contributions, evaluation settings and limitations; rewrote "not explored" gap claims; added 3.5 Experimental Configuration; moved two results out of Chapter 3; turned bullet lists into paragraphs; defined abbreviations in all captions; softened two over-strong claims in Chapter 4.
- 21 Dec (night): Chapter 1 and 5 checked against Dr. Maggie's rules. Contributions back as bullets (the one allowed place); 1.2 renamed "Motivation"; organization paragraph updated; Chapter 5 rewritten to fit 2 pages; plain-language pass (long sentences split, repeated "therefore" removed).

## 30 Dec 2026 — notebook organisation and final evaluation
- 30 Dec 2026 — Moved K0 to notebook 99 with its saved output.
- 30 Dec 2026 — Moved R0 to notebook 02 with its saved output.
- 30 Dec 2026 — Moved development cells CG0 and CG1 to notebook 07 and kept all three CountGD versions.
- 30 Dec 2026 — Recorded that the locked V* questions were not evaluated in Session 6.
- 30 Dec 2026 — Added N0 before TEST-SCORE and updated the Session 7 run order.
- 30 Dec 2026 — Added TEST-OUTLIERS with its saved Colab output for direct counting answers above 40.
- 30 Dec 2026 — Added the standalone `R1_examiner_checks.py` script.
- 30 Dec 2026 — Added CPU-only Session 8 with N0 and the full R1 examiner checks.
- 30 Dec 2026 — Extended `tools/check_split.py` to report notebook counts, missing cells, duplicate markers and repeated code.
- 30 Dec 2026 — Updated the README notebook map and final evaluation run order through Session 8.

## 31 Dec 2026 — supervisor's final checklist and public release
- Thesis: Limitations section and separate Discussion sections removed; genuine limitations moved to Chapter 5 before future work. Every research question and gap answered in 5.1.
- Thesis: appendix keeps only the list of abbreviations; withdrawn CoRGI reference removed; range of true counts corrected to 7-20.
- Thesis: R1/R1b checks added (ablations on the locked test, two-option reversal, which early runs touched test questions).
- Repo: standalone cell scripts moved into `cells/`; duplicate copies removed; `tools/check_split.py` reads `cells/`.
- Repo: added R1b (FINAL_EVALUATION Session 8) and F6 (Session 9, figure from saved test records).
- Repo: README rewritten for examiners; `.gitignore` now allows `results/SCORES.txt`, `results/EXAMINER_CHECKS.txt` and `figures/`.
