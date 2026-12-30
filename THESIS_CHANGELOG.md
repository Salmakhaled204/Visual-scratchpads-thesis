# Thesis changelog: the "make it stronger" additions

Each entry lists what changed in the thesis and which experiment it comes from. Pending items are marked **[ ]** placeholders in the PDF.

## Notebook organisation and final evaluation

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

## Still to fill
- X8 for the 3B: the 3B columns of Table 4.10 and `\ph{3B ablation and sensitivity}`.
- X3, X4, X5, X6 and X7: the paragraphs in Section 4.5.
- P1 for the 7B: the 7B rows of Table 4.6 and the LVLM-Count table.
- The picker and the locked test (as before).

## Open decision (settle before the locked test)
For the 3B spatial method, the thesis describes the **3B variant** (simpler facing rule, VISER for camera depth), which scored **67.0%**. K2-3B, which X8 reads, scores **66.3%**, because it uses the **same rules as the 7B**. Pick ONE as the frozen 3B method, and make the text, Table 4.10 and the locked test all use it.
