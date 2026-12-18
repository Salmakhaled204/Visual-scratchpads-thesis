# Thesis changelog: the "make it stronger" additions

Each entry lists what changed in the thesis and which experiment it comes from. Pending items are marked **[ ]** placeholders in the PDF.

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

## Still to fill
- X3, X4, X5, X6 and X7: the paragraphs in Section 4.5.
- P1 for the 7B: the 7B rows of Table 4.6 and the LVLM-Count table.
- The picker and the locked test (as before).

## 13 Dec 2026: decision B (one spatial method for both models)
- Ch3: the special 3B facing and depth rules are removed. Both models use the same rules. The dropped 3B variant (67.0%) is mentioned once as a development step.
- Abstract, Ch1, Ch4 and Ch5: the 3B spatial result is now 66.3% (60.8, 71.4); vs direct +52/-15, vs VISER +62/-29.
- Ch4: removed the old "nine-zone grid only 59.3%" row (an earlier version). The ablation table now covers it (61.3%).
- Ch4: the 3B facing and depth sentences were rewritten for the shared rules (other perspective 28.8% -> 56.1%).
- **For the locked test:** the 3B spatial method = K1-3B + K2-3B (the same rules as the 7B).
