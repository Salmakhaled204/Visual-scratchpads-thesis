# RESULTS LOG: strengthening experiments (dev data only)

Thesis: *Visual Scratchpads for Multimodal Reasoning*. Every entry is the full printed output of one cell,
copied from the saved notebook. The locked test was not opened.

---

## Step 1: X1 (where does "+2" break?)
- **Date:** 2026-12-13
- **Runtime:** Colab CPU (N0, then X1)
- **Cell changes:** one diagnostic print added (`# ADDED (Claude Code)`): number of unreadable direct answers. Scoring unchanged.

```
true counts in these 120 photos: smallest 8, largest 20 (FSC-147 photos usually have 7 or more objects, so there may be no very small counts)
(check) 3B: unreadable direct answers = 0/120

=================== 3B: 120 dev counting photos ===================
--- true count ALL ---
  just answer            n=120 | exact  10.8% | ±1  28.3% | MAE  2.85 | bias -2.62
  answer + 2             n=120 | exact  22.5% | ±1  49.2% | MAE  1.87 | bias -0.62
  OURS (frozen)          n=120 | exact  21.7% | ±1  45.0% | MAE  2.23 | bias -1.77
  LVLM-Count             n=120 | exact  23.3% | ±1  50.8% | MAE  2.40 | bias -0.33
  Mix C                  n=120 | exact  26.7% | ±1  55.0% | MAE  1.98 | bias -1.61
--- true count up to 10 ---
  just answer            n= 21 | exact  23.8% | ±1  52.4% | MAE  1.38 | bias -1.19
  answer + 2             n= 21 | exact  33.3% | ±1  66.7% | MAE  1.10 | bias +0.81
  OURS (frozen)          n= 21 | exact  28.6% | ±1  61.9% | MAE  1.48 | bias -0.52
  LVLM-Count             n= 21 | exact  42.9% | ±1  76.2% | MAE  1.29 | bias +0.52
  Mix C                  n= 21 | exact  42.9% | ±1  81.0% | MAE  0.86 | bias -0.19
--- true count 11-15 ---
  just answer            n= 57 | exact  10.5% | ±1  29.8% | MAE  2.35 | bias -1.96
  answer + 2             n= 57 | exact  26.3% | ±1  52.6% | MAE  1.54 | bias +0.04
  OURS (frozen)          n= 57 | exact  22.8% | ±1  47.4% | MAE  1.82 | bias -1.33
  LVLM-Count             n= 57 | exact  22.8% | ±1  52.6% | MAE  2.32 | bias +0.11
  Mix C                  n= 57 | exact  28.1% | ±1  59.6% | MAE  1.60 | bias -1.25
--- true count 16-20 ---
  just answer            n= 42 | exact   4.8% | ±1  14.3% | MAE  4.26 | bias -4.21
  answer + 2             n= 42 | exact  11.9% | ±1  35.7% | MAE  2.69 | bias -2.21
  OURS (frozen)          n= 42 | exact  16.7% | ±1  33.3% | MAE  3.17 | bias -2.98
  LVLM-Count             n= 42 | exact  14.3% | ±1  35.7% | MAE  3.07 | bias -1.36
  Mix C                  n= 42 | exact  16.7% | ±1  35.7% | MAE  3.05 | bias -2.81

OURS vs answer+2: ours right & +2 wrong 24 | +2 right & ours wrong 25 | McNemar p=1.000
photos where the plain answer was RIGHT and +2 made it WRONG: 13 | where OURS made a right answer wrong: 0
   up to 10: ours-only right  6 | +2-only right  7
   11-15 : ours-only right 11 | +2-only right 13
   16-20 : ours-only right  7 | +2-only right  5
(check) 7B: unreadable direct answers = 0/120
(note: LVLM-Count 7B not run yet — 0/120 photos — skipped)

=================== 7B: 120 dev counting photos ===================
--- true count ALL ---
  just answer            n=120 | exact  25.0% | ±1  52.5% | MAE  2.07 | bias -1.05
  answer + 2             n=120 | exact   8.3% | ±1  35.0% | MAE  2.42 | bias +0.95
  OURS (frozen)          n=120 | exact  30.0% | ±1  52.5% | MAE  2.02 | bias -0.52
--- true count up to 10 ---
  just answer            n= 21 | exact  38.1% | ±1  71.4% | MAE  0.95 | bias +0.19
  answer + 2             n= 21 | exact   4.8% | ±1  23.8% | MAE  2.29 | bias +2.19
  OURS (frozen)          n= 21 | exact  52.4% | ±1  71.4% | MAE  0.81 | bias +0.33
--- true count 11-15 ---
  just answer            n= 57 | exact  31.6% | ±1  59.6% | MAE  1.51 | bias -0.25
  answer + 2             n= 57 | exact  12.3% | ±1  33.3% | MAE  2.21 | bias +1.75
  OURS (frozen)          n= 57 | exact  35.1% | ±1  59.6% | MAE  1.81 | bias +0.40
--- true count 16-20 ---
  just answer            n= 42 | exact   9.5% | ±1  33.3% | MAE  3.38 | bias -2.76
  answer + 2             n= 42 | exact   4.8% | ±1  42.9% | MAE  2.76 | bias -0.76
  OURS (frozen)          n= 42 | exact  11.9% | ±1  33.3% | MAE  2.90 | bias -2.19

OURS vs answer+2: ours right & +2 wrong 35 | +2 right & ours wrong 9 | McNemar p=0.000
photos where the plain answer was RIGHT and +2 made it WRONG: 30 | where OURS made a right answer wrong: 1
   up to 10: ours-only right 11 | +2-only right  1
   11-15 : ours-only right 19 | +2-only right  6
   16-20 : ours-only right  5 | +2-only right  2
```

---

## Step 1b: X1b (best fixed shift per model, added by Salma)
- **Date:** 2026-12-13
- **Runtime:** Colab CPU (same runtime as X1)
- **Note:** Salma's own cell, not in `X_cells_stronger_thesis.py`. Source:

```python
# X1b — BEST FIXED SHIFT PER MODEL, chosen on dev (fair version of "+2")  [CPU, ~1 s]  Run right after X1 (same runtime).
for size in ("3B", "7B"):
    direct, dotsR, lvlm = load(size)
    print(f"\n{size}: exact % for 'answer + k'")
    for k in range(0, 5):
        e = [(direct[i] or 0) + k - gt[i] for i in ids]
        print(f"   +{k}: exact {100*sum(x == 0 for x in e)/len(e):5.1f}% | MAE {statistics.mean(map(abs, e)):.2f}")
    # honest check: pick k on one half of the photos, score it on the other half (both ways)
    half = [ids[0::2], ids[1::2]]; tot = 0
    for a, b in ((0, 1), (1, 0)):
        best = max(range(5), key=lambda k: sum((direct[i] or 0) + k == gt[i] for i in half[a]))
        tot += sum((direct[i] or 0) + best == gt[i] for i in half[b])
        print(f"   picked +{best} on half {a+1} -> scored on half {b+1}")
    print(f"   cross-checked shift: exact {100*tot/len(ids):.1f}%   (ours: {'21.7' if size=='3B' else '30.0'}%)")
```

Output:

```
3B: exact % for 'answer + k'
   +0: exact  10.8% | MAE 2.85
   +1: exact  14.2% | MAE 2.22
   +2: exact  22.5% | MAE 1.87
   +3: exact  12.5% | MAE 1.97
   +4: exact  13.3% | MAE 2.32
   picked +2 on half 1 -> scored on half 2
   picked +2 on half 2 -> scored on half 1
   cross-checked shift: exact 22.5%   (ours: 21.7%)

7B: exact % for 'answer + k'
   +0: exact  25.0% | MAE 2.07
   +1: exact  17.5% | MAE 2.07
   +2: exact   8.3% | MAE 2.42
   +3: exact   9.2% | MAE 2.93
   +4: exact   5.8% | MAE 3.63
   picked +0 on half 1 -> scored on half 2
   picked +0 on half 2 -> scored on half 1
   cross-checked shift: exact 25.0%   (ours: 30.0%)
```

---

## Step 2: X2 (counting ablation + sensitivity)
- **Date:** 2026-12-13
- **Runtime:** Colab CPU (same runtime as X1)
- **Cell changes:** none (copied as is)

```
=== 3B: ABLATION — the method built up one piece at a time ===
   1 just answer                      exact  10.8% | ±1  28.3% | MAE  2.85 | bias -2.62
   2 just answer + 2                  exact  22.5% | ±1  49.2% | MAE  1.87 | bias -0.62
   3 first dots only                  exact  12.5% | ±1  23.3% | MAE  3.82 | bias -3.45
   4 dots + self-check                exact  14.2% | ±1  26.7% | MAE  3.75 | bias -2.80
   5 dots + self-check + merge        exact  15.0% | ±1  28.3% | MAE  3.69 | bias -3.16
   6 + combine with answer (LARGER)   exact  21.7% | ±1  45.0% | MAE  2.33 | bias -1.62
   7 + cap κ=2  = FULL METHOD         exact  21.7% | ±1  45.0% | MAE  2.23 | bias -1.77

=== 3B: exact % (MAE) — rows = merge ratio, columns = cap κ — self-check ON ===
ratio \ cap           None           1.5          1.75           2.0           2.5           3.0
       None   20.0 (2.44)   19.2 (2.38)   20.0 (2.32)   20.0 (2.34)   20.0 (2.44)   20.0 (2.44)
        0.3   22.5 (2.39)   21.7 (2.34)   22.5 (2.27)   22.5 (2.29)   22.5 (2.39)   22.5 (2.39)
        0.4   20.8 (2.37)   20.0 (2.32)   20.8 (2.25)   20.8 (2.27)   20.8 (2.37)   20.8 (2.37)
        0.5   21.7 (2.33)   20.8 (2.30)   21.7 (2.17)   21.7 (2.23)*  21.7 (2.33)   21.7 (2.33)
        0.6   20.0 (2.38)   19.2 (2.35)   20.0 (2.23)   20.0 (2.28)   20.0 (2.38)   20.0 (2.38)
        0.7   19.2 (2.39)   18.3 (2.38)   19.2 (2.25)   19.2 (2.30)   19.2 (2.39)   19.2 (2.39)
self-check OFF (first dots only): exact 19.2% MAE 2.32   |   self-check ON [*]: exact 21.7% MAE 2.23
range over all non-extreme settings: 18.3% - 22.5%  (frozen: 21.7%)

=== 7B: ABLATION — the method built up one piece at a time ===
   1 just answer                      exact  25.0% | ±1  52.5% | MAE  2.07 | bias -1.05
   2 just answer + 2                  exact   8.3% | ±1  35.0% | MAE  2.42 | bias +0.95
   3 first dots only                  exact  21.7% | ±1  38.3% | MAE  3.10 | bias -1.85
   4 dots + self-check                exact  21.7% | ±1  38.3% | MAE  3.32 | bias -1.62
   5 dots + self-check + merge        exact  20.8% | ±1  37.5% | MAE  3.37 | bias -1.67
   6 + combine with answer (LARGER)   exact  30.0% | ±1  51.7% | MAE  2.38 | bias +0.15
   7 + cap κ=2  = FULL METHOD         exact  30.0% | ±1  52.5% | MAE  2.02 | bias -0.52

=== 7B: exact % (MAE) — rows = merge ratio, columns = cap κ — self-check ON ===
ratio \ cap           None           1.5          1.75           2.0           2.5           3.0
       None   30.0 (2.38)   30.0 (1.94)   30.0 (2.09)   30.0 (2.02)   30.0 (2.05)   30.0 (2.05)
        0.3   30.0 (2.38)   30.0 (1.94)   30.0 (2.09)   30.0 (2.02)   30.0 (2.05)   30.0 (2.05)
        0.4   30.0 (2.38)   30.0 (1.94)   30.0 (2.09)   30.0 (2.02)   30.0 (2.05)   30.0 (2.05)
        0.5   30.0 (2.38)   30.0 (1.94)   30.0 (2.09)   30.0 (2.02)*  30.0 (2.05)   30.0 (2.05)
        0.6   30.8 (2.35)   30.8 (1.94)   30.8 (2.06)   30.8 (1.98)   30.8 (2.02)   30.8 (2.02)
        0.7   29.2 (2.37)   29.2 (2.05)   29.2 (2.08)   29.2 (2.00)   29.2 (2.03)   29.2 (2.03)
self-check OFF (first dots only): exact 30.0% MAE 1.88   |   self-check ON [*]: exact 30.0% MAE 2.02
range over all non-extreme settings: 29.2% - 30.8%  (frozen: 30.0%)
```

---

## Step 3: K2 (7B), then X8 (7B spatial ablation + sensitivity)
- **Date:** 2026-12-13
- **Runtime:** Colab CPU (same runtime as steps 1-2; N0 -> ... -> K2 -> X8)
- **Cell changes:** none. K2 re-run is deterministic (no model); it re-wrote `k2_spatial_7b/summary.json` with the same result (72.3%).

### K2 output
```
=== SPATIAL, 300 extra practice questions — 7B, full method (v3) ===
7B alone (direct)                   60.3%    (54.7, 65.7)
7B + VISER                          56.0%    (50.3, 61.5)
7B + OUR METHOD (v3)                72.3%    (67.0, 77.1) | vs 7B direct +52/-16 p=0.000 | vs 7B viser +64/-15 p=0.000
(for reference) 3B alone            54.0%    (48.3, 59.6)
(for reference) 3B + our v2         67.0%    (61.5, 72.1)

By question type (manifest):
                                                    n     7B  VISER   OURS  decided: ours vs 7B
  camera / none stated                            234   69.7   65.0   75.2   150:  79.3 vs  70.7
  other's perspective                              66   27.3   24.2   62.1    60:  65.0 vs  26.7

By kind of correct answer:
                                                    n     7B  VISER   OURS  decided: ours vs 7B
  yes/no                                          147   63.9   62.6   78.2    98:  81.6 vs  60.2
  left/right                                       98   61.2   53.1   71.4    78:  76.9 vs  64.1
  front/behind                                     24   33.3   41.7   50.0    23:  52.2 vs  34.8
  above/below                                      17   58.8   35.3   64.7    10:  60.0 vs  50.0
  other (on, inside, next to...)                   14   64.3   57.1   64.3     1:   0.0 vs   0.0

By frame used x answer kind:
                                                    n     7B  VISER   OURS  decided: ours vs 7B
  camera | yes/no                                  99   79.8   77.8   79.8    51:  88.2 vs  88.2
  camera | left/right                              82   65.9   57.3   74.4    65:  78.5 vs  67.7
  person | yes/no                                  48   31.2   31.2   75.0    47:  74.5 vs  29.8
  person | left/right                              16   37.5   31.2   56.2    13:  69.2 vs  46.2
  camera | above/below                             15   53.3   33.3   60.0    10:  60.0 vs  50.0
  person | front/behind                            15   20.0   26.7   33.3    14:  35.7 vs  21.4
  camera | other (on, inside, next to...)          13   61.5   53.8   61.5     1:   0.0 vs   0.0
  camera | front/behind                             9   55.6   66.7   77.8     9:  77.8 vs  55.6
  person | above/below                              2  100.0   50.0  100.0     0:   nan vs   nan
  person | other (on, inside, next to...)           1  100.0  100.0  100.0     0:   nan vs   nan

which rule answered: {'camera grid': 73, 'camera yes/no grid': 46, 'yes/no other relation (AI)': 32, 'person yes/no (C)': 23, 'grid unsure (AI)': 19, 'camera depth': 17, 'person direction (L)': 13, 'other kind (AI)': 12, 'person direction (A)': 12, 'overlap (AI)': 11, 'person yes/no (A)': 10, 'person yes/no (R)': 8, 'person yes/no (L)': 7, 'too close (AI)': 4, 'person direction (C)': 4, 'person: other kind (AI)': 3, 'no boxes (AI)': 3, 'person direction (R)': 2, 'depth unsure (AI)': 1}
Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/k2_spatial_7b
```

### X8 output (7B)
```
=== 7B SPATIAL ABLATION, 300 practice questions ===
  just answer                                   60.3%
  VISER                                         56.0%
  FULL METHOD                                   72.3%
  without camera grid (left/right/up/down)       69.0%   (119 questions go back to the model; change -3.3)
  without camera depth (which is closer)         72.3%   (17 questions go back to the model; change +0.0)
  without other person's view (facing table)     63.7%   (74 questions go back to the model; change -8.7)
  ONLY the camera grid (everything else = model)  63.7%

=== 7B SPATIAL SENSITIVITY (frozen value marked *) — re-decided now: 72.3% ===
  MIN_MARGIN  0.1: 72.0% | 0.15: 72.3% | 0.2*: 72.3% | 0.25: 72.3% | 0.3: 72.0%
  MARGIN      0.05: 72.3% | 0.1*: 72.3% | 0.15: 72.7% | 0.2: 72.7%
  GAP         0.02: 72.3% | 0.05*: 72.3% | 0.08: 72.3% | 0.1: 72.3%
  CUT         0.1: 72.7% | 0.15*: 72.3% | 0.2: 72.3% | 0.25: 71.7%
  INSIDE_MAX  0.4: 72.7% | 0.5*: 72.3% | 0.6: 72.7%
(If the numbers stay within a few points of the frozen value, the spatial rules are not fragile.)
```

---

## Step 4: K2-3B, then X8 (3B spatial ablation + sensitivity)
- **Date:** 2026-12-13
- **Runtime:** Colab CPU (same server; N0 re-run first -> K2-3B -> X8)
- **Cell changes:** none. Salma duplicated X8 so the 7B output (cell 86) and the 3B output (cell 87) are both kept.
  K2-3B re-run is deterministic; it re-wrote `k2_spatial_3b/summary.json` with the same result (66.3%).

### K2-3B output
```
=== SPATIAL, 300 extra practice questions — 3B, same full method as 7B (v3) ===
3B alone (direct)                   54.0%    (48.3, 59.6)
3B + VISER                          55.3%    (49.7, 60.9)
3B + OUR METHOD (v3)                66.3%    (60.8, 71.4) | vs 3B direct +52/-15 p=0.000 | vs 3B viser +62/-29 p=0.001
(earlier) 3B + our v2 (E1)          67.0%    (61.5, 72.1)
(reference) 7B alone                60.3%    (54.7, 65.7)
(reference) 7B + our v3             72.3%    (67.0, 77.1)

By question type (manifest):
                                                    n     3B  VISER   OURS  decided: ours vs 3B
  camera / none stated                            234   61.1   62.8   69.2   148:  74.3 vs  61.5
  other's perspective                              66   28.8   28.8   56.1    54:  59.3 vs  25.9

By kind of correct answer:
                                                    n     3B  VISER   OURS  decided: ours vs 3B
  yes/no                                          147   56.5   60.5   68.0    92:  76.1 vs  57.6
  left/right                                       98   52.0   52.0   69.4    79:  73.4 vs  51.9
  front/behind                                     24   41.7   45.8   45.8    20:  45.0 vs  40.0
  above/below                                      17   52.9   35.3   64.7     9:  55.6 vs  33.3
  other (on, inside, next to...)                   14   64.3   64.3   64.3     2:   0.0 vs   0.0

By frame used x answer kind:
                                                    n     3B  VISER   OURS  decided: ours vs 3B
  camera | yes/no                                  99   69.7   72.7   75.8    49:  95.9 vs  83.7
  camera | left/right                              82   57.3   56.1   74.4    67:  76.1 vs  55.2
  person | yes/no                                  48   29.2   35.4   52.1    43:  53.5 vs  27.9
  person | left/right                              16   25.0   31.2   43.8    12:  58.3 vs  33.3
  camera | above/below                             15   46.7   26.7   60.0     9:  55.6 vs  33.3
  person | front/behind                            15   33.3   40.0   46.7    11:  45.5 vs  27.3
  camera | other (on, inside, next to...)          13   61.5   61.5   61.5     2:   0.0 vs   0.0
  camera | front/behind                             9   55.6   55.6   44.4     9:  44.4 vs  55.6
  person | above/below                              2  100.0  100.0  100.0     0:   nan vs   nan
  person | other (on, inside, next to...)           1  100.0  100.0  100.0     0:   nan vs   nan

which rule answered: {'camera grid': 75, 'camera yes/no grid': 47, 'yes/no other relation (AI)': 32, 'person yes/no (A)': 26, 'person direction (A)': 24, 'person yes/no (C)': 21, 'grid unsure (AI)': 20, 'camera depth': 14, 'other kind (AI)': 10, 'overlap (AI)': 10, 'person direction (C)': 6, 'depth unsure (AI)': 5, 'too close (AI)': 4, 'person: other kind (AI)': 3, 'person direction (L)': 1, 'no boxes (AI)': 1, 'person yes/no (L)': 1}
Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/k2_spatial_3b
```

### X8 output (3B)
```
=== 3B SPATIAL ABLATION, 300 practice questions ===
  just answer                                   54.0%
  VISER                                         55.3%
  FULL METHOD                                   66.3%
  without camera grid (left/right/up/down)       59.0%   (122 questions go back to the model; change -7.3)
  without camera depth (which is closer)         66.7%   (14 questions go back to the model; change +0.3)
  without other person's view (facing table)     61.0%   (66 questions go back to the model; change -5.3)
  ONLY the camera grid (everything else = model)  61.3%

=== 3B SPATIAL SENSITIVITY (frozen value marked *) — re-decided now: 66.3% ===
  MIN_MARGIN  0.1: 66.0% | 0.15: 66.0% | 0.2*: 66.3% | 0.25: 66.3% | 0.3: 66.0%
  MARGIN      0.05: 66.7% | 0.1*: 66.3% | 0.15: 66.3% | 0.2: 66.0%
  GAP         0.02: 66.3% | 0.05*: 66.3% | 0.08: 66.3% | 0.1: 66.3%
  CUT         0.1: 65.7% | 0.15*: 66.3% | 0.2: 66.7% | 0.25: 66.7%
  INSIDE_MAX  0.4: 66.3% | 0.5*: 66.3% | 0.6: 66.3%
(If the numbers stay within a few points of the frozen value, the spatial rules are not fragile.)
```

---

## Step 5: X3 with SIZE="3B" (same-effort baseline: 5 sampled answers)
- **Date:** 2026-12-13
- **Runtime:** Colab L4 (new server; N0 -> X3). Run time 2.9 min (estimate was ~15 min).
- **Cell changes:** two rows added at Salma's request ("LARGEST of 3 / 5 tries"), plus one diagnostic `(check)` line
  (photos where all 5 tries agree; unreadable tries). The original four rows are unchanged.
- **Environment note:** this runtime has Python 3.13 and a newer transformers (FutureWarning about `min_pixels`).
  Input size still looks right (317 tokens per call, image at least 256 tokens).

```
Copying Qwen2.5-VL-3B-Instruct to local disk ...
PASS 3B loaded
photos: 120 | already done: 0
/usr/local/lib/python3.13/dist-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py:129: FutureWarning: Passing `min_pixels` and `max_pixels` to a processor call is deprecated and will be removed in v5.23. Pass in `size={'longest_edge': xxx, 'shortest_edge': xxx} to override the target size.`
  warnings.warn(
[10/120] 0.3 min
[20/120] 0.6 min
[30/120] 0.8 min
[40/120] 1.1 min
[50/120] 1.3 min
[60/120] 1.5 min
[70/120] 1.8 min
[80/120] 2.0 min
[90/120] 2.2 min
[100/120] 2.5 min
[110/120] 2.7 min
[120/120] 2.9 min

=== SAME-EFFORT BASELINE, 3B, 120 dev photos ===
  vote of 3 tries                    exact  10.8% | ±1  29.2% | MAE  2.79 | bias -2.33
  middle of 3 tries                  exact  10.8% | ±1  29.2% | MAE  2.79 | bias -2.33
  middle of 5 tries                  exact  13.3% | ±1  31.7% | MAE  2.77 | bias -2.32
  vote of 5 tries                    exact  13.3% | ±1  29.2% | MAE  2.85 | bias -2.38
  LARGEST of 3 tries                 exact  16.7% | ±1  40.0% | MAE  2.32 | bias -1.10
  LARGEST of 5 tries                 exact  20.8% | ±1  44.2% | MAE  2.17 | bias -0.44
  (check) photos where all 5 tries gave the same number: 9/120 | unreadable tries: 0/600
(compare: OURS 3B = 21.7% exact on the same photos; just answer = 10.8%)
cost per photo (all 5 tries): 1.1 s | image tokens in: 317 per call | tokens out: 13.8 | peak GPU 7.1 GB
(3 tries ≈ 3/5 of this time. OUR method's time, tokens and memory get measured the same way in the final test.)
Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x3_samevote_3b
```

---

## Step 6: X3 with SIZE="7B" (same-effort baseline: 5 sampled answers)
- **Date:** 2026-12-13
- **Runtime:** Colab L4 (new server; N0 -> X3 7B copy, cell 89). Run time 3.2 min.
- **Cell changes:** a copy of the step-5 X3 cell with only `SIZE = "7B"` changed (same added rows and check line).

```
Copying Qwen2.5-VL-7B-Instruct to local disk ...
PASS 7B loaded
photos: 120 | already done: 0
/usr/local/lib/python3.13/dist-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py:129: FutureWarning: Passing `min_pixels` and `max_pixels` to a processor call is deprecated and will be removed in v5.23. Pass in `size={'longest_edge': xxx, 'shortest_edge': xxx} to override the target size.`
  warnings.warn(
[10/120] 0.3 min
[20/120] 0.6 min
[30/120] 0.8 min
[40/120] 1.1 min
[50/120] 1.4 min
[60/120] 1.6 min
[70/120] 1.9 min
[80/120] 2.2 min
[90/120] 2.4 min
[100/120] 2.7 min
[110/120] 3.0 min
[120/120] 3.2 min

=== SAME-EFFORT BASELINE, 7B, 120 dev photos ===
  vote of 3 tries                    exact  18.3% | ±1  53.3% | MAE  2.01 | bias -0.71
  middle of 3 tries                  exact  18.3% | ±1  53.3% | MAE  2.01 | bias -0.71
  middle of 5 tries                  exact  22.5% | ±1  54.2% | MAE  1.93 | bias -0.72
  vote of 5 tries                    exact  21.7% | ±1  52.5% | MAE  2.03 | bias -0.67
  LARGEST of 3 tries                 exact  23.3% | ±1  43.3% | MAE  2.21 | bias +0.42
  LARGEST of 5 tries                 exact  22.5% | ±1  43.3% | MAE  2.25 | bias +1.15
  (check) photos where all 5 tries gave the same number: 17/120 | unreadable tries: 0/600
(compare: OURS 7B = 30.0% exact on the same photos; just answer = 25.0%)
cost per photo (all 5 tries): 1.6 s | image tokens in: 317 per call | tokens out: 14.5 | peak GPU 15.5 GB
(3 tries ≈ 3/5 of this time. OUR method's time, tokens and memory get measured the same way in the final test.)
Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x3_samevote_7b
```

---

## Step 6b: X3b (photo-by-photo test: OURS vs "LARGEST of N tries", added by Salma)
- **Date:** 2026-12-13
- **Runtime:** the same Colab L4 server as step 6 (the cell uses no model; it only reads saved records)
- **Note:** Salma's own cell (cell 90). Checked: `ours()` matches the frozen method (P1/P2/M5), and the counts agree with X3's percentages.

```
=== 3B: OURS vs 'LARGEST of N tries' (120 dev photos) ===
  OURS exact 21.7%
  vs LARGEST of 3 (16.7%): ours-only right 19 | largest-only right 13 | McNemar p=0.377
  vs LARGEST of 5 (20.8%): ours-only right 17 | largest-only right 16 | McNemar p=1.000
  either one right (ours or largest of 5): 35.0%

=== 7B: OURS vs 'LARGEST of N tries' (120 dev photos) ===
  OURS exact 30.0%
  vs LARGEST of 3 (23.3%): ours-only right 15 | largest-only right 7 | McNemar p=0.134
  vs LARGEST of 5 (22.5%): ours-only right 17 | largest-only right 8 | McNemar p=0.108
  either one right (ours or largest of 5): 36.7%
```

---

## Step 7: X6 with SIZE="3B" (chain-of-thought on the 300 spatial practice questions)
- **Date:** 2026-12-13
- **Runtime:** Colab L4 (new server; N0 -> X6, cell 91). Run time 24.7 min.
- **Cell changes:** none (copied as is)

```
PASS 3B loaded
questions: 300 | already done: 0
/usr/local/lib/python3.13/dist-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py:129: FutureWarning: Passing `min_pixels` and `max_pixels` to a processor call is deprecated and will be removed in v5.23. Pass in `size={'longest_edge': xxx, 'shortest_edge': xxx} to override the target size.`
  warnings.warn(
[25/300] 2.1 min
[50/300] 4.3 min
[75/300] 6.4 min
[100/300] 8.4 min
[125/300] 10.5 min
[150/300] 12.5 min
[175/300] 14.6 min
[200/300] 16.7 min
[225/300] 18.8 min
[250/300] 20.8 min
[275/300] 22.7 min
[300/300] 24.7 min

=== THINKING IN WORDS (CoT), 3B, 300 spatial practice questions ===
  just answer 54.0% | thinking in words (CoT) 56.3% | VISER 55.3% | OURS 66.3%   (OURS = K2's saved answers)
  unreadable CoT answers: 0 | hit 512-token limit: 0
   camera / none stated         n=234 | answer  61.1 | CoT  62.0 | VISER  62.8 | OURS  69.2
   other's perspective          n= 66 | answer  28.8 | CoT  36.4 | VISER  28.8 | OURS  56.1
  by kind of correct answer:
   yes/no                       n=147 | answer  56.5 | CoT  57.8 | VISER  60.5 | OURS  68.0
   left/right                   n= 98 | answer  52.0 | CoT  52.0 | VISER  52.0 | OURS  69.4
   front/behind                 n= 24 | answer  41.7 | CoT  58.3 | VISER  45.8 | OURS  45.8
   above/below                  n= 17 | answer  52.9 | CoT  52.9 | VISER  35.3 | OURS  64.7
   other (on, inside, next to...) n= 14 | answer  64.3 | CoT  71.4 | VISER  64.3 | OURS  64.3
  CoT vs just answer: +56/-49  McNemar p=0.558
  OURS vs CoT: +78/-48  McNemar p=0.010
time per question: 4.9 s | Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x6_cot_spatial_3b
```

---

## Step 8: X6 with SIZE="7B" (chain-of-thought on the 300 spatial practice questions)
- **Date:** 2026-12-13
- **Runtime:** Colab L4 (new server; N0 -> X6 7B copy, cell 92). Run time 33.7 min.
- **Cell changes:** a copy of the step-7 X6 cell with only `SIZE = "7B"` changed.
- **Runtime note:** the first attempt did not start. The notebook was still attached to the deleted server's kernel,
  and the old 3B process still held 7.8 GB on the GPU. Fixed by re-selecting the kernel
  (Select Another Kernel -> Colab -> gpu-l4). Salma's helper cells "FREE GPU + CHECK" and `!nvidia-smi` (cells 93-94)
  show outputs from that old server.

```
Copying Qwen2.5-VL-7B-Instruct to local disk ...
PASS 7B loaded
questions: 300 | already done: 0
/usr/local/lib/python3.13/dist-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py:129: FutureWarning: Passing `min_pixels` and `max_pixels` to a processor call is deprecated and will be removed in v5.23. Pass in `size={'longest_edge': xxx, 'shortest_edge': xxx} to override the target size.`
  warnings.warn(
[25/300] 2.8 min
[50/300] 5.8 min
[75/300] 8.4 min
[100/300] 11.2 min
[125/300] 14.0 min
[150/300] 16.7 min
[175/300] 19.4 min
[200/300] 22.1 min
[225/300] 25.0 min
[250/300] 27.8 min
[275/300] 30.8 min
[300/300] 33.7 min

=== THINKING IN WORDS (CoT), 7B, 300 spatial practice questions ===
  just answer 60.3% | thinking in words (CoT) 63.7% | VISER 56.0% | OURS 72.3%   (OURS = K2's saved answers)
  unreadable CoT answers: 0 | hit 512-token limit: 0
   camera / none stated         n=234 | answer  69.7 | CoT  70.9 | VISER  65.0 | OURS  75.2
   other's perspective          n= 66 | answer  27.3 | CoT  37.9 | VISER  24.2 | OURS  62.1
  by kind of correct answer:
   yes/no                       n=147 | answer  63.9 | CoT  69.4 | VISER  62.6 | OURS  78.2
   left/right                   n= 98 | answer  61.2 | CoT  60.2 | VISER  53.1 | OURS  71.4
   front/behind                 n= 24 | answer  33.3 | CoT  54.2 | VISER  41.7 | OURS  50.0
   above/below                  n= 17 | answer  58.8 | CoT  58.8 | VISER  35.3 | OURS  64.7
   other (on, inside, next to...) n= 14 | answer  64.3 | CoT  50.0 | VISER  57.1 | OURS  64.3
  CoT vs just answer: +41/-31  McNemar p=0.289
  OURS vs CoT: +57/-31  McNemar p=0.007
time per question: 6.7 s | Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x6_cot_spatial_7b
```

---

## Step 9: X4 (GroundingDINO detector alone, no Qwen)
- **Date:** 2026-12-13
- **Runtime:** Colab GPU, planned as a T4 (N0 -> X4, cell 95). Salma ran it before the break; the notebook does not record which GPU it was.
- **Cell changes:** none (copied as is). Frozen choice written to `x4_detector_only/frozen.json`: threshold 0.35, NMS IoU 0.5.

```
PASS GroundingDINO Swin-B loaded
photos: 120 | already done: 0

=== DETECTOR ONLY (GroundingDINO Swin-B, no language model), 120 dev photos ===
  threshold 0.20: exact  10.0% | ±1  52.5% | MAE  3.15 | bias -0.05
  threshold 0.25: exact  13.3% | ±1  50.8% | MAE  3.83 | bias -1.91
  threshold 0.30: exact  16.7% | ±1  50.8% | MAE  4.95 | bias -3.78
  threshold 0.35: exact  20.8% | ±1  43.3% | MAE  6.22 | bias -5.55
  threshold 0.40: exact  18.3% | ±1  34.2% | MAE  7.40 | bias -7.10
  threshold 0.45: exact  16.7% | ±1  25.0% | MAE  8.88 | bias -8.81
  threshold 0.50: exact  13.3% | ±1  15.8% | MAE 10.24 | bias -10.24

BEST ON DEV: threshold 0.35  -> FREEZE this value for the locked test (write it in the thesis).
Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x4_detector_only
```

---

## Step 10: X5 with SIZE="3B" (Set-of-Mark-inspired counting baseline: SAM marks + Qwen picks)
- **Date:** 2026-12-13
- **Runtime:** Colab L4 (new server; N0 -> X5, cell 96). Phase A (SAM) about 10 min, Phase B about 9 min.
- **First attempt crashed** on photo 1 of Phase A, before anything was saved:
  `OSError: cannot open resource` at `ImageFont.truetype(K.FONT_PATH, fs)`. This Colab image has no
  `/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf`.
- **FIX (Claude Code):** if that file is missing, use the same font (DejaVu Sans Bold) shipped inside matplotlib
  (`matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf`). The marks look the same, and nothing about the method changed. Marked in the cell.

```
Phase A: marking 120 photos with SAM ...
  [10/120]
  [20/120]
  [30/120]
  [40/120]
  [50/120]
  [60/120]
  [70/120]
  [80/120]
  [90/120]
  [100/120]
  [110/120]
  [120/120]
PASS marks ready for 120 photos | median marks per photo: 66.0
Copying Qwen2.5-VL-3B-Instruct to local disk ...
PASS 3B loaded
/usr/local/lib/python3.13/dist-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py:129: FutureWarning: Passing `min_pixels` and `max_pixels` to a processor call is deprecated and will be removed in v5.23. Pass in `size={'longest_edge': xxx, 'shortest_edge': xxx} to override the target size.`
  warnings.warn(
  [20/120]
  [40/120]
  [60/120]
  [80/120]
  [100/120]
  [120/120]

=== SET-OF-MARK (SAM marks + 3B picks), 120 dev photos ===
  exact   2.5% | ±1   5.8% | MAE 12.29 | bias +4.74
  photos where SAM made FEWER marks than true objects (SoM cannot be right there): 0
  photos with regions inside other regions (one object may carry 2+ numbers): 119  -> if SoM over-counts, check these before blaming Qwen
time per photo: SAM 5.0 s + Qwen 4.7 s | Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x5_som_3b
```

**Check of the raw answers** (read from `x5_som_3b/records.jsonl` on Drive, dev only):
- This is not a reading bug: `picked` matches the numbers the 3B wrote, and numbers above the mark count are correctly ignored.
- SAM gives many regions (median 66, often the cap of 99), and in 119/120 photos some regions sit inside others.
- The 3B lists scattered or consecutive numbers that have little to do with the objects:
  11 photos "None", 36 photos under by 5 or more, 51 photos over by 5 or more, only 3 exact.
- So the 2.5% is a real weak result for this baseline with the frozen settings, not a crash or a parsing error.

---

## Step 11: X5 with SIZE="7B" (Set-of-Mark-inspired baseline, same SAM marks as step 10)
- **Date:** 2026-12-13
- **Runtime:** Colab L4 (new server; N0 -> X5 7B copy, cell 97). Phase A skipped (marks already on Drive).
- **Cell changes:** a copy of the fixed step-10 X5 cell with only `SIZE = "7B"` changed.

```
PASS marks ready for 120 photos | median marks per photo: 66.0
Copying Qwen2.5-VL-7B-Instruct to local disk ...
PASS 7B loaded
/usr/local/lib/python3.13/dist-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py:129: FutureWarning: Passing `min_pixels` and `max_pixels` to a processor call is deprecated and will be removed in v5.23. Pass in `size={'longest_edge': xxx, 'shortest_edge': xxx} to override the target size.`
  warnings.warn(
  [20/120]
  [40/120]
  [60/120]
  [80/120]
  [100/120]
  [120/120]

=== SET-OF-MARK (SAM marks + 7B picks), 120 dev photos ===
  exact   5.0% | ±1   7.5% | MAE 12.63 | bias +5.03
  photos where SAM made FEWER marks than true objects (SoM cannot be right there): 0
  photos with regions inside other regions (one object may carry 2+ numbers): 119  -> if SoM over-counts, check these before blaming Qwen
time per photo: SAM 5.0 s + Qwen 4.6 s | Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x5_som_7b
```

---

## Note: X5b ("clean" Set-of-Mark, added by Salma after seeing X5)
- Salma's own cells: X5b-3B (cell 98) and a 7B copy X5b-7B (cell 99, made by Claude Code; only SIZE changed).
- Rule: keep SAM regions from largest to smallest, and drop a region if more than half of it is already covered. At most 99 marks. Same prompt as X5.
- FIX (Claude Code) applied to X5b-3B before its first run: the same font fallback as X5 (the cell used `K.FONT_PATH`).
- For the thesis: this variant was designed AFTER the X5 dev result was seen (a fairer baseline, still dev only,
  fixed before the locked test).

---

## Step 11b: X5b-3B and X5b-7B ("clean" Set-of-Mark: no region mostly inside another)
- **Date:** 2026-12-13
- **Runtime:** Colab L4, one server per model (N0 -> X5b-3B, cell 98; then a new server: N0 -> X5b-7B, cell 99)
- **Cell changes:** font FIX (Claude Code) as in X5; the 7B copy changes only SIZE.

### X5b-3B
```
Phase A: clean marks for 120 photos ...
  [10/120]
  [20/120]
  [30/120]
  [40/120]
  [50/120]
  [60/120]
  [70/120]
  [80/120]
  [90/120]
  [100/120]
  [110/120]
  [120/120]
PASS clean marks: median 26.0 per photo (before cleaning: 66.5) | photos with FEWER marks than true objects: 8
Copying Qwen2.5-VL-3B-Instruct to local disk ...
PASS 3B loaded
/usr/local/lib/python3.13/dist-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py:129: FutureWarning: Passing `min_pixels` and `max_pixels` to a processor call is deprecated and will be removed in v5.23. Pass in `size={'longest_edge': xxx, 'shortest_edge': xxx} to override the target size.`
  warnings.warn(
  [20/120]
  [40/120]
  [60/120]
  [80/120]
  [100/120]
  [120/120]

=== SET-OF-MARK CLEAN (whole-object marks + 3B picks), 120 dev photos ===
  exact   5.8% | ±1  14.2% | MAE  8.38 | bias +3.24
  (compare X5 original: 3B 2.5% / 7B 5.0% exact)
time per photo: SAM 7.9 s + Qwen 5.9 s | Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x5b_som_clean_3b
```

### X5b-7B
```
PASS clean marks: median 26.0 per photo (before cleaning: 66.5) | photos with FEWER marks than true objects: 8
Copying Qwen2.5-VL-7B-Instruct to local disk ...
PASS 7B loaded
/usr/local/lib/python3.13/dist-packages/transformers/models/qwen2_vl/image_processing_qwen2_vl.py:129: FutureWarning: Passing `min_pixels` and `max_pixels` to a processor call is deprecated and will be removed in v5.23. Pass in `size={'longest_edge': xxx, 'shortest_edge': xxx} to override the target size.`
  warnings.warn(
  [20/120]
  [40/120]
  [60/120]
  [80/120]
  [100/120]
  [120/120]

=== SET-OF-MARK CLEAN (whole-object marks + 7B picks), 120 dev photos ===
  exact   8.3% | ±1  15.0% | MAE  8.25 | bias +3.12
  (compare X5 original: 3B 2.5% / 7B 5.0% exact)
time per photo: SAM 7.9 s + Qwen 4.6 s | Saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x5b_som_clean_7b
```

---

## Step 12 (attempt 1): P1 with SIZE="7B" (LVLM-Count rebuild), NOT finished
- **Date:** 2026-12-13
- **Runtime:** Colab L4 (N0 -> P3-FIX -> P1 7B copy, cell 100)
- **Result:** `torch.OutOfMemoryError` on photo 1, inside SAM's image encoder (7B + GroundingDINO already used about 21 GB of 22 GB).
  Nothing was written. Waiting for an A100 (Salma's approval needed), or a two-pass version.

---

## Step X9: the picker (no model, added by Salma on 14 Dec)
- **Date:** 2026-12-14
- **Runtime:** Colab CPU (N0 -> X9, cell 101)
- **Cell changes:** none (copied from Salma's updated `X_cells_stronger_thesis.py`)
- **Check:** the cell reports 100 "depth" questions, against 24 questions whose answer is front/behind. `is_depth` also searches
  the answer options, and many non-depth questions list "in front of" or "behind" as options. The spatial routing test
  therefore sent many left/right and yes/no questions to CoT too.

```
=================== 3B COUNTING PICKER (120 dev photos) ===================
  curve on all dev photos (t = how many of the 5 quick tries must agree to keep the fast answer):
   slow=OURS   t=2                              exact  15.0% | MAE  2.60 | sent to slow path:  48.3%
   slow=OURS   t=3                              exact  16.7% | MAE  2.41 | sent to slow path:  66.7%
   slow=OURS   t=4                              exact  20.8% | MAE  2.19 | sent to slow path:  90.0%
   slow=OURS   t=5                              exact  20.8% | MAE  2.18 | sent to slow path:  95.0%
   slow=OURS   always slow (= current method)   exact  21.7% | MAE  2.23 | sent to slow path: 100.0%
   slow=Mix C  t=2                              exact  15.0% | MAE  2.60 | sent to slow path:  48.3%
   slow=Mix C  t=3                              exact  20.0% | MAE  2.31 | sent to slow path:  66.7%
   slow=Mix C  t=4                              exact  25.8% | MAE  1.99 | sent to slow path:  90.0%
   slow=Mix C  t=5                              exact  27.5% | MAE  1.96 | sent to slow path:  95.0%
   slow=Mix C  always slow (= current method)   exact  26.7% | MAE  1.98 | sent to slow path: 100.0%
  HONEST estimate (choose on one half, score on the other): exact 24.2%   picks per half: [('Mix C', 4), ('Mix C', 6)]
  FROZEN for the locked test: slow path = Mix C, t = 5 (exact 27.5% on all dev, slow path used for 95.0% of photos)
  perfect picker (any of ['direct', 'largest of 5', 'OURS', 'Mix C'] right): 46.7%  <- upper limit only

=================== 7B COUNTING PICKER (120 dev photos) ===================
  curve on all dev photos (t = how many of the 5 quick tries must agree to keep the fast answer):
   slow=OURS   t=2                              exact  25.8% | MAE  2.07 | sent to slow path:  52.5%
   slow=OURS   t=3                              exact  26.7% | MAE  2.05 | sent to slow path:  63.3%
   slow=OURS   t=4                              exact  27.5% | MAE  2.06 | sent to slow path:  80.8%
   slow=OURS   t=5                              exact  28.3% | MAE  2.05 | sent to slow path:  90.0%
   slow=OURS   always slow (= current method)   exact  30.0% | MAE  2.02 | sent to slow path: 100.0%
  HONEST estimate (choose on one half, score on the other): exact 28.3%   picks per half: [('OURS', 5), ('OURS', 6)]
  FROZEN for the locked test: slow path = OURS, t = always slow (exact 30.0% on all dev, slow path used for 100.0% of photos)
  perfect picker (any of ['direct', 'largest of 5', 'OURS'] right): 37.5%  <- upper limit only

=================== 3B SPATIAL PICKER (300 dev questions) ===================
  depth questions found from the question text: 100 | on them: OURS 58.0% vs CoT 51.0%
  all questions: OURS everywhere 66.3% | depth -> CoT, rest OURS 64.0%
  HONEST estimate (choose on one half, score on the other): 63.0%   route chosen per half: [False, True]
  FROZEN for the locked test: depth questions -> OURS (no change)
  perfect picker (any of ['direct', 'VISER', 'OURS', 'CoT'] right): 86.3%  <- upper limit only

=================== 7B SPATIAL PICKER (300 dev questions) ===================
  depth questions found from the question text: 100 | on them: OURS 67.0% vs CoT 65.0%
  all questions: OURS everywhere 72.3% | depth -> CoT, rest OURS 71.7%
  HONEST estimate (choose on one half, score on the other): 72.3%   route chosen per half: [False, False]
  FROZEN for the locked test: depth questions -> OURS (no change)
  perfect picker (any of ['direct', 'VISER', 'OURS', 'CoT'] right): 85.3%  <- upper limit only

FROZEN PICKER saved: /content/drive/MyDrive/Visual_Scratchpads_ZoomEye/viser/results/x9_picker/frozen.json
{
 "count_3B": {
  "slow_path": "Mix C",
  "t": 5,
  "round_numbers": [
   10,
   15,
   20,
   25,
   30
  ]
 },
 "count_7B": {
  "slow_path": "OURS",
  "t": 6,
  "round_numbers": [
   10,
   15,
   20,
   25,
   30
  ]
 },
 "spatial_3B": {
  "depth_to_cot": false,
  "depth_words": [
   "front",
   "behind",
   "closer",
   "farther",
   "further",
   "nearer"
  ]
 },
 "spatial_7B": {
  "depth_to_cot": false,
  "depth_words": [
   "front",
   "behind",
   "closer",
   "farther",
   "further",
   "nearer"
  ]
 }
}
```

---

## Step X10: add the quick tries to our "take the larger" rule (no model, added by Salma)
- **Date:** 2026-12-14
- **Runtime:** Colab CPU (cell 102)
- **Cell changes:** none (copied as pasted by Salma)
- **Check:** with n=0 it reproduces the current methods exactly (3B ours 21.7%, 3B Mix C 26.7%, 7B ours 30.0%).
- **Decision printed by the cell (rule fixed before running):** KEEP the current method for both models.

```
=== 3B: adding the quick tries to our rule (120 dev photos) — n=0 is the current method ===
   ours (n=0)     exact  21.7% | ±1  45.0% | MAE  2.23 | bias -1.77 | vs current +15/-21 p=0.405
   ours (n=3)     exact  26.7% | ±1  49.2% | MAE  2.12 | bias -0.50 | vs current +21/-21 p=1.000
   ours (n=5)     exact  27.5% | ±1  50.0% | MAE  2.08 | bias +0.05 | vs current +22/-21 p=1.000
   Mix C (n=0)    exact  26.7% | ±1  55.0% | MAE  1.98 | bias -1.61
   Mix C (n=3)    exact  25.0% | ±1  56.7% | MAE  1.88 | bias -1.12 | vs current +2/-4 p=0.688
   Mix C (n=5)    exact  25.8% | ±1  55.8% | MAE  1.83 | bias -0.82 | vs current +3/-4 p=1.000
   HONEST estimate (choose on one half, score on the other): 20.8%  picks: ['ours (n=5)', 'Mix C (n=0)']
   current method (Mix C (n=0)): 26.7%
   DECISION: KEEP the current method (Mix C (n=0))

=== 7B: adding the quick tries to our rule (120 dev photos) — n=0 is the current method ===
   ours (n=0)     exact  30.0% | ±1  52.5% | MAE  2.02 | bias -0.52
   ours (n=3)     exact  23.3% | ±1  44.2% | MAE  2.36 | bias +0.91 | vs current +4/-12 p=0.077
   ours (n=5)     exact  22.5% | ±1  41.7% | MAE  2.50 | bias +1.62 | vs current +6/-15 p=0.078
   HONEST estimate (choose on one half, score on the other): 30.0%  picks: ['ours (n=0)', 'ours (n=0)']
   current method (ours (n=0)): 30.0%
   DECISION: KEEP the current method (ours (n=0))
```


---

## Step 12 (attempt 2): P1 7B in two steps (P1b), L4, 16 Dec 2026
Cells #102 (copy of P1 with LIMIT = -1000, then LIMIT = None for the scores) and #103 (P1b). The first P1b run was interrupted after 18 photos and resumed (18 cut photos kept).
Cutting 102 photos took 53.7 min, and counting all 120 took 11.8 min. The 7B was moved to the CPU and back without a problem (GPU 2.5 GB → 15.5 GB).

```
=== COUNTING, 120 dev photos so far — 7B ===
  just answer                        exact  25.0% | ±1  52.5% | MAE  2.07 | bias  -1.05 | vs just answer +0/-0
  OUR frozen method (cap 2)          exact  30.0% | ±1  52.5% | MAE  2.02 | bias  -0.52 | vs just answer +7/-1
  LVLM-Count (rebuilt, Qwen)         exact  25.8% | ±1  53.3% | MAE  2.75 | bias  +1.50 | vs just answer +17/-16
time per photo: 38.2 s | fallbacks: 0
```
**Notes:**
- With the 7B, LVLM-Count (25.8%) is barely above the direct answer (25.0%, +17/−16) and below ours (30.0%).
- It also has the highest MAE and over-counts (bias +1.50), partly because the pieces repeat the 10/15/20 habit (e.g. [10, 10, 10] → 30 on a photo with 10 objects).
- It costs about 38 s per photo.
