# One-type vs four-type occlusion attributions (705 test crystals)
Method: xai.py occlusion (zero node features of one atom; attribution = base - masked prediction, signed), inference only. Four-type member = lowest val FE MAE of the 15 CV checkpoints (repeat2_fold0, val 0.0799); one-type member = lowest val FE MAE of the 5 collapsed (repeat2_fold2, 0.0677).
Reproduction: 20 random test structures, saved vs recomputed four-type attributions: median Pearson 1.0000, min 0.992 (FE) / 0.999 (BG), max abs diff 0.003 / 0.013.

## Per-structure agreement (median [Q1,Q3] Pearson; median Spearman; top-3 sign agreement)
FE four vs one (705): 0.81 [0.20,0.97]; 0.54; 0.79
FE four vs other four-type members (150, pooled 4): 0.98 [0.92,1.00]; 0.88; 0.95
FE one-type selected vs other one-type members (150): 0.98 [0.93,1.00]; 0.89; 0.97
BG four vs one (705): 0.79 [0.04,0.98]; 0.46; 0.72
BG four vs other four-type members (150): 0.94 [0.71,0.99]; 0.70; 0.84
BG one-type selected vs other one-type members (150): 0.95 [0.82,1.00]; 0.79; 0.94

## Element level (atom-pooled mean attribution; rank 1 = most positive of 51)
Spearman across elements four vs one: FE 0.80 (all), 0.85 (Scenario A, 427 structs); BG 0.77 (all), 0.70 (A, 100 structs; 0.55 for elements with >=10 atoms).
FE (eV/atom), all / A:
- O: four -0.048/-0.047 (rank 42/40), one -0.018/-0.025 (32/29)
- F: four -0.081/-0.083 (47/46), one -0.043/-0.052 (43/36)
- La: four -0.103/-0.147, one -0.129/-0.207 (rank 48-49 both)
- Ce, Y, Sc also strongly negative in both. Only La, Ce, Y, Sc occur among rare earths in the data.
- Cl: four -0.007, one +0.020 (sign differs)
BG (eV), all:
- O: four +0.025 (rank 9), one +0.046 (9)
- F: +0.041 (5) vs +0.053 (8)
- Br: +0.051 (4) vs +0.076 (5)
- I: +0.000 (15) vs +0.086 (3)
- Cl: +0.017 (10) vs -0.046 (22), sign differs
Scenario A only (n=100): O +0.033 vs +0.138; F +0.116 vs +0.133; Br +0.161 vs +0.383; Cl +0.058 vs -0.045.

Known chemistry: O and F lower FE and La/Y/Sc/Ce are the most negative elements in both models (sign holds, O effect about 2.6x smaller and F about 1.9x smaller in the one-type model). F, Br and O raise band gap in both; I is positive only in one-type, Cl is positive only in four-type.

## Conclusion
Four-type vs one-type attribution agreement (median Pearson 0.81 FE, 0.79 BG; Spearman 0.54, 0.46) is clearly lower than the agreement between four-type members (0.98, 0.94; Spearman 0.88, 0.70), and one-type members agree among themselves as tightly as four-type members do. So the difference exceeds member-to-member spread, mostly in per-atom ranking and the halide band-gap effects (Cl, I). Element-level direction for O, F, rare earths (FE) and F, Br, O (BG) is the same. Files: results.json and element_*_{all,A}.csv in this folder.
