# Significance of the main comparisons

Built by scripts/significance.py. Sampled error: 8 samples per validation question at T = 1.0;
the difference (configuration - baseline, in points) has a 95% interval from a paired two-level
bootstrap over seeds and questions. Greedy: wrong answers pooled over seeds (300 questions per seed),
Fisher's exact test (unpaired, so conservative). Only seeds present for both runs are used.

## Training stages

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| GRPO only (no SFT, steps prompt, 1 seed) -> SFT + GRPO 200 | 1 | 5.79 -> 0.83 | -4.96 [-7.21, -2.92] | 0.000 | 14/300 -> 2/300 | 0.004 |
| SFT -> GRPO 200 | 3 | 2.24 -> 1.42 | -0.82 [-1.61, +0.06] | 0.067 | 14/900 -> 10/900 | 0.539 |
| GRPO 200 -> T = 1.4 continuation 200 (B) | 3 | 1.42 -> 1.22 | -0.19 [-0.81, +0.38] | 0.456 | 10/900 -> 7/900 | 0.627 |
| SFT -> B | 3 | 2.24 -> 1.22 | -1.01 [-1.79, -0.22] | 0.019 | 14/900 -> 7/900 | 0.187 |

## Continuation (vs B)

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| fixed-length normalization (dr_grpo), std kept | 3 | 1.22 -> 0.79 | -0.43 [-1.17, +0.14] | 0.145 | 7/900 -> 3/900 | 0.342 |
| no std scaling (bnpo) | 3 | 1.22 -> 1.01 | -0.21 [-0.75, +0.21] | 0.393 | 7/900 -> 6/900 | 1.000 |
| dr_grpo, no std (D) | 3 | 1.22 -> 1.15 | -0.07 [-1.08, +0.92] | 0.911 | 7/900 -> 8/900 | 1.000 |
| T = 1.0 instead of 1.4 (A) | 3 | 1.22 -> 1.50 | +0.28 [-0.46, +0.99] | 0.362 | 7/900 -> 13/900 | 0.260 |
| branched rollouts (C) | 3 | 1.22 -> 1.21 | -0.01 [-0.92, +0.67] | 0.960 | 7/900 -> 8/900 | 1.000 |

## GRPO stage (vs GRPO 200)

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| G = 8 | 3 | 1.42 -> 1.72 | +0.31 [-0.36, +1.12] | 0.377 | 10/900 -> 13/900 | 0.676 |
| G = 32 | 3 | 1.42 -> 1.50 | +0.08 [-0.31, +0.50] | 0.687 | 10/900 -> 9/900 | 1.000 |
| T = 0.7 | 3 | 1.42 -> 1.85 | +0.43 [-0.18, +1.29] | 0.189 | 10/900 -> 10/900 | 1.000 |
| T = 1.4 | 3 | 1.42 -> 1.47 | +0.06 [-0.75, +0.74] | 0.823 | 10/900 -> 10/900 | 1.000 |
| lr 5e-6 | 3 | 1.42 -> 1.39 | -0.03 [-0.99, +0.71] | 0.984 | 10/900 -> 6/900 | 0.452 |
| lr 3e-5 | 3 | 1.42 -> 1.83 | +0.42 [-0.81, +1.65] | 0.448 | 10/900 -> 12/900 | 0.831 |
| hard questions only | 3 | 1.42 -> 1.24 | -0.18 [-1.21, +0.60] | 0.708 | 10/900 -> 8/900 | 0.814 |
| cosine schedule | 3 | 1.42 -> 1.33 | -0.08 [-1.04, +0.65] | 0.922 | 10/900 -> 7/900 | 0.627 |
| KL 0.04 | 3 | 1.42 -> 2.08 | +0.67 [-0.01, +1.43] | 0.059 | 10/900 -> 10/900 | 1.000 |
| 16 questions per step | 3 | 1.42 -> 1.65 | +0.24 [-0.79, +1.33] | 0.603 | 10/900 -> 15/900 | 0.421 |
| positive advantages only | 3 | 1.42 -> 2.15 | +0.74 [+0.08, +1.50] | 0.031 | 10/900 -> 10/900 | 1.000 |
| negative advantages only | 3 | 1.42 -> 1.44 | +0.03 [-0.78, +0.78] | 0.934 | 10/900 -> 10/900 | 1.000 |
| grpo loss (per-answer length) | 3 | 1.42 -> 1.11 | -0.31 [-1.22, +0.36] | 0.410 | 10/900 -> 6/900 | 0.452 |
| Dr. GRPO | 3 | 1.42 -> 1.69 | +0.28 [-0.32, +0.94] | 0.322 | 10/900 -> 11/900 | 1.000 |
| binary reward | 3 | 1.42 -> 1.40 | -0.01 [-0.40, +0.40] | 0.944 | 10/900 -> 8/900 | 0.814 |
| step_partial reward | 3 | 1.42 -> 1.56 | +0.14 [-0.42, +0.82] | 0.702 | 10/900 -> 12/900 | 0.831 |
| first-error credit | 3 | 1.42 -> 1.29 | -0.12 [-0.67, +0.40] | 0.571 | 10/900 -> 8/900 | 0.814 |
| PPO-style reuse, 2 steps per batch (step 400) | 3 | 1.42 -> 1.94 | +0.53 [-0.68, +1.72] | 0.360 | 10/900 -> 14/900 | 0.539 |
| GSPO, 2 steps per batch (step 400) | 3 | 1.42 -> 1.64 | +0.22 [-0.49, +1.10] | 0.598 | 10/900 -> 12/900 | 0.831 |

## LoRA, optimizer, SFT (vs GRPO 200)

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| all modules rank 1 (550k) | 3 | 1.42 -> 1.25 | -0.17 [-1.38, +0.92] | 0.783 | 10/900 -> 8/900 | 0.814 |
| q/v rank 8 (541k) | 3 | 1.42 -> 7.29 | +5.88 [+3.60, +8.18] | 0.000 | 10/900 -> 39/900 | 0.000 |
| attention rank 7 | 3 | 1.42 -> 1.86 | +0.44 [-0.83, +1.81] | 0.486 | 10/900 -> 13/900 | 0.676 |
| MLP rank 2 | 3 | 1.42 -> 2.46 | +1.04 [-0.38, +2.58] | 0.153 | 10/900 -> 20/900 | 0.096 |
| attention rank 1 (135k) | 3 | 1.42 -> 2.04 | +0.62 [-0.47, +1.76] | 0.238 | 10/900 -> 15/900 | 0.421 |
| layers 0-11 only (same budget) | 3 | 1.42 -> 1.88 | +0.46 [-0.54, +1.56] | 0.365 | 10/900 -> 14/900 | 0.539 |
| layers 12-23 only (same budget) | 3 | 1.42 -> 3.44 | +2.03 [+0.54, +3.68] | 0.011 | 10/900 -> 24/900 | 0.023 |
| alpha 16 | 3 | 1.42 -> 1.96 | +0.54 [-0.42, +1.47] | 0.229 | 10/900 -> 12/900 | 0.831 |
| alpha 64 | 3 | 1.42 -> 2.38 | +0.96 [-0.24, +2.12] | 0.102 | 10/900 -> 18/900 | 0.181 |
| LoRA+ (same lr: SFT collapses) | 3 | 1.42 -> 99.67 | +98.25 [+96.94, +99.22] | 0.000 | 10/900 -> 897/900 | 0.000 |
| Muon | 3 | 1.42 -> 2.43 | +1.01 [-0.74, +2.89] | 0.242 | 10/900 -> 20/900 | 0.096 |
| Muon, SFT lr 1e-4 | 3 | 1.42 -> 3.11 | +1.69 [+0.11, +3.46] | 0.040 | 10/900 -> 25/900 | 0.016 |
| SFT batch 16 | 3 | 1.42 -> 1.99 | +0.57 [-0.94, +2.11] | 0.410 | 10/900 -> 17/900 | 0.244 |
| DoRA all_r1 (854k) | 3 | 1.42 -> 1.97 | +0.56 [-0.36, +1.50] | 0.216 | 10/900 -> 14/900 | 0.539 |
| LoRA-FA (A frozen, 559k) | 3 | 1.42 -> 1.72 | +0.31 [-0.90, +1.49] | 0.555 | 10/900 -> 12/900 | 0.831 |
| VeRA r1024 (476k) | 3 | 1.42 -> 2.49 | +1.07 [-0.29, +2.53] | 0.118 | 10/900 -> 12/900 | 0.831 |
| (IA)^3, SFT lr 3e-2 (399k) | 3 | 1.42 -> 4.07 | +2.65 [+0.93, +4.62] | 0.003 | 10/900 -> 30/900 | 0.002 |
| (IA)^3, SFT lr 1e-2 (399k) | 3 | 1.42 -> 2.47 | +1.06 [-0.35, +2.68] | 0.145 | 10/900 -> 18/900 | 0.181 |
| DoRA all_r1 vs LoRA all_r1 | 3 | 1.25 -> 1.97 | +0.72 [-0.18, +1.74] | 0.120 | 8/900 -> 14/900 | 0.283 |

## Traces and prompt (vs GRPO 200)

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| mul traces | 3 | 1.42 -> 1.83 | +0.42 [-0.44, +1.39] | 0.327 | 10/900 -> 15/900 | 0.421 |
| handout prompt | 3 | 1.42 -> 2.01 | +0.60 [-0.38, +1.62] | 0.202 | 10/900 -> 14/900 | 0.539 |

## Trace format, handout example only (vs hybrid)

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| mul | 3 | 2.01 -> 1.97 | -0.04 [-1.22, +1.17] | 0.946 | 14/900 -> 18/900 | 0.593 |
| mul_round | 3 | 2.01 -> 5.24 | +3.22 [+1.15, +5.74] | 0.001 | 14/900 -> 44/900 | 0.000 |
| column | 3 | 2.01 -> 2.21 | +0.19 [-1.21, +1.81] | 0.812 | 14/900 -> 19/900 | 0.483 |
| column_labeled | 3 | 2.01 -> 1.71 | -0.31 [-1.42, +0.76] | 0.569 | 14/900 -> 15/900 | 1.000 |

## SFT data selection (vs B75 recipe)

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| natural sampling: after SFT | 3 | 2.24 -> 2.75 | +0.51 [-0.71, +1.99] | 0.439 | 14/900 -> 18/900 | 0.593 |
| natural sampling: after GRPO 200 | 3 | 1.42 -> 2.00 | +0.58 [-0.96, +2.19] | 0.408 | 10/900 -> 15/900 | 0.421 |
| natural sampling: after T=1.4 step 75 | 3 | 1.07 -> 1.60 | +0.53 [-0.58, +1.94] | 0.392 | 5/900 -> 13/900 | 0.095 |
| EpiSelect: after SFT | 3 | 2.24 -> 2.25 | +0.01 [-1.04, +1.17] | 1.000 | 14/900 -> 13/900 | 1.000 |
| EpiSelect: after GRPO 200 | 3 | 1.42 -> 2.00 | +0.58 [-1.04, +2.46] | 0.507 | 10/900 -> 16/900 | 0.323 |
| EpiSelect: after T=1.4 step 75 | 3 | 1.07 -> 1.62 | +0.56 [-0.56, +1.85] | 0.303 | 5/900 -> 12/900 | 0.142 |
| ADO: after SFT | 3 | 2.24 -> 2.47 | +0.24 [-0.93, +1.36] | 0.657 | 14/900 -> 15/900 | 1.000 |
| ADO: after GRPO 200 | 3 | 1.42 -> 1.86 | +0.44 [-0.92, +1.58] | 0.451 | 10/900 -> 14/900 | 0.539 |
| ADO: after T=1.4 step 75 | 3 | 1.07 -> 1.72 | +0.65 [-0.42, +1.68] | 0.201 | 5/900 -> 15/900 | 0.040 |
| RHO-LOSS: after SFT | 3 | 2.24 -> 2.46 | +0.22 [-0.81, +1.49] | 0.716 | 14/900 -> 16/900 | 0.854 |
| RHO-LOSS: after GRPO 200 | 3 | 1.42 -> 2.43 | +1.01 [+0.04, +2.33] | 0.042 | 10/900 -> 16/900 | 0.323 |
| RHO-LOSS: after T=1.4 step 75 | 3 | 1.07 -> 1.62 | +0.56 [-0.29, +1.63] | 0.215 | 5/900 -> 12/900 | 0.142 |
| Rho-1: after SFT | 3 | 2.24 -> 2.42 | +0.18 [-0.71, +1.08] | 0.679 | 14/900 -> 12/900 | 0.844 |
| Rho-1: after GRPO 200 | 3 | 1.42 -> 1.88 | +0.46 [-0.36, +1.33] | 0.256 | 10/900 -> 13/900 | 0.676 |
| Rho-1: after T=1.4 step 75 | 3 | 1.07 -> 1.19 | +0.12 [-0.62, +0.88] | 0.708 | 5/900 -> 9/900 | 0.422 |
| focal loss: after SFT | 3 | 2.24 -> 15.93 | +13.69 [+10.94, +16.79] | 0.000 | 14/900 -> 13/900 | 1.000 |
| focal loss: after GRPO 200 | 3 | 1.42 -> 2.42 | +1.00 [-0.28, +2.31] | 0.122 | 10/900 -> 13/900 | 0.676 |
| focal loss: after T=1.4 step 75 | 3 | 1.07 -> 1.71 | +0.64 [-0.21, +1.67] | 0.147 | 5/900 -> 12/900 | 0.142 |
| focal loss, rescaled: after SFT | 3 | 2.24 -> 2.54 | +0.31 [-0.97, +1.68] | 0.638 | 14/900 -> 13/900 | 1.000 |
| focal loss, rescaled: after GRPO 200 | 3 | 1.42 -> 1.88 | +0.46 [-0.60, +1.61] | 0.399 | 10/900 -> 12/900 | 0.831 |
| focal loss, rescaled: after T=1.4 step 75 | 3 | 1.07 -> 1.62 | +0.56 [-0.29, +1.46] | 0.198 | 5/900 -> 12/900 | 0.142 |

## SFT data selection (EpiSelect vs natural)

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| after SFT | 3 | 2.75 -> 2.25 | -0.50 [-2.36, +1.11] | 0.572 | 18/900 -> 13/900 | 0.469 |
| after GRPO 200 | 3 | 2.00 -> 2.00 | +0.00 [-1.85, +1.71] | 1.000 | 15/900 -> 16/900 | 1.000 |
| after T=1.4 step 75 | 3 | 1.60 -> 1.62 | +0.03 [-1.46, +1.50] | 0.958 | 13/900 -> 12/900 | 1.000 |

## SFT data (vs full data)

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| SFT on 10% of train: after SFT | 3 | 2.24 -> 44.65 | +42.42 [+37.40, +47.08] | 0.000 | 14/900 -> 300/900 | 0.000 |
| SFT on 25% of train: after SFT | 3 | 2.24 -> 18.50 | +16.26 [+13.00, +19.74] | 0.000 | 14/900 -> 108/900 | 0.000 |
| SFT on 50% of train: after SFT | 3 | 2.24 -> 5.36 | +3.12 [+1.33, +5.17] | 0.001 | 14/900 -> 27/900 | 0.057 |
| SFT on 10% of train: after GRPO 200 | 3 | 1.42 -> 15.72 | +14.31 [+10.11, +18.81] | 0.000 | 10/900 -> 132/900 | 0.000 |
| SFT on 25% of train: after GRPO 200 | 3 | 1.42 -> 6.67 | +5.25 [+3.21, +7.40] | 0.000 | 10/900 -> 54/900 | 0.000 |
| SFT on 50% of train: after GRPO 200 | 3 | 1.42 -> 2.44 | +1.03 [-0.06, +2.18] | 0.065 | 10/900 -> 16/900 | 0.323 |

## SFT data (GRPO gain)

| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p | greedy wrong: baseline -> config | Fisher p |
|---|---|---|---|---|---|---|
| 10% of train: SFT -> GRPO 200 | 3 | 44.65 -> 15.72 | -28.93 [-35.29, -21.65] | 0.000 | 300/900 -> 132/900 | 0.000 |
| 25% of train: SFT -> GRPO 200 | 3 | 18.50 -> 6.67 | -11.83 [-14.96, -9.12] | 0.000 | 108/900 -> 54/900 | 0.000 |
| 50% of train: SFT -> GRPO 200 | 3 | 5.36 -> 2.44 | -2.92 [-4.60, -1.46] | 0.000 | 27/900 -> 16/900 | 0.122 |

How large must a greedy difference be? With 900 answers per configuration and 3 errors in the
baseline (99.7%), Fisher's test reaches p < 0.05 only when the other configuration makes at least
12 errors (98.7%).

