# Ablations

Cells show the mean over seeds; with several seeds, the individual values follow in brackets.
Accuracy is greedy validation accuracy (300 questions; 50 per template). "Sampled error" is the
share of wrong answers among 8 samples per validation question at T=1.0. "Signal" is the share of
GRPO groups whose rewards are not all equal (only those groups give a gradient).

## 0. Compute

LoRA size, GPU and wall-clock training time (training loop only; evaluation excluded).

| Setting | trainable params | GPU | train minutes | peak GiB |
|---|---|---|---|---|
| SFT, 1,800 questions, 3 epochs (mul, walkthrough) | 964,608 | NVIDIA L40S | 1.92 | 29.3 |
| SFT, 1,800 questions, 3 epochs (hybrid, few-shot prompt) | 964,608 | NVIDIA L40S | 4.23 | 19.6 |
| GRPO after SFT, 200 steps, G=16 (walkthrough) | 964,608 | NVIDIA L40S | 19 | 13.2 |
| GRPO after SFT, 200 steps, G=16 (few-shot prompt) | 964,608 | NVIDIA L40S | 44.7 | 14.5 |
| GRPO continuation, 400 steps, T=1.4 | 964,608 | NVIDIA L40S | 91.5 | 17 |
| GRPO continuation, 400 steps, branched G=32 | 964,608 | NVIDIA L40S | 178 | 17.3 |
| GRPO only, 300 steps, G=16 | 964,608 | NVIDIA L40S | 14.9 | 15.6 |
| GRPO, hard set, G=128, 300 steps | 964,608 | NVIDIA L40S | 104 | 15.7 |

## 1. Baselines and training stages

Frozen base model and the supplied baseline (evaluated with our greedy evaluator), then each training stage on all 1,800 training questions (seed 42): mul traces with the walkthrough prompt, then the hybrid traces with the few-shot cases_examples prompt (best setting so far).

| Setting | val | easy | medium | hard | a*b-c |
|---|---|---|---|---|---|
| Base, starter prompt | 46.0 | 96.0 | 39.0 | 3.0 | 0.0 |
| Base, steps prompt | 67.3 | 80.0 | 39.0 | 83.0 | 66.0 |
| Base, partials prompt | 49.7 | 87.0 | 3.0 | 59.0 | 18.0 |
| Supplied GRPO baseline (q/v r8, starter script) | 45.3 | 96.0 | 38.0 | 2.0 | 0.0 |
| GRPO only, steps prompt (300 steps) | 94.0 | 99.0 | 100.0 | 83.0 | 66.0 |
| SFT only (mul traces) | 99.0 | 100.0 | 99.0 | 98.0 | 96.0 |
| SFT + GRPO 25 steps | 99.3 | 100.0 | 99.0 | 99.0 | 98.0 |
| SFT + GRPO 200 steps | 97.7 | 100.0 | 98.0 | 95.0 | 90.0 |
| Hybrid traces + few-shot prompt: SFT only | 98.3 | 100.0 | 100.0 | 95.0 | 90.0 |
| Hybrid: SFT + GRPO 200 steps | 99.3 | 100.0 | 100.0 | 98.0 | 96.0 |
| Hybrid: + GRPO T=1.4, step 75 (current best submission) | 99.7 | 100.0 | 100.0 | 99.0 | 98.0 |

## 2. LoRA placement (GRPO only, no SFT)

1,500 training questions (train_pool), steps prompt, G=16, seed 42. attn1_mlp2 = rank 1 on q/k/v/o and rank 2 on gate/up/down (964,608 parameters); starter_qv_r8 = rank 8 on q and v (540,672 parameters).

| Setting | params | best val | best step | val @300 | holdout @300 |
|---|---|---|---|---|---|
| starter_qv_r8, lr 2e-5 | 540,672 | 94.7 | 225 | 94.0 | 93.3 |
| starter_qv_r8, lr 2e-4 | 540,672 | 94.7 | 300 | 94.7 | 91.7 |
| attn1_mlp2, lr 1e-5 | 964,608 | 94.0 | 25 | 93.0 | 92.0 |
| attn1_mlp2, lr 3e-5 | 964,608 | 94.0 | 25 | 93.0 | 91.3 |
| attn1_mlp2, lr 1e-4 | 964,608 | 89.0 | 200 | 79.0 | 79.7 |

## 3. SFT learning rate and epochs

mul traces, walkthrough prompt, train_pool, batch 32. lr 3e-4 has 3 seeds.

| Setting | val | a*b-c | holdout | sampled err |
|---|---|---|---|---|
| lr 1e-4, 3 epochs | 98.0 | 90.0 | 98.3 | - |
| lr 3e-4, 3 epochs | 99.1 (99.7/99.0/98.7) | 96.0 (98.0/96.0/94.0) | 98.8 (100.0/98.7/97.7) | 1.8 (1.6/1.7/2.0) |
| lr 1e-3, 3 epochs | 96.3 | 82.0 | 98.0 | - |
| lr 3e-4, 5 epochs | 98.7 | 94.0 | 99.3 | 1.7 |

## 4. Oversampling a*b-c in SFT

Same as the lr 3e-4 row of section 3, with a*b-c questions repeated 2 or 3 times.

| Setting | val | a*b-c | holdout | sampled err |
|---|---|---|---|---|
| x1 | 99.1 (99.7/99.0/98.7) | 96.0 (98.0/96.0/94.0) | 98.8 (100.0/98.7/97.7) | 1.8 (1.6/1.7/2.0) |
| x2 | 98.3 | 94.0 | 98.3 | 1.9 |
| x3 | 98.4 (99.0/98.0/98.3) | 92.7 (94.0/92.0/92.0) | 98.3 (98.7/98.7/97.7) | 1.7 (1.1/2.0/1.9) |

## 5. System prompt used for SFT

mul traces, train_pool, 3 seeds, SFT only. The prompt is used for training and inference.

| Setting | val | a*b-c | holdout | sampled err |
|---|---|---|---|---|
| walkthrough (default) | 99.1 (99.7/99.0/98.7) | 96.0 (98.0/96.0/94.0) | 98.8 (100.0/98.7/97.7) | 1.8 (1.6/1.7/2.0) |
| walkthrough_columns (column rules) | 97.6 (97.3/97.0/98.3) | 90.0 (88.0/88.0/94.0) | 98.8 (99.3/97.7/99.3) | 3.1 (3.2/3.2/2.7) |
| walkthrough_careful (check rule) | 98.0 (98.0/98.0/98.0) | 90.7 (92.0/88.0/92.0) | 97.8 (98.0/97.7/97.7) | 2.7 (2.7/3.2/2.2) |
| walkthrough_full (numbered rules) | 97.9 (98.3/97.7/97.7) | 90.7 (92.0/88.0/92.0) | 98.6 (98.7/97.7/99.3) | 3.0 (2.4/3.5/3.0) |
| minimal (format only) | 98.4 (98.0/99.0/98.3) | 93.3 (92.0/94.0/94.0) | 99.1 (99.0/98.7/99.7) | 2.3 (2.7/2.1/2.0) |

## 6. Inference-only prompt swap

Models trained with the walkthrough prompt, evaluated with another prompt (no retraining).

| Setting | base model | SFT seed 42 | SFT seed 1 | SFT seed 2 | SFT+GRPO (v3 step 175) |
|---|---|---|---|---|---|
| walkthrough | 37.7 | 99.7 | 99.0 | 98.7 | 99.7 |
| walkthrough_columns | 28.7 | 99.7 | 99.0 | 99.0 | 99.7 |
| walkthrough_careful | 32.7 | 99.3 | 99.0 | 98.7 | 99.7 |
| walkthrough_full | 38.7 | 99.7 | 99.0 | 99.0 | 99.7 |
| minimal | 40.0 | 97.7 | 98.7 | 98.3 | 97.7 |

## 7. Trace format (full pipeline)

SFT on all 1,800 questions (lr 3e-4, 3 epochs), then GRPO (G=16, T=1.0, lr 1e-5, 200 steps), 3 seeds. Each format uses its matching prompt.

| Setting | SFT (step 0) | GRPO 25 | GRPO 200 | a*b-c @200 | sampled err @0 | sampled err @25 | sampled err @200 |
|---|---|---|---|---|---|---|---|
| mul (walkthrough) | 98.6 (99.0/98.3/98.3) | 98.8 (99.3/98.0/99.0) | 98.0 (97.7/98.0/98.3) | 90.0 (90.0/90.0/90.0) | 2.0 (1.7/2.2/2.1) | 1.9 (1.4/2.7/1.7) | 2.0 (2.2/1.9/1.8) |
| mul_sub (walkthrough_sub) | 98.0 (97.3/99.0/97.7) | 98.4 (98.3/98.7/98.3) | 98.3 (97.3/98.7/99.0) | 92.7 (90.0/94.0/94.0) | 3.6 (4.6/3.0/3.2) | 3.1 (3.8/3.1/2.5) | 2.4 (3.3/2.0/1.9) |
| mul_sub_add (walkthrough_sub_add) | 97.7 (97.7/97.7/97.7) | 97.3 (97.0/98.3/96.7) | 97.8 (98.0/98.0/97.3) | 86.7 (88.0/88.0/84.0) | 4.0 (4.5/4.1/3.2) | 3.7 (4.2/3.5/3.5) | 2.8 (2.5/3.0/2.9) |
| mul_round (walkthrough) | 94.8 (95.3/95.7/93.3) | 94.9 (95.3/95.0/94.3) | 95.1 (97.0/93.3/95.0) | 70.7 (82.0/60.0/70.0) | 6.8 (5.6/7.0/7.8) | 6.2 (5.2/6.0/7.5) | 5.2 (3.5/6.7/5.5) |
| column (walkthrough) | 97.7 (98.3/96.3/98.3) | 97.8 (98.7/96.7/98.0) | 97.9 (98.7/96.7/98.3) | 89.3 (94.0/80.0/94.0) | 2.6 (1.5/4.4/1.9) | 2.7 (2.1/3.9/2.2) | 2.2 (1.4/3.6/1.6) |
| column_labeled (walkthrough) | 98.0 (98.7/98.0/97.3) | 98.3 (98.3/98.0/98.7) | 98.3 (98.7/98.3/98.0) | 91.3 (94.0/90.0/90.0) | 2.4 (1.7/2.8/2.8) | 2.4 (2.3/2.5/2.2) | 1.7 (1.4/1.6/2.2) |
| hybrid (cases_examples, few-shot) | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/98.7/99.0) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.9/1.8) | 1.4 (0.8/2.3/1.1) |

## 8. Few-shot examples x trace format (full pipeline, 2x2)

Handout example only vs one training example per template (six) in the system prompt. Same pipeline as section 7.

| Setting | SFT (step 0) | GRPO 25 | GRPO 200 | a*b-c @200 | sampled err @0 | sampled err @25 | sampled err @200 |
|---|---|---|---|---|---|---|---|
| mul, handout example (walkthrough) | 98.6 (99.0/98.3/98.3) | 98.8 (99.3/98.0/99.0) | 98.0 (97.7/98.0/98.3) | 90.0 (90.0/90.0/90.0) | 2.0 (1.7/2.2/2.1) | 1.9 (1.4/2.7/1.7) | 2.0 (2.2/1.9/1.8) |
| mul, six examples (cases_examples_mul) | 98.7 (99.3/97.7/99.0) | 98.1 (99.0/96.3/99.0) | 98.3 (98.7/97.0/99.3) | 90.7 (94.0/82.0/96.0) | 2.3 (1.8/3.3/1.7) | 2.5 (2.0/4.0/1.6) | 1.8 (1.6/2.8/1.1) |
| hybrid, handout example (cases_handout) | 98.2 (99.7/98.0/97.0) | 98.3 (99.7/98.3/97.0) | 98.4 (99.0/98.3/98.0) | 91.3 (96.0/90.0/88.0) | 2.5 (1.7/3.1/2.7) | 2.2 (1.4/2.8/2.5) | 2.0 (1.5/2.3/2.2) |
| hybrid, six examples (cases_examples) | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/98.7/99.0) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.9/1.8) | 1.4 (0.8/2.3/1.1) |

## 9. GRPO after SFT: learning rate

From the train_pool SFT adapter (seed 42), G=16, T=1.0, 200 steps; holdout = 300 held-out training questions.

| Setting | SFT | val @25 | val @200 | best val | holdout @200 |
|---|---|---|---|---|---|
| lr 1e-5 | 99.7 | 99.3 | 99.3 | 99.7 | 98.7 |
| lr 3e-5 | 99.7 | 99.3 | 96.0 | 99.7 | 94.3 |

## 10. GRPO on hard questions, group size and credit assignment

From the train_pool SFT adapter (seed 42), lr 1e-5. Hard set = 108 questions with pass rate < 1 in a 32-sample profile. first_error = only tokens up to the first wrong step get credit.

| Setting | best val | val last | holdout last | sampled err (val) | sampled err (holdout) |
|---|---|---|---|---|---|
| full pool, G=16, 200 steps | 99.7 | 99.3 | 98.7 | 0.7 | 1.2 |
| targeted (pass-rate filter), G=16 | 99.7 | 99.3 | 99.3 | 0.8 | 1.3 |
| hard set, G=64, outcome credit, 100 steps | 99.8 (100.0/99.7) | 99.0 (99.3/98.7) | 99.8 (100.0/99.7) | 0.8 (0.7/0.9) | 0.7 (0.5/0.9) |
| hard set, G=64, first-error credit, 100 steps | 99.7 (99.7/99.7) | 98.8 (98.7/99.0) | 99.5 (99.0/100.0) | 0.9 (1.0/0.7) | 1.0 (1.2/0.7) |
| hard set, G=128, 300 steps | 99.7 | 99.3 | 100.0 | 0.8 | 0.5 |
| full pool, G=64, 400 steps | 99.7 | 99.0 | 99.3 | 1.0 | 1.2 |

## 11. Continuing GRPO from the hybrid model (step 200)

lr 1e-5, G=16 (branched: G=32 on prefixes of the reference trace cut before risky steps). Seed 42 ran 400 steps, seeds 1 and 2 ran 200. Step 0 = the GRPO step-200 checkpoint.

| Setting | val @0 | val @100 | val @200 | best val | a*b-c @200 | sampled err @100 | sampled err @200 | signal 1-50 | signal 150-200 |
|---|---|---|---|---|---|---|---|---|---|
| A: T=1.0 | 98.9 (99.3/98.0/99.3) | 97.8 (98.3/96.3/98.7) | 98.6 (98.3/98.0/99.3) | 99.2 (99.7/98.3/99.7) | 91.3 (90.0/88.0/96.0) | 2.2 (1.9/3.5/1.2) | 1.5 (1.3/2.1/1.1) | 1.5 (1.2/1.2/2.0) | 1.5 (1.5/1.8/1.2) |
| B: T=1.4 | 98.9 (99.3/98.0/99.3) | 99.1 (99.0/98.7/99.7) | 99.2 (99.3/98.7/99.7) | 99.4 (99.7/99.0/99.7) | 95.3 (96.0/92.0/98.0) | 1.2 (1.2/1.6/0.9) | 1.2 (1.0/1.9/0.7) | 18.9 (18.5/17.8/20.5) | 8.5 (8.0/7.8/9.8) |
| C: branched, T=1.4 | 98.9 (99.3/98.0/99.3) | 99.2 (99.3/99.0/99.3) | 99.1 (99.0/98.7/99.7) | 99.4 (99.7/99.0/99.7) | 94.7 (94.0/92.0/98.0) | 1.1 (1.1/1.4/0.9) | 1.2 (1.3/1.3/1.0) | 25.3 (25.0/21.0/30.0) | 8.8 (9.5/7.0/10.0) |
| D: Dr. GRPO, T=1.4 | 98.9 (99.3/98.0/99.3) | 98.8 (98.7/98.7/99.0) | 99.1 (99.7/99.0/98.7) | 99.3 (99.7/99.0/99.3) | 94.7 (98.0/94.0/92.0) | 1.4 (1.2/2.0/1.0) | 1.2 (0.7/1.3/1.5) | 18.6 (17.2/16.2/22.2) | 7.7 (6.5/8.0/8.5) |

## 12. GRPO loss normalization (length and std)

Hybrid GRPO step-200 models, T=1.4. Within a seed every row uses the same training seed (142, 101, 102 for seeds 42, 1, 2), so the first rollouts are identical. bnpo = mean over all tokens of a micro-batch; grpo = mean per answer, then over answers (short answers weigh more per token); dr_grpo = sum / (answers x 128). scale = divide advantages by the group std. The grpo-loss row has seed 42 only.

| Setting | val @0 | val @100 | val @200 | best val | a*b-c @200 | sampled err @100 | sampled err @200 | signal 1-50 | signal 150-200 |
|---|---|---|---|---|---|---|---|---|---|
| bnpo, scale (= B) | 98.9 (99.3/98.0/99.3) | 99.1 (99.0/98.7/99.7) | 99.2 (99.3/98.7/99.7) | 99.4 (99.7/99.0/99.7) | 95.3 (96.0/92.0/98.0) | 1.2 (1.2/1.6/0.9) | 1.2 (1.0/1.9/0.7) | 18.9 (18.5/17.8/20.5) | 8.5 (8.0/7.8/9.8) |
| bnpo, no scale | 98.9 (99.3/98.0/99.3) | 99.4 (99.3/99.0/100.0) | 99.3 (100.0/98.3/99.7) | 99.7 (100.0/99.0/100.0) | 96.0 (100.0/90.0/98.0) | 0.9 (1.0/1.2/0.6) | 1.0 (0.7/1.8/0.6) | 19.7 (18.5/18.5/22.0) | 6.4 (6.2/6.5/6.5) |
| grpo (per-answer length), scale | 99.3 | 98.7 | 98.7 | 99.7 | 92.0 | 1.5 | 1.0 | 15.0 | 7.2 |
| dr_grpo, scale | 98.9 (99.3/98.0/99.3) | 99.2 (99.0/99.0/99.7) | 99.7 (100.0/99.3/99.7) | 99.7 (100.0/99.3/99.7) | 98.0 (100.0/96.0/98.0) | 0.9 (0.9/1.3/0.5) | 0.8 (0.5/1.3/0.5) | 19.4 (19.2/16.5/22.5) | 7.3 (7.2/7.0/7.8) |
| dr_grpo, no scale (= D, Dr. GRPO) | 98.9 (99.3/98.0/99.3) | 98.8 (98.7/98.7/99.0) | 99.1 (99.7/99.0/98.7) | 99.3 (99.7/99.0/99.3) | 94.7 (98.0/94.0/92.0) | 1.4 (1.2/2.0/1.0) | 1.2 (0.7/1.3/1.5) | 18.6 (17.2/16.2/22.2) | 7.7 (6.5/8.0/8.5) |

## 13. Optimizer (full pipeline)

Hybrid traces, cases_examples prompt, SFT (lr 3e-4) then GRPO (lr 1e-5, 200 steps), 3 seeds; the same optimizer in both stages. Muon: orthogonalized momentum with AdamW-matched update RMS (same learning rates unless noted). LoRA+: AdamW with 16x the learning rate on the B matrices.

| Setting | SFT (step 0) | GRPO 25 | GRPO 200 | a*b-c @200 | sampled err @0 | sampled err @25 | sampled err @200 |
|---|---|---|---|---|---|---|---|
| AdamW (reference) | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/98.7/99.0) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.9/1.8) | 1.4 (0.8/2.3/1.1) |
| Muon | 98.1 (97.0/99.0/98.3) | 97.9 (96.7/98.7/98.3) | 97.8 (97.0/98.3/98.0) | 88.7 (86.0/90.0/90.0) | 2.5 (3.3/1.9/2.3) | 2.7 (3.4/1.7/3.0) | 2.4 (3.2/1.5/2.5) |
| Muon, SFT lr 1e-4 | 99.0 (99.0/99.0/99.0) | 98.0 (98.3/97.7/98.0) | 97.2 (96.7/97.0/98.0) | 90.0 (88.0/92.0/90.0) | 2.7 (2.7/2.7/2.6) | 3.2 (3.5/3.4/2.7) | 3.1 (3.4/2.7/3.2) |
| LoRA+ | 0.3 (0.3/0.0/0.7) | 0.7 (0.3/1.0/0.7) | 0.3 (0.3/0.3/0.3) | 0.0 (0.0/0.0/0.0) | 99.8 (99.9/99.9/99.7) | 99.7 (99.7/99.9/99.5) | 99.7 (99.7/99.8/99.6) |

## 14. Optimizer learning rate (SFT only, seed 42)

Hybrid traces, cases_examples prompt, SFT on all 1,800 questions, 3 epochs.

| Setting | val | a*b-c |
|---|---|---|
| AdamW, lr 3e-4 | 98.3 | 90.0 |
| Muon, lr 1e-4 | 99.0 | 94.0 |
| Muon, lr 3e-4 | 97.0 | 84.0 |
| Muon, lr 1e-3 | 96.7 | 80.0 |
| LoRA+, lr 1e-4 | 96.0 | 80.0 |
| LoRA+, lr 3e-4 | 0.3 | 0.0 |
| LoRA+, lr 1e-3 | 0.0 | 0.0 |

## 15. LoRA rank, alpha and placement (full pipeline)

Same pipeline as section 13 with AdamW. The update of an adapter is scaled by alpha / rank. attn1_mlp2: rank 1 on q/k/v/o, rank 2 on gate/up/down (964,608 parameters); attn_r7: rank 7 on q/k/v/o only (946,176); mlp_r2: rank 2 on gate/up/down only (829,440); all_r1: rank 1 on all seven (549,888); starter_qv_r8: the starter's rank 8 on q/v, alpha 16 (540,672); attn_r1: rank 1 on q/k/v/o only (135,168); layers 0-11 / 12-23: attn1_mlp2 with doubled ranks on half the layers, alpha 64 so each module's alpha / rank equals attn1_mlp2's (964,608).

| Setting | params | SFT (step 0) | GRPO 25 | GRPO 200 | a*b-c @200 | sampled err @0 | sampled err @25 | sampled err @200 |
|---|---|---|---|---|---|---|---|---|
| attn1_mlp2, alpha 32 (reference) | 964,608 (964,608/964,608/964,608) | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/98.7/99.0) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.9/1.8) | 1.4 (0.8/2.3/1.1) |
| all_r1 (about half the parameters) | 549,888 (549,888/549,888/549,888) | 99.0 (99.0/99.3/98.7) | 98.8 (98.0/98.7/99.7) | 99.1 (99.3/98.3/99.7) | 95.3 (96.0/92.0/98.0) | 2.4 (2.5/2.3/2.5) | 2.3 (2.9/2.2/1.8) | 1.2 (1.3/1.4/1.0) |
| starter_qv_r8 (starter layout) | 540,672 (540,672/540,672/540,672) | 94.6 (95.7/94.7/93.3) | 94.6 (94.7/95.0/94.0) | 95.7 (97.3/96.0/93.7) | 93.3 (98.0/92.0/90.0) | 10.2 (10.4/9.3/11.0) | 9.7 (9.8/9.0/10.1) | 7.3 (6.8/6.7/8.3) |
| attn1_mlp2, alpha 16 | 964,608 (964,608/964,608/964,608) | 98.7 (98.7/98.7/98.7) | 98.8 (98.7/98.7/99.0) | 98.7 (99.3/98.3/98.3) | 92.7 (96.0/92.0/90.0) | 2.4 (2.1/2.7/2.2) | 2.2 (2.2/2.7/1.7) | 2.0 (1.4/2.5/2.0) |
| attn1_mlp2, alpha 64 | 964,608 (964,608/964,608/964,608) | 97.6 (97.7/97.0/98.0) | 97.2 (97.3/96.3/98.0) | 98.0 (99.0/97.3/97.7) | 88.7 (94.0/84.0/88.0) | 3.3 (3.3/3.4/3.0) | 3.4 (2.7/4.5/3.0) | 2.4 (1.6/2.8/2.7) |
| attn_r7 (attention only) | 946,176 (946,176/946,176/946,176) | 98.4 (99.3/98.7/97.3) | 98.2 (98.7/99.0/97.0) | 98.6 (99.3/98.7/97.7) | 93.3 (96.0/92.0/92.0) | 3.1 (2.4/3.0/3.9) | 2.8 (2.0/2.7/3.5) | 1.9 (1.2/1.7/2.6) |
| mlp_r2 (MLP only) | 829,440 (829,440/829,440/829,440) | 98.8 (99.0/98.3/99.0) | 98.7 (99.0/98.3/98.7) | 97.8 (98.3/97.7/97.3) | 90.7 (92.0/88.0/92.0) | 2.3 (2.4/2.4/2.2) | 2.4 (2.6/2.2/2.4) | 2.5 (2.1/2.1/3.2) |
| attn_r1 (attention only, no budget transfer) | 135,168 (135,168/135,168/135,168) | 98.1 (98.3/98.7/97.3) | 98.4 (98.7/98.7/98.0) | 98.3 (98.3/98.3/98.3) | 90.7 (92.0/90.0/90.0) | 2.9 (2.9/2.5/3.4) | 2.6 (2.9/2.3/2.5) | 2.0 (2.3/2.3/1.5) |
| attn r2 + MLP r4 on layers 0-11 only | 964,608 (964,608/964,608/964,608) | 98.7 (98.7/99.3/98.0) | 98.6 (98.0/99.3/98.3) | 98.4 (98.3/98.0/99.0) | 92.0 (90.0/90.0/96.0) | 2.3 (2.7/1.4/2.9) | 2.0 (2.0/1.4/2.6) | 1.9 (2.1/2.3/1.2) |
| attn r2 + MLP r4 on layers 12-23 only | 964,608 (964,608/964,608/964,608) | 97.2 (97.3/97.7/96.7) | 97.1 (98.0/97.0/96.3) | 97.3 (97.7/97.3/97.0) | 93.3 (92.0/92.0/96.0) | 5.1 (4.7/4.4/6.2) | 4.3 (3.8/3.7/5.4) | 3.4 (3.1/3.2/4.0) |

## 16. Batch size, schedule and KL penalty

SFT batch: full pipeline with SFT batch 16 instead of 32. The GRPO rows restart GRPO from the same three SFT adapters as the reference, with the same seed, changing one setting. KL: penalty towards the reference policy, which for a LoRA model in TRL is the base model (adapters off).

| Setting | SFT (step 0) | GRPO 25 | GRPO 200 | a*b-c @200 | sampled err @0 | sampled err @25 | sampled err @200 |
|---|---|---|---|---|---|---|---|
| reference (SFT batch 32; GRPO constant lr, 8 questions/step, no KL) | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/98.7/99.0) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.9/1.8) | 1.4 (0.8/2.3/1.1) |
| SFT batch 16 | 98.1 (96.7/99.3/98.3) | 98.6 (97.0/99.7/99.0) | 98.1 (97.0/99.3/98.0) | 90.0 (86.0/96.0/88.0) | 2.2 (3.1/1.6/1.9) | 2.2 (3.2/1.5/1.7) | 2.0 (2.7/1.7/1.6) |
| GRPO cosine learning-rate decay | 98.4 (98.3/98.7/98.3) | 98.3 (98.3/98.3/98.3) | 99.2 (99.0/99.3/99.3) | 95.3 (94.0/96.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.2 (2.2/2.4/1.9) | 1.3 (1.4/1.7/1.0) |
| GRPO 16 questions per step (256 answers) | 98.4 (98.3/98.7/98.3) | 98.9 (99.0/98.7/99.0) | 98.3 (98.0/98.7/98.3) | 90.0 (88.0/92.0/90.0) | 2.2 (2.2/2.7/1.9) | 1.7 (1.5/2.0/1.5) | 1.7 (2.1/1.7/1.2) |
| GRPO KL penalty beta = 0.04 | 98.4 (98.3/98.7/98.3) | 98.6 (98.0/98.7/99.0) | 98.9 (99.3/98.7/98.7) | 94.7 (96.0/92.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.1 (2.1/2.6/1.6) | 2.1 (1.5/3.1/1.6) |

## 17. GRPO without SFT: KL, curriculum, reward and optimizer

From the base model with the steps prompt (the starter-like setting), all 1,800 questions, G=16, lr 1e-5, 300 steps, 3 seeds. Curriculum: easy, then medium, then hard questions, then a mix. Rewards: starter = 1 correct / 0.1 valid but wrong / 0 invalid; binary = 1 / 0; step_partial = starter plus up to 0.4 for the share of arithmetically correct steps in a wrong answer.

| Setting | val @50 | val @300 | best val | a*b-c @300 | sampled err @300 |
|---|---|---|---|---|---|
| reference (starter reward, AdamW, shuffled, no KL) | 94.1 (93.7/93.3/95.3) | 93.6 (94.0/93.3/93.3) | 95.1 (95.3/94.7/95.3) | 65.3 (66.0/66.0/64.0) | 6.7 (6.5/7.1/6.5) |
| KL penalty beta = 0.04 | 94.8 (94.7/94.7/95.0) | 94.1 (94.3/93.3/94.7) | 95.3 (95.3/94.7/96.0) | 65.3 (66.0/60.0/70.0) | 6.4 (6.2/6.4/6.8) |
| curriculum easy -> hard | 80.9 (81.3/80.7/80.7) | 94.0 (94.0/94.7/93.3) | 94.8 (94.7/95.0/94.7) | 66.0 (66.0/72.0/60.0) | 6.3 (6.2/6.2/6.5) |
| binary reward | 94.6 (94.0/95.0/94.7) | 94.6 (94.3/94.3/95.0) | 95.3 (95.0/95.3/95.7) | 69.3 (68.0/68.0/72.0) | 6.1 (6.2/6.0/6.1) |
| step_partial reward | 94.0 (93.7/93.7/94.7) | 94.2 (93.7/94.0/95.0) | 94.9 (94.7/94.7/95.3) | 67.3 (64.0/66.0/72.0) | 6.1 (5.9/6.5/6.0) |
| Muon | 94.1 (94.7/93.7/94.0) | 94.8 (93.7/95.0/95.7) | 95.3 (95.0/95.3/95.7) | 70.0 (66.0/70.0/74.0) | 6.0 (7.1/5.3/5.7) |

## 18. Combining what helped: cosine GRPO, then a T=1.4 continuation

Step 0 = the step-200 checkpoint of the first GRPO stage, with a constant or a cosine learning rate (section 16). The continuation runs 200 steps at T=1.4 with a constant lr 1e-5, training seeds 142, 101, 102. Seed 42 of the constant-lr B row ran 400 steps.

| Setting | val @0 | val @100 | val @200 | best val | a*b-c @200 | sampled err @100 | sampled err @200 | signal 1-50 | signal 150-200 |
|---|---|---|---|---|---|---|---|---|---|
| constant-lr GRPO, then bnpo with scale (= B) | 98.9 (99.3/98.0/99.3) | 99.1 (99.0/98.7/99.7) | 99.2 (99.3/98.7/99.7) | 99.4 (99.7/99.0/99.7) | 95.3 (96.0/92.0/98.0) | 1.2 (1.2/1.6/0.9) | 1.2 (1.0/1.9/0.7) | 18.9 (18.5/17.8/20.5) | 8.5 (8.0/7.8/9.8) |
| constant-lr GRPO, then dr_grpo with scale | 98.9 (99.3/98.0/99.3) | 99.2 (99.0/99.0/99.7) | 99.7 (100.0/99.3/99.7) | 99.7 (100.0/99.3/99.7) | 98.0 (100.0/96.0/98.0) | 0.9 (0.9/1.3/0.5) | 0.8 (0.5/1.3/0.5) | 19.4 (19.2/16.5/22.5) | 7.3 (7.2/7.0/7.8) |
| cosine GRPO, then bnpo with scale | 99.2 (99.0/99.3/99.3) | 99.4 (99.3/99.3/99.7) | 99.3 (99.7/98.7/99.7) | 99.6 (99.7/99.3/99.7) | 96.0 (98.0/92.0/98.0) | 0.9 (1.0/1.0/0.7) | 1.2 (0.7/2.0/1.0) | 20.2 (20.2/18.8/21.8) | 9.2 (10.0/7.5/10.0) |
| cosine GRPO, then dr_grpo with scale | 99.2 (99.0/99.3/99.3) | 99.2 (99.0/99.3/99.3) | 98.8 (99.0/98.0/99.3) | 99.4 (99.3/99.3/99.7) | 92.7 (94.0/88.0/96.0) | 1.2 (1.2/1.6/1.0) | 1.2 (1.0/1.7/1.0) | 21.2 (18.2/19.5/25.8) | 7.9 (8.5/7.8/7.5) |

## 19. GRPO group size, temperature, learning rate and training questions

Each row restarts the 200-step GRPO stage from the same three SFT adapters as the reference, with the same seed, changing one setting (8 questions per step throughout, so G=32 samples twice as many answers as G=16). Signal = share of groups whose rewards are not all equal. Hard only = the 600 hard training questions (a*b-c and (a-b)*d), seen about 2.7 times each instead of 0.9.

| Setting | SFT (step 0) | GRPO 25 | GRPO 200 | a*b-c @200 | sampled err @0 | sampled err @25 | sampled err @200 | signal 1-50 | signal 150-200 | train minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| reference (G=16, T=1.0, lr 1e-5, all questions) | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/98.7/99.0) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.9/1.8) | 1.4 (0.8/2.3/1.1) | 5.6 (5.0/5.5/6.2) | 2.7 (2.5/2.8/2.8) | 44.6 (44.7/44.5/44.5) |
| group size G=8 | 98.4 (98.3/98.7/98.3) | 98.6 (98.0/99.0/98.7) | 98.6 (99.0/98.3/98.3) | 91.3 (94.0/90.0/90.0) | 2.2 (2.2/2.7/1.9) | 1.9 (2.2/2.0/1.5) | 1.7 (1.0/2.4/1.8) | 4.1 (3.5/4.8/4.0) | 2.3 (1.8/2.2/2.8) | 27.1 (25.3/25.4/30.5) |
| group size G=32 | 98.4 (98.3/98.7/98.3) | 98.8 (98.3/99.0/99.0) | 99.0 (99.3/98.3/99.3) | 94.0 (96.0/90.0/96.0) | 2.2 (2.2/2.7/1.9) | 1.9 (1.9/2.2/1.7) | 1.5 (1.2/2.2/1.2) | 8.6 (9.2/7.8/8.8) | 3.2 (3.2/3.2/3.0) | 85.7 (84.8/85.4/87) |
| temperature 0.7 | 98.4 (98.3/98.7/98.3) | 98.1 (97.3/98.3/98.7) | 98.9 (99.3/98.7/98.7) | 93.3 (96.0/92.0/92.0) | 2.2 (2.2/2.7/1.9) | 2.2 (2.2/2.4/2.0) | 1.8 (1.1/2.3/2.1) | 2.8 (3.2/2.8/2.5) | 2.2 (2.2/2.8/1.5) | 44.7 (44.6/44.6/44.7) |
| temperature 1.4 | 98.4 (98.3/98.7/98.3) | 98.8 (98.3/98.7/99.3) | 98.9 (99.3/98.3/99.0) | 94.0 (96.0/90.0/96.0) | 2.2 (2.2/2.7/1.9) | 1.7 (1.6/2.1/1.4) | 1.5 (1.0/2.1/1.3) | 26.8 (24.0/28.2/28.2) | 8.8 (10.2/7.0/9.2) | 46.3 (46.4/46.3/46.2) |
| lr 5e-6 | 98.4 (98.3/98.7/98.3) | 98.7 (98.7/98.7/98.7) | 99.3 (99.7/99.0/99.3) | 96.0 (98.0/94.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.1 (2.1/2.2/1.9) | 1.4 (1.4/1.6/1.2) | 6.2 (5.5/6.8/6.2) | 3.3 (3.5/2.8/3.8) | 46.8 (44.7/45.3/50.4) |
| lr 3e-5 | 98.4 (98.3/98.7/98.3) | 97.9 (96.0/99.3/98.3) | 98.7 (98.7/98.7/98.7) | 92.7 (94.0/92.0/92.0) | 2.2 (2.2/2.7/1.9) | 2.6 (3.9/1.8/2.0) | 1.8 (1.7/1.7/2.1) | 6.0 (6.5/5.8/5.8) | 4.2 (4.8/4.2/3.8) | 46.6 (44.6/44.9/50.3) |
| hard questions only | 98.4 (98.3/98.7/98.3) | 98.7 (98.7/98.7/98.7) | 99.1 (99.3/99.0/99.0) | 94.7 (96.0/94.0/94.0) | 2.2 (2.2/2.7/1.9) | 1.8 (1.8/2.0/1.5) | 1.2 (1.2/1.3/1.2) | 12.6 (11.0/13.0/13.8) | 4.8 (4.5/5.0/4.8) | 47.1 (46.7/47.6/46.9) |

## 20. SFT data: does GRPO gain more after a weaker SFT?

SFT on a fraction of the training questions (stratified by template; for each seed the smaller sets are subsets of the larger ones), with the usual 3 epochs, so fewer SFT steps too. GRPO then trains 200 steps on all 1,800 questions with the reference recipe. Step 0 = the SFT adapter.

| Setting | SFT (step 0) | GRPO 25 | GRPO 200 | a*b-c @200 | sampled err @0 | sampled err @25 | sampled err @200 | signal 1-50 | signal 150-200 |
|---|---|---|---|---|---|---|---|---|---|
| SFT on 10% (180 questions) | 66.7 (62.3/65.0/72.7) | 70.0 (65.0/72.7/72.3) | 85.3 (86.7/87.0/82.3) | 86.7 (90.0/88.0/82.0) | 44.7 (46.6/47.3/40.1) | 34.3 (36.1/36.3/30.4) | 15.7 (14.7/13.5/18.9) | 65.2 (71.2/72.8/51.7) | 28.1 (27.0/28.0/29.2) |
| SFT on 25% (450 questions) | 88.0 (87.3/88.3/88.3) | 87.3 (87.3/89.0/85.7) | 94.0 (94.3/93.7/94.0) | 84.7 (82.0/88.0/84.0) | 18.5 (20.5/16.8/18.2) | 16.5 (16.5/15.3/17.8) | 6.7 (6.4/6.5/7.0) | 43.4 (45.0/44.2/41.0) | 16.1 (15.8/16.8/15.8) |
| SFT on 50% (900 questions) | 97.0 (98.3/94.3/98.3) | 97.6 (99.0/95.7/98.0) | 98.2 (98.0/97.7/99.0) | 91.3 (92.0/86.0/96.0) | 5.4 (4.9/7.5/3.7) | 4.3 (4.0/6.1/2.6) | 2.4 (2.6/3.5/1.3) | 14.1 (17.2/14.5/10.5) | 6.2 (7.2/6.0/5.2) |
| SFT on 100% (reference) | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/98.7/99.0) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.9/1.8) | 1.4 (0.8/2.3/1.1) | 5.6 (5.0/5.5/6.2) | 2.7 (2.5/2.8/2.8) |

## 21. Which half of the GRPO signal matters: positive or negative advantages

Each row restarts the 200-step GRPO stage from the reference SFT adapters. Positive only: advantages below zero are set to zero, so only answers better than their group's mean are reinforced. Negative only: only worse-than-mean answers are pushed down. After SFT a typical informative group has 15 correct answers and 1 wrong one.

| Setting | SFT (step 0) | GRPO 25 | GRPO 200 | a*b-c @200 | sampled err @0 | sampled err @25 | sampled err @200 | signal 1-50 | signal 150-200 | train minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| reference (both signs) | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/98.7/99.0) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.9/1.8) | 1.4 (0.8/2.3/1.1) | 5.6 (5.0/5.5/6.2) | 2.7 (2.5/2.8/2.8) | 44.6 (44.7/44.5/44.5) |
| positive advantages only | 98.4 (98.3/98.7/98.3) | 98.2 (98.0/98.0/98.7) | 98.9 (99.3/98.0/99.3) | 94.7 (96.0/92.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.8/1.8) | 2.2 (1.5/3.2/1.8) | 6.1 (5.8/6.2/6.2) | 4.3 (3.0/5.5/4.5) | 45.4 (45.4/45/45.7) |
| negative advantages only | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/99.0/98.7) | 98.9 (99.7/98.0/99.0) | 93.3 (98.0/88.0/94.0) | 2.2 (2.2/2.7/1.9) | 2.1 (2.1/2.2/1.8) | 1.4 (0.7/2.2/1.4) | 5.7 (5.2/5.5/6.2) | 2.3 (2.0/2.2/2.8) | 45.2 (44.6/45.3/45.6) |

## 22. GRPO variants: loss, reward, credit assignment and sample reuse

Each row restarts the GRPO stage from the reference SFT adapters with the same seed. grpo loss: mean over each answer's tokens, then over answers (DeepSeekMath); Dr. GRPO: fixed-length normalization and no division by the group std (Liu et al., 2025); binary = 1 / 0 reward; step_partial = starter plus up to 0.4 for the share of correct steps in a wrong answer; first-error credit: a wrong answer is penalized only on its first wrong line (step checking against the hybrid reference). PPO-style reuse: each batch of samples is used for 2 optimizer steps (400 steps on the same 200 batches of samples), so the clipping (0.2 / 0.28) is active. GSPO (Zheng et al., 2025): the same reuse with one importance ratio per answer (geometric mean of its token ratios), clipped to [1 - 3e-4, 1 + 4e-4], loss averaged over answers. 'final' = step 200, or 400 for the reuse rows.

| Setting | SFT (step 0) | GRPO 200 | final | a*b-c final | sampled err @0 | sampled err @200 | sampled err final | signal 1-50 | train minutes |
|---|---|---|---|---|---|---|---|---|---|
| reference (bnpo loss, std scaling, starter reward, outcome credit, 1 step per batch) | 98.4 (98.3/98.7/98.3) | 98.9 (99.3/98.0/99.3) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 1.4 (0.8/2.3/1.1) | 1.4 (0.8/2.3/1.1) | 5.6 (5.0/5.5/6.2) | 44.6 (44.7/44.5/44.5) |
| grpo loss (per-answer length normalization) | 98.4 (98.3/98.7/98.3) | 99.3 (99.7/98.7/99.7) | 99.3 (99.7/98.7/99.7) | 96.0 (98.0/92.0/98.0) | 2.2 (2.2/2.7/1.9) | 1.1 (0.9/1.8/0.6) | 1.1 (0.9/1.8/0.6) | 6.1 (5.8/6.0/6.5) | 45.2 (44.8/45.1/45.6) |
| Dr. GRPO (dr_grpo loss, no std scaling) | 98.4 (98.3/98.7/98.3) | 98.8 (99.3/98.3/98.7) | 98.8 (99.3/98.3/98.7) | 94.0 (96.0/94.0/92.0) | 2.2 (2.2/2.7/1.9) | 1.7 (1.0/2.5/1.5) | 1.7 (1.0/2.5/1.5) | 6.0 (5.8/6.0/6.2) | 44.9 (44.5/44.6/45.6) |
| binary reward | 98.4 (98.3/98.7/98.3) | 99.1 (99.7/98.0/99.7) | 99.1 (99.7/98.0/99.7) | 94.7 (98.0/88.0/98.0) | 2.2 (2.2/2.7/1.9) | 1.4 (0.9/2.5/0.9) | 1.4 (0.9/2.5/0.9) | 5.6 (5.2/5.0/6.5) | 44.8 (45.2/44.4/44.7) |
| step_partial reward | 98.4 (98.3/98.7/98.3) | 98.7 (99.0/97.7/99.3) | 98.7 (99.0/97.7/99.3) | 94.7 (98.0/90.0/96.0) | 2.2 (2.2/2.7/1.9) | 1.6 (1.3/2.5/0.9) | 1.6 (1.3/2.5/0.9) | 5.8 (5.0/5.8/6.8) | 45.8 (44.9/44.7/47.9) |
| first-error credit (step checking) | 98.4 (98.3/98.7/98.3) | 99.1 (99.7/98.3/99.3) | 99.1 (99.7/98.3/99.3) | 94.7 (98.0/90.0/96.0) | 2.2 (2.2/2.7/1.9) | 1.3 (0.8/2.2/0.9) | 1.3 (0.8/2.2/0.9) | 5.6 (4.8/5.8/6.2) | 45 (45.3/44.6/45.2) |
| PPO-style reuse: 2 steps per batch (400 steps) | 98.4 (98.3/98.7/98.3) | 98.9 (98.7/98.7/99.3) | 98.4 (98.3/97.7/99.3) | 94.7 (94.0/92.0/98.0) | 2.2 (2.2/2.7/1.9) | 1.7 (1.9/2.0/1.3) | 1.9 (2.1/2.5/1.2) | 7.2 (6.5/7.0/8.0) | 78.8 (80.7/78.1/77.5) |
| GSPO, 2 steps per batch (400 steps) | 98.4 (98.3/98.7/98.3) | 98.8 (98.3/99.0/99.0) | 98.7 (99.0/98.0/99.0) | 93.3 (94.0/90.0/96.0) | 2.2 (2.2/2.7/1.9) | 1.6 (1.7/1.7/1.3) | 1.6 (0.9/3.0/1.0) | 7.2 (6.0/7.5/8.0) | 77 (77/76.6/77.4) |

## 23. LoRA variants on all seven projections (full pipeline)

Same pipeline as section 15, every layer, q/k/v/o and gate/up/down. DoRA (Liu et al., 2024): all_r1 plus a trained magnitude per output feature (854,016); LoRA-FA (Zhang et al., 2023): attn1_mlp2 with every A frozen at its random initialization, so only B trains (559,104); VeRA (Kopiczko et al., 2024): frozen random rank-1024 matrices shared across layers, trained scaling vectors only (476,160); (IA)^3 (Liu et al., 2022): a trained scale on each projection's output (on down_proj's input) (399,360). Learning rates for VeRA (SFT 1e-2, GRPO 3e-4) and (IA)^3 (SFT 3e-2, GRPO 1e-3) come from an SFT probe on seed 42 over 1e-3 to 3e-2 (runs/sft_probe_hybrid_*); GRPO lr = SFT lr / 30, as for LoRA (3e-4 / 1e-5). The (IA)^3 probe at 3e-2 (99.3%) did not reproduce in the full runs (98.0% on the same seed), so (IA)^3 was rerun at SFT 1e-2, GRPO 3e-4.

| Setting | params | SFT (step 0) | GRPO 25 | GRPO 200 | a*b-c @200 | sampled err @0 | sampled err @25 | sampled err @200 |
|---|---|---|---|---|---|---|---|---|
| LoRA attn1_mlp2 (reference) | 964,608 (964,608/964,608/964,608) | 98.4 (98.3/98.7/98.3) | 98.7 (98.3/98.7/99.0) | 98.9 (99.3/98.0/99.3) | 93.3 (96.0/88.0/96.0) | 2.2 (2.2/2.7/1.9) | 2.3 (2.2/2.9/1.8) | 1.4 (0.8/2.3/1.1) |
| LoRA all_r1 | 549,888 (549,888/549,888/549,888) | 99.0 (99.0/99.3/98.7) | 98.8 (98.0/98.7/99.7) | 99.1 (99.3/98.3/99.7) | 95.3 (96.0/92.0/98.0) | 2.4 (2.5/2.3/2.5) | 2.3 (2.9/2.2/1.8) | 1.2 (1.3/1.4/1.0) |
| DoRA all_r1 | 854,016 (854,016/854,016/854,016) | 99.0 (99.7/98.7/98.7) | 98.6 (99.0/98.7/98.0) | 98.4 (98.7/97.7/99.0) | 91.3 (92.0/88.0/94.0) | 2.2 (1.5/2.7/2.5) | 2.3 (1.9/2.7/2.4) | 2.0 (1.8/2.3/1.8) |
| LoRA-FA attn1_mlp2 (A frozen) | 559,104 (559,104/559,104/559,104) | 98.3 (98.0/99.0/98.0) | 98.2 (97.7/99.0/98.0) | 98.7 (98.7/99.0/98.3) | 92.7 (92.0/94.0/92.0) | 2.5 (2.9/1.8/2.6) | 2.5 (2.5/2.0/2.8) | 1.7 (1.9/1.6/1.7) |
| VeRA r1024 | 476,160 (476,160/476,160/476,160) | 98.4 (99.0/98.3/98.0) | 98.3 (98.3/98.7/98.0) | 98.7 (98.0/99.0/99.0) | 94.7 (94.0/96.0/94.0) | 3.5 (3.5/3.1/4.0) | 3.0 (3.0/2.7/3.2) | 2.5 (2.8/2.2/2.5) |
| (IA)^3, SFT lr 3e-2 | 399,360 (399,360/399,360/399,360) | 96.3 (98.0/95.7/95.3) | 97.0 (98.0/96.0/97.0) | 96.7 (97.0/97.7/95.3) | 82.0 (84.0/86.0/76.0) | 6.2 (3.7/6.2/8.6) | 6.1 (3.5/6.6/8.2) | 4.1 (3.7/3.5/5.0) |
| (IA)^3, SFT lr 1e-2 | 399,360 (399,360/399,360/399,360) | 98.9 (99.3/98.7/98.7) | 98.6 (98.7/98.3/98.7) | 98.0 (98.0/98.7/97.3) | 92.0 (94.0/92.0/90.0) | 2.6 (2.2/2.5/3.2) | 2.4 (1.5/2.3/3.3) | 2.5 (2.1/2.0/3.2) |

## 24. SFT data selection and token weighting: EpiSelect, ADO, RHO-LOSS, Rho-1, focal loss (B75 recipe)

The submitted recipe (SFT 171 steps of 32, GRPO 200 steps at T=1.0, then 75 steps at T=1.4) with the SFT batches drawn differently. Reference: three shuffled epochs. natural: each example's template drawn uniformly (the template sizes), then the next question of that template; this isolates the sampler. EpiSelect (Su et al., 2026, arXiv 2608.11746; arith/episelect.py): every 5 steps from step 20, fit L_m = eps_m + beta_m n_m^-alpha_m to each template's smoothed training loss and sample templates by softmax(alpha_m (L_m - eps_m) / tau), mixed 0.9 / 0.1 with the running mean of past distributions. One law per template (the official EpiSelect_diag ablation): with near-uniform sampling the cross-template weights of the full law are not identified. At the paper's tau = 1 the distribution stays uniform (0.166-0.167 in a seed-42 pilot, tmp_smoke/episelect): per-token SFT losses are 0.01-0.06 nats after step 20, about 100x smaller than in pretraining, so the runs use tau = 0.01. ADO (Jiang et al., 2024; the official baseline of the EpiSelect code): the same per-template laws, templates weighted by alpha (L - eps) / n x sqrt(recent share), normalized, clipped at 1%. RHO-LOSS (Mindermann et al., 2022): each step keeps the 32 of 128 random candidates with the largest reducible loss (sequence loss minus the loss under an SFT model trained on the other half of train). Rho-1 (Lin et al., 2024): shuffled epochs, loss on the 60% of label tokens with the largest excess loss over the same two-fold reference (scripts/reference_losses.py). Focal loss (Lin et al., 2017; --focal-gamma 2): shuffled epochs, each token's cross-entropy times (1 - p)^2. After a few dozen steps most tokens have p > 0.999, so the loss and its gradient shrink with training; the rescaled variant (--focal-rescale) divides the factors by their mean in each micro-batch, keeping the scale of cross-entropy and changing only the relative token weights.

| Setting | SFT (step 0) | GRPO 200 | T=1.4 @75 | a*b-c @75 | sampled err @0 | sampled err @200 | sampled err @75 |
|---|---|---|---|---|---|---|---|
| reference: shuffled epochs (B75 recipe) | 98.4 (98.3/98.7/98.3) | 98.9 (99.3/98.0/99.3) | 99.4 (99.7/99.0/99.7) | 96.7 (98.0/94.0/98.0) | 2.2 (2.2/2.7/1.9) | 1.4 (0.8/2.3/1.1) | 1.1 (1.0/1.7/0.5) |
| natural: uniform template draws | 98.0 (98.7/98.7/96.7) | 98.3 (99.0/98.7/97.3) | 98.6 (99.0/98.7/98.0) | 92.7 (94.0/92.0/92.0) | 2.8 (2.1/2.7/3.4) | 2.0 (1.6/1.6/2.8) | 1.6 (1.3/1.4/2.1) |
| EpiSelect, one law per template, tau 0.01 | 98.6 (98.3/98.0/99.3) | 98.2 (96.7/99.0/99.0) | 98.7 (97.7/99.0/99.3) | 92.0 (86.0/94.0/96.0) | 2.3 (2.2/3.3/1.2) | 2.0 (3.1/1.6/1.3) | 1.6 (2.5/1.3/1.0) |
| ADO | 98.3 (98.0/98.3/98.7) | 98.4 (98.7/98.7/98.0) | 98.3 (97.7/98.7/98.7) | 91.3 (86.0/96.0/92.0) | 2.5 (2.7/2.1/2.6) | 1.9 (2.0/1.7/1.9) | 1.7 (2.2/1.5/1.4) |
| RHO-LOSS, 32 of 128 | 98.2 (98.7/97.7/98.3) | 98.2 (99.3/97.0/98.3) | 98.7 (99.0/98.3/98.7) | 92.7 (96.0/90.0/92.0) | 2.5 (1.8/2.7/2.9) | 2.4 (1.2/3.7/2.3) | 1.6 (1.0/2.2/1.6) |
| Rho-1, 60% of tokens | 98.7 (98.7/98.7/98.7) | 98.6 (99.3/97.7/98.7) | 99.0 (99.0/98.7/99.3) | 94.0 (94.0/92.0/96.0) | 2.4 (2.2/2.7/2.3) | 1.9 (1.3/2.5/1.8) | 1.2 (1.2/1.4/0.9) |
| focal loss, gamma 2 | 98.6 (98.3/98.7/98.7) | 98.6 (98.0/98.3/99.3) | 98.7 (99.0/98.3/98.7) | 93.3 (94.0/92.0/94.0) | 15.9 (15.2/19.3/13.3) | 2.4 (2.9/2.7/1.7) | 1.7 (1.2/2.5/1.5) |
| focal loss, gamma 2, rescaled to mean 1 | 98.6 (98.0/99.3/98.3) | 98.7 (98.3/98.3/99.3) | 98.7 (98.7/98.3/99.0) | 92.7 (92.0/90.0/96.0) | 2.5 (2.0/2.3/3.3) | 1.9 (2.0/2.0/1.6) | 1.6 (1.5/1.8/1.5) |
