"""Write results/ablations.md: every controlled comparison, built from the tables of
scripts/collect_results.py (run that first). Missing runs show as "pending".

    python scripts/ablation_tables.py [--results results]

Cells show the mean over seeds; with several seeds, the individual values follow in brackets.
Accuracy is greedy validation accuracy (300 questions; 50 per template). "Sampled error" is the
share of wrong answers among 8 samples per validation question at T=1.0. "Signal" is the share of
GRPO groups whose rewards are not all equal (only those groups give a gradient).
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

SEEDS = (42, 1, 2)
HYB = "full_sft_grpo_hybrid_cases_examples_seed"


def seeds(pattern, values=SEEDS):
    return [pattern.format(s=s) for s in values]


# ---------------------------------------------------------------------------------------------
# Metrics. Each is (column header, function(tables, run) -> value or None).

def fixed_step(run):
    """A row entry "run#75" means that run's checkpoint at step 75 (used for "last")."""
    name, _, step = run.partition("#")
    return name, int(step) if step else None


def val(step="last", group="all", split="validation"):
    def get(t, run):
        name, fixed = fixed_step(run)
        rows = t.evals.get((name, split, group), {})
        if fixed is not None:
            rows = {fixed: rows[fixed]} if fixed in rows else {}
        if not rows:
            return None
        if step == "last":
            return rows[max(rows)]
        if step == "best":
            return max(rows.values())
        return rows.get(step)
    get.group = group  # lets stand-alone evaluation files (rows named "@...") use this column
    return get


def best_step(t, run):
    rows = t.evals.get((run, "validation", "all"), {})
    return max(rows, key=lambda s: (rows[s], -s)) if rows else None


def sampled(step=None, split="validation", key="sampled_error"):
    """step=None: a file without a step folder; "last": the latest step measured."""
    def get(t, run):
        name, fixed = fixed_step(run)
        wanted = fixed if fixed is not None else step
        if wanted == "last":
            steps = [k[1] for k in t.sampled if k[0] == name and k[2] == split]
            numbered = [x for x in steps if x is not None]
            wanted = max(numbered) if numbered else None
        row = t.sampled.get((name, wanted, split))
        return None if row is None or row.get(key) in (None, "") else float(row[key])
    return get


def continuation_of(run):
    """The T=1.4 continuation of a full-pipeline GRPO run (the reference's seed 42 ran 400 steps)."""
    if run == HYB + "42":
        return run + "_cont400_T1.4"
    if run.startswith(HYB):
        return run + "_cont200_T1.4"
    return run + "_cont75_T1.4"


def at_continuation(fn, step):
    """Metric `fn` measured on the run's T=1.4 continuation at `step`."""
    def get(t, run):
        return fn(t, f"{continuation_of(run)}#{step}")
    return get


def signal(first, last):
    def get(t, run):
        values = [1 - c["frac_zero_std"] for s, c in t.curves.get(run, {}).items()
                  if first < s <= last and c.get("frac_zero_std") is not None]
        return sum(values) / len(values) if values else None
    return get


def prompt_swap(folder):
    """Greedy validation accuracy stored in `folder` for the row's prompt (rows are prompt names)."""
    def get(t, prompt):
        return t.inference.get((folder, f"{prompt}_validation", "all"))
    get.standalone = True
    return get


def setting(key):
    def get(t, run):
        value = t.runs.get(fixed_step(run)[0], {}).get(key)
        return value or None
    return get


def train_minutes(t, run):
    seconds = t.runs.get(run, {}).get("train_seconds")
    return float(seconds) / 60 if seconds not in (None, "") else None


PCT = "pct"    # value is a fraction, shown as a percentage
NUM = "num"    # number shown as is
TEXT = "text"  # text shown as is (first run of the row)


def acc(header, fn):
    return (header, fn, PCT)


def num(header, fn):
    return (header, fn, NUM)


def text(header, fn):
    return (header, fn, TEXT)


# ---------------------------------------------------------------------------------------------
# Ablation sections: (title, description, columns, rows); a row is (label, [run names]).

GRPO_STAGES = [acc("SFT (step 0)", val(0)), acc("GRPO 25", val(25)), acc("GRPO 200", val(200)),
               acc("a*b-c @200", val(200, "a*b-c")),
               acc("sampled err @0", sampled(0)), acc("sampled err @25", sampled(25)),
               acc("sampled err @200", sampled(200))]

CONTINUATION = [acc("val @0", val(0)), acc("val @100", val(100)), acc("val @200", val(200)),
                acc("best val", val("best")), acc("a*b-c @200", val(200, "a*b-c")),
                acc("sampled err @100", sampled(100)), acc("sampled err @200", sampled(200)),
                acc("signal 1-50", signal(0, 50)), acc("signal 150-200", signal(150, 200))]

SECTIONS = [
    ("0. Compute",
     "LoRA size, GPU and wall-clock training time (training loop only; evaluation excluded).",
     [num("trainable params", setting("trainable_parameters")), text("GPU", setting("gpu")),
      num("train minutes", train_minutes), num("peak GiB", setting("peak_gib"))],
     [("SFT, 1,800 questions, 3 epochs (mul, walkthrough)", ["full_sft_seed42"]),
      ("SFT, 1,800 questions, 3 epochs (hybrid, few-shot prompt)", ["full_sft_hybrid_cases_examples_seed42"]),
      ("GRPO after SFT, 200 steps, G=16 (walkthrough)", ["full_sft_grpo_v3_seed42"]),
      ("GRPO after SFT, 200 steps, G=16 (few-shot prompt)", [HYB + "42"]),
      ("GRPO continuation, 400 steps, T=1.4", [HYB + "42_cont400_T1.4"]),
      ("GRPO continuation, 400 steps, branched G=32", [HYB + "42_cont400_branch_T1.4"]),
      ("GRPO only, 300 steps, G=16", ["full_grpo_only_seed42"]),
      ("GRPO, hard set, G=128, 300 steps", ["grpo_long_hard_G128"])]),

    ("1. Baselines and training stages",
     "Frozen base model and the supplied baseline (evaluated with our greedy evaluator), then each "
     "training stage on all 1,800 training questions (seed 42): mul traces with the walkthrough prompt, "
     "then the hybrid traces with the few-shot cases_examples prompt (best setting so far).",
     [acc("val", val("last")), acc("easy", val("last", "easy")), acc("medium", val("last", "medium")),
      acc("hard", val("last", "hard")), acc("a*b-c", val("last", "a*b-c"))],
     [("Base, starter prompt", ["@base/eval/starter_validation"]),
      ("Base, steps prompt", ["@base/eval/steps_validation"]),
      ("Base, partials prompt", ["@base/eval/partials_validation"]),
      ("Supplied GRPO baseline (q/v r8, starter script)", ["@starter_baseline/eval/starter_validation"]),
      ("GRPO only, steps prompt (300 steps)", ["full_grpo_only_seed42"]),
      ("SFT only (mul traces)", ["full_sft_seed42"]),
      ("SFT + GRPO 25 steps", ["full_sft_grpo_v3_seed42#25"]),
      ("SFT + GRPO 200 steps", ["full_sft_grpo_v3_seed42#200"]),
      ("Hybrid traces + few-shot prompt: SFT only", ["full_sft_hybrid_cases_examples_seed42"]),
      ("Hybrid: SFT + GRPO 200 steps", [HYB + "42#200"]),
      ("Hybrid: + GRPO T=1.4, step 75 (current best submission)", [HYB + "42_cont400_T1.4#75"])]),

    ("2. LoRA placement (GRPO only, no SFT)",
     "1,500 training questions (train_pool), steps prompt, G=16, seed 42. attn1_mlp2 = rank 1 on "
     "q/k/v/o and rank 2 on gate/up/down (964,608 parameters); starter_qv_r8 = rank 8 on q and v "
     "(540,672 parameters).",
     [num("params", lambda t, r: t.runs.get(r, {}).get("trainable_parameters")),
      acc("best val", val("best")), num("best step", best_step), acc("val @300", val(300)),
      acc("holdout @300", val(300, split="holdout"))],
     [("starter_qv_r8, lr 2e-5", ["ablation_qv_r8_lr2e-5"]),
      ("starter_qv_r8, lr 2e-4", ["ablation_qv_r8_lr2e-4"]),
      ("attn1_mlp2, lr 1e-5", ["grpo_v1_lr1e-5"]),
      ("attn1_mlp2, lr 3e-5", ["grpo_v1_lr3e-5"]),
      ("attn1_mlp2, lr 1e-4", ["grpo_v1_lr1e-4"])]),

    ("3. SFT learning rate and epochs",
     "mul traces, walkthrough prompt, train_pool, batch 32. lr 3e-4 has 3 seeds.",
     [acc("val", val("last")), acc("a*b-c", val("last", "a*b-c")),
      acc("holdout", val("last", split="holdout")), acc("sampled err", sampled(None))],
     [("lr 1e-4, 3 epochs", ["sft_v1_lr1e-4"]),
      ("lr 3e-4, 3 epochs", ["sft_v1_lr3e-4", "sft_v1_lr3e-4_seed1", "sft_v1_lr3e-4_seed2"]),
      ("lr 1e-3, 3 epochs", ["sft_v1_lr1e-3"]),
      ("lr 3e-4, 5 epochs", ["sft_v1_5ep"])]),

    ("4. Oversampling a*b-c in SFT",
     "Same as the lr 3e-4 row of section 3, with a*b-c questions repeated 2 or 3 times.",
     [acc("val", val("last")), acc("a*b-c", val("last", "a*b-c")),
      acc("holdout", val("last", split="holdout")), acc("sampled err", sampled(None))],
     [("x1", ["sft_v1_lr3e-4", "sft_v1_lr3e-4_seed1", "sft_v1_lr3e-4_seed2"]),
      ("x2", ["sft_v1_lr3e-4_abc2"]),
      ("x3", ["sft_v1_lr3e-4_abc3", "sft_v1_lr3e-4_abc3_seed1", "sft_v1_lr3e-4_abc3_seed2"])]),

    ("5. System prompt used for SFT",
     "mul traces, train_pool, 3 seeds, SFT only. The prompt is used for training and inference.",
     [acc("val", val("last")), acc("a*b-c", val("last", "a*b-c")),
      acc("holdout", val("last", split="holdout")), acc("sampled err", sampled(None))],
     [("walkthrough (default)", ["sft_v1_lr3e-4", "sft_v1_lr3e-4_seed1", "sft_v1_lr3e-4_seed2"]),
      ("walkthrough_columns (column rules)", seeds("sft_prompt_walkthrough_columns_seed{s}")),
      ("walkthrough_careful (check rule)", seeds("sft_prompt_walkthrough_careful_seed{s}")),
      ("walkthrough_full (numbered rules)", seeds("sft_prompt_walkthrough_full_seed{s}")),
      ("minimal (format only)", seeds("sft_prompt_minimal_seed{s}"))]),

    ("6. Inference-only prompt swap",
     "Models trained with the walkthrough prompt, evaluated with another prompt (no retraining).",
     [acc("base model", prompt_swap("prompt_compare/inference/base")),
      acc("SFT seed 42", prompt_swap("prompt_compare/inference/sft_v1_lr3e-4/greedy")),
      acc("SFT seed 1", prompt_swap("prompt_compare/inference/sft_v1_lr3e-4_seed1/greedy")),
      acc("SFT seed 2", prompt_swap("prompt_compare/inference/sft_v1_lr3e-4_seed2/greedy")),
      acc("SFT+GRPO (v3 step 175)", prompt_swap("prompt_compare/inference_grpo/grpo_v3_step175/greedy"))],
     [(p, [p]) for p in ("walkthrough", "walkthrough_columns", "walkthrough_careful",
                         "walkthrough_full", "minimal")]),

    ("7. Trace format (full pipeline)",
     "SFT on all 1,800 questions (lr 3e-4, 3 epochs), then GRPO (G=16, T=1.0, lr 1e-5, 200 steps), "
     "3 seeds. Each format uses its matching prompt.",
     GRPO_STAGES,
     [("mul (walkthrough)", ["full_sft_grpo_v3_seed42", "full_sft_grpo_mul_seed1", "full_sft_grpo_mul_seed2"]),
      ("mul_sub (walkthrough_sub)", seeds("full_sft_grpo_mul_sub_walkthrough_sub_seed{s}")),
      ("mul_sub_add (walkthrough_sub_add)", seeds("full_sft_grpo_mul_sub_add_walkthrough_sub_add_seed{s}")),
      ("mul_round (walkthrough)", seeds("full_sft_grpo_mul_round_seed{s}")),
      ("column (walkthrough)", seeds("full_sft_grpo_column_seed{s}")),
      ("column_labeled (walkthrough)", seeds("full_sft_grpo_column_labeled_seed{s}")),
      ("hybrid (cases_examples, few-shot)", seeds(HYB + "{s}"))]),

    ("8. Few-shot examples x trace format (full pipeline, 2x2)",
     "Handout example only vs one training example per template (six) in the system prompt. "
     "Same pipeline as section 7.",
     GRPO_STAGES,
     [("mul, handout example (walkthrough)", ["full_sft_grpo_v3_seed42", "full_sft_grpo_mul_seed1", "full_sft_grpo_mul_seed2"]),
      ("mul, six examples (cases_examples_mul)", seeds("full_sft_grpo_mul_cases_examples_mul_seed{s}")),
      ("hybrid, handout example (cases_handout)", seeds("full_sft_grpo_hybrid_cases_handout_seed{s}")),
      ("hybrid, six examples (cases_examples)", seeds(HYB + "{s}"))]),

    ("9. GRPO after SFT: learning rate",
     "From the train_pool SFT adapter (seed 42), G=16, T=1.0, 200 steps; holdout = 300 held-out training questions.",
     [acc("SFT", val(0)), acc("val @25", val(25)), acc("val @200", val(200)), acc("best val", val("best")),
      acc("holdout @200", val(200, split="holdout"))],
     [("lr 1e-5", ["grpo_v3_sft_lr1e-5"]), ("lr 3e-5", ["grpo_v3_sft_lr3e-5"])]),

    ("10. GRPO on hard questions, group size and credit assignment",
     "From the train_pool SFT adapter (seed 42), lr 1e-5. Hard set = 108 questions with pass rate < 1 "
     "in a 32-sample profile. first_error = only tokens up to the first wrong step get credit.",
     [acc("best val", val("best")), acc("val last", val("last")), acc("holdout last", val("last", split="holdout")),
      acc("sampled err (val)", sampled("last")), acc("sampled err (holdout)", sampled("last", "holdout"))],
     [("full pool, G=16, 200 steps", ["grpo_v3_sft_lr1e-5"]),
      ("targeted (pass-rate filter), G=16", ["grpo_v4_targeted"]),
      ("hard set, G=64, outcome credit, 100 steps", ["grpo_hard_sft42_outcome_seed42", "grpo_hard_sft42_outcome_seed1"]),
      ("hard set, G=64, first-error credit, 100 steps", ["grpo_hard_sft42_first_error_seed42", "grpo_hard_sft42_first_error_seed1"]),
      ("hard set, G=128, 300 steps", ["grpo_long_hard_G128"]),
      ("full pool, G=64, 400 steps", ["grpo_long_pool_G64"])]),

    ("11. Continuing GRPO from the hybrid model (step 200)",
     "lr 1e-5, G=16 (branched: G=32 on prefixes of the reference trace cut before risky steps). "
     "Seed 42 ran 400 steps, seeds 1 and 2 ran 200. Step 0 = the GRPO step-200 checkpoint.",
     CONTINUATION,
     [("A: T=1.0", [HYB + "42_cont400", HYB + "1_cont200", HYB + "2_cont200"]),
      ("B: T=1.4", [HYB + "42_cont400_T1.4", HYB + "1_cont200_T1.4", HYB + "2_cont200_T1.4"]),
      ("C: branched, T=1.4", [HYB + "42_cont400_branch_T1.4", HYB + "1_cont200_branch_T1.4", HYB + "2_cont200_branch_T1.4"]),
      ("D: Dr. GRPO, T=1.4", [HYB + "42_cont400_T1.4_drgrpo", HYB + "1_cont200_T1.4_drgrpo", HYB + "2_cont200_T1.4_drgrpo"])]),

    ("12. GRPO loss normalization (length and std)",
     "Hybrid GRPO step-200 models, T=1.4. Within a seed every row uses the same training seed "
     "(142, 101, 102 for seeds 42, 1, 2), so the first rollouts are identical. bnpo = mean over all "
     "tokens of a micro-batch; grpo = mean per answer, then over answers (short answers weigh more "
     "per token); dr_grpo = sum / (answers x 128). scale = divide advantages by the group std. The "
     "grpo-loss row has seed 42 only.",
     CONTINUATION,
     [("bnpo, scale (= B)", [HYB + "42_cont400_T1.4", HYB + "1_cont200_T1.4", HYB + "2_cont200_T1.4"]),
      ("bnpo, no scale", seeds(HYB + "{s}_cont200_T1.4_bnpo_noscale")),
      ("grpo (per-answer length), scale", [HYB + "42_cont200_T1.4_grpoloss"]),
      ("dr_grpo, scale", seeds(HYB + "{s}_cont200_T1.4_drgrpo_scale")),
      ("dr_grpo, no scale (= D, Dr. GRPO)", [HYB + "42_cont400_T1.4_drgrpo", HYB + "1_cont200_T1.4_drgrpo",
                                             HYB + "2_cont200_T1.4_drgrpo"])]),

    ("13. Optimizer (full pipeline)",
     "Hybrid traces, cases_examples prompt, SFT (lr 3e-4) then GRPO (lr 1e-5, 200 steps), 3 seeds; the "
     "same optimizer in both stages. Muon: orthogonalized momentum with AdamW-matched update RMS "
     "(same learning rates unless noted). LoRA+: AdamW with 16x the learning rate on the B matrices.",
     GRPO_STAGES,
     [("AdamW (reference)", seeds(HYB + "{s}")),
      ("Muon", seeds("full_sft_grpo_hybrid_cases_examples_muon_seed{s}")),
      ("Muon, SFT lr 1e-4", seeds("full_sft_grpo_hybrid_cases_examples_muon_lr1e-4_seed{s}")),
      ("LoRA+", seeds("full_sft_grpo_hybrid_cases_examples_loraplus_seed{s}"))]),

    ("14. Optimizer learning rate (SFT only, seed 42)",
     "Hybrid traces, cases_examples prompt, SFT on all 1,800 questions, 3 epochs.",
     [acc("val", val("last")), acc("a*b-c", val("last", "a*b-c"))],
     [("AdamW, lr 3e-4", ["full_sft_hybrid_cases_examples_seed42"]),
      ("Muon, lr 1e-4", ["sft_hybrid_muon_lr1e-4"]),
      ("Muon, lr 3e-4", ["full_sft_hybrid_cases_examples_muon_seed42"]),
      ("Muon, lr 1e-3", ["sft_hybrid_muon_lr1e-3"]),
      ("LoRA+, lr 1e-4", ["sft_hybrid_loraplus_lr1e-4"]),
      ("LoRA+, lr 3e-4", ["full_sft_hybrid_cases_examples_loraplus_seed42"]),
      ("LoRA+, lr 1e-3", ["sft_hybrid_loraplus_lr1e-3"])]),

    ("15. LoRA rank, alpha and placement (full pipeline)",
     "Same pipeline as section 13 with AdamW. The update of an adapter is scaled by alpha / rank. "
     "attn1_mlp2: rank 1 on q/k/v/o, rank 2 on gate/up/down (964,608 parameters); attn_r7: rank 7 "
     "on q/k/v/o only (946,176); mlp_r2: rank 2 on gate/up/down only (829,440); all_r1: rank 1 on all "
     "seven (549,888); starter_qv_r8: the starter's rank 8 on q/v, alpha 16 (540,672); attn_r1: rank 1 on "
     "q/k/v/o only (135,168); layers 0-11 / 12-23: attn1_mlp2 with doubled ranks on half the layers, alpha 64 "
     "so each module's alpha / rank equals attn1_mlp2's (964,608).",
     [num("params", setting("trainable_parameters"))] + GRPO_STAGES,
     [("attn1_mlp2, alpha 32 (reference)", seeds(HYB + "{s}")),
      ("all_r1 (about half the parameters)", seeds("full_sft_grpo_hybrid_cases_examples_all_r1_seed{s}")),
      ("starter_qv_r8 (starter layout)", seeds("full_sft_grpo_hybrid_cases_examples_starter_qv_r8_seed{s}")),
      ("attn1_mlp2, alpha 16", seeds("full_sft_grpo_hybrid_cases_examples_a16_seed{s}")),
      ("attn1_mlp2, alpha 64", seeds("full_sft_grpo_hybrid_cases_examples_a64_seed{s}")),
      ("attn_r7 (attention only)", seeds("full_sft_grpo_hybrid_cases_examples_attn_r7_seed{s}")),
      ("mlp_r2 (MLP only)", seeds("full_sft_grpo_hybrid_cases_examples_mlp_r2_seed{s}")),
      ("attn_r1 (attention only, no budget transfer)", seeds("full_sft_grpo_hybrid_cases_examples_attn_r1_seed{s}")),
      ("attn r2 + MLP r4 on layers 0-11 only", seeds("full_sft_grpo_hybrid_cases_examples_first12_attn2_mlp4_seed{s}")),
      ("attn r2 + MLP r4 on layers 12-23 only", seeds("full_sft_grpo_hybrid_cases_examples_last12_attn2_mlp4_seed{s}"))]),

    ("16. Batch size, schedule and KL penalty",
     "SFT batch: full pipeline with SFT batch 16 instead of 32. The GRPO rows restart GRPO from the "
     "same three SFT adapters as the reference, with the same seed, changing one setting. KL: penalty "
     "towards the reference policy, which for a LoRA model in TRL is the base model (adapters off).",
     GRPO_STAGES,
     [("reference (SFT batch 32; GRPO constant lr, 8 questions/step, no KL)", seeds(HYB + "{s}")),
      ("SFT batch 16", seeds("full_sft_grpo_hybrid_cases_examples_sftbs16_seed{s}")),
      ("GRPO cosine learning-rate decay", seeds("grpo_stage_hybrid_cosine_seed{s}")),
      ("GRPO 16 questions per step (256 answers)", seeds("grpo_stage_hybrid_q16_seed{s}")),
      ("GRPO KL penalty beta = 0.04", seeds("grpo_stage_hybrid_kl0.04_seed{s}"))]),

    ("17. GRPO without SFT: KL, curriculum, reward and optimizer",
     "From the base model with the steps prompt (the starter-like setting), all 1,800 questions, G=16, "
     "lr 1e-5, 300 steps, 3 seeds. Curriculum: easy, then medium, then hard questions, then a mix. "
     "Rewards: starter = 1 correct / 0.1 valid but wrong / 0 invalid; binary = 1 / 0; step_partial = "
     "starter plus up to 0.4 for the share of arithmetically correct steps in a wrong answer.",
     [acc("val @50", val(50)), acc("val @300", val(300)), acc("best val", val("best")),
      acc("a*b-c @300", val(300, "a*b-c")), acc("sampled err @300", sampled(300))],
     [("reference (starter reward, AdamW, shuffled, no KL)", ["full_grpo_only_seed42", "grpo_only_seed1", "grpo_only_seed2"]),
      ("KL penalty beta = 0.04", seeds("grpo_only_kl0.04_seed{s}")),
      ("curriculum easy -> hard", seeds("grpo_only_curriculum_seed{s}")),
      ("binary reward", seeds("grpo_only_binary_seed{s}")),
      ("step_partial reward", seeds("grpo_only_steppartial_seed{s}")),
      ("Muon", seeds("grpo_only_muon_seed{s}"))]),

    ("18. Combining what helped: cosine GRPO, then a T=1.4 continuation",
     "Step 0 = the step-200 checkpoint of the first GRPO stage, with a constant or a cosine learning "
     "rate (section 16). The continuation runs 200 steps at T=1.4 with a constant lr 1e-5, training "
     "seeds 142, 101, 102. Seed 42 of the constant-lr B row ran 400 steps.",
     CONTINUATION,
     [("constant-lr GRPO, then bnpo with scale (= B)",
       [HYB + "42_cont400_T1.4", HYB + "1_cont200_T1.4", HYB + "2_cont200_T1.4"]),
      ("constant-lr GRPO, then dr_grpo with scale", seeds(HYB + "{s}_cont200_T1.4_drgrpo_scale")),
      ("cosine GRPO, then bnpo with scale", seeds("grpo_stage_hybrid_cosine_seed{s}_cont200_T1.4")),
      ("cosine GRPO, then dr_grpo with scale", seeds("grpo_stage_hybrid_cosine_seed{s}_cont200_T1.4_drgrpo_scale"))]),

    ("19. GRPO group size, temperature, learning rate and training questions",
     "Each row restarts the 200-step GRPO stage from the same three SFT adapters as the reference, "
     "with the same seed, changing one setting (8 questions per step throughout, so G=32 samples twice "
     "as many answers as G=16). Signal = share of groups whose rewards are not all equal. Hard only = "
     "the 600 hard training questions (a*b-c and (a-b)*d), seen about 2.7 times each instead of 0.9.",
     GRPO_STAGES + [acc("signal 1-50", signal(0, 50)), acc("signal 150-200", signal(150, 200)),
                    num("train minutes", train_minutes)],
     [("reference (G=16, T=1.0, lr 1e-5, all questions)", seeds(HYB + "{s}")),
      ("group size G=8", seeds("grpo_stage_hybrid_G8_seed{s}")),
      ("group size G=32", seeds("grpo_stage_hybrid_G32_seed{s}")),
      ("temperature 0.7", seeds("grpo_stage_hybrid_T0.7_seed{s}")),
      ("temperature 1.4", seeds("grpo_stage_hybrid_T1.4_seed{s}")),
      ("lr 5e-6", seeds("grpo_stage_hybrid_lr5e-6_seed{s}")),
      ("lr 3e-5", seeds("grpo_stage_hybrid_lr3e-5_seed{s}")),
      ("hard questions only", seeds("grpo_stage_hybrid_hardonly_seed{s}"))]),

    ("20. SFT data: does GRPO gain more after a weaker SFT?",
     "SFT on a fraction of the training questions (stratified by template; for each seed the smaller "
     "sets are subsets of the larger ones), with the usual 3 epochs, so fewer SFT steps too. GRPO then "
     "trains 200 steps on all 1,800 questions with the reference recipe. Step 0 = the SFT adapter.",
     GRPO_STAGES + [acc("signal 1-50", signal(0, 50)), acc("signal 150-200", signal(150, 200))],
     [("SFT on 10% (180 questions)", seeds(HYB.removesuffix("_seed") + "_frac10_seed{s}")),
      ("SFT on 25% (450 questions)", seeds(HYB.removesuffix("_seed") + "_frac25_seed{s}")),
      ("SFT on 50% (900 questions)", seeds(HYB.removesuffix("_seed") + "_frac50_seed{s}")),
      ("SFT on 100% (reference)", seeds(HYB + "{s}"))]),

    ("21. Which half of the GRPO signal matters: positive or negative advantages",
     "Each row restarts the 200-step GRPO stage from the reference SFT adapters. Positive only: "
     "advantages below zero are set to zero, so only answers better than their group's mean are "
     "reinforced. Negative only: only worse-than-mean answers are pushed down. After SFT a typical "
     "informative group has 15 correct answers and 1 wrong one.",
     GRPO_STAGES + [acc("signal 1-50", signal(0, 50)), acc("signal 150-200", signal(150, 200)),
                    num("train minutes", train_minutes)],
     [("reference (both signs)", seeds(HYB + "{s}")),
      ("positive advantages only", seeds("grpo_stage_hybrid_posadv_seed{s}")),
      ("negative advantages only", seeds("grpo_stage_hybrid_negadv_seed{s}"))]),

    ("22. GRPO variants: loss, reward, credit assignment and sample reuse",
     "Each row restarts the GRPO stage from the reference SFT adapters with the same seed. grpo loss: "
     "mean over each answer's tokens, then over answers (DeepSeekMath); Dr. GRPO: fixed-length "
     "normalization and no division by the group std (Liu et al., 2025); binary = 1 / 0 reward; "
     "step_partial = starter plus up to 0.4 for the share of correct steps in a wrong answer; first-error "
     "credit: a wrong answer is penalized only on its first wrong line (step checking against the hybrid "
     "reference). PPO-style reuse: each batch of samples is used for 2 optimizer steps (400 steps on the "
     "same 200 batches of samples), so the clipping (0.2 / 0.28) is active. GSPO (Zheng et al., 2025): "
     "the same reuse with one importance ratio per answer (geometric mean of its token ratios), clipped "
     "to [1 - 3e-4, 1 + 4e-4], loss averaged over answers. 'final' = step 200, or 400 for the reuse rows.",
     [acc("SFT (step 0)", val(0)), acc("GRPO 200", val(200)), acc("final", val("last")),
      acc("a*b-c final", val("last", "a*b-c")), acc("sampled err @0", sampled(0)),
      acc("sampled err @200", sampled(200)), acc("sampled err final", sampled("last")),
      acc("signal 1-50", signal(0, 50)), num("train minutes", train_minutes)],
     [("reference (bnpo loss, std scaling, starter reward, outcome credit, 1 step per batch)", seeds(HYB + "{s}")),
      ("grpo loss (per-answer length normalization)", seeds("grpo_stage_hybrid_lossgrpo_seed{s}")),
      ("Dr. GRPO (dr_grpo loss, no std scaling)", seeds("grpo_stage_hybrid_drgrpo_seed{s}")),
      ("binary reward", seeds("grpo_stage_hybrid_binary_seed{s}")),
      ("step_partial reward", seeds("grpo_stage_hybrid_steppartial_seed{s}")),
      ("first-error credit (step checking)", seeds("grpo_stage_hybrid_firsterror_seed{s}")),
      ("PPO-style reuse: 2 steps per batch (400 steps)", seeds("grpo_stage_hybrid_ppo2_seed{s}")),
      ("GSPO, 2 steps per batch (400 steps)", seeds("grpo_stage_hybrid_gspo2_seed{s}"))]),

    ("23. LoRA variants on all seven projections (full pipeline)",
     "Same pipeline as section 15, every layer, q/k/v/o and gate/up/down. DoRA (Liu et al., 2024): "
     "all_r1 plus a trained magnitude per output feature (854,016); LoRA-FA (Zhang et al., 2023): "
     "attn1_mlp2 with every A frozen at its random initialization, so only B trains (559,104); VeRA "
     "(Kopiczko et al., 2024): frozen random rank-1024 matrices shared across layers, trained scaling "
     "vectors only (476,160); (IA)^3 (Liu et al., 2022): a trained scale on each projection's output "
     "(on down_proj's input) (399,360). Learning rates for VeRA (SFT 1e-2, GRPO 3e-4) and (IA)^3 (SFT 3e-2, "
     "GRPO 1e-3) come from an SFT probe on seed 42 over 1e-3 to 3e-2 (runs/sft_probe_hybrid_*); GRPO lr = "
     "SFT lr / 30, as for LoRA (3e-4 / 1e-5). The (IA)^3 probe at 3e-2 (99.3%) did not reproduce in the "
     "full runs (98.0% on the same seed), so (IA)^3 was rerun at SFT 1e-2, GRPO 3e-4.",
     [num("params", setting("trainable_parameters"))] + GRPO_STAGES,
     [("LoRA attn1_mlp2 (reference)", seeds(HYB + "{s}")),
      ("LoRA all_r1", seeds("full_sft_grpo_hybrid_cases_examples_all_r1_seed{s}")),
      ("DoRA all_r1", seeds("full_sft_grpo_hybrid_cases_examples_dora_seed{s}")),
      ("LoRA-FA attn1_mlp2 (A frozen)", seeds("full_sft_grpo_hybrid_cases_examples_lorafa_seed{s}")),
      ("VeRA r1024", seeds("full_sft_grpo_hybrid_cases_examples_vera_seed{s}")),
      ("(IA)^3, SFT lr 3e-2", seeds("full_sft_grpo_hybrid_cases_examples_ia3_seed{s}")),
      ("(IA)^3, SFT lr 1e-2", seeds("full_sft_grpo_hybrid_cases_examples_ia3_lr1e-2_seed{s}"))]),

    ("24. SFT data selection and token weighting: EpiSelect, ADO, RHO-LOSS, Rho-1, focal loss (B75 recipe)",
     "The submitted recipe (SFT 171 steps of 32, GRPO 200 steps at T=1.0, then 75 steps at T=1.4) with "
     "the SFT batches drawn differently. Reference: three shuffled epochs. natural: each example's "
     "template drawn uniformly (the template sizes), then the next question of that template; this "
     "isolates the sampler. EpiSelect (Su et al., 2026, arXiv 2608.11746; arith/episelect.py): every 5 "
     "steps from step 20, fit L_m = eps_m + beta_m n_m^-alpha_m to each template's smoothed training "
     "loss and sample templates by softmax(alpha_m (L_m - eps_m) / tau), mixed 0.9 / 0.1 with the "
     "running mean of past distributions. One law per template (the official EpiSelect_diag ablation): "
     "with near-uniform sampling the cross-template weights of the full law are not identified. At the "
     "paper's tau = 1 the distribution stays uniform (0.166-0.167 in a seed-42 pilot, tmp_smoke/episelect): "
     "per-token SFT losses are 0.01-0.06 nats after step 20, about 100x smaller than in pretraining, so "
     "the runs use tau = 0.01. ADO (Jiang et al., 2024; the official baseline of the EpiSelect code): the "
     "same per-template laws, templates weighted by alpha (L - eps) / n x sqrt(recent share), normalized, "
     "clipped at 1%. RHO-LOSS (Mindermann et al., 2022): each step keeps the 32 of 128 random candidates "
     "with the largest reducible loss (sequence loss minus the loss under an SFT model trained on the other "
     "half of train). Rho-1 (Lin et al., 2024): shuffled epochs, loss on the 60% of label tokens with the "
     "largest excess loss over the same two-fold reference (scripts/reference_losses.py). Focal loss "
     "(Lin et al., 2017; --focal-gamma 2): shuffled epochs, each token's cross-entropy times (1 - p)^2. "
     "After a few dozen steps most tokens have p > 0.999, so the loss and its gradient shrink with "
     "training; the rescaled variant (--focal-rescale) divides the factors by their mean in each "
     "micro-batch, keeping the scale of cross-entropy and changing only the relative token weights.",
     [acc("SFT (step 0)", val(0)), acc("GRPO 200", val(200)),
      acc("T=1.4 @75", at_continuation(val("last"), 75)),
      acc("a*b-c @75", at_continuation(val("last", "a*b-c"), 75)),
      acc("sampled err @0", sampled(0)), acc("sampled err @200", sampled(200)),
      acc("sampled err @75", at_continuation(sampled("last"), 75))],
     [("reference: shuffled epochs (B75 recipe)", seeds(HYB + "{s}")),
      ("natural: uniform template draws", seeds("full_sft_grpo_hybrid_cases_examples_natural_seed{s}")),
      ("EpiSelect, one law per template, tau 0.01", seeds("full_sft_grpo_hybrid_cases_examples_episelect_diag_tau0.01_seed{s}")),
      ("ADO", seeds("full_sft_grpo_hybrid_cases_examples_ado_seed{s}")),
      ("RHO-LOSS, 32 of 128", seeds("full_sft_grpo_hybrid_cases_examples_rho_loss_seed{s}")),
      ("Rho-1, 60% of tokens", seeds("full_sft_grpo_hybrid_cases_examples_rho1_seed{s}")),
      ("focal loss, gamma 2", seeds("full_sft_grpo_hybrid_cases_examples_focal_g2_seed{s}")),
      ("focal loss, gamma 2, rescaled to mean 1",
       seeds("full_sft_grpo_hybrid_cases_examples_focal_g2_rescale_seed{s}"))]),
]


# ---------------------------------------------------------------------------------------------

class Tables:
    def __init__(self, results):
        def rows(name):
            with open(results / name) as f:
                return list(csv.DictReader(f))
        self.runs = {r["run"]: r for r in rows("runs.csv")}
        self.evals = defaultdict(dict)
        for r in rows("evals.csv"):
            self.evals[(r["run"], r["split"], r["group"])][int(r["step"])] = float(r["accuracy"])
        self.sampled = {}
        for r in rows("sampled.csv"):
            if "/inference" in r["source"] or "candidate_step" in r["source"]:
                continue
            step = int(r["step"]) if r["step"] else None
            self.sampled[(r["run"], step, r["split"])] = r
        self.curves = defaultdict(dict)
        for r in rows("train_curves.csv"):
            if r["frac_zero_std"]:
                self.curves[r["run"]][int(r["step"])] = {"frac_zero_std": float(r["frac_zero_std"])}
        self.inference = {}
        for r in rows("inference.csv"):
            folder = r["folder"]
            prefix = Path(r["source"]).name.removesuffix("_metrics.json")
            if r["accuracy"]:
                self.inference[(folder, prefix, r["group"])] = float(r["accuracy"])


def cell(tables, runs, fn, kind):
    values = []
    for run in runs:
        if run.startswith("@"):  # stand-alone evaluation file: @<folder>/<file prefix>
            folder, prefix = run[1:].rsplit("/", 1)
            group = getattr(fn, "group", None)
            value = tables.inference.get((folder, prefix, group)) if group else None
        else:
            value = fn(tables, run)
        if value is not None:
            values.append(value if kind == TEXT else float(value))
    if not values:
        return "-" if getattr(fn, "standalone", False) else status(tables, runs)
    if kind == TEXT:
        return str(values[0])
    show = (lambda v: f"{100 * v:.1f}") if kind == PCT else (lambda v: f"{v:,.0f}" if v == int(v) and v >= 1000 else f"{v:.3g}")
    text = show(sum(values) / len(values))
    if len(values) > 1:
        text += " (" + "/".join(show(v) for v in values) + ")"
    elif len(runs) > 1:
        text += f" (1 of {len(runs)} seeds)"
    return text


def status(tables, runs):
    """Why a cell is empty: not started, still training, or not measured for this run."""
    names = [fixed_step(r)[0] for r in runs if not r.startswith("@")]
    if names and not any(n in tables.runs for n in names):
        return "pending"
    if any(n in tables.runs and not tables.runs[n].get("train_seconds") for n in names):
        return "running"
    return "-"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    tables = Tables(args.results)
    lines = ["# Ablations", "", __doc__.split("\n\n", 2)[2].strip(), ""]
    for title, description, columns, rows in SECTIONS:
        lines += [f"## {title}", "", description, "",
                  "| Setting | " + " | ".join(h for h, _, _ in columns) + " |",
                  "|---" * (len(columns) + 1) + "|"]
        for label, runs in rows:
            lines.append(f"| {label} | " + " | ".join(cell(tables, runs, fn, kind) for _, fn, kind in columns) + " |")
        lines.append("")
    out = args.results / "ablations.md"
    out.write_text("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
