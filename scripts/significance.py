"""Which differences between configurations are larger than the noise? Writes results/significance.md.

For each comparison of a configuration B with a baseline A (same seeds 42, 1, 2):
  * sampled error (8 samples per validation question at T = 1.0): the difference B - A with a 95%
    interval from a two-level paired bootstrap, resampling seeds and then questions (both runs keep
    the same seeds and questions in every resample), and a two-sided bootstrap p-value;
  * greedy validation errors pooled over seeds (at most 900 answers each) and Fisher's exact test.
    Greedy predictions per question are not saved during training, so this test is unpaired, which
    makes it conservative.

    python scripts/significance.py [--reps 20000] [--out results/significance.md]
"""
import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
RUNS = Path("runs")
HYB = "full_sft_grpo_hybrid_cases_examples"
SAMPLES = 8


def cont(seed, suffix=""):
    """The T = 1.4 continuation of the final recipe (seed 42's ran for 400 steps)."""
    base = f"{HYB}_seed42_cont400_T1.4" if seed == 42 else f"{HYB}_seed{seed}_cont200_T1.4"
    return base + suffix


def stage(run_of_seed, step):
    return lambda seed: (run_of_seed(seed), step)


REF = stage(lambda s: f"{HYB}_seed{s}", 200)
SFT = stage(lambda s: f"{HYB}_seed{s}", 0)
B = stage(cont, 200)


def variant(pattern, step=200):
    return stage(lambda s: pattern.format(s=s), step)


# (section, label, baseline, configuration)
COMPARISONS = [
    ("Training stages", "GRPO only (no SFT, steps prompt, 1 seed) -> SFT + GRPO 200",
     stage(lambda s: "full_grpo_only_seed42" if s == 42 else "missing", 200), REF),
    ("Training stages", "SFT -> GRPO 200", SFT, REF),
    ("Training stages", "GRPO 200 -> T = 1.4 continuation 200 (B)", REF, B),
    ("Training stages", "SFT -> B", SFT, B),
    ("Continuation (vs B)", "fixed-length normalization (dr_grpo), std kept",
     B, variant(HYB + "_seed{s}_cont200_T1.4_drgrpo_scale")),
    ("Continuation (vs B)", "no std scaling (bnpo)", B, variant(HYB + "_seed{s}_cont200_T1.4_bnpo_noscale")),
    ("Continuation (vs B)", "dr_grpo, no std (D)",
     B, stage(lambda s: f"{HYB}_seed42_cont400_T1.4_drgrpo" if s == 42 else f"{HYB}_seed{s}_cont200_T1.4_drgrpo", 200)),
    ("Continuation (vs B)", "T = 1.0 instead of 1.4 (A)",
     B, stage(lambda s: f"{HYB}_seed42_cont400" if s == 42 else f"{HYB}_seed{s}_cont200", 200)),
    ("Continuation (vs B)", "branched rollouts (C)",
     B, stage(lambda s: f"{HYB}_seed42_cont400_branch_T1.4" if s == 42 else f"{HYB}_seed{s}_cont200_branch_T1.4", 200)),
    *[("GRPO stage (vs GRPO 200)", label, REF, variant(f"grpo_stage_hybrid_{tag}_seed{{s}}"))
      for tag, label in [("G8", "G = 8"), ("G32", "G = 32"), ("T0.7", "T = 0.7"), ("T1.4", "T = 1.4"),
                         ("lr5e-6", "lr 5e-6"), ("lr3e-5", "lr 3e-5"), ("hardonly", "hard questions only"),
                         ("cosine", "cosine schedule"), ("kl0.04", "KL 0.04"), ("q16", "16 questions per step"),
                         ("posadv", "positive advantages only"), ("negadv", "negative advantages only"),
                         ("lossgrpo", "grpo loss (per-answer length)"), ("drgrpo", "Dr. GRPO"),
                         ("binary", "binary reward"), ("steppartial", "step_partial reward"),
                         ("firsterror", "first-error credit")]],
    *[("GRPO stage (vs GRPO 200)", label, REF, variant(f"grpo_stage_hybrid_{tag}_seed{{s}}", 400))
      for tag, label in [("ppo2", "PPO-style reuse, 2 steps per batch (step 400)"),
                         ("gspo2", "GSPO, 2 steps per batch (step 400)")]],
    *[("LoRA, optimizer, SFT (vs GRPO 200)", label, REF, variant(f"{HYB}_{tag}_seed{{s}}"))
      for tag, label in [("all_r1", "all modules rank 1 (550k)"), ("starter_qv_r8", "q/v rank 8 (541k)"),
                         ("attn_r7", "attention rank 7"), ("mlp_r2", "MLP rank 2"), ("attn_r1", "attention rank 1 (135k)"),
                         ("first12_attn2_mlp4", "layers 0-11 only (same budget)"),
                         ("last12_attn2_mlp4", "layers 12-23 only (same budget)"), ("a16", "alpha 16"),
                         ("a64", "alpha 64"), ("loraplus", "LoRA+ (same lr: SFT collapses)"), ("muon", "Muon"),
                         ("muon_lr1e-4", "Muon, SFT lr 1e-4"), ("sftbs16", "SFT batch 16"),
                         ("dora", "DoRA all_r1 (854k)"), ("lorafa", "LoRA-FA (A frozen, 559k)"),
                         ("vera", "VeRA r1024 (476k)"), ("ia3", "(IA)^3, SFT lr 3e-2 (399k)"),
                         ("ia3_lr1e-2", "(IA)^3, SFT lr 1e-2 (399k)")]],
    ("LoRA, optimizer, SFT (vs GRPO 200)", "DoRA all_r1 vs LoRA all_r1",
     variant(HYB + "_all_r1_seed{s}"), variant(HYB + "_dora_seed{s}")),
    ("Traces and prompt (vs GRPO 200)", "mul traces", REF, variant("full_sft_grpo_mul_cases_examples_mul_seed{s}")),
    ("Traces and prompt (vs GRPO 200)", "handout prompt", REF, variant("full_sft_grpo_hybrid_cases_handout_seed{s}")),
    *[("Trace format, handout example only (vs hybrid)", label, variant("full_sft_grpo_hybrid_cases_handout_seed{s}"), other)
      for label, other in [
          ("mul", stage(lambda s: "full_sft_grpo_v3_seed42" if s == 42 else f"full_sft_grpo_mul_seed{s}", 200)),
          ("mul_round", variant("full_sft_grpo_mul_round_seed{s}")),
          ("column", variant("full_sft_grpo_column_seed{s}")),
          ("column_labeled", variant("full_sft_grpo_column_labeled_seed{s}"))]],
    *[("SFT data selection (vs B75 recipe)", f"{label}: {when}", base, variant(f"{HYB}_{tag}_seed{{s}}{suffix}", step))
      for tag, label in (("natural", "natural sampling"), ("episelect_diag_tau0.01", "EpiSelect"), ("ado", "ADO"),
                         ("rho_loss", "RHO-LOSS"), ("rho1", "Rho-1"), ("focal_g2", "focal loss"),
                         ("focal_g2_rescale", "focal loss, rescaled"))
      for when, base, suffix, step in (("after SFT", SFT, "", 0), ("after GRPO 200", REF, "", 200),
                                       ("after T=1.4 step 75", stage(cont, 75), "_cont75_T1.4", 75))],
    *[("SFT data selection (EpiSelect vs natural)", when, variant(f"{HYB}_natural_seed{{s}}{suffix}", step),
       variant(f"{HYB}_episelect_diag_tau0.01_seed{{s}}{suffix}", step))
      for when, suffix, step in (("after SFT", "", 0), ("after GRPO 200", "", 200),
                                 ("after T=1.4 step 75", "_cont75_T1.4", 75))],
    *[("SFT data (vs full data)", f"SFT on {f}% of train: after SFT", SFT, variant(f"{HYB}_frac{f}_seed{{s}}", 0))
      for f in (10, 25, 50)],
    *[("SFT data (vs full data)", f"SFT on {f}% of train: after GRPO 200", REF, variant(f"{HYB}_frac{f}_seed{{s}}"))
      for f in (10, 25, 50)],
    *[("SFT data (GRPO gain)", f"{f}% of train: SFT -> GRPO 200", variant(f"{HYB}_frac{f}_seed{{s}}", 0),
       variant(f"{HYB}_frac{f}_seed{{s}}")) for f in (10, 25, 50)],
]


def wrong_counts(run, step):
    """Wrong samples per validation question (in question order), or None if not measured."""
    path = RUNS / run / "diagnostics" / f"step_{step}" / "sampled_validation.json"
    if not path.exists():
        return None
    profile = json.loads(path.read_text())
    return np.array([round((1 - profile[q]["pass_rate"]) * profile[q]["samples"]) for q in sorted(profile)])


def greedy_wrong(run, step):
    path = RUNS / run / "evals.jsonl"
    if not path.exists():
        return None
    for line in open(path):
        record = json.loads(line)
        if record["step"] == step and "validation" in record:
            m = record["validation"]["all"]
            return round((1 - m["accuracy"]) * m["n"]), m["n"]
    return None


def fisher_two_sided(a, n_a, b, n_b):
    """Fisher's exact test for a/n_a vs b/n_b errors."""
    total, k = n_a + n_b, a + b
    def prob(x):
        return comb(n_a, x) * comb(n_b, k - x) / comb(total, k)
    observed = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, k - n_b), min(k, n_a) + 1) if prob(x) <= observed * (1 + 1e-9)))


def paired_bootstrap(base, other, reps, rng):
    """Mean difference (other - base) in error rate, its 95% interval and a two-sided p-value."""
    diff = (other - base) / SAMPLES  # seeds x questions
    n_seeds, n_questions = diff.shape
    seeds = rng.integers(0, n_seeds, size=(reps, n_seeds))
    questions = rng.integers(0, n_questions, size=(reps, n_questions))
    means = diff[seeds[:, :, None], questions[:, None, :]].mean(axis=(1, 2))
    low, high = np.percentile(means, [2.5, 97.5])
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return diff.mean(), low, high, p


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reps", type=int, default=20000)
    p.add_argument("--out", type=Path, default=Path("results/significance.md"))
    args = p.parse_args()
    rng = np.random.default_rng(0)
    md = ["# Significance of the main comparisons", "",
          "Built by scripts/significance.py. Sampled error: 8 samples per validation question at T = 1.0;",
          "the difference (configuration - baseline, in points) has a 95% interval from a paired two-level",
          "bootstrap over seeds and questions. Greedy: wrong answers pooled over seeds (300 questions per seed),",
          "Fisher's exact test (unpaired, so conservative). Only seeds present for both runs are used."]
    section = None
    results = []
    for sec, label, base_of, other_of in COMPARISONS:
        if sec != section:
            section = sec
            md += ["", f"## {sec}", "", "| comparison | seeds | sampled error: baseline -> config | difference [95% CI] | p |"
                   " greedy wrong: baseline -> config | Fisher p |", "|---|---|---|---|---|---|---|"]
        pairs = [(wrong_counts(*base_of(s)), wrong_counts(*other_of(s))) for s in SEEDS]
        pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
        greedy = [(greedy_wrong(*base_of(s)), greedy_wrong(*other_of(s))) for s in SEEDS]
        greedy = [(a, b) for a, b in greedy if a is not None and b is not None]
        if not pairs and not greedy:
            md.append(f"| {label} | 0 | pending | | | | |")
            continue
        row = {"section": sec, "label": label, "seeds": len(pairs)}
        cells = [label, str(len(pairs))]
        if pairs:
            base, other = np.array([a for a, _ in pairs]), np.array([b for _, b in pairs])
            mean, low, high, pval = paired_bootstrap(base, other, args.reps, rng)
            row.update(base_error=base.mean() / SAMPLES, error=other.mean() / SAMPLES, diff=mean, low=low, high=high, p=pval)
            cells += [f"{100 * base.mean() / SAMPLES:.2f} -> {100 * other.mean() / SAMPLES:.2f}",
                      f"{100 * mean:+.2f} [{100 * low:+.2f}, {100 * high:+.2f}]", f"{pval:.3f}"]
        else:
            cells += ["pending", "", ""]
        if greedy:
            a = sum(x[0] for x, _ in greedy); n_a = sum(x[1] for x, _ in greedy)
            b = sum(y[0] for _, y in greedy); n_b = sum(y[1] for _, y in greedy)
            fp = fisher_two_sided(a, n_a, b, n_b)
            row.update(greedy_base=(a, n_a), greedy=(b, n_b), fisher_p=fp)
            cells += [f"{a}/{n_a} -> {b}/{n_b}", f"{fp:.3f}"]
        else:
            cells += ["pending", ""]
        results.append(row)
        md.append("| " + " | ".join(cells) + " |")
    md += ["", "How large must a greedy difference be? With 900 answers per configuration and 3 errors in the",
           "baseline (99.7%), Fisher's test reaches p < 0.05 only when the other configuration makes at least",
           f"{next(b for b in range(3, 60) if fisher_two_sided(3, 900, b, 900) < 0.05)} errors "
           f"({100 * (1 - next(b for b in range(3, 60) if fisher_two_sided(3, 900, b, 900) < 0.05) / 900):.1f}%).", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(md) + "\n")
    args.out.with_suffix(".json").write_text(json.dumps(results, indent=1, default=float))
    print("\n".join(md))


if __name__ == "__main__":
    main()
