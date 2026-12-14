"""What does GRPO change? Sharpening and error types from the saved validation samples.

Reads the 8 samples per validation question (T = 1.0) that scripts/profile_pass_rates.py --completions-out
saved (runs/<run>/diagnostics/step_<N>/sampled_validation.jsonl) at each stage of
a run family (SFT = GRPO step 0, GRPO steps, the T = 1.4 continuation) for seeds 42, 1 and 2, and writes
results/sampling_analysis.md and .json:

  1. Sharpening: per stage, sampled accuracy, pass@8 (solved by at least one sample), majority-vote
     accuracy, and how many questions are never / always solved; then where the questions that SFT
     never, sometimes or always solved end up after GRPO. If GRPO only sharpens, questions SFT never
     solved stay unsolved while sometimes-solved ones become always solved.
  2. Error types: the first wrong step of every wrong sample (arith/error_taxonomy.py), per stage.

    python scripts/sampling_analysis.py [--out results/sampling_analysis]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arith.data import TEMPLATES, load_split  # noqa: E402
from arith.error_taxonomy import COARSE, COARSE_ORDER, classify  # noqa: E402
from arith.official_reward import parse_answer  # noqa: E402

SEEDS = (42, 1, 2)
RUNS = Path("runs")
HYB = "full_sft_grpo_hybrid_cases_examples"


def continuation(seed):
    return f"{HYB}_seed42_cont400_T1.4" if seed == 42 else f"{HYB}_seed{seed}_cont200_T1.4"


def stage_files(run, steps):
    return [(f"GRPO {s}" if s else "SFT", f"{run}/diagnostics/step_{s}/sampled_validation.jsonl") for s in steps]


# family -> seed -> [(stage label, completions file)]
FAMILIES = {
    "final recipe": {s: stage_files(f"{HYB}_seed{s}", (0, 25, 200))
                     + [("T=1.4 +100", f"{continuation(s)}/diagnostics/step_100/sampled_validation.jsonl"),
                        ("T=1.4 +200", f"{continuation(s)}/diagnostics/step_200/sampled_validation.jsonl")]
                     for s in SEEDS},
    **{f"SFT on {f}% of train": {s: stage_files(f"{HYB}_frac{f}_seed{s}", (0, 25, 200)) for s in SEEDS}
       for f in (10, 25, 50)},
    "positive advantages only": {s: stage_files(f"grpo_stage_hybrid_posadv_seed{s}", (0, 25, 200)) for s in SEEDS},
    "negative advantages only": {s: stage_files(f"grpo_stage_hybrid_negadv_seed{s}", (0, 25, 200)) for s in SEEDS},
}


def load_samples(path, rows):
    """{question id: [(completion, prediction)]} or None if the file is missing."""
    if not path.exists():
        return None
    samples = defaultdict(list)
    for line in open(path):
        g = json.loads(line)
        samples[g["id"]].append((g["completion"], parse_answer(g["completion"])))
    assert set(samples) == set(rows), f"{path} does not cover the split"
    return samples


def solve_counts(samples, rows):
    return {qid: sum(p == rows[qid]["answer"] for _, p in group) for qid, group in samples.items()}


def stage_summary(samples, rows):
    counts = solve_counts(samples, rows)
    k = len(next(iter(samples.values())))
    majority = sum(Counter(p for _, p in group).most_common(1)[0][0] == rows[qid]["answer"]
                   for qid, group in samples.items())
    n = len(rows)
    return {"k": k, "sampled_accuracy": sum(counts.values()) / (n * k), "pass_at_k": sum(c > 0 for c in counts.values()) / n,
            "majority": majority / n, "never": sum(c == 0 for c in counts.values()),
            "sometimes": sum(0 < c < k for c in counts.values()), "always": sum(c == k for c in counts.values())}


def bucket(count, k):
    return "never" if count == 0 else "always" if count == k else "sometimes"


def transitions(first, last, rows):
    """Counts of (bucket at the first stage, bucket at the last stage) over questions."""
    k = len(next(iter(first.values())))
    a, b = solve_counts(first, rows), solve_counts(last, rows)
    return Counter((bucket(a[q], k), bucket(b[q], k)) for q in rows)


def error_types(samples, rows):
    fine, by_template = Counter(), defaultdict(Counter)
    examples = defaultdict(list)
    for qid, group in samples.items():
        row = rows[qid]
        for completion, _ in group:
            result = classify(completion, row["expression"], row["answer"])
            if result is None:
                continue
            label, line = result
            fine[label] += 1
            by_template[row["template"]][COARSE[label]] += 1
            if len(examples[label]) < 3:
                examples[label].append(f"{row['expression']} -> {line}")
    return fine, by_template, examples


def mean(values):
    return sum(values) / len(values) if values else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("results/sampling_analysis"))
    args = p.parse_args()
    rows = {r["id"]: r for r in load_split("validation")}
    result, md = {}, ["# What GRPO changes: sharpening and error types (8 samples per validation question, T = 1.0)",
                      "", "Built by scripts/sampling_analysis.py. Counts are per seed (mean over the seeds present);",
                      "error counts are summed over seeds. 300 questions, so 2,400 samples per seed and stage.", ""]
    for family, per_seed in FAMILIES.items():
        loaded = {s: [(label, load_samples(RUNS / f, rows)) for label, f in stages] for s, stages in per_seed.items()}
        labels = [label for label, _ in next(iter(per_seed.values()))]
        present = {label: [samples for s in loaded for lab, samples in loaded[s] if lab == label and samples]
                   for label in labels}
        if not any(present.values()):
            md += [f"## {family}", "", "pending", ""]
            continue
        fam = result[family] = {"stages": {}, "transitions": {}, "errors": {}}
        md += [f"## {family}", "", "| stage | seeds | sampled acc. | pass@8 | majority@8 | never | sometimes | always |",
               "|---|---|---|---|---|---|---|---|"]
        for label in labels:
            summaries = [stage_summary(x, rows) for x in present[label]]
            if not summaries:
                md.append(f"| {label} | 0 | pending | | | | | |")
                continue
            avg = {key: mean([s[key] for s in summaries]) for key in summaries[0]}
            fam["stages"][label] = {"seeds": len(summaries), **avg, "per_seed": summaries}
            md.append(f"| {label} | {len(summaries)} | {avg['sampled_accuracy']:.2%} | {avg['pass_at_k']:.1%} | "
                      f"{avg['majority']:.1%} | {avg['never']:.1f} | {avg['sometimes']:.1f} | {avg['always']:.1f} |")

        # SFT -> last stage, pooled over seeds that have both.
        last_label = next((lab for lab in reversed(labels) if present[lab]), None)
        pooled = Counter()
        for s, stages in loaded.items():
            by_label = dict(stages)
            if by_label.get("SFT") and by_label.get(last_label) and last_label != "SFT":
                pooled += transitions(by_label["SFT"], by_label[last_label], rows)
        if pooled:
            fam["transitions"] = {f"{a}->{b}": n for (a, b), n in pooled.items()}
            fam["transitions_to"] = last_label
            md += ["", f"Where questions go from SFT to {last_label} (question x seed pairs):", "",
                   f"| at SFT | n | never at {last_label} | sometimes | always |", "|---|---|---|---|---|"]
            for a in ("never", "sometimes", "always"):
                total = sum(pooled[(a, b)] for b in ("never", "sometimes", "always"))
                md.append(f"| {a} | {total} | " + " | ".join(str(pooled[(a, b)]) for b in ("never", "sometimes", "always")) + " |")

        md += ["", "First wrong step, summed over seeds (fine labels; arith/error_taxonomy.py):", ""]
        fine_labels = sorted(COARSE, key=lambda x: (COARSE_ORDER.index(COARSE[x]), x))
        md += ["| stage | wrong | " + " | ".join(fine_labels) + " |", "|---|---|" + "---|" * len(fine_labels)]
        for label in labels:
            if not present[label]:
                continue
            fine, by_template, examples = Counter(), defaultdict(Counter), {}
            for samples in present[label]:
                f, t, e = error_types(samples, rows)
                fine += f
                for template, c in t.items():
                    by_template[template] += c
                for key, ex in e.items():
                    examples.setdefault(key, ex)
            fam["errors"][label] = {"seeds": len(present[label]), "fine": dict(fine),
                                    "coarse": {c: sum(n for k, n in fine.items() if COARSE[k] == c) for c in COARSE_ORDER},
                                    "by_template": {t: dict(by_template[t]) for t in TEMPLATES},
                                    "examples": examples}
            md.append(f"| {label} | {sum(fine.values())} | " + " | ".join(str(fine[x]) for x in fine_labels) + " |")
        first = fam["errors"].get("SFT")
        if first:
            md += ["", "Examples (SFT stage):", ""]
            md += [f"- {label}: " + "; ".join(f"`{x}`" for x in ex) for label, ex in sorted(first["examples"].items())]
        md.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=1))
    args.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
