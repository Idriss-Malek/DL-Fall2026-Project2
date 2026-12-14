"""Summarize scripts/adapter_ablation.py outputs (one JSON per seed) into results/adapter_ablation.md.

    python scripts/adapter_ablation_table.py [--inputs runs/analysis] [--out results/adapter_ablation.md]
"""
import argparse
import json
from pathlib import Path

TEMPLATES = ("a+b", "a-b", "a*d", "a+d*d", "(a-b)*d", "a*b-c")


def mean_cell(values, scale=100, digits=1):
    values = [v for v in values if v is not None]
    if not values:
        return "-"
    text = f"{scale * sum(values) / len(values):.{digits}f}"
    if len(values) > 1:
        text += " (" + "/".join(f"{scale * v:.{digits}f}" for v in values) + ")"
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", type=Path, default=Path("runs/analysis"))
    p.add_argument("--out", type=Path, default=Path("results/adapter_ablation.md"))
    args = p.parse_args()
    files = sorted(args.inputs.glob("adapter_ablation_seed*.json"))
    if not files:
        raise SystemExit(f"no adapter_ablation_seed*.json in {args.inputs}")
    data = [json.loads(f.read_text()) for f in files]
    seeds = [f.stem.removeprefix("adapter_ablation_seed") for f in files]
    md = ["# Adapter ablation at inference", "",
          f"Built by scripts/adapter_ablation_table.py from {', '.join(f.name for f in files)} (seeds {', '.join(seeds)}).",
          "Final model = T = 1.4 continuation, step 75. *off*: those LoRA modules switched off (base weights).",
          "*revert*: those modules set back to the SFT adapter's weights (undoing GRPO there). Greedy accuracy",
          "and sampled error (8 samples per question, T = 1.0) on validation, in %; mean (per seed).", "",
          "| edit | greedy | " + " | ".join(TEMPLATES) + " | sampled error |", "|---" * (len(TEMPLATES) + 3) + "|"]
    for edit in data[0]["greedy"]:
        greedy = [d["greedy"][edit] for d in data]
        sampled = [d["sampled"].get(edit, {}).get("all") for d in data]
        md.append(f"| {edit} | {mean_cell([g['all'] for g in greedy])} | "
                  + " | ".join(mean_cell([g.get(t) for g in greedy], digits=0) for t in TEMPLATES)
                  + f" | {mean_cell(sampled, digits=2)} |")
    md += ["", "Size of the weight change, ||B A * alpha / r|| (Frobenius, summed in quadrature over the group):", "",
           "| group | SFT adapter | final adapter | GRPO change | GRPO change / SFT |", "|---|---|---|---|---|"]
    for group in data[0]["weight_change"]:
        rows = [d["weight_change"][group] for d in data]
        md.append(f"| {group} | {mean_cell([r['sft'] for r in rows], 1, 3)} | {mean_cell([r['final'] for r in rows], 1, 3)} | "
                  f"{mean_cell([r['grpo_change'] for r in rows], 1, 3)} | "
                  f"{mean_cell([r['grpo_change'] / r['sft'] for r in rows], 100, 1)}% |")
    args.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
