"""Estimate each training question's pass rate under the current policy.

Samples `--samples` completions per question at `--temperature` (the GRPO sampling setup) and scores
them against the provided training labels. The output feeds `train_grpo.py --pass-rates`, which
drops always-solved questions: a group with identical rewards gives GRPO no gradient.

    python scripts/profile_pass_rates.py --adapter runs/X/checkpoints/step_50 --prompt steps \
        --split train_pool --out runs/profiles/X_step50.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arith.data import load_split  # noqa: E402
from arith.modeling import MAX_NEW_TOKENS, generate, load_for_inference, sampling_config  # noqa: E402
from arith.official_reward import parse_answer  # noqa: E402
from arith.prompts import get_prompt  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--prompt", default="steps")
    p.add_argument("--split", default="train_pool")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--completions-out", type=Path, help="also save every sampled completion (JSONL)")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    model, tok = load_for_inference(args.adapter)
    config = sampling_config(tok, model, args.temperature, MAX_NEW_TOKENS)
    rows = load_split(args.split)
    build_prompt = get_prompt(args.prompt)
    conversations = [build_prompt(r["expression"]) for r in rows for _ in range(args.samples)]
    generations = generate(model, tok, conversations, config, args.batch_size)

    profile = {}
    for i, row in enumerate(rows):
        group = generations[i * args.samples:(i + 1) * args.samples]
        n_correct = sum(parse_answer(g["completion"]) == row["answer"] for g in group)
        profile[row["id"]] = {"template": row["template"], "difficulty": row["difficulty"],
                              "pass_rate": n_correct / args.samples, "samples": args.samples}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profile, indent=1))
    if args.completions_out:
        with open(args.completions_out, "w") as f:
            for i, row in enumerate(rows):
                for g in generations[i * args.samples:(i + 1) * args.samples]:
                    f.write(json.dumps({"id": row["id"], "completion": g["completion"]}) + "\n")

    by_template = defaultdict(list)
    for entry in profile.values():
        by_template[entry["template"]].append(entry["pass_rate"])
    print(f"pass rates: adapter={args.adapter} k={args.samples} T={args.temperature}")
    for template, rates in sorted(by_template.items()):
        print(f"  {template:>8}: mean {sum(rates) / len(rates):5.1%}  always solved "
              f"{sum(r == 1 for r in rates) / len(rates):5.1%}  never solved "
              f"{sum(r == 0 for r in rates) / len(rates):5.1%}  (n={len(rates)})")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
