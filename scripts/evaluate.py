"""Greedy inference and scoring. This is the exact script used to produce Kaggle submissions.

One greedy completion per question, at most 128 new tokens, a fixed prompt template, and the
official parser. Examples:

    # validation accuracy (overall, per difficulty, per template) of an adapter
    python scripts/evaluate.py --adapter runs/X/adapter --prompt steps --split validation

    # Kaggle submission
    python scripts/evaluate.py --adapter runs/X/adapter --prompt steps --split test

    # any CSV with id,expression[,answer] columns (e.g. a fresh hidden set)
    python scripts/evaluate.py --adapter runs/X/adapter --prompt steps --data path/to/questions.csv
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arith.data import load_csv, load_split  # noqa: E402
from arith.metrics import format_metrics, score  # noqa: E402
from arith.modeling import MAX_NEW_TOKENS, generate, greedy_config, load_for_inference  # noqa: E402
from arith.prompts import get_prompt  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adapter", type=Path, help="LoRA adapter directory; omit for the frozen base model")
    p.add_argument("--prompt", nargs="+", default=["steps"], help="prompt template name(s)")
    p.add_argument("--split", nargs="+", default=["validation"],
                   help="train | validation | test | train_pool | holdout")
    p.add_argument("--data", type=Path, help="score a CSV file instead of named splits")
    p.add_argument("--out", type=Path, help="output directory (default: <adapter>/../eval or runs/base/eval)")
    p.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--tag", default="", help="suffix for output file names")
    return p.parse_args()


def write_outputs(out_dir, name, generations, metrics):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "answer"])
        writer.writeheader()
        writer.writerows({"id": g["id"], "answer": g["prediction"]} for g in generations)
    with open(out_dir / f"{name}.jsonl", "w") as f:
        f.writelines(json.dumps(g) + "\n" for g in generations)
    (out_dir / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2))


def main():
    args = parse_args()
    assert args.max_new_tokens <= MAX_NEW_TOKENS, "the competition allows at most 128 new tokens"
    model, tok = load_for_inference(args.adapter)
    config = greedy_config(tok, model, args.max_new_tokens, args.repetition_penalty)
    out_dir = args.out or (args.adapter.parent / "eval" if args.adapter else Path("runs/base/eval"))
    datasets = {args.data.stem: load_csv(args.data)} if args.data else {s: load_split(s) for s in args.split}

    for prompt_name in args.prompt:
        build_prompt = get_prompt(prompt_name)
        for data_name, rows in datasets.items():
            start = time.monotonic()
            generations = generate(model, tok, [build_prompt(r["expression"]) for r in rows], config,
                                   args.batch_size)
            metrics = score(rows, generations)
            name = f"{prompt_name}_{data_name}{args.tag}"
            write_outputs(out_dir, name, generations, metrics)
            print(f"\n[{name}] adapter={args.adapter} max_new_tokens={args.max_new_tokens} "
                  f"repetition_penalty={args.repetition_penalty} ({time.monotonic() - start:.0f}s)")
            print(format_metrics(metrics))
    print(f"\nOutputs written to {out_dir}")


if __name__ == "__main__":
    main()
