"""Print the best checkpoint across one or more runs, by mean greedy accuracy over the eval splits.

Ties go to the earlier step (less training, less risk of over-fitting the selection sets).

    python scripts/best_checkpoint.py runs/sft runs/grpo         # prints runs/<run>/checkpoints/step_<N>
    python scripts/best_checkpoint.py runs/sft runs/grpo --table  # also prints every evaluation
"""
import argparse
import json
from pathlib import Path


def evaluations(run_dir):
    with open(run_dir / "evals.jsonl") as f:
        for line in f:
            record = json.loads(line)
            splits = {k: v for k, v in record.items() if k != "step"}
            mean = sum(m["all"]["accuracy"] for m in splits.values()) / len(splits)
            yield run_dir, record["step"], mean, splits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--table", action="store_true")
    p.add_argument("--skip-step0", action="store_true", help="ignore the untrained step-0 evaluation")
    args = p.parse_args()

    candidates = [e for run in args.runs if (run / "evals.jsonl").exists() for e in evaluations(run)
                  if not (args.skip_step0 and e[1] == 0)]
    if args.table:
        for run, step, mean, splits in candidates:
            detail = "  ".join(f"{k} {m['all']['accuracy']:.1%} (a*b-c {m.get('a*b-c', {}).get('accuracy', 0):.0%})"
                               for k, m in splits.items())
            print(f"{run.name:>28} step {step:>4}: mean {mean:.1%}  {detail}")
    run, step, mean, _ = max(candidates, key=lambda e: (e[2], -e[1]))
    if args.table:
        print(f"best: {run}/checkpoints/step_{step} (mean {mean:.2%})")
    else:
        print(f"{run}/checkpoints/step_{step}")


if __name__ == "__main__":
    main()
