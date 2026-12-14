"""Re-run the report's controlled experiments and compare them with the numbers we recorded.

The experiments and their command-line changes are listed in arith/experiments.py. Each full
pipeline takes 45-90 minutes on one NVIDIA L40S; the report averages seeds 42, 1 and 2.

    python scripts/experiments.py list
    python scripts/experiments.py run trace_mul_handout grpo_T1.4 --seeds 42 1 2
    python scripts/experiments.py summary trace_mul_handout grpo_T1.4 --seeds 42 1 2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arith.experiments import EXPERIMENTS, run, summary  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["list", "run", "summary"])
    p.add_argument("experiments", nargs="*", help="experiment keys (default for summary: all)")
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--no-sampled", action="store_true", help="skip the sampled error (8 samples per question)")
    args = p.parse_args()
    unknown = [k for k in args.experiments if k not in EXPERIMENTS]
    if unknown:
        p.error(f"unknown experiments {unknown}; see `python scripts/experiments.py list`")

    if args.command == "list":
        for key, exp in EXPERIMENTS.items():
            print(f"{key:<24} {exp.kind:<9} {exp.where:<17} {exp.label}\n{'':<24} changes: {exp.changes()}")
    elif args.command == "run":
        for key in args.experiments:
            for seed in args.seeds:
                print(f"\n=== {key}, seed {seed}", flush=True)
                run(key, seed, sampled=not args.no_sampled)
        print(summary(args.experiments, args.seeds))
    else:
        print(summary(args.experiments or list(EXPERIMENTS), args.seeds))


if __name__ == "__main__":
    main()
