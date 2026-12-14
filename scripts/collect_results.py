"""Gather every result under runs/ into flat CSV tables in results/ (re-run at any time).

    python scripts/collect_results.py [--runs runs] [--out results]

Tables:
  runs.csv       one row per training run: settings, parameter count, GPU, training time, best and
                 last greedy validation accuracy.
  evals.csv      greedy accuracy during training: run, step, split, group (all, easy/medium/hard,
                 each template), n, accuracy, valid, truncated, mean_tokens.
  sampled.csv    sampled error rate (8 samples per question at T=1.0): run, step, split, overall and
                 per-template error, questions with pass rate < 1 and <= 0.5.
  inference.csv  stand-alone evaluations (frozen base model, supplied baseline, prompt swaps, extra
                 greedy runs, test-set format checks): source file, split, group, metrics.
  test_csvs.csv  every test-set submission file with the number of answers that differ from the
                 reference submission.
  train_curves.csv  per-step training log: GRPO reward, share of zero-variance groups, completion
                 length, loss, gradient norm (SFT runs: loss).
Runs in runs/failed/ are skipped.
"""
import argparse
import csv
import json
import re
from pathlib import Path

GROUPS = ("all", "easy", "medium", "hard", "a+b", "a-b", "a*d", "a+d*d", "(a-b)*d", "a*b-c")
TEMPLATES = GROUPS[4:]
RUN_SETTINGS = (
    "init_adapter", "prompt", "trace_style", "branch_trace_style", "train_split", "lora_layout",
    "epochs", "steps", "lr", "batch_size", "micro_batch", "num_generations", "prompts_per_step",
    "temperature", "loss_type", "scale_rewards", "beta", "credit", "reward", "pass_rates", "seed",
    "train_fraction", "advantage_sign", "difficulty",
)
REFERENCE_SUBMISSION = Path("final_model/submission.csv")


def read_json(path):
    with open(path) as f:
        return json.load(f)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def metric_rows(metrics, **keys):
    """One row per group present in an evaluate.py metrics dict."""
    return [{**keys, "group": group, **{k: metrics[group].get(k) for k in
                                         ("n", "accuracy", "valid", "truncated", "mean_tokens")}}
            for group in GROUPS if group in metrics]


def training_runs(runs_dir):
    return sorted(d for d in runs_dir.iterdir()
                  if d.is_dir() and d.name != "failed" and (d / "config.json").exists()
                  and (d / "evals.jsonl").exists())


def run_kind(config):
    if config.get("num_generations"):
        return "grpo"
    return "sft" if config.get("trace_style") or config.get("epochs") else "other"


def collect_evals(run):
    rows = []
    for record in read_jsonl(run / "evals.jsonl"):
        for split, metrics in record.items():
            if isinstance(metrics, dict) and "all" in metrics:
                rows += metric_rows(metrics, run=run.name, step=record["step"], split=split)
    return rows


def run_row(run, eval_rows):
    config = read_json(run / "config.json")
    stats = read_json(run / "stats.json") if (run / "stats.json").exists() else {}
    validation = [r for r in eval_rows if r["split"] == "validation" and r["group"] == "all"]
    best = max(validation, key=lambda r: (r["accuracy"], -r["step"]), default=None)
    last = max(validation, key=lambda r: r["step"], default=None)
    return {
        "run": run.name, "kind": run_kind(config),
        **{key: config.get(key) for key in RUN_SETTINGS},
        "trainable_parameters": stats.get("trainable_parameters"), "gpu": stats.get("gpu"),
        "train_seconds": stats.get("seconds"), "peak_gib": stats.get("peak_allocated_gib"),
        "best_val_step": best and best["step"], "best_val_accuracy": best and best["accuracy"],
        "last_val_step": last and last["step"], "last_val_accuracy": last and last["accuracy"],
    }


def sampled_row(path, run_name, step):
    questions = read_json(path)
    pass_rates = [q["pass_rate"] for q in questions.values()]
    row = {"run": run_name, "step": step, "split": path.stem.removeprefix("sampled_"),
           "source": str(path), "n_questions": len(pass_rates),
           "sampled_error": 1 - sum(pass_rates) / len(pass_rates),
           "n_pass_lt_1": sum(p < 1 for p in pass_rates),
           "n_pass_le_half": sum(p <= 0.5 for p in pass_rates)}
    for template in TEMPLATES:
        rates = [q["pass_rate"] for q in questions.values() if q.get("template") == template]
        if rates:
            row[f"error_{template}"] = 1 - sum(rates) / len(rates)
    return row


CURVE_KEYS = {  # train_log.jsonl key -> column
    "reward": "reward", "reward_std": "reward_std", "frac_reward_zero_std": "frac_zero_std",
    "completions/mean_length": "mean_length", "loss": "loss", "grad_norm": "grad_norm",
    "learning_rate": "learning_rate",
}


def collect_curves(run):
    """Per-step training log (GRPO: reward, share of zero-variance groups, length; SFT: loss)."""
    path = run / "train_log.jsonl"
    if not path.exists():
        return []
    rows = []
    for record in read_jsonl(path):
        if "step" in record and ("loss" in record or "reward" in record):
            rows.append({"run": run.name, "step": record["step"],
                         **{column: record.get(key) for key, column in CURVE_KEYS.items()}})
    return rows


def collect_sampled(runs_dir):
    """Sampled-error files; the step comes from a step_N folder, else it is left empty."""
    rows = []
    for path in sorted(runs_dir.rglob("sampled_*.json")):
        relative = path.relative_to(runs_dir)
        if relative.parts[0] == "failed":
            continue
        match = re.search(r"step_(\d+)", str(relative))
        rows.append(sampled_row(path, relative.parts[0], int(match.group(1)) if match else None))
    return rows


def collect_inference(runs_dir):
    rows = []
    for path in sorted(runs_dir.rglob("*_metrics.json")):
        relative = path.relative_to(runs_dir)
        if relative.parts[0] == "failed":
            continue
        name = path.name.removesuffix("_metrics.json")
        split = next((s for s in ("validation", "holdout", "test", "train_pool") if s in name), "")
        rows += metric_rows(read_json(path), source=str(path), run=relative.parts[0],
                            folder=str(relative.parent), split=split)
    return rows


def answers(path):
    with open(path) as f:
        return {row[0]: row[1] for row in list(csv.reader(f))[1:]}


def collect_test_csvs(runs_dir, submissions_dir):
    reference = answers(REFERENCE_SUBMISSION) if REFERENCE_SUBMISSION.exists() else None
    paths = [p for p in runs_dir.rglob("*test.csv") if p.relative_to(runs_dir).parts[0] != "failed"]
    rows = []
    for path in sorted(paths) + sorted(submissions_dir.glob("*.csv")):
        submitted = answers(path)
        rows.append({"file": str(path), "rows": len(submitted),
                     "differs_from_reference": None if reference is None else
                     sum(submitted.get(k) != v for k, v in reference.items())})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--submissions", type=Path, default=Path("submissions"))
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    eval_rows, run_rows, curve_rows = [], [], []
    for run in training_runs(args.runs):
        rows = collect_evals(run)
        eval_rows += rows
        run_rows.append(run_row(run, rows))
        curve_rows += collect_curves(run)
    write_csv(args.out / "runs.csv", run_rows)
    write_csv(args.out / "evals.csv", eval_rows)
    write_csv(args.out / "train_curves.csv", curve_rows)
    write_csv(args.out / "sampled.csv", collect_sampled(args.runs))
    write_csv(args.out / "inference.csv", collect_inference(args.runs))
    write_csv(args.out / "test_csvs.csv", collect_test_csvs(args.runs, args.submissions))


if __name__ == "__main__":
    main()
