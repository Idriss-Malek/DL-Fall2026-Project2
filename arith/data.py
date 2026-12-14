"""Dataset loading, question templates, and the fixed train/holdout split."""
import csv
import random
import re
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "nyu-dl-f26-project-2"
DIFFICULTIES = ("easy", "medium", "hard")

# Every split uses exactly these six expression shapes (N = an integer literal).
_SHAPE_TO_TEMPLATE = {
    "N + N": "a+b",
    "N - N": "a-b",
    "N * N": "a*d",
    "N + N * N": "a+d*d",
    "(N - N) * N": "(a-b)*d",
    "N * N - N": "a*b-c",
}
TEMPLATES = tuple(_SHAPE_TO_TEMPLATE.values())

# A slice of train that is never trained on, used next to validation for checkpoint selection
# (validation alone has only 50 questions per template).
HOLDOUT_PER_TEMPLATE = 50
HOLDOUT_SEED = 0
# Two stratified halves of train for reference models: each example is scored by the model trained
# on the other half (scripts/reference_losses.py).
FOLD_SEED = 0


def template_of(expression):
    shape = re.sub(r"\d+", "N", expression.strip())
    return _SHAPE_TO_TEMPLATE.get(shape, "other")


def load_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["template"] = template_of(row["expression"])
        if "answer" in row:
            row["answer"] = int(row["answer"])
    return rows


def split_train(rows, per_template=HOLDOUT_PER_TEMPLATE, seed=HOLDOUT_SEED):
    """Return (train_pool, holdout), stratified by template and deterministic in `seed`."""
    by_template = defaultdict(list)
    for row in rows:
        by_template[row["template"]].append(row)
    rng = random.Random(seed)
    holdout_ids = set()
    for template in sorted(by_template):
        chosen = rng.sample(by_template[template], per_template)
        holdout_ids.update(row["id"] for row in chosen)
    pool = [row for row in rows if row["id"] not in holdout_ids]
    holdout = [row for row in rows if row["id"] in holdout_ids]
    return pool, holdout


def load_split(name):
    """Named splits: train, validation, test, train_pool (train minus holdout), holdout, and
    train_fold_a / train_fold_b (stratified halves of train)."""
    if name in ("train_pool", "holdout"):
        pool, holdout = split_train(load_csv(DATA_DIR / "train.csv"))
        return pool if name == "train_pool" else holdout
    if name in ("train_fold_a", "train_fold_b"):
        train = load_csv(DATA_DIR / "train.csv")
        fold_a = {row["id"] for row in subsample_by_template(train, 0.5, FOLD_SEED)}
        return [row for row in train if (row["id"] in fold_a) == (name == "train_fold_a")]
    return load_csv(DATA_DIR / f"{name}.csv")


def subsample_by_template(rows, fraction, seed):
    """`fraction` of each template's rows, in their original order.

    Each template's rows are shuffled once with `seed` and the first ones kept, so for one seed the
    questions kept at a smaller fraction are a subset of those kept at a larger fraction.
    """
    by_template = defaultdict(list)
    for row in rows:
        by_template[row["template"]].append(row)
    rng = random.Random(seed)
    kept = set()
    for template in sorted(by_template):
        group = list(by_template[template])
        rng.shuffle(group)
        kept.update(row["id"] for row in group[:round(fraction * len(group))])
    return [row for row in rows if row["id"] in kept]


def filter_by_pass_rate(rows, pass_rates, keep_solved_frac, seed):
    """Drop questions the policy always solves (zero GRPO gradient), keeping a random fraction of them.

    `pass_rates` maps question id -> {"pass_rate": float, ...} as written by scripts/profile_pass_rates.py.
    """
    rng = random.Random(seed)
    solved = [r for r in rows if pass_rates[r["id"]]["pass_rate"] == 1.0]
    unsolved = [r for r in rows if pass_rates[r["id"]]["pass_rate"] < 1.0]
    kept_solved = rng.sample(solved, round(keep_solved_frac * len(solved)))
    return unsolved + kept_solved


def curriculum_order(rows, total, seed):
    """`total` training prompts in curriculum order: every easy question, then every medium one,
    then every hard one (each stage shuffled), then a shuffled mix of all questions for the rest."""
    rng = random.Random(seed)
    ordered = []
    for difficulty in DIFFICULTIES:
        stage = [r for r in rows if r["difficulty"] == difficulty]
        rng.shuffle(stage)
        ordered += stage
    while len(ordered) < total:
        mixed = list(rows)
        rng.shuffle(mixed)
        ordered += mixed
    return ordered[:total]
