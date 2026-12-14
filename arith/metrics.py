"""Exact-match scoring, broken down by difficulty and template."""
from collections import defaultdict

from .data import DIFFICULTIES, TEMPLATES
from .official_reward import INVALID, parse_answer


def score(rows, generations):
    """Attach predictions to `generations` (in place) and return a metrics dict.

    Rows without an `answer` (the test split) only get format statistics.
    """
    groups = defaultdict(list)
    for row, gen in zip(rows, generations):
        gen["id"] = row["id"]
        gen["prediction"] = parse_answer(gen["completion"])
        if "answer" in row:
            gen["correct"] = gen["prediction"] == row["answer"]
        for key in ("all", row.get("difficulty"), row["template"]):
            groups[key].append(gen)

    def summary(gens):
        out = {
            "n": len(gens),
            "valid": sum(g["prediction"] != INVALID for g in gens) / len(gens),
            "truncated": sum(not g["finished"] for g in gens) / len(gens),
            "mean_tokens": sum(g["n_tokens"] for g in gens) / len(gens),
        }
        if "correct" in gens[0]:
            out["accuracy"] = sum(g["correct"] for g in gens) / len(gens)
        return out

    order = ["all", *DIFFICULTIES, *TEMPLATES, "other"]
    return {key: summary(groups[key]) for key in order if groups.get(key)}


def format_metrics(metrics):
    lines = []
    for key, m in metrics.items():
        acc = f"acc {m['accuracy']:6.2%}  " if "accuracy" in m else ""
        lines.append(f"  {key:>8}: {acc}valid {m['valid']:6.2%}  truncated {m['truncated']:5.1%}  "
                     f"tokens {m['mean_tokens']:5.1f}  (n={m['n']})")
    return "\n".join(lines)
