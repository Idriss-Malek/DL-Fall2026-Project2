"""Figures for the ICML-format report (run scripts/collect_results.py first).

    python scripts/report_figures.py [--results results] [--out report/figures]

Writes training_curves.pdf/.png: (a) GRPO training reward and (b) the share of groups whose rewards
are not all equal (the only groups that produce a policy gradient), for GRPO from the base model, GRPO
after SFT (T = 1.0) and the T = 1.4 continuation that produced the final checkpoint.

Writes data_scaling.pdf/.png: greedy validation accuracy (a) and sampled error (b) after SFT on 10, 25,
50 and 100% of the training questions and after the 200 GRPO steps that follow (seeds 42, 1, 2).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

SERIES = ("#257de0", "#f47230", "#00b894")  # categorical slots 1-3, fixed order
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"
HYB = "full_sft_grpo_hybrid_cases_examples_seed42"
STAGE1_STEPS = 200      # GRPO after SFT
CONTINUATION_SHOWN = 200
FINAL_STEP = STAGE1_STEPS + 75  # the submitted checkpoint: continuation step 75
SMOOTH = 10
SEEDS = (42, 1, 2)
FRACTIONS = {180: "_frac10", 450: "_frac25", 900: "_frac50", 1800: ""}  # SFT questions -> run tag


def curve(rows, run, column, offset=0, last=None):
    points = sorted((int(r["step"]), float(r[column])) for r in rows
                    if r["run"] == run and r[column] not in ("", None))
    points = [(s, v) for s, v in points if last is None or s <= last]
    return [s + offset for s, _ in points], [v for _, v in points]


def trailing_mean(values, window=SMOOTH):
    return [sum(values[max(0, i - window + 1):i + 1]) / len(values[max(0, i - window + 1):i + 1])
            for i in range(len(values))]


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=8)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=7)


def training_curves(rows, out):
    runs = [("GRPO only (base model)", "full_grpo_only_seed42", 0, None),
            ("GRPO after SFT, T = 1.0", HYB, 0, STAGE1_STEPS),
            ("continuation, T = 1.4", HYB + "_cont400_T1.4", STAGE1_STEPS, CONTINUATION_SHOWN)]
    fig, (ax_reward, ax_signal) = plt.subplots(1, 2, figsize=(6.75, 2.2), dpi=300)
    for (label, run, offset, last), color in zip(runs, SERIES):
        xs, reward = curve(rows, run, "reward", offset, last)
        _, zero_std = curve(rows, run, "frac_zero_std", offset, last)
        signal = [100 * (1 - z) for z in zero_std]
        for ax, ys in ((ax_reward, reward), (ax_signal, signal)):
            ax.plot(xs, trailing_mean(ys), color=color, linewidth=1.4, solid_capstyle="round", label=label)
    for ax in (ax_reward, ax_signal):
        ax.axvline(FINAL_STEP, color=TEXT_SECONDARY, linewidth=0.8, linestyle=(0, (3, 3)))
    ax_reward.annotate("final checkpoint", (FINAL_STEP, 0.42), xytext=(4, 0), textcoords="offset points",
                       fontsize=7, color=TEXT_PRIMARY, va="bottom")
    style(ax_reward, "GRPO step", "training reward")
    style(ax_signal, "GRPO step", "groups with a gradient (%)")
    ax_reward.set_ylim(0.4, 1.02)
    ax_signal.set_ylim(0, 100)
    ax_reward.set_title("(a)", loc="left", fontsize=8, color=TEXT_PRIMARY)
    ax_signal.set_title("(b)", loc="left", fontsize=8, color=TEXT_PRIMARY)
    handles, labels = ax_reward.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.03), labelcolor=TEXT_PRIMARY)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, out, "training_curves")


def data_scaling(results, out):
    """Accuracy and sampled error after SFT on part of the data and after GRPO; None if runs are missing."""
    with open(results / "evals.csv") as f:
        accuracy = {(r["run"], int(r["step"])): 100 * float(r["accuracy"]) for r in csv.DictReader(f)
                    if r["split"] == "validation" and r["group"] == "all"}
    with open(results / "sampled.csv") as f:
        error = {(r["run"], int(r["step"])): 100 * float(r["sampled_error"]) for r in csv.DictReader(f)
                 if r["split"] == "validation" and r["step"] and "/diagnostics/" in r["source"]}
    stages = [("after SFT", 0, SERIES[0]), ("after SFT + 200 GRPO steps", 200, SERIES[1])]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.85), dpi=300)
    found = False
    for ax, table, ylabel in ((axes[0], accuracy, "greedy accuracy (%)"),
                              (axes[1], error, "sampled error (%)")):
        for label, step, color in stages:
            xs, means = [], []
            for n, tag in FRACTIONS.items():
                values = [table[(f"full_sft_grpo_hybrid_cases_examples{tag}_seed{s}", step)] for s in SEEDS
                          if (f"full_sft_grpo_hybrid_cases_examples{tag}_seed{s}", step) in table]
                if not values:
                    continue
                ax.scatter([n] * len(values), values, s=5, color=color, alpha=0.45, linewidths=0, zorder=2)
                xs.append(n)
                means.append(sum(values) / len(values))
            if len(xs) > 1:
                found = True
                ax.plot(xs, means, color=color, linewidth=1.2, marker="o", markersize=2.8, label=label, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(list(FRACTIONS), ["10%", "25%", "50%", "100%"])
        ax.minorticks_off()
        style(ax, "SFT data (of 1,800 questions)", ylabel)
        ax.xaxis.label.set_fontsize(6)
        ax.yaxis.label.set_fontsize(6.5)
        ax.tick_params(labelsize=6)
    if not found:
        plt.close(fig)
        return None
    axes[0].set_yticks([60, 70, 80, 90, 100])
    axes[1].set_yscale("log")
    ticks = [1, 2, 5, 10, 20, 50]
    axes[1].yaxis.set_major_locator(FixedLocator(ticks))
    axes[1].yaxis.set_minor_locator(NullLocator())
    axes[1].set_yticklabels([str(t) for t in ticks])
    axes[0].set_title("(a)", loc="left", fontsize=7, color=TEXT_PRIMARY)
    axes[1].set_title("(b)", loc="left", fontsize=7, color=TEXT_PRIMARY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=6.5,
               bbox_to_anchor=(0.5, 1.0), labelcolor=TEXT_PRIMARY, handlelength=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.5)
    return save(fig, out, "data_scaling")


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}/{name}.pdf/.png")
    return out / f"{name}.pdf"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("report/figures"))
    args = p.parse_args()
    with open(args.results / "train_curves.csv") as f:
        rows = list(csv.DictReader(f))
    training_curves(rows, args.out)
    if data_scaling(args.results, args.out) is None:
        print("data_scaling: runs not collected yet, skipped")


if __name__ == "__main__":
    main()
