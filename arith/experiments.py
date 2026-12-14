"""The controlled experiments of the report: how to re-run each one and what we recorded for it.

Every experiment is our recipe (configs/) with one change, given as command-line options of
scripts/train_sft.py and scripts/train_grpo.py. Kinds of pipeline:

  full       SFT (configs/sft.yaml + `sft` options), then 200 GRPO steps (configs/grpo.yaml + `grpo`
             options), measured at the end. Tables 2 and 3, Figure 2.
  grpo       the reference SFT adapter, then 200 GRPO steps with the `grpo` options. Table 4.
  cont       the reference model after 200 GRPO steps, then 200 more steps at T=1.4
             (configs/grpo_t14.yaml + `cont` options). Table 5.
  b75        SFT with the `sft` options, 200 GRPO steps, then 75 steps at T=1.4: the submitted recipe.
             The data-selection paragraph of Section 4.2.
  grpo_only  GRPO from the base model (configs/grpo_only.yaml + `grpo` options). Table 1, Section 4.2.

The reference stages (SFT and 200 GRPO steps without changes) are trained once per seed and shared by
the experiments that start from them. The T=1.4 stage uses seed 100 + the seed, as in the report (the
report's seeds are 42, 1 and 2). Runs are written to runs/experiments/<key>_seed<seed>/{sft,grpo,cont};
a stage whose stats.json exists is not trained again.

Each experiment also names the run that produced its numbers in the report, so `summary` can put the
recorded values (results/*.csv) next to the reproduced ones. Nothing here runs at inference time.
"""
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "experiments"
RESULTS = ROOT / "results"
REFERENCE_LOSSES = "results/reference_losses_hybrid_cases_examples.json"
FINAL_PROMPT, FINAL_STYLE = "cases_examples", "hybrid"
FINAL_STEP = {"full": 200, "grpo": 200, "cont": 200, "b75": 75, "grpo_only": 300}

H = "full_sft_grpo_hybrid_cases_examples"  # name prefix of our recorded runs with the final format


def _cont(suffix=""):
    """Recorded continuation runs: seed 42 ran 400 steps, seeds 1 and 2 ran 200."""
    return lambda s: f"{H}_seed42_cont400{suffix}" if s == 42 else f"{H}_seed{s}_cont200{suffix}"


@dataclass(frozen=True)
class Experiment:
    kind: str
    where: str                      # where the report shows it
    label: str
    recorded: Callable[[int], str]  # seed -> name of our run in results/*.csv
    prompt: str = FINAL_PROMPT      # system prompt, used by every stage and the evaluation
    style: str = FINAL_STYLE        # solution format of the SFT targets
    sft: tuple = ()                 # extra options of train_sft.py
    grpo: tuple = ()                # extra options of train_grpo.py, first GRPO stage
    cont: tuple = ()                # extra options of train_grpo.py, T=1.4 stage

    def changes(self):
        """The command-line changes from our recipe, as one line."""
        parts = [f"--prompt {self.prompt}"] if self.prompt != FINAL_PROMPT and self.kind != "grpo_only" else []
        parts += [f"--trace-style {self.style}"] if self.kind != "grpo_only" and self.style != FINAL_STYLE else []
        parts += [f"{stage}: {' '.join(getattr(self, stage))}" for stage in ("sft", "grpo", "cont") if getattr(self, stage)]
        return "; ".join(parts) or "none"

    @property
    def final_step(self):
        options = {"grpo_only": self.grpo, "full": self.grpo, "grpo": self.grpo}.get(self.kind, ())
        if "--steps" in options:
            return int(options[options.index("--steps") + 1])
        return FINAL_STEP[self.kind]


def _family(kind, where, label, run, **kw):
    return Experiment(kind, where, label, lambda s: run.format(s=s), **kw)


_LAYOUTS = {  # LoRA layouts of Table 3 (arith/modeling.py), with our run tags
    "lora_alpha16": ("attn1_mlp2_a16", "a16", "attn r=1, MLP r=2, alpha=16"),
    "lora_alpha64": ("attn1_mlp2_a64", "a64", "attn r=1, MLP r=2, alpha=64"),
    "lora_attn_r7": ("attn_r7", "attn_r7", "attention only, r=7"),
    "lora_attn_r1": ("attn_r1", "attn_r1", "attention only, r=1"),
    "lora_mlp_r2": ("mlp_r2", "mlp_r2", "MLP only, r=2"),
    "lora_first12": ("first12_attn2_mlp4", "first12_attn2_mlp4", "layers 0-11 only, r=2/4, alpha=64"),
    "lora_last12": ("last12_attn2_mlp4", "last12_attn2_mlp4", "layers 12-23 only, r=2/4, alpha=64"),
    "lora_all_r1": ("all_r1", "all_r1", "all seven projections, r=1"),
    "lora_starter_qv_r8": ("starter_qv_r8", "starter_qv_r8", "q, v only, r=8, alpha=16 (starter)"),
    "lora_dora": ("all_r1_dora", "dora", "DoRA, all seven, r=1"),
}

_GRPO_CHANGES = {  # Table 4: one change to the first GRPO stage, from the reference SFT adapters
    "grpo_G8": ("G8", "G=8", ("--num-generations", "8")),
    "grpo_G32": ("G32", "G=32", ("--num-generations", "32")),
    "grpo_T0.7": ("T0.7", "T=0.7", ("--temperature", "0.7")),
    "grpo_T1.4": ("T1.4", "T=1.4", ("--temperature", "1.4")),
    "grpo_lr5e-6": ("lr5e-6", "lr 5e-6", ("--lr", "5e-6")),
    "grpo_lr3e-5": ("lr3e-5", "lr 3e-5", ("--lr", "3e-5")),
    "grpo_hard_only": ("hardonly", "hard questions only", ("--difficulty", "hard")),
    "grpo_16_questions": ("q16", "16 questions per step", ("--prompts-per-step", "16")),
    "grpo_cosine": ("cosine", "cosine decay", ("--lr-scheduler", "cosine")),
    "grpo_kl": ("kl0.04", "KL penalty beta=0.04", ("--beta", "0.04")),
    "grpo_loss_grpo": ("lossgrpo", "grpo loss (per answer)", ("--loss-type", "grpo")),
    "grpo_dr_grpo": ("drgrpo", "Dr. GRPO", ("--loss-type", "dr_grpo", "--scale-rewards", "0")),
    "grpo_binary": ("binary", "binary reward", ("--reward", "binary")),
    "grpo_step_partial": ("steppartial", "partial credit for correct steps", ("--reward", "step_partial")),
    "grpo_first_error": ("firsterror", "first-error credit",
                         ("--credit", "first_error", "--credit-trace-style", "hybrid")),
    "grpo_ppo_reuse": ("ppo2", "PPO-style reuse (2 steps per batch, 400 steps)",
                       ("--num-iterations", "2", "--steps", "400")),
    "grpo_gspo": ("gspo2", "GSPO (2 steps per batch, 400 steps)",
                  ("--num-iterations", "2", "--steps", "400", "--importance-level", "sequence",
                   "--loss-type", "grpo", "--epsilon", "3e-4", "--epsilon-high", "4e-4")),
    "grpo_positive_only": ("posadv", "positive advantages only", ("--advantage-sign", "positive")),
    "grpo_negative_only": ("negadv", "negative advantages only", ("--advantage-sign", "negative")),
}

_SELECTION = {  # SFT data selection and token weighting (Section 4.2), on the submitted recipe
    "select_natural": ("natural", "template-mixture sampler, uniform", ("--data-selection", "natural")),
    "select_episelect": ("episelect_diag_tau0.01", "EpiSelect (tau 0.01)",
                         ("--data-selection", "episelect", "--episelect-diag-gamma", "--episelect-tau", "0.01")),
    "select_ado": ("ado", "ADO", ("--data-selection", "ado")),
    "select_rho_loss": ("rho_loss", "RHO-LOSS", ("--data-selection", "rho_loss", "--reference-losses", REFERENCE_LOSSES)),
    "select_rho1": ("rho1", "Rho-1 (60% of tokens)", ("--token-selection", "rho1", "--reference-losses", REFERENCE_LOSSES)),
    "select_focal": ("focal_g2", "focal loss, gamma 2", ("--focal-gamma", "2")),
    "select_focal_rescaled": ("focal_g2_rescale", "focal loss, factors divided by their mean",
                              ("--focal-gamma", "2", "--focal-rescale")),
}

_GRPO_ONLY = {  # GRPO without SFT (Section 4.2)
    "grpo_only_kl": ("kl0.04", "KL penalty beta=0.04", ("--beta", "0.04")),
    "grpo_only_curriculum": ("curriculum", "easy-to-hard curriculum", ("--curriculum",)),
    "grpo_only_binary": ("binary", "binary reward", ("--reward", "binary")),
    "grpo_only_step_partial": ("steppartial", "partial credit for correct steps", ("--reward", "step_partial")),
    "grpo_only_muon": ("muon", "Muon optimizer", ("--optimizer", "muon")),
}

EXPERIMENTS = {
    "reference": _family("full", "Tables 2-4", "our recipe: SFT, then 200 GRPO steps", H + "_seed{s}"),
    "final": Experiment("b75", "Table 1", "the submitted recipe: + 75 GRPO steps at T=1.4", _cont("_T1.4")),
    "grpo_only": Experiment("grpo_only", "Table 1", "GRPO only (no SFT), steps prompt",
                            lambda s: "full_grpo_only_seed42" if s == 42 else f"grpo_only_seed{s}",
                            prompt="steps", style="mul"),
    # Table 2: solution format and prompt examples
    "trace_mul_handout": Experiment("full", "Table 2", "mul format, handout example",
                                    lambda s: "full_sft_grpo_v3_seed42" if s == 42 else f"full_sft_grpo_mul_seed{s}",
                                    prompt="walkthrough", style="mul"),
    "trace_mul_round": _family("full", "Table 2", "mul_round format, handout example",
                               "full_sft_grpo_mul_round_seed{s}", prompt="walkthrough", style="mul_round"),
    "trace_column": _family("full", "Table 2", "column format, handout example",
                            "full_sft_grpo_column_seed{s}", prompt="walkthrough", style="column"),
    "trace_column_labeled": _family("full", "Table 2", "column labelled format, handout example",
                                    "full_sft_grpo_column_labeled_seed{s}", prompt="walkthrough",
                                    style="column_labeled"),
    "trace_hybrid_handout": _family("full", "Table 2", "hybrid format, handout example",
                                    "full_sft_grpo_hybrid_cases_handout_seed{s}", prompt="cases_handout"),
    "trace_mul_six": _family("full", "Table 2", "mul format, six training examples",
                             "full_sft_grpo_mul_cases_examples_mul_seed{s}", prompt="cases_examples_mul", style="mul"),
    "trace_mul_sub": _family("full", "Section 4.2", "mul_sub format (not in Table 2)",
                             "full_sft_grpo_mul_sub_walkthrough_sub_seed{s}", prompt="walkthrough_sub", style="mul_sub"),
    "trace_mul_sub_add": _family("full", "Section 4.2", "mul_sub_add format (not in Table 2)",
                                 "full_sft_grpo_mul_sub_add_walkthrough_sub_add_seed{s}",
                                 prompt="walkthrough_sub_add", style="mul_sub_add"),
    # Table 3: adapter layout, LoRA variants, optimizer
    **{key: _family("full", "Table 3", label, f"{H}_{tag}_seed{{s}}", sft=("--lora-layout", layout))
       for key, (layout, tag, label) in _LAYOUTS.items()},
    "lora_fa": _family("full", "Table 3", "LoRA-FA (A frozen)", H + "_lorafa_seed{s}",
                       sft=("--freeze-lora-a",), grpo=("--freeze-lora-a",)),
    "lora_vera": _family("full", "Table 3", "VeRA, all seven, r=1024", H + "_vera_seed{s}",
                         sft=("--lora-layout", "vera_r1024", "--lr", "1e-2"), grpo=("--lr", "3e-4")),
    "lora_ia3": _family("full", "Table 3", "(IA)^3, all seven", H + "_ia3_lr1e-2_seed{s}",
                        sft=("--lora-layout", "ia3_all", "--lr", "1e-2"), grpo=("--lr", "3e-4")),
    "opt_loraplus": _family("full", "Table 3", "LoRA+ (B learning rate x16)", H + "_loraplus_seed{s}",
                            sft=("--optimizer", "loraplus"), grpo=("--optimizer", "loraplus")),
    "opt_muon": _family("full", "Table 3", "Muon, same learning rates", H + "_muon_seed{s}",
                        sft=("--optimizer", "muon"), grpo=("--optimizer", "muon")),
    "opt_muon_sft_lr1e-4": _family("full", "Table 3", "Muon, SFT lr 1e-4", H + "_muon_lr1e-4_seed{s}",
                                   sft=("--optimizer", "muon", "--lr", "1e-4"), grpo=("--optimizer", "muon")),
    # Table 4: one change to the GRPO stage
    **{key: _family("grpo", "Table 4", label, f"grpo_stage_hybrid_{tag}_seed{{s}}", grpo=options)
       for key, (tag, label, options) in _GRPO_CHANGES.items()},
    # Table 5: continuing GRPO from the stage-1 models
    "cont_T1.0": Experiment("cont", "Table 5", "T=1.0, bnpo, std", _cont(), cont=("--temperature", "1.0")),
    "cont_T1.4": Experiment("cont", "Table 5", "T=1.4, bnpo, std (ours)", _cont("_T1.4")),
    "cont_branched": Experiment("cont", "Table 5", "T=1.4, branched rollouts", _cont("_branch_T1.4"),
                                cont=("--branch-trace-style", "hybrid", "--num-generations", "32")),
    "cont_no_std": _family("cont", "Table 5", "T=1.4, bnpo, no std", H + "_seed{s}_cont200_T1.4_bnpo_noscale",
                           cont=("--scale-rewards", "0")),
    "cont_grpo_loss": _family("cont", "Table 5", "T=1.4, grpo, std", H + "_seed{s}_cont200_T1.4_grpoloss",
                              cont=("--loss-type", "grpo")),
    "cont_dr_grpo_std": _family("cont", "Table 5", "T=1.4, dr_grpo, std", H + "_seed{s}_cont200_T1.4_drgrpo_scale",
                                cont=("--loss-type", "dr_grpo")),
    "cont_dr_grpo": Experiment("cont", "Table 5", "T=1.4, dr_grpo, no std", _cont("_T1.4_drgrpo"),
                               cont=("--loss-type", "dr_grpo", "--scale-rewards", "0")),
    # Figure 2 and Table 6: SFT on part of the training questions
    **{f"sft_data_{pct}": _family("full", "Figure 2, Table 6", f"SFT on {pct}% of the questions",
                                  f"{H}_frac{pct}_seed{{s}}", sft=("--train-fraction", str(pct / 100)))
       for pct in (10, 25, 50)},
    # Section 4.2: SFT data selection and token weighting, on the submitted recipe
    **{key: _family("b75", "Section 4.2", label, f"{H}_{tag}_seed{{s}}_cont75_T1.4", sft=options)
       for key, (tag, label, options) in _SELECTION.items()},
    # Section 4.2: GRPO without SFT
    **{key: _family("grpo_only", "Section 4.2", f"GRPO only, {label}", f"grpo_only_{tag}_seed{{s}}",
                    prompt="steps", style="mul", grpo=options)
       for key, (tag, label, options) in _GRPO_ONLY.items()},
}


# ------------------------------------------------------------------------------------------------
# Training

def _stage_dirs(key, seed):
    base = RUNS / f"{key}_seed{seed}"
    return base / "sft", base / "grpo", base / "cont"


def _train(script, config, out, *options):
    if (out / "stats.json").exists():
        print(f"[{out}] already trained", flush=True)
        return
    if out.exists():  # an interrupted run: the training scripts refuse to write into it
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    command = [script, "--config", config, "--output", out, *options]
    print("$ python " + " ".join(map(str, command)), flush=True)
    subprocess.run([sys.executable, "-u", *map(str, command)], cwd=ROOT, check=True)


def final_stage(key, seed):
    """The stage directory that holds the experiment's result (its checkpoint at final_step)."""
    if EXPERIMENTS[key].kind in ("cont", "b75"):
        return _stage_dirs(key, seed)[2]
    return _stage_dirs(_owner(key, "grpo"), seed)[1]


def _owner(key, stage):
    """Which experiment's directory holds this stage: the shared reference when nothing changes."""
    exp = EXPERIMENTS[key]
    if exp.kind == "grpo_only":
        return key
    sft_is_reference = exp.kind in ("grpo", "cont") or (
        not exp.sft and exp.prompt == FINAL_PROMPT and exp.style == FINAL_STYLE)
    if stage == "sft":
        return "reference" if sft_is_reference else key
    if stage == "grpo":
        return "reference" if sft_is_reference and (exp.kind == "cont" or not exp.grpo) else key
    return key


def run(key, seed, sampled=True):
    """Train every missing stage of one experiment for one seed, then measure its sampled error."""
    exp = EXPERIMENTS[key]
    prompt = ("--prompt", exp.prompt)
    if exp.kind == "grpo_only":
        _train("scripts/train_grpo.py", "configs/grpo_only.yaml", _stage_dirs(key, seed)[1],
               "--seed", seed, *prompt, *exp.grpo)
    else:
        sft = _stage_dirs(_owner(key, "sft"), seed)[0]
        _train("scripts/train_sft.py", "configs/sft.yaml", sft, "--seed", seed, *prompt,
               "--trace-style", exp.style, *(() if _owner(key, "sft") == "reference" else exp.sft))
        grpo = _stage_dirs(_owner(key, "grpo"), seed)[1]
        _train("scripts/train_grpo.py", "configs/grpo.yaml", grpo, "--init-adapter", sft / "adapter",
               "--seed", seed, *prompt, *(() if _owner(key, "grpo") == "reference" else exp.grpo))
        if exp.kind in ("cont", "b75"):
            _train("scripts/train_grpo.py", "configs/grpo_t14.yaml", _stage_dirs(key, seed)[2],
                   "--init-adapter", grpo / "checkpoints" / "step_200", "--seed", 100 + seed,
                   "--steps", exp.final_step, *prompt, *exp.cont)
    if sampled:
        sampled_error(key, seed)


# ------------------------------------------------------------------------------------------------
# Measurements

def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sampled_error(key, seed):
    """Share of wrong answers among 8 samples at T=1 per validation question, at the final checkpoint."""
    stage = final_stage(key, seed)
    out = stage / f"sampled_validation_step{EXPERIMENTS[key].final_step}.json"
    if not out.exists():
        checkpoint = stage / "checkpoints" / f"step_{EXPERIMENTS[key].final_step}"
        subprocess.run([sys.executable, "-u", "scripts/profile_pass_rates.py", "--adapter", str(checkpoint),
                        "--prompt", EXPERIMENTS[key].prompt, "--split", "validation", "--samples", "8",
                        "--temperature", "1.0", "--out", str(out),
                        "--completions-out", str(out.with_suffix(".jsonl"))], cwd=ROOT, check=True)
    rates = [q["pass_rate"] for q in json.loads(out.read_text()).values()]
    return 1 - mean(rates)


def reproduced(key, seed):
    """Validation accuracy, a*b-c accuracy, sampled error, signal and minutes of a finished run."""
    exp, stage = EXPERIMENTS[key], final_stage(key, seed)
    if not (stage / "stats.json").exists():
        return None
    evals = {r["step"]: r["validation"] for r in _read_jsonl(stage / "evals.jsonl")}
    final = evals[exp.final_step]
    logs = [r for r in _read_jsonl(stage / "train_log.jsonl") if "frac_reward_zero_std" in r and r["step"] <= 50]
    samples = stage / f"sampled_validation_step{exp.final_step}.json"
    return {"val": final["all"]["accuracy"], "abc": final["a*b-c"]["accuracy"],
            "sampled": sampled_error(key, seed) if samples.exists() else None,
            "signal": mean(1 - r["frac_reward_zero_std"] for r in logs) if logs else None,
            "minutes": json.loads((stage / "stats.json").read_text())["seconds"] / 60}


def _csv(name):
    with open(RESULTS / name, newline="") as f:
        return list(csv.DictReader(f))


_RECORDED_CACHE = {}


def recorded(key, seed):
    """The same numbers for our run in results/*.csv (None where not measured)."""
    if not _RECORDED_CACHE:
        _RECORDED_CACHE["evals"] = {(r["run"], int(r["step"]), r["group"]): float(r["accuracy"])
                                    for r in _csv("evals.csv") if r["split"] == "validation" and r["step"]}
        _RECORDED_CACHE["sampled"] = {(r["run"], int(r["step"])): float(r["sampled_error"])
                                      for r in _csv("sampled.csv") if r["split"] == "validation" and r["step"]}
        curves = {}
        for r in _csv("train_curves.csv"):
            if r["frac_zero_std"] and 1 <= int(r["step"]) <= 50:
                curves.setdefault(r["run"], []).append(1 - float(r["frac_zero_std"]))
        _RECORDED_CACHE["signal"] = curves
    run_name, step = EXPERIMENTS[key].recorded(seed), EXPERIMENTS[key].final_step
    val = _RECORDED_CACHE["evals"].get((run_name, step, "all"))
    if val is None:
        return None
    signal = _RECORDED_CACHE["signal"].get(run_name)
    return {"val": val, "abc": _RECORDED_CACHE["evals"].get((run_name, step, "a*b-c")),
            "sampled": _RECORDED_CACHE["sampled"].get((run_name, step)),
            "signal": mean(signal) if signal else None}


REPORT_SEEDS = (42, 1, 2)


def summary(keys, seeds):
    """Markdown table: per experiment, the mean recorded over the report's seeds -> reproduced over `seeds`."""
    def cell(rows, field, scale=100, digits=1):
        values = [r[field] for r in rows if r and r[field] is not None]
        return f"{scale * mean(values):.{digits}f}" if values else "-"

    lines = ["| Experiment | Report | Seeds run | Val. (%) | a\\*b-c (%) | Sampled err. (%) | Signal (%) |",
             "|---|---|---|---|---|---|---|"]
    for key in keys:
        exp = EXPERIMENTS[key]
        done = [s for s in seeds if reproduced(key, s)]
        ours = [recorded(key, s) for s in REPORT_SEEDS]
        now = [reproduced(key, s) for s in done]
        cells = [f"{cell(ours, f)} → {cell(now, f)}" for f in ("val", "abc", "sampled", "signal")]
        lines.append(f"| `{key}`: {exp.label} | {exp.where} | {', '.join(map(str, done)) or 'none'} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines) + ("\n\nEach cell: recorded in our runs (mean over seeds 42, 1 and 2, as in the report) "
                               "→ reproduced now (mean over the seeds run; - = not run yet).")
