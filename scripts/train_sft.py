"""LoRA SFT warm start on script-generated reasoning traces (arith/traces.py).

Targets are built only for training questions, and the FINAL value is the provided label. The loss
covers only the assistant tokens (trace + end-of-turn). After every epoch the adapter is scored
greedily on validation and the train holdout and saved to <output>/checkpoints/step_<N>.

    python scripts/train_sft.py --config configs/sft.yaml --trace-style mul --prompt walkthrough --output runs/sft_mul
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from peft import get_peft_model
from transformers import Trainer, TrainingArguments, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arith.callbacks import GreedyEvalCallback  # noqa: E402
from arith.data import TEMPLATES, load_split, subsample_by_template  # noqa: E402
from arith.episelect import DomainSampler, DomainSelector  # noqa: E402
from arith.modeling import PARAM_CAP, count_trainable, freeze_lora_A, load_base, lora_config  # noqa: E402
from arith.optimizers import OPTIMIZERS, build_optimizer  # noqa: E402
from arith.prompts import get_prompt  # noqa: E402
from arith.selection import ReducibleLossSampler, SelectiveTrainer, SelectorStepCallback  # noqa: E402
from arith.sft_data import PadCollator, tokenize_example  # noqa: E402
from arith.traces import build_trace  # noqa: E402

TEMPLATE_RULES = ("natural", "episelect", "ado")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--prompt", default="walkthrough")
    p.add_argument("--trace-style", default="mul", help="one of arith.traces.TRACE_STYLES (mul, column, ...)")
    p.add_argument("--lora-layout", default="attn1_mlp2")
    p.add_argument("--freeze-lora-a", action="store_true", help="LoRA-FA: train only the B matrices")
    p.add_argument("--train-split", default="train_pool")
    p.add_argument("--train-fraction", type=float, default=1.0,
                   help="train on this fraction of each template's questions (seeded; nested across fractions)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--micro-batch", type=int, help="examples per forward pass (gradient accumulation); "
                   "defaults to --batch-size")
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--optimizer", default="adamw", choices=OPTIMIZERS)
    p.add_argument("--loraplus-ratio", type=float, default=16.0, help="LoRA+: lr of B / lr of A")
    p.add_argument("--lr-scheduler", default="cosine")
    p.add_argument("--oversample", nargs="*", default=[], metavar="TEMPLATE=N",
                   help="repeat each training question of a template N times per epoch, e.g. a*b-c=3")
    p.add_argument("--data-selection", default="shuffle", choices=["shuffle", *TEMPLATE_RULES, "rho_loss"],
                   help="shuffle: plain epochs; natural: each example's template drawn from the template "
                   "sizes; episelect / ado: template distribution set by EpiSelect or ADO (arith/episelect.py); "
                   "rho_loss: each batch = the examples of a larger random candidate batch with the largest "
                   "reducible loss (arith/selection.py). All keep the number of steps and examples of shuffle")
    p.add_argument("--reference-losses", type=Path,
                   help="scripts/reference_losses.py output, needed by rho_loss and --token-selection rho1")
    p.add_argument("--rho-candidates", type=int, default=128, help="rho_loss candidate batch size")
    p.add_argument("--token-selection", default="all", choices=["all", "rho1"],
                   help="rho1: train only on the label tokens with the largest excess loss (Rho-1)")
    p.add_argument("--rho1-ratio", type=float, default=0.6, help="share of label tokens Rho-1 keeps")
    p.add_argument("--focal-gamma", type=float,
                   help="train with token-level focal loss, -(1-p)^gamma log p (Lin et al., 2017)")
    p.add_argument("--focal-rescale", action="store_true",
                   help="divide the focal factors by their mean in each micro-batch, so the loss keeps the "
                   "scale of cross-entropy and only reweights tokens")
    p.add_argument("--episelect-tau", type=float, default=1.0)
    p.add_argument("--episelect-ema", type=float, default=0.9)
    p.add_argument("--episelect-start", type=int, default=20, help="first step that uses the fitted distribution")
    p.add_argument("--episelect-ignore", type=int, default=10, help="initial steps left out of the fit")
    p.add_argument("--episelect-interval", type=int, default=5, help="refit the scaling laws every N steps")
    p.add_argument("--episelect-window", type=int, default=21, help="Savitzky-Golay window over step losses")
    p.add_argument("--episelect-diag-gamma", action="store_true",
                   help="one scaling law per template (official EpiSelect_diag ablation)")
    p.add_argument("--eval-splits", nargs="+", default=["validation", "holdout"])
    p.add_argument("--seed", type=int, default=42)
    pre, _ = p.parse_known_args()
    if pre.config:
        config = yaml.safe_load(pre.config.read_text()) or {}
        unknown = set(config) - {a.dest for a in p._actions}
        if unknown:
            p.error(f"unknown keys in {pre.config}: {sorted(unknown)}")
        p.set_defaults(**config)
    args = p.parse_args()
    if args.output is None:
        p.error("--output is required (or set `output` in the config)")
    args.micro_batch = args.micro_batch or args.batch_size
    if not 0 < args.train_fraction <= 1:
        p.error("--train-fraction must be in (0, 1]")
    if args.batch_size % args.micro_batch:
        p.error("--batch-size must be a multiple of --micro-batch")
    try:
        args.oversample = {t: int(n) for t, n in (item.split("=") for item in args.oversample)}
    except ValueError:
        p.error(f"--oversample takes TEMPLATE=N items, got {args.oversample}")
    if not set(args.oversample) <= set(TEMPLATES):
        p.error(f"--oversample templates must be among {TEMPLATES}")
    if args.oversample and args.data_selection != "shuffle":
        p.error("--oversample only applies to --data-selection shuffle")
    needs_reference = args.data_selection == "rho_loss" or args.token_selection == "rho1"
    if needs_reference and args.reference_losses is None:
        p.error("rho_loss and --token-selection rho1 need --reference-losses")
    if args.rho_candidates < args.batch_size:
        p.error("--rho-candidates must be at least --batch-size")
    if args.focal_gamma is not None and args.focal_gamma <= 0:
        p.error("--focal-gamma must be positive (leave it out for plain cross-entropy)")
    if args.focal_rescale and args.focal_gamma is None:
        p.error("--focal-rescale needs --focal-gamma")
    return args


def main():
    args = parse_args()
    if (args.output / "evals.jsonl").exists():
        raise SystemExit(f"{args.output} already contains a run; choose a new --output")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    random.seed(args.seed)
    set_seed(args.seed)

    model, tok = load_base()
    model = get_peft_model(model, lora_config(args.lora_layout))
    for p in model.parameters():  # FP32 adapters for stable mixed-precision updates
        if p.requires_grad:
            p.data = p.data.float()
    if args.freeze_lora_a:
        freeze_lora_A(model)
    n_trainable = count_trainable(model)
    print(f"LoRA layout {args.lora_layout}: trainable parameters = {n_trainable:,}", flush=True)
    assert 0 < n_trainable <= PARAM_CAP

    build_prompt = get_prompt(args.prompt)
    questions = subsample_by_template(load_split(args.train_split), args.train_fraction, args.seed)
    rows = [r for r in questions for _ in range(args.oversample.get(r["template"], 1))]
    traces = [build_trace(r["expression"], r["answer"], args.trace_style) for r in rows]
    train_data = [tokenize_example(tok, build_prompt(r["expression"]), t) for r, t in zip(rows, traces)]
    example = next(t for r, t in zip(rows, traces) if r["template"] == "a*b-c")
    print(f"SFT examples: {len(train_data)} (trace style {args.trace_style}); example target:\n{example}", flush=True)
    steps_per_epoch = math.ceil(len(train_data) / args.batch_size)

    collator = PadCollator(tok.pad_token_id)
    domains = [TEMPLATES.index(r["template"]) for r in rows]
    reference = json.loads(args.reference_losses.read_text()) if args.reference_losses else None
    if args.token_selection == "rho1":
        for row, example in zip(rows, train_data):
            example["reference_loss"] = reference[row["id"]]["token_loss"]
            assert len(example["reference_loss"]) == len(example["labels"]), "reference built for another format"
    trainer_class, trainer_kwargs, callbacks, epochs = Trainer, {}, [], args.epochs
    total_examples = steps_per_epoch * args.epochs * args.batch_size
    if args.data_selection in TEMPLATE_RULES:
        for example, domain in zip(train_data, domains):
            example["domain"] = domain
        selector = DomainSelector(
            [domains.count(k) for k in range(len(TEMPLATES))], rule=args.data_selection,
            log_path=args.output / "episelect.jsonl", tau=args.episelect_tau, ema=args.episelect_ema,
            start_step=args.episelect_start, ignore_steps=args.episelect_ignore,
            update_interval=args.episelect_interval, window=args.episelect_window,
            diagonal_gamma=args.episelect_diag_gamma, device="cuda")
        sampler = DomainSampler(domains, selector, total=total_examples, seed=args.seed)
        trainer_kwargs = {"sampler": sampler, "selector": selector}
        callbacks, epochs = [SelectorStepCallback(selector)], 1  # one pass over the sampler = all steps
    elif args.data_selection == "rho_loss":
        irreducible = np.array([reference[r["id"]]["sequence_loss"] for r in rows])
        sampler = ReducibleLossSampler(
            train_data, irreducible, model, collator, args.batch_size, args.rho_candidates,
            steps=steps_per_epoch * args.epochs, seed=args.seed, domains=domains,
            log_path=args.output / "rho_loss.jsonl")
        trainer_kwargs, epochs = {"sampler": sampler}, 1
    if trainer_kwargs or args.token_selection == "rho1" or args.focal_gamma is not None:
        trainer_class = SelectiveTrainer
        trainer_kwargs["token_ratio"] = args.rho1_ratio if args.token_selection == "rho1" else None
        trainer_kwargs.update(focal_gamma=args.focal_gamma, focal_rescale=args.focal_rescale)

    bf16 = torch.cuda.get_device_capability()[0] >= 8
    training_args = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=epochs, learning_rate=args.lr,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.batch_size // args.micro_batch, lr_scheduler_type=args.lr_scheduler,
        warmup_ratio=args.warmup_ratio, weight_decay=0.0, max_grad_norm=1.0,
        bf16=bf16, fp16=not bf16, logging_steps=10, save_strategy="no", report_to="none",
        remove_unused_columns=False, seed=args.seed, data_seed=args.seed)
    callback = GreedyEvalCallback(tok, build_prompt, {s: load_split(s) for s in args.eval_splits},
                                  steps_per_epoch, args.output)
    optimizer = build_optimizer(args.optimizer, model, args.lr, args.loraplus_ratio)
    trainer = trainer_class(model=model, args=training_args, train_dataset=train_data,
                            data_collator=collator, callbacks=[*callbacks, callback],
                            optimizers=(optimizer, None), **trainer_kwargs)

    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    elapsed = time.monotonic() - start

    trainer.save_model(str(args.output / "adapter"))
    (args.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {"trainable_parameters": n_trainable, "seconds": elapsed,
             "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
             "gpu": torch.cuda.get_device_name(), "epochs": args.epochs, "seed": args.seed,
             "train_questions": len(questions)}
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
