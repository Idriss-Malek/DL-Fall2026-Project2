"""LoRA + GRPO training with periodic greedy evaluation.

Settings come from a YAML config (keys = the argparse options below); any option given on the
command line overrides the config. Example:

    python scripts/train_grpo.py --config configs/grpo.yaml --temperature 1.4 --output runs/grpo_T1.4

Every `eval_every` steps (and at step 0) the current adapter is scored with greedy decoding on the
validation set and the train holdout, exactly as in scripts/evaluate.py, and saved to
<output>/checkpoints/step_<N>; the best checkpoint is chosen afterwards from <output>/evals.jsonl.
"""
import argparse
import functools
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from arith.callbacks import GreedyEvalCallback  # noqa: E402
from arith.data import curriculum_order, filter_by_pass_rate, load_split  # noqa: E402
from arith.modeling import PARAM_CAP, count_trainable, freeze_lora_A, load_base, lora_config  # noqa: E402
from arith.optimizers import OPTIMIZERS, build_optimizer  # noqa: E402
from arith.prompts import get_prompt  # noqa: E402
from arith.rewards import REWARDS, completion_texts, with_prefix  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--prompt", default="steps")
    p.add_argument("--reward", default="starter", choices=sorted(REWARDS))
    p.add_argument("--branch-trace-style",
                   help="branched rollouts: sample continuations from cut points of this trace style's "
                        "reference traces, just before risky steps (arith/branching.py)")
    p.add_argument("--credit", default="outcome", choices=["outcome", "first_error"],
                   help="first_error: failed completions are penalized only from their first wrong token "
                        "to the end of that line, found by step checking (arith/credit.py)")
    p.add_argument("--credit-trace-style", default="mul",
                   help="with --credit first_error: trace style of the reference solutions")
    p.add_argument("--advantage-sign", default="both", choices=["both", "positive", "negative"],
                   help="keep only positive (reinforce above-mean completions) or only negative advantages")
    p.add_argument("--lora-layout", default="attn1_mlp2")
    p.add_argument("--freeze-lora-a", action="store_true", help="LoRA-FA: train only the B matrices")
    p.add_argument("--init-adapter", type=Path, help="continue training this adapter (ignores --lora-layout)")
    p.add_argument("--train-split", default="train_pool", help="train_pool (train minus holdout) or train")
    p.add_argument("--pass-rates", type=Path, help="JSON from scripts/profile_pass_rates.py; enables filtering")
    p.add_argument("--keep-solved-frac", type=float, default=0.1,
                   help="with --pass-rates: fraction of always-solved questions kept (against forgetting)")
    p.add_argument("--difficulty", choices=["easy", "medium", "hard"],
                   help="train only on questions with this difficulty label (training data filter)")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--lr-scheduler", default="constant_with_warmup")
    p.add_argument("--optimizer", default="adamw", choices=OPTIMIZERS)
    p.add_argument("--loraplus-ratio", type=float, default=16.0, help="LoRA+: lr of B / lr of A")
    p.add_argument("--curriculum", action="store_true",
                   help="easy, then medium, then hard questions, then a mix (no shuffling)")
    p.add_argument("--warmup-steps", type=int, default=10)
    p.add_argument("--num-generations", type=int, default=16, help="group size G")
    p.add_argument("--prompts-per-step", type=int, default=8)
    p.add_argument("--micro-batch", type=int, default=64, help="completions per forward/backward pass")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-completion-length", type=int, default=128)
    p.add_argument("--beta", type=float, default=0.0, help="KL penalty")
    p.add_argument("--loss-type", default="bnpo", choices=["grpo", "bnpo", "dr_grpo"])
    p.add_argument("--epsilon", type=float, default=0.2)
    p.add_argument("--epsilon-high", type=float, default=0.28)
    p.add_argument("--num-iterations", type=int, default=1,
                   help="optimizer steps per batch of samples (PPO-style reuse; the clipping is then active)")
    p.add_argument("--importance-level", default="token", choices=["token", "sequence"],
                   help="sequence: GSPO, one clipped importance ratio per completion (arith/gspo.py)")
    p.add_argument("--scale-rewards", type=int, default=1, help="divide advantages by the group std")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--gradient-checkpointing", type=int, default=1)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-splits", nargs="+", default=["validation", "holdout"])
    p.add_argument("--sample-log-every", type=int, default=10, help="log one group's completions every N steps")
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
    if args.advantage_sign != "both" and args.credit != "outcome":
        p.error("--advantage-sign needs --credit outcome")
    if args.importance_level == "sequence" and (args.credit != "outcome" or args.advantage_sign != "both"):
        p.error("--importance-level sequence cannot be combined with --credit or --advantage-sign")
    return args


def logged_reward(reward_fn, out_path, num_generations, every):
    """Wrap a reward function so one group of completions is written to disk every `every` calls."""
    calls = {"n": 0}

    @functools.wraps(reward_fn)
    def wrapper(completions, answer, **kwargs):
        rewards = reward_fn(completions, answer, **kwargs)
        if calls["n"] % every == 0:
            texts = completion_texts(completions)[:num_generations]
            record = {"call": calls["n"], "answer": answer[0], "template": kwargs.get("template", [None])[0],
                      "prefix": kwargs.get("prefix", [None])[0],
                      "completions": texts, "rewards": rewards[:num_generations]}
            with open(out_path, "a") as f:
                f.write(json.dumps(record) + "\n")
        calls["n"] += 1
        return rewards
    return wrapper


def main():
    args = parse_args()
    import torch
    from datasets import Dataset
    from peft import PeftModel, get_peft_model
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer

    if (args.output / "evals.jsonl").exists():
        raise SystemExit(f"{args.output} already contains a run; choose a new --output")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    random.seed(args.seed)
    set_seed(args.seed)

    model, tok = load_base()
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
    else:
        model = get_peft_model(model, lora_config(args.lora_layout))
    for p in model.parameters():  # FP32 adapters (as in the starter) for stable mixed-precision updates
        if p.requires_grad:
            p.data = p.data.float()
    if args.freeze_lora_a:
        freeze_lora_A(model)
    n_trainable = count_trainable(model)
    source = f"adapter {args.init_adapter}" if args.init_adapter else f"LoRA layout {args.lora_layout}"
    print(f"{source}: trainable parameters = {n_trainable:,}", flush=True)
    assert 0 < n_trainable <= PARAM_CAP

    build_prompt = get_prompt(args.prompt)
    train_rows = load_split(args.train_split)
    if args.pass_rates:
        pass_rates = json.loads(args.pass_rates.read_text())
        train_rows = filter_by_pass_rate(train_rows, pass_rates, args.keep_solved_frac, args.seed)
    if args.difficulty:
        train_rows = [r for r in train_rows if r["difficulty"] == args.difficulty]
    print(f"training questions: {len(train_rows)} {dict(Counter(r['template'] for r in train_rows))}", flush=True)
    if args.curriculum:
        train_rows = curriculum_order(train_rows, args.steps * args.prompts_per_step, args.seed)
        print(f"curriculum order: {len(train_rows)} prompts, easy -> medium -> hard -> mixed", flush=True)
    if args.branch_trace_style:
        from arith.branching import branch_rows
        branch_data = branch_rows(train_rows, build_prompt, tok, args.branch_trace_style)
        print(f"branched rollouts: {len(branch_data)} (question, cut point) prompts from "
              f"{args.branch_trace_style} traces", flush=True)
        dataset = Dataset.from_list(branch_data)
    else:
        dataset = Dataset.from_list([
            {"prompt": build_prompt(r["expression"]), "answer": r["answer"], "template": r["template"],
             "expression": r["expression"]}
            for r in train_rows])
    eval_sets = {name: load_split(name) for name in args.eval_splits}

    completions_per_step = args.prompts_per_step * args.num_generations
    assert completions_per_step % args.micro_batch == 0, "prompts_per_step * G must be a multiple of micro_batch"
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    config = GRPOConfig(
        output_dir=str(args.output), max_steps=args.steps, seed=args.seed,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=completions_per_step // args.micro_batch,
        num_generations=args.num_generations,
        max_prompt_length=1024, max_completion_length=args.max_completion_length,
        temperature=args.temperature, top_p=1.0, top_k=None, repetition_penalty=1.0,
        learning_rate=args.lr, lr_scheduler_type=args.lr_scheduler, warmup_steps=args.warmup_steps,
        weight_decay=0.0, max_grad_norm=args.max_grad_norm,
        beta=args.beta, loss_type=args.loss_type, epsilon=args.epsilon, epsilon_high=args.epsilon_high,
        scale_rewards=bool(args.scale_rewards), mask_truncated_completions=False, num_iterations=args.num_iterations,
        bf16=bf16, fp16=not bf16,
        gradient_checkpointing=bool(args.gradient_checkpointing),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False, logging_steps=1, save_strategy="no", report_to="none",
        shuffle_dataset=not args.curriculum,
        remove_unused_columns=False)

    reward_fn = with_prefix(REWARDS[args.reward]) if args.branch_trace_style else REWARDS[args.reward]
    reward = logged_reward(reward_fn, args.output / "samples.jsonl",
                           args.num_generations, args.sample_log_every)
    callback = GreedyEvalCallback(tok, build_prompt, eval_sets, args.eval_every, args.output)
    trainer_class = GRPOTrainer
    if args.credit == "first_error":
        from arith.credit import FirstErrorGRPOTrainer
        trainer_class = functools.partial(FirstErrorGRPOTrainer, trace_style=args.credit_trace_style)
    if args.advantage_sign != "both":
        from arith.credit import SignedAdvantageGRPOTrainer
        trainer_class = functools.partial(SignedAdvantageGRPOTrainer, keep_sign=args.advantage_sign)
    if args.importance_level == "sequence":
        from arith.gspo import GSPOTrainer
        trainer_class = GSPOTrainer
    optimizer = build_optimizer(args.optimizer, model, args.lr, args.loraplus_ratio)
    trainer = trainer_class(model=model, args=config, processing_class=tok, reward_funcs=reward,
                          train_dataset=dataset, callbacks=[callback], optimizers=(optimizer, None))

    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    elapsed = time.monotonic() - start

    trainer.save_model(str(args.output / "adapter"))
    (args.output / "history.json").write_text(json.dumps(trainer.state.log_history, indent=2))
    stats = {"trainable_parameters": n_trainable, "seconds": elapsed,
             "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
             "gpu": torch.cuda.get_device_name(), "steps": args.steps, "seed": args.seed}
    (args.output / "stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
