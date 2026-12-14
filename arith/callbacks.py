"""Greedy evaluation and checkpointing during training (shared by SFT and GRPO)."""
import json

from transformers import TrainerCallback

from .metrics import format_metrics, score
from .modeling import generate, greedy_config


class GreedyEvalCallback(TrainerCallback):
    """Greedy evaluation + adapter checkpointing during training."""

    def __init__(self, tok, build_prompt, eval_sets, every, out_dir):
        self.tok, self.build_prompt, self.eval_sets = tok, build_prompt, eval_sets
        self.every, self.out_dir = every, out_dir
        self.last_evaluated = None

    def run(self, model, step):
        self.last_evaluated = step
        was_training = model.training
        model.eval()
        record = {"step": step}
        config = greedy_config(self.tok, model)
        for name, rows in self.eval_sets.items():
            generations = generate(model, self.tok, [self.build_prompt(r["expression"]) for r in rows], config)
            metrics = score(rows, generations)
            record[name] = metrics
            print(f"\n[eval step {step}] {name}\n{format_metrics(metrics)}", flush=True)
        model.save_pretrained(str(self.out_dir / "checkpoints" / f"step_{step}"))
        with open(self.out_dir / "evals.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        if was_training:
            model.train()

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.run(model, 0)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.every == 0 or state.global_step == state.max_steps:
            self.run(model, state.global_step)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        # The trainer can stop short of max_steps when its epoch count runs out (seen with TRL GRPO).
        if self.last_evaluated != state.global_step:
            self.run(model, state.global_step)

    def on_log(self, args, state, control, logs=None, **kwargs):
        with open(self.out_dir / "train_log.jsonl", "a") as f:
            f.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")
