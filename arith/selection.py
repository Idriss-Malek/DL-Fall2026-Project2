"""Data selection during SFT: which examples go into a batch and which tokens carry the loss.

- Template mixture (EpiSelect, ADO): a DomainSampler draws each example's template from a DomainSelector
  (arith/episelect.py) that is updated from per-template training losses.
- RHO-LOSS (Mindermann et al., 2022): ReducibleLossSampler scores a uniformly drawn candidate batch with the
  current model and keeps the examples whose loss most exceeds their irreducible loss, the loss under a
  model trained on held-out data.
- Rho-1 (Lin et al., 2024): SelectiveTrainer keeps, in each micro-batch, the share of label tokens with the
  largest excess loss over a reference model, and trains only on those.
- Focal loss (Lin et al., 2017): SelectiveTrainer down-weights the tokens the model already predicts with
  high probability, without a reference model.

Reference losses come from scripts/reference_losses.py (two-fold: each example scored by the adapter
trained on the other half of train).
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
from transformers import Trainer, TrainerCallback

from .data import TEMPLATES
from .sft_data import token_losses

MIN_MEAN_FOCAL_FACTOR = 1e-12  # guards the rescaled focal loss against a micro-batch of exact predictions


class SelectiveTrainer(Trainer):
    """Trainer with an optional custom sampler, per-template loss recording, Rho-1 token selection and
    focal loss.

    With every token kept the loss equals the default causal-LM loss: summed token cross-entropy over
    num_items_in_batch when the model takes loss kwargs, otherwise the micro-batch token mean (the Trainer
    then divides by the accumulation steps). With Rho-1 the denominator shrinks by the kept share. Focal
    loss (Lin et al., 2017) multiplies each token's cross-entropy by (1 - p)^gamma, where p is the
    probability of the label token, so tokens the model already predicts well contribute little."""

    def __init__(self, *args, sampler=None, selector=None, token_ratio=None, focal_gamma=None,
                 focal_rescale=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom_sampler, self.selector, self.token_ratio = sampler, selector, token_ratio
        self.focal_gamma, self.focal_rescale = focal_gamma, focal_rescale

    def _get_train_sampler(self, train_dataset=None):
        if self.custom_sampler is not None:
            return self.custom_sampler
        return super()._get_train_sampler(train_dataset)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        domains = inputs.pop("domain", None)
        reference = inputs.pop("reference_loss", None)
        per_token, mask, outputs = token_losses(model, inputs)
        if self.selector is not None:
            per_example = (per_token.sum(1) / mask.sum(1)).detach().cpu().numpy()
            self.selector.record(domains.cpu().numpy(), per_example)
        weight, kept_share = mask.float(), 1.0
        if self.token_ratio is not None:
            weight = self._rho1_weights(per_token.detach() - reference[:, 1:], mask)
            kept_share = self.token_ratio
        if self.focal_gamma is not None:
            per_token = self._focal_losses(per_token, weight)
        total = (per_token * weight).sum()
        if self.model_accepts_loss_kwargs and num_items_in_batch is not None:
            loss = total / (kept_share * num_items_in_batch)
        else:
            loss = total / weight.sum()
        return (loss, outputs) if return_outputs else loss

    def _rho1_weights(self, excess, mask):
        """1 for the top token_ratio of the micro-batch's label tokens by excess loss, else 0."""
        scores = excess.masked_fill(~mask, -math.inf).flatten()
        keep = max(1, math.ceil(self.token_ratio * int(mask.sum())))
        threshold = scores.topk(keep).values[-1]
        return ((excess >= threshold) & mask).float()

    def _focal_losses(self, cross_entropy, weight):
        """Focal loss per token, -(1 - p)^gamma log p, from the cross-entropy -log p. The factor
        (1 - p)^gamma keeps its gradient, as in Lin et al. (2017); 1 - p is computed as -expm1(-ce) to
        stay accurate when p is close to 1. With focal_rescale the factors are divided by their
        (detached) mean over the micro-batch's label tokens, so the loss keeps the scale of cross-entropy
        and only the relative weight of the tokens changes."""
        factor = (-torch.expm1(-cross_entropy)).pow(self.focal_gamma)
        if self.focal_rescale:
            mean_factor = (factor.detach() * weight).sum() / weight.sum()
            factor = factor / mean_factor.clamp_min(MIN_MEAN_FOCAL_FACTOR)
        return factor * cross_entropy


class SelectorStepCallback(TrainerCallback):
    def __init__(self, selector):
        self.selector = selector

    def on_step_end(self, args, state, control, **kwargs):
        self.selector.end_step(state.global_step)


def sequence_losses(model, examples, collator, chunk=8):
    """Summed token loss of each example (the sequence's negative log-likelihood) under `model`."""
    totals = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(examples), chunk):
            batch = {k: v.to(model.device) for k, v in collator(examples[start:start + chunk]).items()}
            per_token, _, _ = token_losses(model, batch)
            totals.append(per_token.sum(1).float().cpu())
    return torch.cat(totals).numpy()


class ReducibleLossSampler(torch.utils.data.Sampler):
    """RHO-LOSS batch selection. For each optimizer step: draw `candidates` examples uniformly without
    replacement, score them with the current model, and yield the `batch_size` with the largest
    reducible loss (training loss minus irreducible loss). The data loader prefetches one micro-batch,
    so a step's batch is chosen with the weights from before the previous update."""

    def __init__(self, examples, irreducible, model, collator, batch_size, candidates, steps, seed,
                 domains, log_path):
        self.examples, self.irreducible = examples, np.asarray(irreducible)
        self.model, self.collator = model, collator
        self.batch_size, self.candidates, self.steps, self.seed = batch_size, candidates, steps, seed
        self.domains, self.log_path = np.asarray(domains), Path(log_path)

    def __len__(self):
        return self.steps * self.batch_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for step in range(1, self.steps + 1):
            pool = rng.choice(len(self.examples), self.candidates, replace=False)
            training = sequence_losses(self.model, [self.examples[i] for i in pool], self.collator)
            reducible = training - self.irreducible[pool]
            order = np.argsort(-reducible)
            chosen = pool[order[:self.batch_size]]
            self._log(step, training, reducible, order, chosen)
            yield from (int(i) for i in chosen)

    def _log(self, step, training, reducible, order, chosen):
        kept = order[:self.batch_size]
        record = {"step": step, "candidate_training_loss": float(training.mean()),
                  "kept_training_loss": float(training[kept].mean()),
                  "candidate_reducible": float(reducible.mean()), "kept_reducible": float(reducible[kept].mean()),
                  "kept_per_template": np.bincount(self.domains[chosen], minlength=len(TEMPLATES)).tolist()}
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")
