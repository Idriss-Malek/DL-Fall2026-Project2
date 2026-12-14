"""First-error credit assignment for GRPO: step checking against the Python reference trace.

The reward stays the official outcome reward; only the tokens that receive a failed completion's
(negative) advantage change. A wrong completion is compared character by character with the
reference trace of its training question (arith/traces.py), and only the tokens from the first
character that differs to the end of that line are penalized. The correct prefix is left alone,
and so are the later lines, which are often correct arithmetic on a wrong intermediate value
("4630 + 528 = 5158" after "66 * 70 = 4630") and would teach bad arithmetic if pushed down.
Correct completions keep their advantage on every token, as in standard GRPO.

References are only built for training questions (the FINAL value is the provided label).
"""
from itertools import accumulate

import torch
from trl import GRPOTrainer

from .official_reward import parse_answer
from .traces import build_trace


def error_span(completion, reference):
    """Characters [start, end) from the first difference with the reference to the end of that line.

    Returns None when the completion equals the reference.
    """
    if completion == reference:
        return None
    start = next((i for i, (got, want) in enumerate(zip(completion, reference)) if got != want),
                 min(len(completion), len(reference)))
    if start >= len(completion):  # the completion stopped early: blame its last line
        start = completion.rfind("\n", 0, max(len(completion) - 1, 0)) + 1
    end = completion.find("\n", start)
    if end == -1:
        end = len(completion)
    return start, max(end, start + 1)  # a wrong line break is itself the error token


def token_credit(tok, ids, completion, reference, correct):
    """Per-token 0/1 credit for one completion (token ids as generated, padding included)."""
    if correct:
        return [1.0] * len(ids)
    pieces = tok.batch_decode([[i] for i in ids], skip_special_tokens=True)
    if "".join(pieces) != completion:  # cannot align tokens with characters: standard GRPO
        return [1.0] * len(ids)
    span = error_span(completion, reference)
    if span is None:
        return [1.0] * len(ids)
    start, end = span
    ends = list(accumulate(len(p) for p in pieces))
    return [float(len(p) > 0 and e - len(p) < end and e > start) for p, e in zip(pieces, ends)]


def credit_mask(tok, completion_ids, completions, expressions, answers, style="mul"):
    rows = []
    for ids, completion, expression, answer in zip(completion_ids, completions, expressions, answers):
        reference = build_trace(expression, answer, style)
        rows.append(token_credit(tok, ids, completion, reference, parse_answer(completion) == answer))
    return torch.tensor(rows)


class FirstErrorGRPOTrainer(GRPOTrainer):
    """GRPOTrainer whose failed completions take gradient only on their first wrong step.

    Needs an `expression` and an `answer` column in the training dataset. Uncredited tokens keep
    their log-probability in the loss but detached, so their ratio is exactly 1 with no gradient.
    """

    _credit = None

    def __init__(self, *args, trace_style="mul", **kwargs):
        self.trace_style = trace_style
        super().__init__(*args, **kwargs)

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        if self.model.training:
            ids = out["completion_ids"]
            texts = self.processing_class.batch_decode(ids, skip_special_tokens=True)
            mask = credit_mask(self.processing_class, ids.tolist(), texts,
                               [x["expression"] for x in inputs], [x["answer"] for x in inputs],
                               self.trace_style)
            out["credit_mask"] = mask.to(ids.device)
            failed = [m for m, t, x in zip(mask, texts, inputs) if parse_answer(t) != x["answer"]]
            if failed:
                tokens = torch.stack(failed).sum(dim=1).float().mean().item()
                self._metrics["train"]["credit/penalized_tokens_per_failure"].append(tokens)
            self._metrics["train"]["credit/failures"].append(float(len(failed)))
        return out

    def _compute_loss(self, model, inputs):
        self._credit = inputs.get("credit_mask")
        try:
            return super()._compute_loss(model, inputs)
        finally:
            self._credit = None

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
        logps = super()._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, batch_size)
        if self._credit is None:
            return logps
        return torch.where(self._credit.bool(), logps, logps.detach())


class SignedAdvantageGRPOTrainer(GRPOTrainer):
    """GRPOTrainer that keeps only the positive or only the negative advantages; the rest become 0.

    "positive" only reinforces completions that beat their group mean (correct answers under a 0/1
    style reward); "negative" only pushes down completions below it. Zeroed completions still count
    in the loss normalization, so each half alone has a smaller gradient (AdamW rescales most of it).
    """

    def __init__(self, *args, keep_sign, **kwargs):
        if keep_sign not in ("positive", "negative"):
            raise ValueError(f"keep_sign must be 'positive' or 'negative', got {keep_sign!r}")
        self.keep_sign = keep_sign
        super().__init__(*args, **kwargs)

    def _generate_and_score_completions(self, inputs):
        out = super()._generate_and_score_completions(inputs)
        if self.model.training:
            advantages = out["advantages"]
            kept = advantages.clamp(min=0) if self.keep_sign == "positive" else advantages.clamp(max=0)
            out["advantages"] = kept
            self._metrics["train"]["credit/kept_advantage_share"].append(
                (kept.abs().sum() / advantages.abs().sum().clamp(min=1e-8)).item())
        return out
