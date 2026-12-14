"""GSPO (Zheng et al., 2025, "Group Sequence Policy Optimization", arXiv:2507.18071) on TRL 0.18.

GRPO clips one importance ratio per token. GSPO uses one ratio per completion, the geometric mean of
its token ratios, s_i = exp(mean_t [log pi(y_t) - log pi_old(y_t)]), and clips it at the sequence
level with a much narrower range (the paper uses 1 - 3e-4 to 1 + 4e-4):

    loss = -mean_i min(s_i A_i, clip(s_i, 1 - eps_low, 1 + eps_high) A_i)

With one optimizer step per batch of samples every s_i is 1, and the gradient equals GRPO's with
per-answer length normalization (loss_type "grpo"); the two differ only when samples are reused
(num_iterations > 1).
"""
import torch
from trl import GRPOTrainer


class GSPOTrainer(GRPOTrainer):
    """GRPOTrainer with sequence-level importance ratios and clipping (no KL term)."""

    def _compute_loss(self, model, inputs):
        if self.beta != 0.0:
            raise ValueError("GSPOTrainer supports beta = 0 only")
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logps = self._get_per_token_logps(model, input_ids, attention_mask, completion_ids.size(1))
        old_logps = logps.detach() if inputs["old_per_token_logps"] is None else inputs["old_per_token_logps"]

        lengths = completion_mask.sum(-1).clamp(min=1.0)
        ratio = torch.exp(((logps - old_logps) * completion_mask).sum(-1) / lengths)
        clipped = torch.clamp(ratio, 1 - self.epsilon_low, 1 + self.epsilon_high)
        advantages = inputs["advantages"]
        loss = -torch.min(ratio * advantages, clipped * advantages).mean()

        mode = "train" if self.model.training else "eval"
        is_clipped = (((ratio < 1 - self.epsilon_low) & (advantages < 0))
                      | ((ratio > 1 + self.epsilon_high) & (advantages > 0)))
        self._metrics[mode]["clip_ratio/sequence_mean"].append(
            self.accelerator.gather(is_clipped.float().mean()).nanmean().item())
        self._metrics[mode]["gspo/log_ratio_abs_mean"].append(
            self.accelerator.gather(torch.log(ratio).abs().mean().detach()).nanmean().item())
        return loss
