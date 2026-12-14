"""Optimizer choices for the LoRA adapters: AdamW (default), Muon and LoRA+.

Muon (Jordan et al., 2024, "Muon: An optimizer for hidden layers in neural networks",
https://kellerjordan.github.io/posts/muon/) keeps SGD momentum for each weight matrix and replaces
the update with its nearest semi-orthogonal matrix, computed by a quintic Newton-Schulz iteration.
The update is rescaled by 0.2 * sqrt(max(rows, cols)) so its RMS matches a typical AdamW update
(Liu et al., 2025, "Muon is Scalable for LLM Training", arXiv:2502.16982); the AdamW learning rates
can then be reused. All trainable parameters here are LoRA matrices (2-D), so Muon handles all of
them. With rank 1 an orthogonalized matrix is the normalized momentum, so for the rank-1 attention
adapters Muon reduces to normalized SGD with momentum.

LoRA+ (Hayou et al., 2024, "LoRA+: Efficient Low Rank Adaptation of Large Models",
arXiv:2402.12354) is AdamW with a larger learning rate for the B matrices than for the A matrices
(PEFT's create_loraplus_optimizer).
"""
import torch

OPTIMIZERS = ("adamw", "muon", "loraplus")

_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)  # Jordan et al.'s quintic Newton-Schulz coefficients


def orthogonalize(matrix, steps=5):
    """Approximate U V^T for matrix = U S V^T (all singular values pushed towards 1)."""
    a, b, c = _NS_COEFFICIENTS
    x = matrix.bfloat16()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return (x.T if transposed else x).to(matrix.dtype)


class Muon(torch.optim.Optimizer):
    """Muon for 2-D parameters, with Nesterov momentum and AdamW-matched update RMS."""

    def __init__(self, params, lr, momentum=0.95, weight_decay=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.ndim != 2:
                    raise ValueError("Muon here only handles 2-D (LoRA) parameters")
                buffer = self.state[p].setdefault("momentum", torch.zeros_like(p.grad))
                buffer.lerp_(p.grad, 1 - group["momentum"])
                nesterov = p.grad.lerp(buffer, group["momentum"])
                update = orthogonalize(nesterov, group["ns_steps"]) * (0.2 * max(p.shape) ** 0.5)
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])
        return loss


def build_optimizer(name, model, lr, loraplus_ratio=16.0):
    """An optimizer for the trainable parameters, or None to keep the Trainer's default AdamW."""
    if name == "adamw":
        return None
    if name == "muon":
        return Muon([p for p in model.parameters() if p.requires_grad], lr=lr)
    if name == "loraplus":
        from peft.optimizers import create_loraplus_optimizer
        return create_loraplus_optimizer(model, torch.optim.AdamW, lr=lr, loraplus_lr_ratio=loraplus_ratio,
                                         weight_decay=0.0)
    raise ValueError(f"unknown optimizer {name!r}; choose from {OPTIMIZERS}")
