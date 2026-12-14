"""EpiSelect: epiplexity-guided domain sampling (Su et al., 2026, arXiv 2608.11746).

Ported from the official implementation (github.com/eysu35/EpiSelect: src/data_selectors/episelect.py,
src/data_selectors/ado.py, src/scaling_law.py, configs/loader/commonpile_episelect.yaml). The domains
here are the six question templates of train.csv.

Every step records the mean training loss of each domain (the loss of an example when it is seen) and the
number of examples drawn from it. Every `update_interval` steps a cross-domain scaling law

    L_m(n_1..n_K) = eps_m + beta_m * (sum_k gamma_mk n_k) ** -alpha_m

is fitted to the smoothed per-domain loss curves (Huber loss on log-loss, from a grid of initializations).
Each step the sampling distribution becomes

    p = clip(ema * p_avg + (1 - ema) * softmax(dS/dn / tau)),   p_avg = running mean of p,

where dS/dn_k is the predicted marginal gain in prequential epiplexity from one more example of domain k
(paper eq. 4). Two changes from the official code follow from our scale. The grid and the barriers on
alpha, beta and eps are moved to SFT losses of about 0.01 nats per token instead of pretraining losses of
about 3 (the official barrier eps >= e^0.5 cannot fit them), and the Savitzky-Golay window is shortened
to fit 171 steps instead of 60,000. The official LBFGS run from each of the 729 grid points is replaced by
batched gradient descent from all of them (one adaptive step size per start) followed by LBFGS from the best
three. Steps stay proportional to the gradient, as in LBFGS: under near-uniform sampling every domain's count
grows at the same rate, gamma is barely identified, and a per-parameter normalizer such as Adam's moves it
far along those flat directions. LBFGS itself moves gamma to wherever the noise points for a negligible gain
in the fit, so with near-uniform sampling the cross-domain law is not identified; diagonal_gamma=True is the
official EpiSelect_diag ablation (gamma fixed to the identity, one law per domain).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

HUBER_DELTA = 1e-3
GRID_POINTS = 9
GAMMA_TILT = 10.0
MIN_PROBABILITY = 1e-8
DESCENT_STEPS, POLISHED_STARTS = 600, 3
STEP_GROWTH, STEP_SHRINK, ARMIJO = 1.5, 0.5, 1e-4


@dataclass(frozen=True)
class FitBounds:
    """Barriers and initialization grid of the scaling-law fit (official: alpha <= 0.8, log beta <= 6.5,
    log eps >= 0.5, grids alpha 0..0.8, log beta -2..6, log eps -2..2)."""
    alpha_max: float = 2.0
    log_beta_max: float = 10.5
    log_eps_min: float = -11.0
    log_beta_grid: tuple = (-2.0, 10.0)
    log_eps_grid: tuple = (-10.0, -2.0)


def savgol_smooth(series, window, polyorder):
    """Savitzky-Golay filter along the last axis, edges fitted as in scipy's mode='interp'."""
    length = series.shape[-1]
    window = min(window, length if length % 2 else length - 1)
    if window <= polyorder:
        return series.copy()
    half = window // 2
    offsets = np.arange(-half, half + 1)
    center_weights = np.linalg.pinv(np.vander(offsets, polyorder + 1, increasing=True))[0]
    smoothed = np.empty_like(series)
    for t in range(half, length - half):
        smoothed[..., t] = series[..., t - half:t + half + 1] @ center_weights
    positions = np.arange(window)
    design = np.vander(positions, polyorder + 1, increasing=True)
    for start, edge in ((0, range(half)), (length - window, range(length - half, length))):
        coefficients = np.linalg.lstsq(design, series[..., start:start + window].T, rcond=None)[0]
        for t in edge:
            smoothed[..., t] = np.vander([t - start], polyorder + 1, increasing=True) @ coefficients
    return smoothed


def _huber(residual):
    magnitude = residual.abs()
    return torch.where(magnitude > HUBER_DELTA, HUBER_DELTA * (magnitude - 0.5 * HUBER_DELTA), 0.5 * residual**2)


def gamma_mask(n_domains, diagonal):
    """Additive mask on each target domain's log gamma: zeros, or the identity (official diag_gamma)."""
    if not diagonal:
        return torch.zeros(n_domains, n_domains, dtype=torch.float64)
    return torch.full((n_domains, n_domains), -torch.inf, dtype=torch.float64).fill_diagonal_(0.0)


def _unpack(theta, mask):
    """theta [..., K+3] for one target domain -> log gamma (normalized), alpha, log beta, log eps."""
    log_gamma = torch.log_softmax(theta[..., :-3] + mask, dim=-1)
    return log_gamma, theta[..., -3], theta[..., -2], theta[..., -1]


def _predicted_log_loss(theta, log_counts, mask):
    """theta [..., K+3], log_counts [T, K] -> predicted log loss [..., T]."""
    log_gamma, alpha, log_beta, log_eps = _unpack(theta, mask)
    log_mixture = torch.logsumexp(log_gamma.unsqueeze(-2) + log_counts, dim=-1)
    power_term = log_beta.unsqueeze(-1) - alpha.unsqueeze(-1) * log_mixture
    return torch.logaddexp(power_term, log_eps.unsqueeze(-1).expand_as(power_term))


def _fit_objective(theta, log_counts, log_loss, mask, bounds):
    """Huber loss on log-loss plus the barrier terms of the official fit; one value per init.
    theta [..., K+3], log_counts [T, K], log_loss broadcastable to [..., T], mask broadcastable to theta[..., :K]."""
    _, alpha, log_beta, log_eps = _unpack(theta, mask)
    fit = _huber(log_loss - _predicted_log_loss(theta, log_counts, mask)).sum(-1)
    barriers = ((alpha - bounds.alpha_max).clamp(min=0) - alpha.clamp(max=0.001)
                + (log_beta - bounds.log_beta_max).clamp(min=0) - (log_eps - bounds.log_eps_min).clamp(max=0))
    return fit + barriers


def _initial_grid(n_domains, target, bounds, rng):
    """729 inits (alpha x log beta x log eps) with one gamma draw tilted towards the target domain."""
    alpha, log_beta, log_eps = np.meshgrid(np.linspace(0.0, bounds.alpha_max, GRID_POINTS),
                                           np.linspace(*bounds.log_beta_grid, GRID_POINTS),
                                           np.linspace(*bounds.log_eps_grid, GRID_POINTS), indexing="ij")
    concentration = np.ones(n_domains)
    concentration[target] = GAMMA_TILT
    log_gamma = np.log(rng.dirichlet(concentration))
    scalars = np.stack([alpha.ravel(), log_beta.ravel(), log_eps.ravel()], axis=-1)
    return np.concatenate([np.broadcast_to(log_gamma, (len(scalars), n_domains)), scalars], axis=-1)


def _batched_descent(theta, objective):
    """Gradient descent on many independent starts at once, each with its own step size: a step is kept
    when it satisfies the Armijo condition (and the step size grows), otherwise undone (and it shrinks)."""
    step_size = torch.ones(theta.shape[:-1], dtype=theta.dtype, device=theta.device)
    for _ in range(DESCENT_STEPS):
        theta.requires_grad_(True)
        value = objective(theta)
        gradient, = torch.autograd.grad(value.sum(), theta)
        theta, value = theta.detach(), value.detach()
        with torch.no_grad():
            candidate = theta - step_size.unsqueeze(-1) * gradient
            decrease = ARMIJO * step_size * (gradient**2).sum(-1)
            accepted = objective(candidate) <= value - decrease
            theta = torch.where(accepted.unsqueeze(-1), candidate, theta)
            step_size = torch.where(accepted, step_size * STEP_GROWTH, step_size * STEP_SHRINK)
    with torch.no_grad():
        return theta, objective(theta)


def _polish(theta, objective):
    """LBFGS from one start with the official stopping rule (max 200 iterations, gradient tolerance 1e-5)."""
    theta = theta.detach().clone().requires_grad_(True)
    lbfgs = torch.optim.LBFGS([theta], max_iter=200, tolerance_grad=1e-5, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        value = objective(theta)
        value.backward()
        return value
    lbfgs.step(closure)
    return theta.detach(), float(objective(theta))


def fit_scaling_laws(cumulative_counts, losses, bounds, diagonal, device="cpu", seed=21):
    """Fit every domain's law. cumulative_counts [T, K], losses [K, T].
    Returns theta [K, K+3] and the R^2 of each domain's log loss."""
    n_domains = cumulative_counts.shape[1]
    mask = gamma_mask(n_domains, diagonal)
    log_counts = torch.tensor(np.log(np.maximum(cumulative_counts, 1.0)), dtype=torch.float64)
    log_loss = torch.tensor(np.log(np.maximum(losses, 1e-6)), dtype=torch.float64)
    rng = np.random.default_rng(seed)
    grid = np.stack([_initial_grid(n_domains, m, bounds, rng) for m in range(n_domains)])  # [K, G, K+3]
    counts_on_device, loss_on_device = log_counts.to(device), log_loss.to(device).unsqueeze(1)
    mask_on_device = mask.to(device).unsqueeze(1)
    theta, values = _batched_descent(
        torch.tensor(grid, dtype=torch.float64, device=device),
        lambda t: _fit_objective(t, counts_on_device, loss_on_device, mask_on_device, bounds))
    starts = torch.argsort(torch.nan_to_num(values, nan=float("inf")), dim=1)[:, :POLISHED_STARTS].cpu()
    theta = theta.cpu()
    best = []
    for m in range(n_domains):
        def objective(t, m=m):
            return _fit_objective(t, log_counts, log_loss[m], mask[m], bounds)
        candidates = [_polish(theta[m, g], objective) for g in starts[m]]
        best.append(min(candidates, key=lambda c: c[1] if np.isfinite(c[1]) else float("inf"))[0])
    best = torch.stack(best)
    with torch.no_grad():
        residual = log_loss - _predicted_log_loss(best, log_counts, mask)
        total = ((log_loss - log_loss.mean(1, keepdim=True))**2).sum(1).clamp(min=1e-12)
        r_squared = (1.0 - (residual**2).sum(1) / total).tolist()
    return best.numpy(), r_squared


def readout(theta, diagonal):
    """theta [K, K+3] -> gamma [K, K], alpha [K], beta [K], eps [K] as numpy arrays."""
    theta = torch.as_tensor(theta)
    log_gamma, alpha, log_beta, log_eps = _unpack(theta, gamma_mask(len(theta), diagonal))
    return log_gamma.exp().numpy(), alpha.numpy(), log_beta.exp().numpy(), log_eps.exp().numpy()


def epiplexity_gradients(theta, counts, diagonal):
    """Paper eq. 4: dS/dn_k = sum_m gamma_mk n_m alpha_m (L_m - eps_m) / sum_i gamma_mi n_i."""
    gamma, alpha, beta, eps = readout(theta, diagonal)
    mixture = gamma @ counts
    predicted_loss = eps + beta * mixture ** -alpha
    return ((gamma * counts[:, None]) / mixture[:, None] * (alpha * (predicted_loss - eps))[:, None]).sum(0)


RULES = ("natural", "episelect", "ado")
ADO_MIN_PROBABILITY, ADO_MIN_EXPONENT, HISTORY_DECAY = 1e-2, 0.05, 0.9


def clip_min_probability(probs, min_prob):
    """Official ADO helper: raise every entry to at least min_prob, keeping the total at 1."""
    clipped = np.maximum(probs / probs.sum(), min_prob)
    return clipped / clipped.sum()


class DomainSelector:
    """Domain sampling distribution: fixed at the domain sizes ('natural'), or updated by EpiSelect or by
    ADO (Jiang et al., 2024, the official baseline in the EpiSelect code: src/data_selectors/ado.py).

    ADO fits one law per domain and weights domain k by its predicted loss decrease per example,
    alpha_k (L_k - eps_k) / n_k, times the square root of its recent sampling share and its natural share,
    normalized and clipped at 1%; p = 0.9 x running mean of past targets + 0.1 x target."""

    def __init__(self, domain_sizes, rule, log_path, tau=1.0, ema=0.9, start_step=20, ignore_steps=10,
                 update_interval=5, window=21, polyorder=3, diagonal_gamma=False, bounds=FitBounds(), device="cpu"):
        if rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        self.k = len(domain_sizes)
        self.natural = np.asarray(domain_sizes, dtype=np.float64) / np.sum(domain_sizes)
        self.probs, self.probs_avg = self.natural.copy(), self.natural.copy()
        self.recent_share = self.natural.copy()
        self.rule, self.adaptive, self.log_path = rule, rule != "natural", Path(log_path)
        self.tau, self.ema, self.bounds = tau, ema, bounds
        self.start_step, self.ignore_steps, self.update_interval = start_step, ignore_steps, update_interval
        self.window, self.polyorder, self.device = window, polyorder, device
        self.diagonal_gamma = diagonal_gamma or rule == "ado"  # ADO's law is per domain
        self.counts_history = np.empty((0, self.k))
        self.loss_history = np.empty((0, self.k))
        self.theta, self.r_squared = None, None
        self.epiplexity_ceiling = np.zeros(self.k)
        self._pending_domains, self._pending_losses = [], []

    def record(self, domains, losses):
        """Per-example training losses (mean over target tokens) of the current micro-batch."""
        self._pending_domains.extend(domains.tolist())
        self._pending_losses.extend(losses.tolist())

    def end_step(self, step):
        domains, losses = np.array(self._pending_domains), np.array(self._pending_losses)
        self._pending_domains, self._pending_losses = [], []
        counts = np.bincount(domains, minlength=self.k).astype(np.float64)
        step_loss = np.empty(self.k)
        for k in range(self.k):
            if counts[k]:
                step_loss[k] = losses[domains == k].mean()
            elif len(self.loss_history):
                step_loss[k] = self.loss_history[-1, k]
            else:
                step_loss[k] = losses.mean()
        self.counts_history = np.vstack([self.counts_history, counts])
        self.loss_history = np.vstack([self.loss_history, step_loss])
        self.recent_share = HISTORY_DECAY * self.recent_share + (1 - HISTORY_DECAY) * counts / counts.sum()
        if self.adaptive and step >= self.start_step and step % self.update_interval == 0:
            self._refit()
        record = {"step": step, "probs": self.probs.tolist(), "counts": counts.tolist(),
                  "loss": step_loss.tolist(), "train_epiplexity": self._train_epiplexity(counts, step_loss)}
        if self.adaptive and step >= self.start_step and self.theta is not None:
            record.update(self._update_distribution(step))
        with open(self.log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _refit(self):
        cumulative = np.cumsum(self.counts_history, axis=0)[self.ignore_steps:]
        smoothed = savgol_smooth(self.loss_history.T, self.window, self.polyorder)[:, self.ignore_steps:]
        theta, r_squared = fit_scaling_laws(cumulative, smoothed, self.bounds, self.diagonal_gamma, self.device)
        if np.all(np.isfinite(theta)):
            self.theta, self.r_squared = theta, r_squared

    def _update_distribution(self, step):
        gamma, alpha, beta, eps = readout(self.theta, self.diagonal_gamma)
        counts = self.counts_history.sum(0)
        if self.rule == "ado":
            predicted_loss = eps + beta * counts ** -alpha
            gradients = np.maximum(alpha, ADO_MIN_EXPONENT) * (predicted_loss - eps) / counts
            weighted = gradients * self.recent_share**0.5 * self.natural
            target = clip_min_probability(weighted, ADO_MIN_PROBABILITY)
            self.probs = self.ema * self.probs_avg + (1.0 - self.ema) * target
            self.probs_avg = (1 - 1 / (step + 1)) * self.probs_avg + target / (step + 1)
        else:
            gradients = epiplexity_gradients(self.theta, counts, self.diagonal_gamma)
            weights = np.exp(gradients / self.tau)
            target = weights / weights.sum()
            mixed = self.ema * self.probs_avg + (1.0 - self.ema) * target
            self.probs = np.maximum(mixed, MIN_PROBABILITY) / np.maximum(mixed, MIN_PROBABILITY).sum()
            self.probs_avg = (1 - 1 / (step + 1)) * self.probs_avg + self.probs / (step + 1)
        return {"gradients": gradients.tolist(), "target": target.tolist(), "alpha": alpha.tolist(),
                "beta": beta.tolist(), "eps": eps.tolist(), "gamma": gamma.tolist(), "fit_r2": self.r_squared}

    def _train_epiplexity(self, counts, step_loss):
        """Official prequential running estimate: sum of losses when seen minus current loss x count."""
        self.epiplexity_ceiling += counts * step_loss
        return (self.epiplexity_ceiling - step_loss * self.counts_history.sum(0)).tolist()


class DomainSampler(torch.utils.data.Sampler):
    """Draws each example's domain from the selector's current distribution, then the next example of
    that domain from a reshuffled cycle over its questions."""

    def __init__(self, domain_of_example, selector, total, seed):
        self.selector, self.total, self.seed = selector, total, seed
        domain_of_example = np.asarray(domain_of_example)
        self.pools = [np.flatnonzero(domain_of_example == k) for k in range(selector.k)]

    def __len__(self):
        return self.total

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        orders = [rng.permutation(pool) for pool in self.pools]
        cursors = [0] * len(self.pools)
        for _ in range(self.total):
            k = rng.choice(len(self.pools), p=self.selector.probs)
            if cursors[k] == len(orders[k]):
                orders[k], cursors[k] = rng.permutation(self.pools[k]), 0
            yield int(orders[k][cursors[k]])
            cursors[k] += 1
