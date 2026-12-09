"""Stable importance weights, bridge selection, and resampling."""

from __future__ import annotations

import math

import torch
from torch import Tensor


def normalized(logits: Tensor) -> Tensor:
    if logits.ndim != 1 or not len(logits):
        raise ValueError("Log weights must be a nonempty vector")
    logits = logits.double()
    if (
        torch.isnan(logits).any()
        or torch.isposinf(logits).any()
        or not torch.isfinite(logits).any()
    ):
        raise ValueError("Log weights must contain at least one finite value and no NaN or +Inf")
    centered = logits - logits.max()
    return centered - torch.logsumexp(centered, dim=0)


def uniform_log_weights(n: int, *, device: torch.device) -> Tensor:
    return torch.full((n,), -math.log(n), dtype=torch.float64, device=device)


def effective_size(log_weights: Tensor) -> Tensor:
    return torch.exp(-torch.logsumexp(2 * log_weights, dim=0)).clamp(max=len(log_weights))


def conditional_size(log_weights: Tensor, delta: Tensor, step: float | Tensor) -> Tensor:
    increment = step * (delta.double() - delta.double().max())
    return len(log_weights) * (
        2 * torch.logsumexp(log_weights + increment, dim=0)
        - torch.logsumexp(log_weights + 2 * increment, dim=0)
    ).exp().clamp(max=1)


def bridge_step(log_weights: Tensor, delta: Tensor, remaining: float, threshold: float) -> float:
    if not torch.isfinite(delta).all():
        raise ValueError("Bridge density change must be finite")
    target = threshold * len(log_weights)
    if float(conditional_size(log_weights, delta, remaining)) >= target:
        return remaining
    low = delta.new_zeros((), dtype=torch.float64)
    high = low.new_full((), remaining)
    for _ in range(32):
        middle = (low + high) / 2
        good = conditional_size(log_weights, delta, middle) >= target
        low, high = torch.where(good, middle, low), torch.where(good, high, middle)
    return float(low)


def multinomial(log_weights: Tensor, n: int, rng: torch.Generator) -> Tensor:
    return torch.multinomial(log_weights.exp(), n, replacement=True, generator=rng)


def systematic(log_weights: Tensor, n: int, rng: torch.Generator) -> Tensor:
    cumulative = log_weights.exp().cumsum(dim=0)
    cumulative[-1] = 1
    offset = torch.rand((), dtype=cumulative.dtype, device=cumulative.device, generator=rng)
    strata = (torch.arange(n, device=cumulative.device, dtype=cumulative.dtype) + offset) / n
    return torch.searchsorted(cumulative, strata, right=True)


def weight_metrics(log_weights: Tensor) -> dict[str, float | int]:
    finite = torch.isfinite(log_weights)
    weights = log_weights[finite].exp()
    return {
        "ess": float(effective_size(log_weights)),
        "ess_fraction": float(effective_size(log_weights)) / len(log_weights),
        "max_weight": float(weights.max()),
        "log_weight_min_finite": float(log_weights[finite].min()),
        "log_weight_max": float(log_weights.max()),
        "weight_entropy": float(-(weights * log_weights[finite]).sum()),
        "zero_weight_count": int((~finite).sum()),
    }
