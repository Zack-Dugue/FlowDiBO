"""Post-processing of proposal pools using frozen acquisition snapshots."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .config import SelectionConfig
from .objectives import Box
from .targets import Target


def refine(z: Tensor, target: Target, settings: SelectionConfig) -> Tensor:
    if not settings.local_steps:
        return z
    points = z.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([points], lr=settings.local_lr)
    score = target.log_density if settings.local_target == "log_target" else target.acquisition
    for _ in range(settings.local_steps):
        loss = -score(points).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    points = points.detach()
    if not torch.isfinite(points).all():
        raise FloatingPointError("Local search produced nonfinite coordinates")
    return points


def _unique_ranked(ranked: Tensor) -> Tensor:
    _, inverse = torch.unique(ranked, dim=0, return_inverse=True)
    order = torch.arange(len(ranked), device=ranked.device)
    first = torch.full((len(ranked),), len(ranked), device=ranked.device, dtype=torch.long)
    first.scatter_reduce_(0, inverse, order, reduce="amin")
    return first[first < len(ranked)].sort().values


def _diverse(unit: Tensor, count: int, separation: float) -> list[int]:
    available = torch.ones(len(unit), dtype=torch.bool)
    chosen: list[int] = []
    remaining = list(range(len(unit)))
    for i in remaining:
        if not available[i]:
            continue
        chosen.append(i)
        if len(chosen) == count:
            return chosen
        distance = torch.linalg.vector_norm(unit - unit[i], dim=-1) / math.sqrt(unit.shape[1])
        available &= distance >= separation
    used = set(chosen)
    return (chosen + [i for i in remaining if i not in used])[:count]


@torch.no_grad()
def select(
    z: Tensor, count: int, box: Box, target: Target, settings: SelectionConfig, rng: torch.Generator
) -> tuple[Tensor, Tensor, dict]:
    if z.ndim != 2 or count > len(z) or not torch.isfinite(z).all():
        raise ValueError("Selection requires a finite proposal pool covering the oracle batch")
    if settings.name == "sample":
        order = torch.randperm(len(z), device=z.device, generator=rng)
    else:
        if settings.name == "top_log_target":
            score = target.log_density(z)
        elif settings.name == "top_ucb":
            mean, spread, _ = target.predict(z)
            score = mean + target.gamma * spread
        else:
            score = target.acquisition(z)
        if not torch.isfinite(score).all():
            raise FloatingPointError("Candidate score is nonfinite")
        order = score.argsort(descending=True, stable=True)

    ranked_latent = z[order]
    ranked_x = box.decode(ranked_latent)
    first = _unique_ranked(ranked_x)
    if settings.name == "sample":
        slots = torch.arange(count, device=z.device)
    elif settings.name == "diverse_top":
        unit = box.to_unit(ranked_x[first]).cpu()
        chosen = torch.tensor(_diverse(unit, count, settings.min_distance), device=first.device)
        slots = first[chosen]
    else:
        slots = first[:count]
    if len(slots) < count:
        remaining = torch.ones(len(z), dtype=torch.bool, device=z.device)
        remaining[slots] = False
        slots = torch.cat((slots, remaining.nonzero().flatten()[: count - len(slots)]))

    x, latent = ranked_x[slots], ranked_latent[slots]
    saturated = ((x == box.lower.to(x)) | (x == box.upper.to(x))).sum()
    return (
        x,
        latent,
        {
            "proposal_count": len(z),
            "candidate_duplicate_fraction": 1 - len(first) / len(z),
            "query_duplicate_count": count - len(x.unique(dim=0)),
            "query_saturated_coordinates": int(saturated),
        },
    )
