"""Tempered SMC and AFT-style transport with exact discrete-map Jacobians."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn

from .config import Config
from .models import CouplingFlow, frozen
from .particles import Particles
from .runtime import RandomStreams, StageTimer
from .weights import bridge_step, conditional_size, effective_size

Density = Callable[[Tensor], Tensor]


@torch.no_grad()
def random_walk_mh(
    x: Tensor, log_density: Density, steps: int, std: float, rng: torch.Generator
) -> tuple[Tensor, float | None]:
    if not steps:
        return x, None
    current = log_density(x)
    accepted = torch.zeros((), device=x.device)
    options = {"dtype": x.dtype, "device": x.device, "generator": rng}
    for _ in range(steps):
        proposal = x + std * torch.randn(x.shape, **options)
        proposed = log_density(proposal)
        if torch.isnan(proposed).any() or torch.isposinf(proposed).any():
            raise FloatingPointError("MH encountered invalid target log densities")
        accept = torch.rand(len(x), **options).log() < (proposed - current)
        accepted += accept.sum()
        x = torch.where(accept[:, None], proposal, x)
        current = torch.where(accept, proposed, current)
    return x, float(accepted) / (steps * len(x))


def transport_increment(
    original: Tensor, mapped: Tensor, log_det: Tensor, old_density: Density, new_density: Density
) -> Tensor:
    return new_density(mapped).double() - old_density(original).double() + log_det.double()


def fit_transport(
    source: Particles,
    next_density: Density,
    config: Config,
    streams: RandomStreams,
) -> tuple[CouplingFlow, float | None]:
    settings = config.particles
    dim = source.positions.shape[-1]
    mapping = streams.make_model(
        "transport-init", lambda: CouplingFlow(dim, config.flow.width, settings.transport_layers)
    ).to(dtype=source.positions.dtype)
    optimizer = torch.optim.AdamW(mapping.parameters(), lr=settings.transport_lr)
    rng = streams.get("transport-fit")
    loss = None
    for _ in range(settings.transport_updates):
        originals = source.draw(config.flow.batch_size, rng)
        mapped, log_det = mapping(originals)
        loss = -(next_density(mapped) + log_det).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(mapping.parameters(), 5.0)
        optimizer.step()
    if loss is not None and not torch.isfinite(loss):
        raise FloatingPointError("Transport reverse-KL loss became nonfinite")
    return frozen(mapping), None if loss is None else float(loss.detach())


@dataclass(frozen=True)
class SMCResult:
    inference: Particles
    training: Particles | None
    converged: bool
    metrics: dict


def anneal(
    inference: Particles,
    left: Density,
    right: Density,
    version: int,
    config: Config,
    streams: RandomStreams,
    timer: StageTimer,
    *,
    training: Particles | None = None,
    delta: Density | None = None,
) -> SMCResult:
    settings = config.particles
    target_delta = delta if delta is not None else lambda x: right(x) - left(x)
    position = 0.0
    history = []
    log_normalizer = 0.0
    resamples = 0
    map_loss = None
    mh = []
    density = left
    step_size = settings.mh_step_size / math.sqrt(inference.positions.shape[-1])
    reached_target = False

    def bridge_density(progress: float) -> Density:
        if progress == 1.0:
            return right
        return lambda x: left(x) + progress * target_delta(x)

    def update(
        bank: Particles,
        points: Tensor,
        adjustment: Tensor,
        next_density: Density,
        label: str,
        next_position: float,
    ) -> tuple[Particles, float, float, bool, float | None]:
        with timer.measure("smc_weights"):
            norm_change = float(torch.logsumexp(bank.log_weights + adjustment, dim=0))
            bank = replace(
                bank.reweight(adjustment), positions=points, version=version, stage=next_position
            )
            size = float(effective_size(bank.log_weights))
        resampled = size < settings.resample_ess_fraction * len(points)
        if resampled:
            with timer.measure("resampling"):
                bank = bank.resample(len(points), streams.get(f"smc-resample-{label}"))
        with timer.measure("rejuvenation"):
            moved, acceptance = random_walk_mh(
                bank.positions,
                next_density,
                settings.mh_steps,
                step_size,
                streams.get(f"smc-mh-{label}"),
            )
        return replace(bank, positions=moved), norm_change, size, resampled, acceptance

    for index in range(settings.max_bridges):
        schedule_bank = training if training is not None else inference
        with timer.measure("smc_schedule"), torch.no_grad():
            schedule_delta = target_delta(schedule_bank.positions)
            remaining = 1 - position
            if settings.adaptive_tempering:
                amount = bridge_step(
                    schedule_bank.log_weights,
                    schedule_delta,
                    remaining,
                    settings.conditional_ess_fraction,
                )
                next_position = 1.0 if amount == remaining else position + amount
            else:
                next_position = min(1.0, (index + 1) / settings.fixed_bridges)
                amount = next_position - position
            if amount <= 1e-10:
                break
            cess = float(conditional_size(schedule_bank.log_weights, schedule_delta, amount))
        next_density = bridge_density(next_position)
        points = inference.positions
        if training is None:
            adjustment = amount * schedule_delta
        else:
            with timer.measure("transport_fit"):
                mapping, map_loss = fit_transport(training, next_density, config, streams)
            with timer.measure("transport_move"), torch.no_grad():
                points, log_det = mapping(inference.positions)
                adjustment = transport_increment(
                    inference.positions, points, log_det, density, next_density
                )
        inference, norm, ess, resampled, acceptance = update(
            inference,
            points,
            adjustment,
            next_density,
            "inference",
            next_position,
        )
        if training is not None:
            training, _, _, _, _ = update(
                training,
                training.positions,
                amount * schedule_delta,
                next_density,
                "training",
                next_position,
            )
        history.append({"lambda": next_position, "cess": cess, "ess_before_resample": ess})
        resamples += int(resampled)
        log_normalizer += norm
        if acceptance is not None:
            mh.append(acceptance)
        position, density = next_position, next_density
        if next_position == 1.0:
            reached_target = True
            break

    return SMCResult(
        inference,
        training,
        reached_target,
        {
            "bridge_count": len(history),
            "bridge_history": history,
            "bridge_final_lambda": position,
            "bridge_cess_min": min((row["cess"] for row in history), default=None),
            "smc_resamples": resamples,
            "bridge_reached_target": reached_target,
            "log_normalizer_ratio": log_normalizer if reached_target else None,
            "mh_acceptance": sum(mh) / len(mh) if mh else None,
            "transport_updates": len(history) * settings.transport_updates
            if training is not None
            else 0,
            "last_transport_loss": map_loss,
        },
    )
