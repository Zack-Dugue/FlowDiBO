"""Measure sampler fidelity and work against independently known targets."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path

import torch

from .analytic import AnalyticTarget, GaussianMixture, make_case
from .config import Config
from .ode import ODEWork, integrate
from .particles import Particles
from .runtime import RandomStreams, StageTimer, resolve_device
from .smc import anneal
from .storage import json_file
from .training import fit_velocity
from .weights import effective_size

SAMPLERS = (
    "prior_is",
    "fm_fresh",
    "fm_warm",
    "seq_resample",
    "seq_fm",
    "seq_smc",
    "seq_transport_smc",
)


def _pool(
    target: AnalyticTarget, config: Config, streams: RandomStreams, label: str
) -> tuple[Particles, float]:
    n = config.particles.prior_proposal_count
    x = target.prior.sample(n, streams.get(label))
    logits = target.energy(x)
    log_z = torch.logsumexp(logits, dim=0) - math.log(n)
    return Particles.create(x, 0, logits), float(log_z)


def _fitness_samples(
    method: str,
    old: AnalyticTarget,
    new: AnalyticTarget,
    config: Config,
    streams: RandomStreams,
    timer: StageTimer,
    old_init: str,
) -> tuple[Particles, dict]:
    n = config.particles.count
    work = ODEWork()
    metrics = {}
    flow = config.flow

    def solve(model, x):
        with timer.measure("flow_integration"):
            samples, evaluations = integrate(
                model, x, steps=flow.steps, solver=flow.integrator, chunk=flow.sample_chunk
            )
            work.add(evaluations)
            return samples

    def fresh(label):
        with timer.measure("importance_pool"):
            return _pool(new, config, streams, label)

    def initial_bank(label):
        if old_init == "is":
            with timer.measure("initialization"):
                pool, _ = _pool(old, config, streams, f"{label}-pool")
                return pool.resample(n, streams.get(f"{label}-resample"))
        with timer.measure("initialization"):
            return Particles.create(old.exact.sample(n, streams.get(label)), 0)

    if method in {"prior_is", "fm_fresh", "fm_warm"}:
        pool, log_z = fresh("fresh-pool")
        metrics["proposal_ess"] = float(effective_size(pool.log_weights))
        metrics["log_normalizer_abs_error"] = abs(log_z - new.log_normalizer)
        if method == "prior_is":
            with timer.measure("resampling"):
                bank = pool.resample(n, streams.get("fresh-resample"))
        else:
            previous = None
            if method == "fm_warm":
                with timer.measure("warm_model_fit"):
                    previous_pool, _ = _pool(old, config, streams, "warm-pool")
                    previous, _ = fit_velocity(
                        2,
                        flow,
                        streams,
                        "warm-flow",
                        previous_pool.positions,
                        previous_pool.log_weights,
                        flow.updates_initial,
                    )
            with timer.measure("posterior_fit"):
                model, loss = fit_velocity(
                    2,
                    flow,
                    streams,
                    "posterior-flow",
                    pool.positions,
                    pool.log_weights,
                    flow.updates_per_round if previous is not None else flow.updates_initial,
                    previous=previous,
                )
            noise = torch.randn(
                (n, 2),
                device=streams.device,
                dtype=torch.float64,
                generator=streams.get("ode-noise"),
            )
            bank = Particles.create(solve(model, noise), 1)
            metrics["posterior_loss"] = loss
    else:
        original = initial_bank("held-out-old")
        with timer.measure("importance_weights"):
            delta = new.density(original.positions) - old.density(original.positions)
            weighted = original.reweight(delta)
            metrics["raw_incremental_ess"] = float(effective_size(weighted.log_weights))
        if method == "seq_resample":
            with timer.measure("resampling"):
                bank = weighted.resample(n, streams.get("sequential-resample"))
        elif method == "seq_fm":
            training = initial_bank("training-old")
            endpoints = training.reweight(
                new.density(training.positions) - old.density(training.positions)
            )
            with timer.measure("posterior_fit"):
                model, loss = fit_velocity(
                    2,
                    flow,
                    streams,
                    "sequential-map",
                    endpoints.positions,
                    endpoints.log_weights,
                    flow.updates_per_round,
                    source=training.positions,
                    source_log_weights=training.log_weights,
                )
            bank = replace(original, positions=solve(model, original.positions), version=1)
            metrics["posterior_loss"] = loss
        else:
            train = initial_bank("training-old") if method == "seq_transport_smc" else None
            result = anneal(
                original, old.density, new.density, 1, config, streams, timer, training=train
            )
            bank = result.inference
            metrics.update(result.metrics)
            metrics["fallback_count"] = 0
            if not result.converged:
                pool, _ = fresh("analytic-fallback")
                bank = pool.resample(n, streams.get("fallback-resample"))
                metrics["fallback_count"] = 1
            if result.converged:
                metrics["log_normalizer_ratio_abs_error"] = abs(
                    result.metrics["log_normalizer_ratio"]
                    - (new.log_normalizer - old.log_normalizer)
                )
    metrics.update({"ode_batch_nfe": work.nfe, "ode_sample_evaluations": work.sample_evaluations})
    return bank, metrics


def distance_metrics(sample, ref, streams: RandomStreams) -> dict:
    directions = torch.randn(
        (sample.shape[-1], 64),
        dtype=sample.dtype,
        device=sample.device,
        generator=streams.get("sliced-directions"),
    )
    directions = torch.nn.functional.normalize(directions, dim=0)
    difference = (sample @ directions).sort(dim=0).values - (ref @ directions).sort(dim=0).values
    x, y = sample[:512], ref[:512]
    dxx = torch.cdist(x, x).square()
    dyy = torch.cdist(y, y).square()
    dxy = torch.cdist(x, y).square()
    width = dyy[dyy > 0].median() if (dyy > 0).any() else dyy.new_ones(())
    mmd2 = (
        (-dxx / (2 * width)).exp().mean()
        + (-dyy / (2 * width)).exp().mean()
        - 2 * (-dxy / (2 * width)).exp().mean()
    )
    return {
        "sliced_w2": float(difference.square().mean().sqrt()),
        "rbf_mmd2_biased": float(mmd2.clamp_min(0)),
    }


def sample_test(
    config: Config,
    case: str,
    method: str,
    *,
    drift: float = 1.0,
    old_init: str = "exact",
    output: Path | None = None,
) -> dict:
    if method not in SAMPLERS or not math.isfinite(drift) or drift <= 0:
        raise ValueError(
            "Choose a supported analytic sampler and a finite positive drift multiplier"
        )
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    streams = RandomStreams(config.seed, device)
    timer = StageTimer(device)
    old, target = make_case(case, device, drift)
    timer.sync()
    started = time.perf_counter()
    bank, work = _fitness_samples(method, old, target, config, streams, timer, old_init)
    timer.sync()
    wall = time.perf_counter() - started

    def transform(x):
        return x.sigmoid() if case == "bounded_grid" else x

    values = transform(bank.positions)
    weights = bank.log_weights.exp()
    mean = weights @ values
    centered = values - mean
    covariance = centered.T @ (weights[:, None] * centered)
    y = transform(target.exact.sample(len(values), streams.get("diagnostic-reference")))
    x = transform(bank.resample(len(values), streams.get("diagnostic-resample")).positions)

    metrics = {
        "case": case,
        "method": method,
        "seed": config.seed,
        "old_init": old_init,
        "drift": drift,
        "samples": len(values),
        "mean": mean.tolist(),
        "reference_mean": target.exact.mean.tolist(),
        "covariance": covariance.tolist(),
        "reference_covariance": target.exact.covariance.tolist(),
        "mean_rmse": float((mean - target.exact.mean).square().mean().sqrt()),
        "relative_covariance_error": float(
            torch.linalg.matrix_norm(covariance - target.exact.covariance)
            / torch.linalg.matrix_norm(target.exact.covariance)
        ),
        "reference_log_normalizer": target.log_normalizer,
        "timings_seconds": dict(timer.seconds),
        "sampling_wall_seconds": wall,
        "particles": bank.metrics(),
        **distance_metrics(x, y, streams),
        **work,
    }
    if isinstance(target.exact, GaussianMixture):
        fraction = float(weights[values[:, 0] > 0].sum())
        expected = target.exact.positive_mass()
        metrics.update(
            {
                "positive_mode_fraction": fraction,
                "reference_mode_fraction": expected,
                "mode_fraction_abs_error": abs(fraction - expected),
            }
        )
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        tag = f"{case}-{method}-{config.seed}"
        json_file(output / f"{tag}.json", metrics)
        _plot(output / f"{tag}.png", x, y, target, case, method, device)
    return metrics


def _plot(path: Path, observed, reference, target, case, method, device) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid_lower = torch.minimum(observed.min(0).values, reference.min(0).values)
    grid_upper = torch.maximum(observed.max(0).values, reference.max(0).values)
    if case == "bounded_grid":
        grid_lower = grid_lower.new_full((2,), 1e-4)
        grid_upper = grid_upper.new_full((2,), 1 - 1e-4)
    axis = [
        torch.linspace(grid_lower[i], grid_upper[i], 110, device=device, dtype=torch.float64)
        for i in range(2)
    ]
    u, v = torch.meshgrid(*axis, indexing="xy")
    data = torch.stack((u.flatten(), v.flatten()), dim=-1)
    latent = torch.logit(data) if case == "bounded_grid" else data
    log_density = target.energy(latent) if case == "bounded_grid" else target.density(latent)
    contour = (log_density - log_density.max()).exp().reshape(u.shape).cpu()
    fig, panels = plt.subplots(
        1, 2, figsize=(8.5, 3.7), sharex=True, sharey=True, layout="constrained"
    )
    for axes, points, title in zip(panels, (reference, observed), ("Reference draws", method)):
        axes.contour(
            u.cpu(),
            v.cpu(),
            contour,
            levels=(0.05, 0.2, 0.5, 0.8),
            colors="#8499a8",
            linewidths=0.8,
        )
        xy = points[:1500].cpu()
        axes.scatter(xy[:, 0], xy[:, 1], s=7, alpha=0.24, color="#126e7c", linewidths=0)
        axes.set(title=title, xlabel="Coordinate 1", ylabel="Coordinate 2")
        axes.set_aspect("equal", adjustable="box")
    fig.suptitle(case.replace("_", " ").capitalize())
    fig.savefig(path, dpi=170)
    plt.close(fig)
