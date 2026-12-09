"""A sampler-only comparison on one fitted DiBO diffusion prior and one acquisition."""

from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from .analytic import make_case
from .config import Config
from .diagnostics import distance_metrics
from .ode import integrate
from .particles import Particles
from .runtime import RandomStreams, StageTimer, derived_seed, resolve_device
from .storage import json_file
from .training import fit_velocity
from .upstream import UPSTREAM_REVISION, checked_checkout
from .weights import weight_metrics


@dataclass(frozen=True)
class MatchedSettings:
    prior_updates: int = 300
    rtb_updates: int = 500
    diffusion_steps: int = 30
    width: int = 256
    reference_count: int = 32768
    beta: float = 1.0
    rtb_mode: str = "both"

    def validate(self) -> None:
        if (
            min(self.prior_updates, self.rtb_updates) < 1
            or min(self.diffusion_steps, self.width) < 2
        ):
            raise ValueError("Use positive update counts, diffusion_steps >= 2 and width >= 2")
        if self.reference_count < 2 or not math.isfinite(self.beta) or self.beta < 0:
            raise ValueError(
                "Reference count must be at least 2 and beta must be finite and nonnegative"
            )
        if self.rtb_mode not in {"on", "off", "both"}:
            raise ValueError("RTB mode must be on, off or both")


class FrozenAcquisition(nn.Module):
    def __init__(self, energy):
        super().__init__()
        self.energy = energy

    def log_reward(self, x: Tensor, beta: float = 1.0) -> Tensor:
        return beta * self.energy(x)


def _load_diffusion(checkout: str | None):
    root = checked_checkout(checkout)
    spec = importlib.util.spec_from_file_location(
        "_flowdibo_dibo_diffusion", root / "baselines/models/diffusion.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("Could not load the pinned DiBO diffusion implementation")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install torchdiffeq==0.2.5 to use matched-dibo.") from exc
    return module


def compare_samplers(
    config: Config,
    settings: MatchedSettings,
    case: str,
    checkout: str | None,
    output: Path | None,
) -> dict:
    """Compare against an independent, importance-weighted Monte Carlo reference."""
    settings.validate()
    if config.particles.count < 2:
        raise ValueError("The matched comparison requires at least two particles")
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    streams = RandomStreams(config.seed, device)
    timers = StageTimer(device)
    module = _load_diffusion(checkout)
    old, target = make_case(case, device, drift=1.0)
    acquisition = FrozenAcquisition(target.energy)
    batch = config.flow.batch_size
    count = config.particles.count
    pool_count = config.particles.prior_proposal_count
    chunk = config.flow.sample_chunk
    devices = [device.index] if device.type == "cuda" else []

    def seed_upstream(label):
        seed = derived_seed(config.seed, label)
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)

    @torch.no_grad()
    def prior_draw(model, draw_count: int) -> Tensor:
        return torch.cat(
            [model.sample(min(chunk, draw_count - i), device) for i in range(0, draw_count, chunk)]
        )

    def assess(samples, reference, ref_mean, ref_cov):
        if not torch.isfinite(samples).all():
            raise FloatingPointError("A matched sampler returned nonfinite samples")
        covariance = (samples - samples.mean(0)).T @ (samples - samples.mean(0)) / len(samples)
        return {
            "mean_rmse": float((samples.mean(0) - ref_mean).square().mean().sqrt()),
            "relative_covariance_error": float(
                torch.linalg.matrix_norm(covariance - ref_cov) / torch.linalg.matrix_norm(ref_cov)
            ),
            **distance_metrics(samples, reference, RandomStreams(config.seed, device)),
        }

    with torch.random.fork_rng(devices=devices):
        seed_upstream("matched-prior")
        with timers.measure("prior_fit"), torch.enable_grad():
            prior = module.DiffusionModel(
                x_dim=2,
                diffusion_steps=settings.diffusion_steps,
                hidden_dim=settings.width,
                dtype=torch.float64,
            ).to(device=device, dtype=torch.float64)
            training = old.prior.sample(max(1024, batch), streams.get("matched-prior-data"))
            indices = streams.get("matched-prior-indices")
            optimizer = torch.optim.Adam(prior.parameters(), lr=0.001)
            for _ in range(settings.prior_updates):
                idx = torch.randint(len(training), (batch,), generator=indices, device=device)
                prior_loss = prior.compute_loss(training[idx])
                optimizer.zero_grad(set_to_none=True)
                prior_loss.backward()
                optimizer.step()
            prior.eval()

        with timers.measure("reference_is"), torch.no_grad():
            seed_upstream("matched-reference")
            points = prior_draw(prior, settings.reference_count)
            ref_bank = Particles.create(points, 0, acquisition.log_reward(points, settings.beta))
            ref_weights = ref_bank.log_weights.exp()
            ref_mean = ref_weights @ points
            ref_centered = points - ref_mean
            ref_cov = ref_centered.T @ (ref_weights[:, None] * ref_centered)
            reference = ref_bank.resample(count, streams.get("matched-ref-resample")).positions

        with timers.measure("shared_proposal_pool"), torch.no_grad():
            seed_upstream("matched-proposal")
            points = prior_draw(prior, pool_count)
            pool = Particles.create(points, 0, acquisition.log_reward(points, settings.beta))

        with timers.measure("prior_is"):
            is_samples = pool.resample(count, streams.get("matched-baseline-is")).positions

        with timers.measure("fm_fit"):
            flow, fm_loss = fit_velocity(
                2,
                config.flow,
                streams,
                "matched-cfm",
                pool.positions,
                pool.log_weights,
                config.flow.updates_initial,
            )
        with timers.measure("fm_sample"):
            noise = torch.randn(
                (count, 2),
                dtype=torch.float64,
                device=device,
                generator=streams.get("matched-cfm-base"),
            )
            fm_samples, fm_work = integrate(
                flow, noise, steps=config.flow.steps, solver=config.flow.integrator, chunk=chunk
            )

        with timers.measure("rtb_fit"), torch.enable_grad():
            seed_upstream("matched-rtb-fit")
            posterior = module.QFlow(
                x_dim=2,
                diffusion_steps=settings.diffusion_steps,
                q_net=acquisition,
                bc_net=prior,
                alpha=1.0,
                beta=settings.beta,
            ).to(device=device, dtype=torch.float64)
            prior.requires_grad_(False)
            optimizer = torch.optim.Adam(
                [p for p in posterior.parameters() if p.requires_grad],
                lr=1e-4,
            )
            replay = training
            replay_rng = streams.get("matched-rtb-replay")
            mode_rng = streams.get("matched-rtb-mode", cpu=True)
            for _ in range(settings.rtb_updates):
                off_policy = settings.rtb_mode == "off" or (
                    settings.rtb_mode == "both" and bool(torch.randint(2, (), generator=mode_rng))
                )
                if off_policy:
                    log_reward = acquisition.log_reward(replay, settings.beta)
                    ids = torch.multinomial(
                        log_reward.softmax(0), batch, replacement=True, generator=replay_rng
                    )
                    x = replay[ids] + 0.01 * torch.randn(
                        (batch, 2), dtype=replay.dtype, device=device, generator=replay_rng
                    )
                    rtb_loss, _ = posterior.compute_loss_with_sample(x, device)
                else:
                    rtb_loss, _, x, _ = posterior.compute_loss(device, gfn_batch_size=batch)
                if settings.rtb_mode != "on":
                    replay = torch.cat((replay, x.detach()))
                optimizer.zero_grad(set_to_none=True)
                rtb_loss.backward()
                optimizer.step()

        with timers.measure("rtb_sample"), torch.no_grad():
            seed_upstream("matched-rtb-samples")
            rtb_samples = torch.cat(
                [posterior.sample(min(chunk, count - i), device)[0] for i in range(0, count, chunk)]
            )
    result = {
        "case": case,
        "seed": config.seed,
        "beta": settings.beta,
        "device": str(device),
        "upstream_revision": UPSTREAM_REVISION,
        "reference_count": settings.reference_count,
        "reference_is": weight_metrics(ref_bank.log_weights),
        "reference_mean": ref_mean.tolist(),
        "proposal_count": pool_count,
        "proposal_is": weight_metrics(pool.log_weights),
        "sample_count": count,
        "prior_updates": settings.prior_updates,
        "rtb_updates": settings.rtb_updates,
        "rtb_mode": settings.rtb_mode,
        "prior_loss": float(prior_loss.detach()),
        "diffusion_steps": settings.diffusion_steps,
        "timings_seconds": dict(timers.seconds),
        "samplers": {
            "prior_is": assess(is_samples, reference, ref_mean, ref_cov),
            "fm_fresh": {
                **assess(fm_samples, reference, ref_mean, ref_cov),
                "loss": fm_loss,
                "sample_nfe": fm_work.nfe,
                "sample_network_evaluations": fm_work.sample_evaluations,
            },
            "dibo_rtb": {
                **assess(rtb_samples, reference, ref_mean, ref_cov),
                "loss": float(rtb_loss.detach()),
                "sample_nfe": 2 * settings.diffusion_steps * math.ceil(count / chunk),
                "sample_network_evaluations": 2 * settings.diffusion_steps * count,
            },
        },
    }
    if output is not None:
        json_file(output, result)
    return result
