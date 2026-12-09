"""Frozen prior and acquisition models in the shared latent measure."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import Config
from .models import CouplingFlow, Ensemble, Velocity, frozen, standard_log_prob
from .ode import ODEWork, integrate
from .runtime import RandomStreams
from .training import fit_velocity, reward_log_weights
from .weights import multinomial


class Prior(nn.Module):
    def __init__(self, dim: int, config: Config):
        super().__init__()
        self.dim = dim
        self.family = config.prior.family
        self.flow = config.flow
        self.broad = config.prior.broad_mixture if self.family in {"cfm", "realnvp"} else 0.0
        self.register_buffer("anchor", torch.empty(0), persistent=False)
        if self.family == "realnvp":
            self.model = CouplingFlow(dim, config.flow.width, config.prior.coupling_layers)
        elif self.family == "cfm":
            self.model = Velocity(dim, config.flow)
        else:
            self.model = None

    @property
    def has_density(self) -> bool:
        return self.family != "cfm"

    @torch.no_grad()
    def sample(self, n: int, rng: torch.Generator) -> tuple[Tensor, ODEWork]:
        options = {"device": self.anchor.device, "dtype": self.anchor.dtype, "generator": rng}
        if self.family == "uniform":
            unit = torch.rand((n, self.dim), **{**options, "dtype": torch.float64})
            return torch.logit(unit.clamp_min(torch.finfo(unit.dtype).eps)).to(
                self.anchor
            ), ODEWork()
        base = torch.randn((n, self.dim), **options)
        if self.family == "normal" or self.broad == 1.0:
            return base, ODEWork()

        work = ODEWork()
        if self.broad:
            learned = torch.rand((n,), **options) >= self.broad
            source = base[learned]
        else:
            source = base
        if not len(source):
            return base, work
        if self.family == "realnvp":
            samples, _ = self.model(source)
        else:
            samples, work = integrate(
                self.model,
                source,
                steps=self.flow.steps,
                solver=self.flow.integrator,
                chunk=self.flow.sample_chunk,
            )
        if not torch.isfinite(samples).all():
            raise FloatingPointError("Prior generated nonfinite samples")
        if self.broad:
            base[learned] = samples
            return base, work
        return samples, work

    def log_prob(self, z: Tensor) -> Tensor:
        if not self.has_density:
            raise ValueError("Sample-only CFM prior has no tractable log density")
        if self.family == "uniform":
            return (F.logsigmoid(z) + F.logsigmoid(-z)).sum(-1)
        if self.family == "normal" or self.broad == 1.0:
            return standard_log_prob(z)
        fitted = self.model.log_prob(z)
        if self.broad:
            return torch.logaddexp(
                fitted + math.log1p(-self.broad), standard_log_prob(z) + math.log(self.broad)
            )
        return fitted


def fit_prior(
    x: Tensor, reward: Tensor, config: Config, streams: RandomStreams, previous: Prior | None
) -> tuple[Prior, dict]:
    prior = streams.make_model("prior-init", lambda: Prior(x.shape[1], config))
    settings = config.prior
    updates = settings.training_updates if prior.model is not None and prior.broad < 1 else 0
    loss = None
    log_weights = reward_log_weights(reward, settings.reward_weight_alpha)
    if prior.family == "cfm" and prior.broad < 1:
        prior.model, loss = fit_velocity(
            x.shape[1],
            config.flow,
            streams,
            "prior-cfm",
            x,
            log_weights,
            updates,
            previous=None if previous is None else previous.model,
            endpoint_noise=settings.endpoint_noise_std,
        )
    elif prior.family == "realnvp" and prior.broad < 1:
        if previous is not None:
            prior.model = copy.deepcopy(previous.model)
        prior.model.train().requires_grad_(True)
        optimizer = torch.optim.AdamW(prior.model.parameters(), lr=config.flow.lr)
        rng = streams.get("prior-density-fit")
        for _ in range(updates):
            points = x[multinomial(log_weights, config.flow.batch_size, rng)]
            if settings.endpoint_noise_std:
                noise = torch.randn(
                    points.shape, generator=rng, device=points.device, dtype=points.dtype
                )
                points = points + settings.endpoint_noise_std * noise
            nll = -prior.model.log_prob(points).mean()
            optimizer.zero_grad(set_to_none=True)
            nll.backward()
            nn.utils.clip_grad_norm_(prior.model.parameters(), 1.0)
            optimizer.step()
        if updates:
            loss = float(nll.detach())
            if not math.isfinite(loss):
                raise FloatingPointError("Density prior loss became nonfinite")
    return frozen(prior), {"prior_updates": updates, "prior_loss": loss}


@dataclass(frozen=True)
class Target:
    prior: Prior
    model: Ensemble
    rule: str
    gamma: float
    beta: float
    thompson_member: int
    version: int

    def predict(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        members = self.model(x)
        mean = members.mean(dim=0)
        spread = torch.linalg.vector_norm(members - mean, dim=0) / math.sqrt(len(members))
        if self.rule == "thompson":
            acquisition = members[self.thompson_member]
        elif self.rule == "mean":
            acquisition = mean
        else:
            acquisition = mean + self.gamma * spread
        return mean, spread, acquisition

    def acquisition(self, x: Tensor) -> Tensor:
        return self.predict(x)[2]

    def log_density(self, x: Tensor) -> Tensor:
        prior = self.prior.log_prob(x).double()
        return prior + self.beta * self.acquisition(x).double() if self.beta else prior


def target_delta(old: Target, new: Target, x: Tensor) -> Tensor:
    old_energy = (
        old.beta * old.acquisition(x).double() if old.beta else x.new_zeros(len(x)).double()
    )
    new_energy = (
        new.beta * new.acquisition(x).double() if new.beta else x.new_zeros(len(x)).double()
    )
    increment = new_energy - old_energy
    if old.prior is new.prior:
        return increment
    if not old.prior.has_density or not new.prior.has_density:
        raise ValueError("Changing priors require both old and new log densities")
    return increment + new.prior.log_prob(x).double() - old.prior.log_prob(x).double()
