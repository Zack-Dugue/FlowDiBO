"""Weighted latent particles with ancestry and target identity."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from .weights import multinomial, normalized, systematic, uniform_log_weights, weight_metrics


@dataclass(frozen=True)
class Particles:
    positions: Tensor
    log_weights: Tensor
    ancestry: Tensor
    version: int
    stage: float = 1.0

    @classmethod
    def create(cls, x: Tensor, version: int, log_weights: Tensor | None = None) -> Particles:
        weights = (
            uniform_log_weights(len(x), device=x.device)
            if log_weights is None
            else normalized(log_weights)
        )
        return cls(x, weights, torch.arange(len(x), device=x.device), version)

    def reweight(self, increment: Tensor) -> Particles:
        if increment.shape != self.log_weights.shape:
            raise ValueError("Importance increment shape differs from the particle bank")
        return replace(self, log_weights=normalized(self.log_weights + increment))

    def resample(self, n: int, rng: torch.Generator) -> Particles:
        indices = systematic(self.log_weights, n, rng)
        return replace(
            self,
            positions=self.positions[indices],
            ancestry=self.ancestry[indices],
            log_weights=uniform_log_weights(n, device=self.positions.device),
        )

    def draw(self, n: int, rng: torch.Generator) -> Tensor:
        return self.positions[multinomial(self.log_weights, n, rng)]

    def metrics(self) -> dict:
        size = len(self.positions)
        return {
            **weight_metrics(self.log_weights),
            "count": size,
            "unique_ancestor_fraction": self.ancestry.unique().numel() / size,
            "duplicate_fraction": 1 - self.positions.unique(dim=0).shape[0] / size,
        }

    def state_dict(self) -> dict:
        return {
            "positions": self.positions,
            "log_weights": self.log_weights,
            "ancestry": self.ancestry,
            "version": self.version,
            "stage": self.stage,
        }

    @classmethod
    def from_state(cls, state: dict, device: torch.device) -> Particles:
        return cls(
            state["positions"].to(device),
            state["log_weights"].to(device),
            state["ancestry"].to(device),
            state["version"],
            state["stage"],
        )
