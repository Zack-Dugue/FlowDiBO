"""Append-only evaluations and model-training views."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .config import ArchiveConfig
from .objectives import Observations


class Archive:
    def __init__(self, dim: int):
        self.x = torch.empty((0, dim), dtype=torch.float64)
        self.raw = torch.empty(0, dtype=torch.float64)
        self.reward = torch.empty(0, dtype=torch.float64)

    def __len__(self) -> int:
        return len(self.reward)

    def append(self, x: Tensor, observations: Observations) -> None:
        if x.shape != (len(observations.reward), self.x.shape[1]) or (
            observations.raw.shape != observations.reward.shape
        ):
            raise ValueError("Inconsistent archive or observation shapes")
        self.x = torch.cat((self.x, x.to(self.x)))
        self.raw = torch.cat((self.raw, observations.raw.to(self.raw)))
        self.reward = torch.cat((self.reward, observations.reward.to(self.reward)))

    def training_indices(self, config: ArchiveConfig, rng: torch.Generator) -> Tensor:
        size = min(config.buffer_size, len(self))
        if config.policy == "all" or size == len(self):
            return torch.arange(len(self))
        if config.policy == "uniform":
            return torch.randperm(len(self), generator=rng)[:size]
        ranks = self.reward.argsort(descending=True, stable=True)
        if config.policy == "top":
            return ranks[:size]
        elite = int(size * config.elite_fraction)
        replay = ranks[elite:][torch.randperm(len(self) - elite, generator=rng)[: size - elite]]
        return torch.cat((ranks[:elite], replay))

    def state_dict(self) -> dict:
        return {"x": self.x, "raw": self.raw, "reward": self.reward}

    def load_state_dict(self, state: dict) -> None:
        self.x, self.raw, self.reward = state["x"], state["raw"], state["reward"]


@dataclass(frozen=True)
class RewardScale:
    mean: float
    std: float

    @classmethod
    def from_initial(cls, values: Tensor) -> RewardScale:
        std = float(values.std(unbiased=False))
        return cls(float(values.mean()), std if std >= 1e-8 else 1.0)

    def encode(self, reward: Tensor) -> Tensor:
        return (reward - self.mean) / self.std

    def decode(self, standardized: Tensor) -> Tensor:
        return self.mean + self.std * standardized
