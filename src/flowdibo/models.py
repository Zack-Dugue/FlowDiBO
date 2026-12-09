"""Batched regressors, velocity fields, and analytically invertible flows."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import FlowConfig, SurrogateConfig


class EnsembleLinear(nn.Module):
    def __init__(self, members: int, inputs: int, outputs: int):
        super().__init__()
        bound = inputs**-0.5
        self.weight = nn.Parameter(torch.empty(members, inputs, outputs).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, outputs).uniform_(-bound, bound))

    def forward(self, x: Tensor) -> Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class Ensemble(nn.Module):
    """Accepts common [n,d] or per-member [k,n,d] latent inputs."""

    def __init__(self, dim: int, config: SurrogateConfig):
        super().__init__()
        self.members = config.members
        widths = [dim] + [config.width] * config.layers + [1]
        layers = []
        for i, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
            layers.append(EnsembleLinear(self.members, inputs, outputs))
            if i < config.layers:
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def forward(self, z: Tensor) -> Tensor:
        features = 2 * z.sigmoid() - 1
        if features.ndim == 2:
            features = features.unsqueeze(0).expand(self.members, -1, -1)
        return self.net(features).squeeze(-1)

    def statistics(self, z: Tensor) -> tuple[Tensor, Tensor]:
        predictions = self(z)
        # vector_norm has a zero subgradient at zero spread.
        mean = predictions.mean(0)
        spread = torch.linalg.vector_norm(predictions - mean, dim=0) / math.sqrt(self.members)
        return mean, spread


class ResidualBlock(nn.Module):
    def __init__(self, width: int, normalize: bool):
        super().__init__()
        norm = nn.LayerNorm(width) if normalize else nn.Identity()
        self.block = nn.Sequential(
            norm, nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class Velocity(nn.Module):
    """Velocity field for latent designs [n,d] and times [n,1]."""

    def __init__(self, dim: int, config: FlowConfig):
        super().__init__()
        frequencies = 2 * math.pi * torch.logspace(0, 2, config.time_frequencies)
        self.register_buffer("frequencies", frequencies)
        self.input = nn.Linear(dim + 2 * config.time_frequencies + 1, config.width)
        self.blocks = nn.Sequential(
            *(ResidualBlock(config.width, config.layer_norm) for _ in range(config.layers))
        )
        self.output = nn.Linear(config.width, dim)
        nn.init.zeros_(self.output.bias)
        nn.init.normal_(self.output.weight, std=0.01 / math.sqrt(config.width))

    def forward(self, x: Tensor, time: Tensor) -> Tensor:
        angle = time * self.frequencies
        features = torch.cat((x, time, angle.sin(), angle.cos()), dim=-1)
        return self.output(self.blocks(F.silu(self.input(features))))


class AffineCoupling(nn.Module):
    def __init__(self, dim: int, width: int, parity: int):
        super().__init__()
        self.register_buffer("mask", ((torch.arange(dim) + parity) % 2).float())
        self.net = nn.Sequential(nn.Linear(dim, width), nn.SiLU(), nn.Linear(width, 2 * dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def parameters_for(self, x: Tensor) -> tuple[Tensor, Tensor]:
        shift, scale = self.net(x * self.mask).chunk(2, dim=-1)
        active = 1 - self.mask
        return shift * active, 2 * scale.tanh() * active

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        shift, log_scale = self.parameters_for(x)
        return x * log_scale.exp() + shift, log_scale.sum(-1)

    def inverse(self, y: Tensor) -> tuple[Tensor, Tensor]:
        shift, log_scale = self.parameters_for(y)
        return (y - shift) * (-log_scale).exp(), -log_scale.sum(-1)


def standard_log_prob(z: Tensor) -> Tensor:
    return -0.5 * (z.square() + math.log(2 * math.pi)).sum(-1)


class CouplingFlow(nn.Module):
    """Gaussian-base RealNVP with a diagonal affine layer, also valid in 1D."""

    def __init__(self, dim: int, width: int, layers: int):
        super().__init__()
        self.shift = nn.Parameter(torch.zeros(dim))
        self.raw_scale = nn.Parameter(torch.zeros(dim))
        self.layers = nn.ModuleList(
            AffineCoupling(dim, width, i % 2) for i in range(layers if dim > 1 else 0)
        )

    def forward(self, base: Tensor) -> tuple[Tensor, Tensor]:
        scale = 3 * self.raw_scale.tanh()
        x = base * scale.exp() + self.shift
        log_det = scale.sum().expand(len(base))
        for layer in self.layers:
            x, increment = layer(x)
            log_det = log_det + increment
        return x, log_det

    def inverse(self, x: Tensor) -> tuple[Tensor, Tensor]:
        log_det = x.new_zeros(len(x))
        for layer in reversed(self.layers):
            x, increment = layer.inverse(x)
            log_det = log_det + increment
        scale = 3 * self.raw_scale.tanh()
        return (x - self.shift) * (-scale).exp(), log_det - scale.sum()

    def log_prob(self, x: Tensor) -> Tensor:
        base, inverse_logdet = self.inverse(x)
        return standard_log_prob(base) + inverse_logdet


def frozen(model: nn.Module) -> nn.Module:
    return model.requires_grad_(False).eval()
