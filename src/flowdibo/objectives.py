"""Physical design spaces and private, budgeted evaluators."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import TaskConfig
from .runtime import derived_seed


@dataclass(frozen=True)
class Box:
    lower: Tensor
    upper: Tensor

    @property
    def dim(self) -> int:
        return self.lower.numel()

    def from_unit(self, unit: Tensor) -> Tensor:
        lower = self.lower.to(unit)
        return lower + unit * (self.upper.to(unit) - lower)

    def to_unit(self, physical: Tensor) -> Tensor:
        lower = self.lower.to(physical)
        return (physical - lower) / (self.upper.to(physical) - lower)

    def encode(self, physical: Tensor) -> tuple[Tensor, int]:
        unit = self.to_unit(physical.double())
        eps = torch.finfo(unit.dtype).eps
        clipped = int(((unit < eps) | (unit > 1 - eps)).sum())
        return torch.logit(unit.clamp(eps, 1 - eps)), clipped

    def decode(self, latent: Tensor) -> Tensor:
        return self.from_unit(latent.double().sigmoid())

    def log_abs_det_decode(self, latent: Tensor) -> Tensor:
        width = (self.upper - self.lower).to(latent)
        return (width.log() + F.logsigmoid(latent) + F.logsigmoid(-latent)).sum(dim=-1)

    def sobol(self, n: int, seed: int, *, offset: int = 0, upstream: bool = False) -> Tensor:
        engine = torch.quasirandom.SobolEngine(self.dim, scramble=True, seed=seed)
        if offset:
            engine.fast_forward(offset)
        dtype = torch.float32 if upstream else torch.float64
        return self.from_unit(engine.draw(n, dtype=dtype).double())

    def validate(self, physical: Tensor) -> None:
        if physical.ndim != 2 or physical.shape[0] == 0 or physical.shape[1] != self.dim:
            raise ValueError(f"Expected a nonempty [n, {self.dim}] oracle batch")
        if not torch.isfinite(physical).all():
            raise ValueError("Oracle batch contains nonfinite coordinates")
        if ((physical < self.lower.to(physical)) | (physical > self.upper.to(physical))).any():
            raise ValueError("Oracle batch contains out-of-domain coordinates")


def _sphere(x: Tensor) -> Tensor:
    return x.square().sum(-1)


def _quadratic(x: Tensor) -> Tensor:
    scale = 10.0 ** torch.linspace(0, 4, x.shape[-1], dtype=x.dtype, device=x.device)
    return (scale * x.square()).sum(-1)


def _rastrigin(x: Tensor) -> Tensor:
    return (x.square() + 10 * (1 - (2 * math.pi * x).cos())).sum(-1)


def _rosenbrock(x: Tensor) -> Tensor:
    return (100 * (x[..., 1:] - x[..., :-1].square()).square() + (1 - x[..., :-1]).square()).sum(-1)


def _ackley(x: Tensor) -> Tensor:
    radial = x.square().mean(-1).sqrt()
    cosine = (2 * math.pi * x).cos().mean(-1)
    return -20 * torch.expm1(-0.2 * radial) - math.e * torch.expm1(cosine - 1)


def _levy(x: Tensor) -> Tensor:
    w = 1 + (x - 1) / 4
    first = (math.pi * w[..., 0]).sin().square()
    middle = (
        (w[..., :-1] - 1).square() * (1 + 10 * (math.pi * w[..., :-1] + 1).sin().square())
    ).sum(-1)
    last = (w[..., -1] - 1).square() * (1 + (2 * math.pi * w[..., -1]).sin().square())
    return first + middle + last


def _griewank(x: Tensor) -> Tensor:
    indices = torch.arange(1, x.shape[-1] + 1, dtype=x.dtype, device=x.device)
    return 1 + x.square().sum(-1) / 4000 - (x / indices.sqrt()).cos().prod(-1)


def _mixture(x: Tensor) -> Tensor:
    mode = torch.zeros_like(x[0])
    mode[0] = 1.5
    left = (-0.5 * (x + mode).square().sum(-1) / 0.6**2).exp()
    right = (-0.5 * (x - mode).square().sum(-1) / 0.3**2).exp()
    return torch.maximum(left, 0.95 * right)


FUNCTIONS = {
    "sphere": _sphere,
    "quadratic": _quadratic,
    "rastrigin": _rastrigin,
    "rosenbrock": _rosenbrock,
    "ackley": _ackley,
    "levy": _levy,
    "griewank": _griewank,
    "mixture": _mixture,
}
NATIVE_BOUNDS = {
    "sphere": (-5.0, 5.0),
    "quadratic": (-5.0, 5.0),
    "rastrigin": (-5.12, 5.12),
    "rosenbrock": (-5.0, 10.0),
    "ackley": (-5.0, 10.0),
    "levy": (-10.0, 10.0),
    "griewank": (-10.0, 10.0),
    "mixture": (-4.0, 4.0),
}
DIBO_BOUNDS = {
    "rastrigin": (-5.0, 5.0),
    "rosenbrock": (-5.0, 10.0),
    "ackley": (-5.0, 10.0),
    "levy": (-10.0, 10.0),
    "rover": (0.0, 1.0),
}


@dataclass
class Objective:
    box: Box
    evaluate: Callable[[Tensor], Tensor]
    minimize: bool
    optimum: float | None
    state_dict: Callable[[], dict] | None = None
    load_state_dict: Callable[[dict], None] | None = None


def make_objective(config: TaskConfig, seed: int) -> Objective:
    bounds = DIBO_BOUNDS if config.protocol == "dibo" else NATIVE_BOUNDS
    low, high = bounds[config.name]
    box = Box(
        torch.full((config.dim,), low, dtype=torch.float64),
        torch.full((config.dim,), high, dtype=torch.float64),
    )
    if config.name == "rover":
        from .upstream import rover_objective

        return rover_objective(box, config.upstream_checkout, seed)

    function = FUNCTIONS[config.name]
    optimize_at_one = config.name in {"rosenbrock", "levy"}
    base_optimum = torch.full((config.dim,), float(optimize_at_one), dtype=torch.float64)
    center = base_optimum
    if config.shift_seed is not None:
        shift_rng = torch.Generator().manual_seed(derived_seed(config.shift_seed, "task-shift"))
        center = center + 0.15 * (high - low) * (
            2 * torch.rand(config.dim, generator=shift_rng, dtype=torch.float64) - 1
        )
    rotation = None
    if config.rotate:
        rot_rng = torch.Generator().manual_seed(
            derived_seed(config.shift_seed or 0, "task-rotation")
        )
        matrix = torch.randn((config.dim, config.dim), generator=rot_rng, dtype=torch.float64)
        orthogonal, r = torch.linalg.qr(matrix)
        rotation = orthogonal * r.diag().sign()

    def evaluate(x: Tensor) -> Tensor:
        if config.shift_seed is None and rotation is None:
            return function(x)
        centered = x - center.to(x)
        if rotation is not None:
            centered = centered @ rotation.to(x)
        return function(centered + base_optimum.to(x))

    minimize = config.name != "mixture"
    return Objective(box, evaluate, minimize, 0.0 if minimize else 1.0)


@dataclass(frozen=True)
class Observations:
    raw: Tensor
    reward: Tensor


class BudgetOracle:
    """The sole caller of an objective. Invalid batches are rejected before charging."""

    def __init__(
        self, objective: Objective, limit: int, noise_std: float, noise_rng: torch.Generator
    ):
        self._objective = objective
        self._noise_std = noise_std
        self._noise_rng = noise_rng
        self.limit = limit
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    @property
    def signed_optimum(self) -> float | None:
        if self._objective.optimum is None or self._noise_std:
            return None
        return (-1 if self._objective.minimize else 1) * self._objective.optimum

    @torch.no_grad()
    def query(self, x: Tensor) -> Observations:
        x = x.detach().to(dtype=torch.float64, device="cpu")
        self._objective.box.validate(x)
        if len(x) > self.remaining:
            raise ValueError(f"Requested {len(x)} evaluations with only {self.remaining} remaining")
        self.used += len(x)
        raw = self._objective.evaluate(x)
        if raw.shape != (len(x),) or not torch.isfinite(raw).all():
            raise RuntimeError("Oracle returned invalid observations")
        if self._noise_std:
            raw = raw + self._noise_std * torch.randn(
                raw.shape, generator=self._noise_rng, dtype=raw.dtype
            )
        return Observations(raw, -raw if self._objective.minimize else raw)

    def state_dict(self) -> dict:
        state = {"used": self.used}
        if self._objective.state_dict is not None:
            state["objective"] = self._objective.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        self.used = state["used"]
        if not 0 <= self.used <= self.limit:
            raise ValueError("Invalid checkpoint oracle count")
        if self._objective.load_state_dict is not None:
            self._objective.load_state_dict(state["objective"])
