"""Fixed-step neural ODE solvers and explicit forward evaluation accounting."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

Field = Callable[[Tensor, Tensor], Tensor]


@dataclass
class ODEWork:
    nfe: int = 0
    sample_evaluations: int = 0

    def add(self, other: ODEWork) -> None:
        self.nfe += other.nfe
        self.sample_evaluations += other.sample_evaluations


@torch.no_grad()
def integrate(
    field: Field,
    initial: Tensor,
    *,
    steps: int,
    solver: str,
    start: float = 0.0,
    end: float = 1.0,
    chunk: int | None = None,
) -> tuple[Tensor, ODEWork]:
    if steps < 1 or solver not in {"euler", "heun", "rk4"} or chunk is not None and chunk < 1:
        raise ValueError("Invalid ODE solver, step count, or chunk size")
    count = {"euler": 1, "heun": 2, "rk4": 4}[solver]
    result = []
    work = ODEWork()
    h = (end - start) / steps

    for x in initial.split(chunk or len(initial)):
        for i in range(steps):
            t = x.new_full((len(x), 1), start + i * h)
            k1 = field(x, t)
            if solver == "euler":
                x = x + h * k1
            elif solver == "heun":
                k2 = field(x + h * k1, t + h)
                x = x + 0.5 * h * (k1 + k2)
            else:
                k2 = field(x + 0.5 * h * k1, t + 0.5 * h)
                k3 = field(x + 0.5 * h * k2, t + 0.5 * h)
                k4 = field(x + h * k3, t + h)
                x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        result.append(x)
        work.add(ODEWork(steps * count, steps * count * len(x)))

    samples = torch.cat(result)
    if not torch.isfinite(samples).all():
        raise FloatingPointError(
            "ODE produced nonfinite samples. Inspect flow loss or increase flow.steps."
        )
    return samples, work
