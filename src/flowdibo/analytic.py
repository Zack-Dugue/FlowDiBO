"""Known Gaussian, Gaussian-mixture and bounded-quadrature reference targets."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.distributions import MultivariateNormal
from torch.nn import functional as F

from .weights import normalized

CASES = ("gaussian_tilt", "quadratic_tilt", "mixture_reversal", "bounded_grid")


class Gaussian:
    def __init__(self, mean: Tensor, covariance: Tensor):
        self.mean = mean
        self.covariance = covariance
        self.chol = torch.linalg.cholesky(covariance)
        self.distribution = MultivariateNormal(mean, scale_tril=self.chol)

    def sample(self, count: int, rng: torch.Generator) -> Tensor:
        noise = torch.randn(
            (count, len(self.mean)), dtype=self.mean.dtype, device=self.mean.device, generator=rng
        )
        return self.mean + noise @ self.chol.T

    def log_prob(self, x: Tensor) -> Tensor:
        return self.distribution.log_prob(x)

    def linear_tilt(self, slope: Tensor) -> tuple[Gaussian, float]:
        shift = self.covariance @ slope
        return Gaussian(self.mean + shift, self.covariance), float(
            slope @ (self.mean + 0.5 * shift)
        )

    def quadratic_tilt(self, precision: Tensor, center: Tensor) -> tuple[Gaussian, float]:
        inverse = torch.cholesky_inverse(self.chol)
        tilted = inverse + precision
        covariance = torch.linalg.inv(tilted)
        mean = covariance @ (inverse @ self.mean + precision @ center)
        log_normalizer = 0.5 * (
            mean @ tilted @ mean
            - self.mean @ inverse @ self.mean
            - center @ precision @ center
            - torch.linalg.slogdet(self.covariance).logabsdet
            - torch.linalg.slogdet(tilted).logabsdet
        )
        return Gaussian(mean, covariance), float(log_normalizer)


class GaussianMixture:
    def __init__(self, components: tuple[Gaussian, ...], log_weights: Tensor):
        self.components = components
        self.log_weights = normalized(log_weights)
        self.means = torch.stack([c.mean for c in components])
        self.chols = torch.stack([c.chol for c in components])
        weights = self.log_weights.exp()
        self.mean = weights @ self.means
        centered = self.means - self.mean
        second = (
            torch.stack([c.covariance for c in components])
            + centered[:, :, None] * centered[:, None, :]
        )
        self.covariance = (weights[:, None, None] * second).sum(0)

    def sample(self, count: int, rng: torch.Generator) -> Tensor:
        indices = torch.multinomial(self.log_weights.exp(), count, replacement=True, generator=rng)
        noise = torch.randn(
            (count, len(self.mean), 1),
            dtype=self.mean.dtype,
            device=self.mean.device,
            generator=rng,
        )
        return self.means[indices] + torch.bmm(self.chols[indices], noise).squeeze(-1)

    def log_prob(self, x: Tensor) -> Tensor:
        terms = torch.stack([c.log_prob(x) for c in self.components], dim=-1)
        return torch.logsumexp(terms + self.log_weights, dim=-1)

    def linear_tilt(self, slope: Tensor) -> tuple[GaussianMixture, float]:
        distributions, normalizers = zip(*(c.linear_tilt(slope) for c in self.components))
        logits = self.log_weights + self.log_weights.new_tensor(normalizers)
        return GaussianMixture(distributions, logits), float(torch.logsumexp(logits, 0))

    def positive_mass(self) -> float:
        proportions = torch.special.ndtr(self.means[:, 0] / self.chols[:, 0, 0])
        return float(self.log_weights.exp() @ proportions)


class UniformBox:
    def __init__(self, device: torch.device):
        self.device = device

    def log_prob(self, z: Tensor) -> Tensor:
        return (F.logsigmoid(z) + F.logsigmoid(-z)).sum(-1)

    def sample(self, count: int, rng: torch.Generator) -> Tensor:
        points = torch.rand((count, 2), device=self.device, dtype=torch.float64, generator=rng)
        return torch.logit(points.clamp_min(torch.finfo(points.dtype).eps))


class Quadrature:
    def __init__(self, energy: Callable[[Tensor], Tensor], device: torch.device, cells: int = 160):
        line = (torch.arange(cells, device=device, dtype=torch.float64) + 0.5) / cells
        self.points = torch.cartesian_prod(line, line)
        logits = energy(self.points)
        self.log_normalizer = float(torch.logsumexp(logits, 0) - math.log(len(logits)))
        self.weights = normalized(logits).exp()
        self.mean = self.weights @ self.points
        centered = self.points - self.mean
        self.covariance = centered.T @ (self.weights[:, None] * centered)

    def sample(self, count: int, rng: torch.Generator) -> Tensor:
        index = torch.multinomial(self.weights, count, generator=rng, replacement=True)
        return torch.logit(self.points[index])


@dataclass(frozen=True)
class AnalyticTarget:
    prior: Gaussian | GaussianMixture | UniformBox
    energy: Callable[[Tensor], Tensor]
    exact: Gaussian | GaussianMixture | Quadrature
    log_normalizer: float

    def density(self, x: Tensor) -> Tensor:
        return self.prior.log_prob(x) + self.energy(x)


def make_case(
    case: str, device: torch.device, drift: float
) -> tuple[AnalyticTarget, AnalyticTarget]:
    def tensor(values):
        return torch.tensor(values, device=device, dtype=torch.float64)

    covariance = tensor([[1.0, 0.35], [0.35, 0.8]])
    prior = Gaussian(tensor([0.3, -0.2]), covariance)

    def linear(base, slope):
        exact, log_z = base.linear_tilt(slope)
        return AnalyticTarget(base, lambda x: x @ slope, exact, log_z)

    if case == "gaussian_tilt":
        return linear(prior, tensor([0.15, 0.05])), linear(prior, drift * tensor([0.65, -0.4]))
    if case == "quadratic_tilt":

        def quadratic(base, precision, center):
            exact, log_z = base.quadratic_tilt(precision, center)

            def energy(x):
                difference = x - center
                return -0.5 * ((difference @ precision) * difference).sum(-1)

            return AnalyticTarget(base, energy, exact, log_z)

        changed_prior = Gaussian(tensor([-0.3, 0.45]), tensor([[0.8, -0.22], [-0.22, 1.1]]))
        return (
            quadratic(prior, tensor([[0.7, 0.15], [0.15, 0.5]]), tensor([0.0, -0.1])),
            quadratic(
                changed_prior, drift * tensor([[1.3, -0.3], [-0.3, 0.7]]), tensor([1.0, 0.8])
            ),
        )
    if case == "mixture_reversal":
        components = (
            Gaussian(tensor([-2.5, 0.15]), tensor([[0.40, 0.12], [0.12, 0.60]])),
            Gaussian(tensor([2.5, -0.15]), tensor([[0.32, -0.11], [-0.11, 0.55]])),
        )
        mixture = GaussianMixture(components, tensor([0.5, 0.5]).log())
        return linear(mixture, tensor([-0.75, 0.1])), linear(mixture, drift * tensor([0.75, -0.1]))
    if case != "bounded_grid":
        raise ValueError(f"Unknown analytic case {case}")
    broad = UniformBox(device)
    centers = tensor([[0.26, 0.67], [0.78, 0.29]])

    def bounded(mass: list[float]) -> AnalyticTarget:
        log_mass = tensor(mass).log()

        def physical_energy(u):
            return torch.logsumexp(
                log_mass - (u[:, None, :] - centers).square().sum(-1) / (2 * 0.09**2), dim=-1
            )

        exact = Quadrature(physical_energy, device)
        return AnalyticTarget(
            broad, lambda z: physical_energy(z.sigmoid()), exact, exact.log_normalizer
        )

    imbalance = min(20.0, drift * 2.0)
    return bounded([1.0, math.exp(-imbalance)]), bounded([math.exp(-imbalance), 1.0])
