"""Black-box controls with the same archive and oracle budget."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from .data import Archive
from .optimizer import Optimizer, Proposal, design_seed
from .runtime import StageTimer


class UniformSearch(Optimizer):
    def ask(self, archive: Archive, count: int, timer: StageTimer) -> Proposal:
        with timer.measure("broad_proposals"):
            if self.config.method == "sobol":
                x = self.box.sobol(
                    count,
                    design_seed(self.config),
                    offset=len(archive),
                    upstream=self.config.task.protocol == "dibo",
                )
            else:
                unit = torch.rand(
                    (count, self.box.dim),
                    generator=self.streams.get("uniform", cpu=True),
                    dtype=torch.float64,
                )
                x = self.box.from_unit(unit)
        return Proposal(x, metrics={"proposal_count": count})


class CEM(Optimizer):
    """Diagonal CEM in the same sigmoid-bounded coordinates as the neural methods."""

    def __init__(self, config, box, streams):
        super().__init__(config, box, streams)
        self.mean = self.std = self.last = None

    def _elites(self, z: Tensor, reward: Tensor) -> tuple[Tensor, Tensor]:
        count = max(1, math.ceil(len(z) * self.config.classical.elite_fraction))
        best = z[reward.argsort(descending=True, stable=True)[:count]]
        return best.mean(0), best.std(0, unbiased=False).clamp_min(
            self.config.classical.cem_min_std
        )

    def ask(self, archive: Archive, count: int, timer: StageTimer) -> Proposal:
        with timer.measure("cem_proposals"):
            if self.mean is None:
                z, _ = self.box.encode(archive.x)
                self.mean, self.std = self._elites(
                    z.to(self.device), archive.reward.to(self.device)
                )
                self.std = self.std.clamp_min(0.5)
            noise = torch.randn(
                (count, self.box.dim),
                dtype=self.mean.dtype,
                device=self.device,
                generator=self.streams.get("cem"),
            )
            self.last = self.mean + self.std * noise
            x = self.box.decode(self.last).cpu()
        return Proposal(
            x, metrics={"proposal_count": count, "cem_mean_std": float(self.std.mean())}
        )

    def tell(self, x: Tensor, reward: Tensor) -> None:
        mean, std = self._elites(self.last, reward.to(self.device))
        gain = self.config.classical.cem_smoothing
        self.mean = torch.lerp(self.mean, mean, gain)
        self.std = torch.lerp(self.std, std, gain)

    def state_dict(self) -> dict:
        return {name: getattr(self, name) for name in ("mean", "std", "last")}

    def load_state_dict(self, state: dict) -> None:
        for name, value in state.items():
            setattr(self, name, None if value is None else value.to(self.device))


class CMAES(Optimizer):
    """Rank-mu CMA-ES with positive recombination and cumulative step-size control."""

    def __init__(self, config, box, streams):
        super().__init__(config, box, streams)
        self.mean = self.cov = self.path_sigma = self.path_cov = self.steps = self.inv_sqrt = None
        self.sigma = config.classical.cma_sigma
        self.generation = 0
        dim, pop = box.dim, config.budget.batch
        self.mu = pop // 2
        rank = torch.arange(1, self.mu + 1, dtype=torch.float64, device=self.device)
        log_rank = math.log((pop + 1) / 2) - rank.log()
        self.weights = log_rank / log_rank.sum()
        mass = float(self.weights.square().sum().reciprocal())
        self.c_sigma = (mass + 2) / (dim + mass + 5)
        self.damping = 1 + 2 * max(0.0, math.sqrt((mass - 1) / (dim + 1)) - 1) + self.c_sigma
        self.c_cov = (4 + mass / dim) / (dim + 4 + 2 * mass / dim)
        self.c1 = 2 / ((dim + 1.3) ** 2 + mass)
        self.c_mu = min(1 - self.c1, 2 * (mass - 2 + 1 / mass) / ((dim + 2) ** 2 + mass))
        self.mass = mass
        self.chi = math.sqrt(dim) * (1 - 1 / (4 * dim) + 1 / (21 * dim**2))

    def ask(self, archive: Archive, count: int, timer: StageTimer) -> Proposal:
        with timer.measure("cma_proposals"):
            if self.mean is None:
                z, _ = self.box.encode(archive.x[archive.reward.argmax()].unsqueeze(0))
                self.mean = z[0].to(self.device)
                self.cov = torch.eye(self.box.dim, dtype=z.dtype, device=self.device)
                self.path_sigma = torch.zeros_like(self.mean)
                self.path_cov = torch.zeros_like(self.mean)
            values, vectors = torch.linalg.eigh(self.cov)
            scales = values.clamp_min(1e-14).sqrt()
            self.inv_sqrt = (vectors * scales.reciprocal()) @ vectors.T
            normal = torch.randn(
                (count, self.box.dim),
                dtype=self.mean.dtype,
                device=self.device,
                generator=self.streams.get("cma"),
            )
            self.steps = (normal * scales) @ vectors.T
            z = self.mean + self.sigma * self.steps
            x = self.box.decode(z).cpu()
        return Proposal(
            x,
            metrics={
                "proposal_count": count,
                "cma_sigma": self.sigma,
                "cma_generation": self.generation,
            },
        )

    def tell(self, x: Tensor, reward: Tensor) -> None:
        if len(x) < self.config.budget.batch:
            return
        ranked = reward.argsort(descending=True, stable=True).to(self.device)
        selected = self.steps[ranked[: self.mu]]
        weighted = (self.weights[:, None] * selected).sum(0)
        self.mean = self.mean + self.sigma * weighted
        self.path_sigma = (1 - self.c_sigma) * self.path_sigma + math.sqrt(
            self.c_sigma * (2 - self.c_sigma) * self.mass
        ) * (self.inv_sqrt @ weighted)
        path_norm = float(torch.linalg.vector_norm(self.path_sigma))
        corrected = path_norm / math.sqrt(1 - (1 - self.c_sigma) ** (2 * (self.generation + 1)))
        indicator = corrected < (1.4 + 2 / (self.box.dim + 1)) * self.chi
        self.path_cov = (1 - self.c_cov) * self.path_cov + float(indicator) * math.sqrt(
            self.c_cov * (2 - self.c_cov) * self.mass
        ) * weighted
        loss_of_path = (1 - float(indicator)) * self.c_cov * (2 - self.c_cov)
        rank_mu = (selected.T * self.weights) @ selected
        self.cov = (
            (1 - self.c1 - self.c_mu + self.c1 * loss_of_path) * self.cov
            + self.c1 * torch.outer(self.path_cov, self.path_cov)
            + self.c_mu * rank_mu
        )
        self.cov = 0.5 * (self.cov + self.cov.T)
        self.sigma *= math.exp(self.c_sigma / self.damping * (path_norm / self.chi - 1))
        self.generation += 1

    def state_dict(self) -> dict:
        return {
            name: getattr(self, name)
            for name in (
                "mean",
                "cov",
                "path_sigma",
                "path_cov",
                "steps",
                "inv_sqrt",
                "sigma",
                "generation",
            )
        }

    def load_state_dict(self, state: dict) -> None:
        for name, value in state.items():
            setattr(self, name, value.to(self.device) if isinstance(value, Tensor) else value)


class TuRBO(Optimizer):
    """Single trust region with Thompson sampling using BoTorch's exact GP."""

    def __init__(self, config, box, streams):
        super().__init__(config, box, streams)
        self.length = 0.8
        self.region_start = 0
        self.successes = self.failures = self.restarts = 0
        self.best: float | None = None
        self.failure_limit = math.ceil(max(4 / config.budget.batch, box.dim / config.budget.batch))

    def ask(self, archive: Archive, count: int, timer: StageTimer) -> Proposal:
        try:
            from botorch.fit import fit_gpytorch_mll
            from botorch.generation import MaxPosteriorSampling
            from botorch.models import SingleTaskGP
            from gpytorch.constraints import Interval
            from gpytorch.kernels import MaternKernel, ScaleKernel
            from gpytorch.likelihoods import GaussianLikelihood
            from gpytorch.mlls import ExactMarginalLogLikelihood
        except ImportError as exc:
            raise RuntimeError("TuRBO requires the 'bo' extra. Install flowdibo[bo].") from exc

        if self.length < 0.5**7:
            self.length, self.successes, self.failures = 0.8, 0, 0
            self.region_start, self.best = len(archive), None
            self.restarts += 1
        rng = self.streams.get("turbo-seed", cpu=True)
        seed = int(torch.randint(2**31, (), generator=rng))
        if len(archive) - self.region_start < 2:
            with timer.measure("turbo_restart"):
                x = self.box.sobol(count, seed)
            return Proposal(x, metrics={"proposal_count": count, "turbo_restarts": self.restarts})

        devices = [] if self.device.type == "cpu" else [self.device.index]
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.manual_seed(seed)
            with timer.measure("turbo_gp_fit"):
                x = self.box.to_unit(archive.x[self.region_start :]).to(self.device)
                y = archive.reward[self.region_start :].to(self.device)
                self.best = float(y.max())
                standardized = (y - y.mean()) / y.std(unbiased=False).clamp_min(1e-8)
                cov = ScaleKernel(
                    MaternKernel(
                        nu=2.5,
                        ard_num_dims=self.box.dim,
                        lengthscale_constraint=Interval(0.005, 4.0),
                    )
                )
                likelihood = GaussianLikelihood(noise_constraint=Interval(1e-8, 1e-3))
                gp = SingleTaskGP(
                    x,
                    standardized[:, None],
                    covar_module=cov,
                    likelihood=likelihood,
                    outcome_transform=None,
                ).to(x)
                fit_gpytorch_mll(
                    ExactMarginalLogLikelihood(gp.likelihood, gp),
                    optimizer_kwargs={"options": {"maxiter": 50}},
                )

            with timer.measure("turbo_thompson"), torch.no_grad():
                center = x[y.argmax()]
                lengthscales = gp.covar_module.base_kernel.lengthscale.flatten()
                radii = 0.5 * self.length * (lengthscales.log() - lengthscales.log().mean()).exp()
                low, high = (center - radii).clamp(0, 1), (center + radii).clamp(0, 1)
                n = self.config.classical.turbo_candidates
                unit = (
                    torch.quasirandom.SobolEngine(self.box.dim, scramble=True, seed=seed)
                    .draw(n)
                    .to(x)
                )
                perturb = low + unit * (high - low)
                mask = torch.rand_like(perturb) < min(20 / self.box.dim, 1.0)
                empty = (~mask.any(-1)).nonzero().flatten()
                mask[empty, torch.randint(self.box.dim, (len(empty),), device=x.device)] = True
                candidates = torch.where(mask, perturb, center)
                queries = MaxPosteriorSampling(model=gp, replacement=False)(
                    candidates, num_samples=count
                )
                x = self.box.from_unit(queries).cpu()
        return Proposal(
            x,
            metrics={
                "proposal_count": n,
                "turbo_length": self.length,
                "turbo_restarts": self.restarts,
            },
        )

    def tell(self, x: Tensor, reward: Tensor) -> None:
        current = float(reward.max())
        improved = self.best is None or current > self.best + 1e-3 * abs(self.best)
        self.best = current if self.best is None else max(self.best, current)
        self.successes = self.successes + 1 if improved else 0
        self.failures = 0 if improved else self.failures + 1
        if self.successes >= 10:
            self.length, self.successes = min(2 * self.length, 1.6), 0
        if self.failures >= self.failure_limit:
            self.length, self.failures = self.length / 2, 0

    def state_dict(self) -> dict:
        return {
            name: getattr(self, name)
            for name in ("length", "region_start", "successes", "failures", "restarts", "best")
        }

    def load_state_dict(self, state: dict) -> None:
        for name, value in state.items():
            setattr(self, name, value)
