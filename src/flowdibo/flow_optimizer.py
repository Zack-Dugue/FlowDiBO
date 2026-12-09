"""Shared model fitting and proposal generation for flow and importance samplers."""

from __future__ import annotations

import math
from dataclasses import asdict, replace

import torch
from torch import Tensor

from .config import CORRECTED_METHODS, FIXED_PRIOR_METHODS
from .data import Archive, RewardScale
from .models import Ensemble, Velocity, frozen
from .ode import ODEWork, integrate
from .optimizer import Optimizer, Proposal
from .particles import Particles
from .runtime import StageTimer
from .selection import refine, select
from .smc import anneal
from .targets import Prior, Target, fit_prior, target_delta
from .training import fit_ensemble, fit_velocity
from .weights import effective_size


class FlowOptimizer(Optimizer):
    def __init__(self, config, box, streams):
        super().__init__(config, box, streams)
        self.target: Target | None = None
        self.scale: RewardScale | None = None
        self.posterior: Velocity | None = None
        self.inference: Particles | None = None
        self.training: Particles | None = None

    def _fit_target(self, archive: Archive, timer: StageTimer) -> tuple[Target, dict]:
        config, old = self.config, self.target
        with timer.measure("training_view"):
            if self.scale is None:
                self.scale = RewardScale.from_initial(archive.reward[: config.budget.initial])
            indices = archive.training_indices(config.archive, self.streams.get("buffer", cpu=True))
            latent, clipped = self.box.encode(archive.x[indices])
            x, reward = (
                latent.to(self.device, torch.float32),
                self.scale.encode(archive.reward[indices]).to(self.device, torch.float32),
            )
        settings = config.surrogate
        updates = settings.updates_initial if old is None else settings.updates_per_round
        with timer.measure("surrogate_fit"):
            model, metrics = fit_ensemble(
                x,
                reward,
                settings,
                self.streams,
                updates,
                old.model if old is not None and settings.warm_start else None,
            )

        with timer.measure("prior_fit"):
            if old is not None and config.prior.update == "fixed":
                prior = old.prior
                metrics["prior_updates"] = 0
            elif config.method == "surrogate_multistart":
                prior = frozen(Prior(self.box.dim, self._uniform_config()).to(self.device))
                metrics["prior_updates"] = 0
            else:
                prior, info = fit_prior(
                    x,
                    reward,
                    config,
                    self.streams,
                    old.prior if old is not None and config.prior.warm_start else None,
                )
                metrics.update(info)
        acquisition = config.acquisition
        member = 0
        if acquisition.name == "thompson":
            member = int(
                torch.randint(
                    settings.members, (), generator=self.streams.get("thompson", cpu=True)
                )
            )
        version = 1 if old is None else old.version + 1
        metrics.update(
            {"buffer_count": len(x), "encoded_clips": clipped, "target_version": version}
        )
        return Target(
            prior, model, acquisition.name, acquisition.gamma, acquisition.beta, member, version
        ), metrics

    def _uniform_config(self):
        return replace(
            self.config, prior=replace(self.config.prior, family="uniform", update="fixed")
        )

    def _prior_pool(
        self,
        target: Target,
        count: int,
        label: str,
        work: ODEWork,
        timer: StageTimer,
        *,
        tilt: bool = True,
    ) -> Particles:
        with timer.measure("prior_proposals"):
            points, sample_work = target.prior.sample(count, self.streams.get(f"{label}-prior"))
            work.add(sample_work)
        if not tilt:
            return Particles.create(points, target.version)
        with timer.measure("importance_weights"), torch.no_grad():
            logits = target.beta * target.acquisition(points).double()
            return Particles.create(points, target.version, logits)

    def _solve(self, model: Velocity, source: Tensor, work: ODEWork, timer: StageTimer) -> Tensor:
        flow = self.config.flow
        with timer.measure("flow_integration"):
            samples, ode_work = integrate(
                model,
                source,
                steps=flow.steps,
                solver=flow.integrator,
                chunk=flow.sample_chunk,
            )
            work.add(ode_work)
        return samples

    def _direct_flow(
        self,
        target: Target,
        count: int,
        work: ODEWork,
        timer: StageTimer,
        metrics: dict,
    ) -> Tensor:
        config = self.config
        pool = self._prior_pool(
            target, config.particles.prior_proposal_count, "direct", work, timer
        )
        with timer.measure("particle_diagnostics"):
            metrics["proposal_pool"] = pool.metrics()
        updates = (
            config.flow.updates_initial if self.target is None else config.flow.updates_per_round
        )
        with timer.measure("posterior_fit"):
            self.posterior, loss = fit_velocity(
                self.box.dim,
                config.flow,
                self.streams,
                "posterior",
                pool.positions,
                pool.log_weights,
                updates,
                previous=self.posterior if config.method == "fm_warm" else None,
            )
        metrics.update({"posterior_updates": updates, "posterior_loss": loss})
        x0 = torch.randn(
            (count, self.box.dim), device=self.device, generator=self.streams.get("posterior-noise")
        )
        return self._solve(self.posterior, x0, work, timer)

    def _sequential(
        self, target: Target, work: ODEWork, timer: StageTimer, metrics: dict
    ) -> Particles:
        settings, method, old = self.config.particles, self.config.method, self.target
        if self.inference is None:
            pool = self._prior_pool(
                target, settings.prior_proposal_count, "sequential-init", work, timer
            )
            with timer.measure("particle_diagnostics"):
                metrics["proposal_pool"] = pool.metrics()
            with timer.measure("resampling"):
                bank = pool.resample(settings.count, self.streams.get("sequential-resample"))
            if method == "seq_fm":
                train_pool = self._prior_pool(
                    target,
                    settings.prior_proposal_count,
                    "sequential-train-init",
                    work,
                    timer,
                )
                with timer.measure("resampling"):
                    self.training = train_pool.resample(
                        settings.count, self.streams.get("seq-train-resample")
                    )
            return bank

        with timer.measure("importance_weights"), torch.no_grad():
            delta = target_delta(old, target, self.inference.positions)
            reweighted = self.inference.reweight(delta)
            metrics["incremental_ess"] = float(effective_size(reweighted.log_weights))
            metrics["log_target_delta_mean"] = float(delta.mean())
            metrics["log_target_delta_std"] = float(delta.std(unbiased=False))

        if method in {"seq_resample", "seq_resample_jitter"}:
            with timer.measure("resampling"):
                bank = reweighted.resample(settings.count, self.streams.get("sequential-resample"))
                if method == "seq_resample_jitter":
                    noise = torch.randn(
                        bank.positions.shape,
                        device=self.device,
                        generator=self.streams.get("jitter"),
                    )
                    bank = replace(bank, positions=bank.positions + settings.jitter_std * noise)
            return replace(bank, version=target.version)

        with timer.measure("importance_weights"), torch.no_grad():
            training_delta = target_delta(old, target, self.training.positions)
            weighted_endpoints = self.training.reweight(training_delta)
            metrics["train_endpoint_ess"] = float(effective_size(weighted_endpoints.log_weights))
        with timer.measure("posterior_fit"):
            updates = self.config.flow.updates_per_round
            velocity, loss = fit_velocity(
                self.box.dim,
                self.config.flow,
                self.streams,
                "sequential-map",
                weighted_endpoints.positions,
                weighted_endpoints.log_weights,
                updates,
                source=self.training.positions,
                source_log_weights=self.training.log_weights,
            )
            metrics.update({"posterior_updates": updates, "posterior_loss": loss})
        self.training = replace(
            self.training,
            positions=self._solve(velocity, self.training.positions, work, timer),
            version=target.version,
        )
        positions = self._solve(velocity, self.inference.positions, work, timer)
        return replace(self.inference, positions=positions, version=target.version)

    def _corrected(
        self, target: Target, work: ODEWork, timer: StageTimer, metrics: dict
    ) -> Particles:
        settings, old = self.config.particles, self.target
        if self.inference is None:
            old = replace(target, beta=0.0, version=0)
            bank = self._prior_pool(old, settings.count, "smc-init", work, timer, tilt=False)
            if self.config.method == "seq_transport_smc":
                self.training = self._prior_pool(
                    old, settings.count, "smc-train-init", work, timer, tilt=False
                )
        else:
            bank = self.inference
        with timer.measure("target_drift"), torch.no_grad():
            change = target_delta(old, target, bank.positions)
            metrics["log_target_delta_mean"] = float(change.mean())
            metrics["log_target_delta_std"] = float(change.std(unbiased=False))
            if old.prior is not target.prior:
                prior_change = target.prior.log_prob(bank.positions) - old.prior.log_prob(
                    bank.positions
                )
                metrics["log_prior_delta_mean"] = float(prior_change.mean())
                metrics["log_prior_delta_std"] = float(prior_change.std(unbiased=False))

        result = anneal(
            bank,
            old.log_density,
            target.log_density,
            target.version,
            self.config,
            self.streams,
            timer,
            training=self.training,
            delta=lambda x: target_delta(old, target, x),
        )
        metrics.update(result.metrics)
        self.training = result.training
        if result.converged:
            metrics["fallback_count"] = 0
            return result.inference

        def restart(label: str) -> Particles:
            fresh = self._prior_pool(target, settings.prior_proposal_count, label, work, timer)
            with timer.measure("resampling"):
                return fresh.resample(settings.count, self.streams.get(f"{label}-resample"))

        metrics["fallback_count"] = 2 if self.training is not None else 1
        if self.training is not None:
            self.training = restart("smc-train-fallback")
        return restart("smc-fallback")

    def ask(self, archive: Archive, count: int, timer: StageTimer) -> Proposal:
        config = self.config
        target, metrics = self._fit_target(archive, timer)
        method, choices = config.method, config.selection
        count_explore = min(
            choices.proposal_count - 1, round(choices.proposal_count * choices.exploration_fraction)
        )
        count_model = choices.proposal_count - count_explore
        work = ODEWork()
        particle = None
        if method == "surrogate_multistart":
            with timer.measure("broad_proposals"):
                z, _ = target.prior.sample(count_model, self.streams.get("multistart"))
        elif method == "prior_only":
            z = self._prior_pool(
                target, count_model, "prior-only", work, timer, tilt=False
            ).positions
        elif method == "prior_is":
            particle = self._prior_pool(
                target, config.particles.prior_proposal_count, "prior-is", work, timer
            )
            with timer.measure("resampling"):
                z = particle.draw(count_model, self.streams.get("candidate-draw"))
        elif method in {"fm_fresh", "fm_warm"}:
            z = self._direct_flow(target, count_model, work, timer, metrics)
        else:
            if method in FIXED_PRIOR_METHODS:
                particle = self._sequential(target, work, timer, metrics)
            elif method in CORRECTED_METHODS:
                particle = self._corrected(target, work, timer, metrics)
            else:
                raise ValueError(f"Unhandled model-based method {method}")
            self.inference = particle
            with timer.measure("resampling"):
                z = particle.draw(count_model, self.streams.get("candidate-draw"))

        if count_explore:
            with timer.measure("broad_proposals"):
                unit = torch.rand(
                    (count_explore, self.box.dim),
                    generator=self.streams.get("exploration"),
                    device=self.device,
                    dtype=torch.float64,
                )
                broad = torch.logit(unit.clamp_min(torch.finfo(unit.dtype).eps)).to(z)
                z = torch.cat((z, broad))
        with timer.measure("local_search"):
            z = refine(z, target, choices)
        with timer.measure("selection"):
            x, queried_z, selection = select(
                z, count, self.box, target, choices, self.streams.get("selector")
            )
        with timer.measure("prequery_diagnostics"), torch.no_grad():
            mean, std, acq = target.predict(queried_z)
            predictions = torch.stack(
                (self.scale.decode(mean), self.scale.std * std, self.scale.decode(acq)), dim=-1
            )
            history = self.box.to_unit(archive.x).to(device=x.device, dtype=torch.float32)
            unit_queries = self.box.to_unit(x).float()
            distances = torch.cdist(unit_queries, history).amin(dim=-1) / math.sqrt(self.box.dim)
            metrics["mean_nearest_archive_distance"] = float(distances.mean())
            metrics["max_nearest_archive_distance"] = float(distances.max())
        if particle is not None:
            with timer.measure("particle_diagnostics"):
                metrics["particles"] = particle.metrics()
        metrics.update(selection)
        metrics.update(
            {
                "ode_batch_nfe": work.nfe,
                "ode_sample_evaluations": work.sample_evaluations,
                "exploration_proposals": count_explore,
                "local_steps": choices.local_steps,
            }
        )
        self.target = target
        saved_particles = None
        if config.logging.save_particles and particle is not None:
            saved_particles = {
                key: value.cpu() if isinstance(value, Tensor) else value
                for key, value in particle.state_dict().items()
            }
        return Proposal(x.cpu(), predictions.cpu(), metrics, saved_particles)

    def state_dict(self) -> dict:
        state = {
            "scale": None if self.scale is None else asdict(self.scale),
            "posterior": None if self.posterior is None else self.posterior.state_dict(),
            "inference": None if self.inference is None else self.inference.state_dict(),
            "training": None if self.training is None else self.training.state_dict(),
        }
        if self.target is not None:
            state["target"] = {
                "model": self.target.model.state_dict(),
                "prior": self.target.prior.state_dict(),
                "version": self.target.version,
                "thompson_member": self.target.thompson_member,
            }
        return state

    def load_state_dict(self, state: dict) -> None:
        config, dim = self.config, self.box.dim
        self.scale = RewardScale(**state["scale"]) if state["scale"] is not None else None
        self.posterior = None
        self.inference = None
        self.training = None
        self.target = None
        if state["posterior"] is not None:
            model = Velocity(dim, config.flow).to(self.device)
            model.load_state_dict(state["posterior"])
            self.posterior = frozen(model)
        for key in ("inference", "training"):
            if state[key] is not None:
                setattr(self, key, Particles.from_state(state[key], self.device))
        target = state.get("target")
        if target is not None:
            prior_config = (
                self._uniform_config() if config.method == "surrogate_multistart" else config
            )
            prior = Prior(dim, prior_config).to(self.device)
            prior.load_state_dict(target["prior"])
            model = Ensemble(dim, config.surrogate).to(self.device)
            model.load_state_dict(target["model"])
            acq = config.acquisition
            self.target = Target(
                frozen(prior),
                frozen(model),
                acq.name,
                acq.gamma,
                acq.beta,
                target["thompson_member"],
                target["version"],
            )
