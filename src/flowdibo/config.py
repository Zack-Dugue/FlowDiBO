"""Strict, typed configuration for the shared optimizer runner."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, get_args, get_origin, get_type_hints

import yaml

P0_METHODS = (
    "random",
    "sobol",
    "prior_only",
    "prior_is",
    "fm_fresh",
    "fm_warm",
    "seq_resample",
    "seq_fm",
)
METHODS = P0_METHODS + (
    "seq_resample_jitter",
    "seq_smc",
    "seq_transport_smc",
    "surrogate_multistart",
    "cem",
    "cmaes",
    "turbo",
)
TASKS = (
    "sphere",
    "quadratic",
    "rosenbrock",
    "rastrigin",
    "ackley",
    "levy",
    "griewank",
    "mixture",
    "rover",
)
PAPER_TASKS = {"ackley", "rastrigin", "levy", "rosenbrock", "rover"}
CORRECTED_METHODS = {"seq_smc", "seq_transport_smc"}
FIXED_PRIOR_METHODS = {"seq_fm", "seq_resample", "seq_resample_jitter"}


@dataclass
class TaskConfig:
    name: str = "rastrigin"
    dim: int = 2
    shift_seed: int | None = None
    rotate: bool = False
    noise_std: float = 0.0
    protocol: str = "native"
    upstream_checkout: str | None = None


@dataclass
class BudgetConfig:
    initial: int = 32
    additional: int = 12
    batch: int = 4

    @property
    def total(self) -> int:
        return self.initial + self.additional


@dataclass
class ArchiveConfig:
    buffer_size: int = 512
    policy: str = "elite_replay"
    elite_fraction: float = 0.5


@dataclass
class SurrogateConfig:
    members: int = 5
    width: int = 256
    layers: int = 3
    lr: float = 0.001
    updates_initial: int = 150
    updates_per_round: int = 75
    batch_size: int = 256
    bootstrap: bool = True
    reward_weight_alpha: float = 0.0
    holdout_fraction: float = 0.1
    warm_start: bool = True


@dataclass
class AcquisitionConfig:
    name: str = "ucb"
    gamma: float = 1.0
    beta: float = 1.0


@dataclass
class PriorConfig:
    family: str = "cfm"
    update: str = "fixed"
    warm_start: bool = False
    reward_weight_alpha: float = 0.0
    training_updates: int = 150
    endpoint_noise_std: float = 0.01
    broad_mixture: float = 0.1
    coupling_layers: int = 6


@dataclass
class FlowConfig:
    width: int = 256
    layers: int = 4
    time_frequencies: int = 32
    lr: float = 0.0003
    batch_size: int = 256
    updates_initial: int = 150
    updates_per_round: int = 75
    coupling: str = "independent"
    integrator: str = "heun"
    steps: int = 8
    sample_chunk: int = 4096
    layer_norm: bool = False


@dataclass
class ParticleConfig:
    count: int = 2048
    prior_proposal_count: int = 8192
    adaptive_tempering: bool = True
    fixed_bridges: int = 1
    conditional_ess_fraction: float = 0.8
    resample_ess_fraction: float = 0.5
    max_bridges: int = 24
    mh_steps: int = 2
    mh_step_size: float = 0.5
    transport_layers: int = 4
    transport_updates: int = 24
    transport_lr: float = 0.001
    jitter_std: float = 0.02


@dataclass
class SelectionConfig:
    proposal_count: int = 256
    name: str = "top_ucb"
    local_steps: int = 0
    local_lr: float = 0.025
    local_target: str = "acquisition"
    min_distance: float = 0.03
    exploration_fraction: float = 0.0


@dataclass
class ClassicalConfig:
    elite_fraction: float = 0.25
    cem_smoothing: float = 0.4
    cem_min_std: float = 0.05
    cma_sigma: float = 1.0
    turbo_candidates: int = 2048


@dataclass
class LoggingConfig:
    wandb: bool = False
    wandb_project: str = "flowdibo"
    save_particles: bool = False
    keep_round_checkpoints: bool = False


@dataclass
class Config:
    seed: int = 0
    method: str = "seq_fm"
    device: str = "cpu"
    threads: int = 1
    task: TaskConfig = field(default_factory=TaskConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    archive: ArchiveConfig = field(default_factory=ArchiveConfig)
    surrogate: SurrogateConfig = field(default_factory=SurrogateConfig)
    acquisition: AcquisitionConfig = field(default_factory=AcquisitionConfig)
    prior: PriorConfig = field(default_factory=PriorConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    particles: ParticleConfig = field(default_factory=ParticleConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    classical: ClassicalConfig = field(default_factory=ClassicalConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def validate(self) -> None:
        def one_of(value: str, options, name: str) -> None:
            if value not in options:
                raise ValueError(f"{name} {value!r} must be one of {sorted(options)}")

        one_of(self.method, METHODS, "method")
        one_of(self.task.name, TASKS, "task.name")
        one_of(self.task.protocol, ("native", "dibo"), "task.protocol")
        one_of(self.archive.policy, ("all", "top", "uniform", "elite_replay"), "archive.policy")
        one_of(self.acquisition.name, ("mean", "ucb", "thompson"), "acquisition.name")
        one_of(self.prior.family, ("normal", "uniform", "cfm", "realnvp"), "prior.family")
        one_of(self.prior.update, ("fixed", "adaptive"), "prior.update")
        one_of(self.flow.integrator, ("euler", "heun", "rk4"), "flow.integrator")
        one_of(self.flow.coupling, ("independent", "ot"), "flow.coupling")
        one_of(
            self.selection.name,
            ("sample", "top_ucb", "top_log_target", "diverse_top"),
            "selection.name",
        )
        one_of(self.selection.local_target, ("acquisition", "log_target"), "selection.local_target")

        if not (
            self.device in {"auto", "cpu", "cuda"}
            or self.device.startswith("cuda:")
            and self.device[5:].isdigit()
        ):
            raise ValueError("device must be cpu, cuda, cuda:<index>, or auto")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")

        positive = {
            "threads": self.threads,
            "task.dim": self.task.dim,
            "budget.initial": self.budget.initial,
            "budget.batch": self.budget.batch,
            "archive.buffer_size": self.archive.buffer_size,
            "surrogate.members": self.surrogate.members,
            "surrogate.width": self.surrogate.width,
            "surrogate.layers": self.surrogate.layers,
            "surrogate.lr": self.surrogate.lr,
            "surrogate.batch_size": self.surrogate.batch_size,
            "prior.coupling_layers": self.prior.coupling_layers,
            "flow.width": self.flow.width,
            "flow.layers": self.flow.layers,
            "flow.lr": self.flow.lr,
            "flow.time_frequencies": self.flow.time_frequencies,
            "flow.steps": self.flow.steps,
            "flow.batch_size": self.flow.batch_size,
            "flow.sample_chunk": self.flow.sample_chunk,
            "particles.count": self.particles.count,
            "particles.prior_proposal_count": self.particles.prior_proposal_count,
            "particles.conditional_ess_fraction": self.particles.conditional_ess_fraction,
            "particles.fixed_bridges": self.particles.fixed_bridges,
            "particles.max_bridges": self.particles.max_bridges,
            "particles.mh_step_size": self.particles.mh_step_size,
            "particles.transport_layers": self.particles.transport_layers,
            "particles.transport_lr": self.particles.transport_lr,
            "selection.proposal_count": self.selection.proposal_count,
            "selection.local_lr": self.selection.local_lr,
            "classical.cem_min_std": self.classical.cem_min_std,
            "classical.cma_sigma": self.classical.cma_sigma,
            "classical.turbo_candidates": self.classical.turbo_candidates,
            "classical.elite_fraction": self.classical.elite_fraction,
            "classical.cem_smoothing": self.classical.cem_smoothing,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        nonnegative = {
            "task.noise_std": self.task.noise_std,
            "budget.additional": self.budget.additional,
            "surrogate.updates_initial": self.surrogate.updates_initial,
            "surrogate.updates_per_round": self.surrogate.updates_per_round,
            "prior.training_updates": self.prior.training_updates,
            "prior.endpoint_noise_std": self.prior.endpoint_noise_std,
            "acquisition.beta": self.acquisition.beta,
            "acquisition.gamma": self.acquisition.gamma,
            "flow.updates_initial": self.flow.updates_initial,
            "flow.updates_per_round": self.flow.updates_per_round,
            "particles.mh_steps": self.particles.mh_steps,
            "particles.jitter_std": self.particles.jitter_std,
            "particles.transport_updates": self.particles.transport_updates,
            "selection.local_steps": self.selection.local_steps,
            "selection.min_distance": self.selection.min_distance,
        }
        for name, value in nonnegative.items():
            if value < 0:
                raise ValueError(f"{name} must be nonnegative")
        fractions = {
            "archive.elite_fraction": self.archive.elite_fraction,
            "prior.broad_mixture": self.prior.broad_mixture,
            "particles.conditional_ess_fraction": self.particles.conditional_ess_fraction,
            "particles.resample_ess_fraction": self.particles.resample_ess_fraction,
            "selection.exploration_fraction": self.selection.exploration_fraction,
            "classical.elite_fraction": self.classical.elite_fraction,
            "classical.cem_smoothing": self.classical.cem_smoothing,
        }
        for name, value in fractions.items():
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        if not 0 <= self.surrogate.holdout_fraction < 1:
            raise ValueError("surrogate.holdout_fraction must lie in [0, 1)")
        if self.task.shift_seed is not None and self.task.shift_seed < 0:
            raise ValueError("task.shift_seed must be nonnegative")
        if self.task.name == "rosenbrock" and self.task.dim < 2:
            raise ValueError("Rosenbrock requires task.dim >= 2")
        if self.task.protocol == "dibo" and (
            self.task.name not in PAPER_TASKS
            or self.task.rotate
            or self.task.shift_seed is not None
            or self.task.noise_std
        ):
            raise ValueError(
                "DiBO task protocol requires an upstream task with no shift, rotation or added noise"
            )
        if self.task.name == "rover" and (
            self.task.protocol != "dibo" or self.task.dim not in {60, 100}
        ):
            raise ValueError("Rover requires task.protocol=dibo and dimension 60 or 100")
        if self.method in FIXED_PRIOR_METHODS and self.prior.update != "fixed":
            raise ValueError(
                f"{self.method} requires prior.update=fixed. Use seq_smc or seq_transport_smc for changing priors."
            )
        needs_density = self.method in CORRECTED_METHODS or (
            self.method not in {"random", "sobol", "cem", "cmaes", "turbo"}
            and (
                self.selection.name == "top_log_target"
                or self.selection.local_steps
                and self.selection.local_target == "log_target"
            )
        )
        if needs_density and self.prior.family == "cfm":
            raise ValueError(
                "This configuration requires a prior log density. Use realnvp, normal or uniform."
            )
        score_methods = set(METHODS) - {"random", "sobol", "cem", "cmaes", "turbo"}
        if self.method in score_methods and self.selection.proposal_count < min(
            self.budget.batch, self.budget.additional
        ):
            raise ValueError("selection.proposal_count must cover the largest oracle batch")
        if self.method == "surrogate_multistart" and self.selection.local_steps < 1:
            raise ValueError("surrogate_multistart requires selection.local_steps >= 1")
        if self.method == "cmaes" and self.budget.batch < 2:
            raise ValueError("cmaes requires budget.batch >= 2")
        if self.method == "turbo" and self.classical.turbo_candidates < min(
            self.budget.batch, self.budget.additional
        ):
            raise ValueError("classical.turbo_candidates must cover the largest oracle batch")
        if self.method in CORRECTED_METHODS:
            if self.particles.count < 2:
                raise ValueError("SMC requires at least two particles")
            if (
                not self.particles.adaptive_tempering
                and self.particles.fixed_bridges > self.particles.max_bridges
            ):
                raise ValueError("particles.fixed_bridges exceeds the bridge cap")


def _parse_value(value: Any, annotation, name: str) -> Any:
    if is_dataclass(annotation):
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a mapping")
        return from_mapping(annotation, value, name + ".")
    if get_origin(annotation) is UnionType:
        if value is None and type(None) in get_args(annotation):
            return None
        annotation = next(t for t in get_args(annotation) if t is not type(None))
    if annotation is float and type(value) in {float, int} and math.isfinite(value):
        return float(value)
    if type(value) is annotation and annotation is not float:
        return value
    raise ValueError(f"{name} has invalid value {value!r} for {annotation.__name__}")


def from_mapping(cls, mapping: dict, prefix: str = ""):
    names = {f.name for f in fields(cls)}
    extra = set(mapping) - names
    if extra:
        raise ValueError(f"Unknown config keys at {prefix or 'root'}: {sorted(map(str, extra))}")
    types = get_type_hints(cls)
    return cls(
        **{key: _parse_value(value, types[key], prefix + key) for key, value in mapping.items()}
    )


def make_config(mapping: dict) -> Config:
    config = from_mapping(Config, mapping)
    config.validate()
    return config


def _merge(base: dict, updates: dict) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def load_config(path: str | Path, overrides: list[str] = (), **overrides_top) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a YAML mapping")
    mapping = asdict(Config())
    _merge(mapping, raw)
    for override in overrides:
        field_path, sep, yaml_value = override.partition("=")
        if not sep or not field_path or not yaml_value.strip():
            raise ValueError(f"Expected a dotted key=value override, got {override!r}")
        parts = field_path.split(".")
        node = mapping
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                raise ValueError(f"Unknown config section in {field_path!r}")
            node = node[part]
        node[parts[-1]] = yaml.safe_load(yaml_value)
    mapping.update({key: value for key, value in overrides_top.items() if value is not None})
    config = make_config(mapping)
    if config.task.upstream_checkout:
        checkout = Path(config.task.upstream_checkout).expanduser()
        config.task.upstream_checkout = str(checkout.resolve())
    return config
