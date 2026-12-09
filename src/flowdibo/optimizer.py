"""The optimizer boundary. No objective callable crosses it."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from torch import Tensor

from .config import Config
from .data import Archive
from .objectives import Box
from .runtime import RandomStreams, StageTimer


@dataclass
class Proposal:
    x: Tensor
    predictions: Tensor | None = None
    metrics: dict = field(default_factory=dict)
    particles: dict | None = None

    def state_dict(self) -> dict:
        return {
            "x": self.x,
            "predictions": self.predictions,
            "metrics": self.metrics,
            "particles": self.particles,
        }


class Optimizer(ABC):
    def __init__(self, config: Config, box: Box, streams: RandomStreams):
        self.config = config
        self.box = box
        self.streams = streams
        self.device = streams.device

    @abstractmethod
    def ask(self, archive: Archive, count: int, timer: StageTimer) -> Proposal:
        """Use observed data and request a fixed number of physical designs."""

    def tell(self, x: Tensor, reward: Tensor) -> None:
        """Update after the runner has received an observation receipt."""

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        if state:
            raise ValueError("A stateless optimizer received a nonempty checkpoint")


def design_seed(config: Config) -> int:
    from .runtime import derived_seed

    return (
        config.seed
        if config.task.protocol == "dibo"
        else derived_seed(config.seed, "initial-design") % 2**32
    )


def make_optimizer(config: Config, box: Box, streams: RandomStreams) -> Optimizer:
    if config.method in {"random", "sobol", "cem", "cmaes", "turbo"}:
        from .classical import CEM, CMAES, TuRBO, UniformSearch

        klass = {
            "random": UniformSearch,
            "sobol": UniformSearch,
            "cem": CEM,
            "cmaes": CMAES,
            "turbo": TuRBO,
        }
        return klass[config.method](config, box, streams)
    from .flow_optimizer import FlowOptimizer

    return FlowOptimizer(config, box, streams)
