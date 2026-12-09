"""Run in the upstream Python environment with the published DiBO module."""

from __future__ import annotations

import runpy
import sys
import time
from functools import wraps

import numpy as np
import torch
import wandb
from baselines.functions.test_function import TestFunction
from baselines.models.diffusion import DiffusionModel, QFlow
from baselines.models.value_functions import ProxyEnsemble


def warm_constructor(cls, include):
    """Carry only selected parameters; keep the new round's dependencies and optimizers."""
    previous = None
    initialize = cls.__init__

    @wraps(initialize)
    def warm(self, *args, **kwargs):
        nonlocal previous
        initialize(self, *args, **kwargs)
        if previous is not None:
            self.double()
            parameters = dict(previous.named_parameters())
            with torch.no_grad():
                for name, target in self.named_parameters():
                    if include(name):
                        target.copy_(parameters[name])
        previous = self

    cls.__init__ = warm


def main() -> None:
    trace_path, device, warm, *args = sys.argv[1:]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch in the upstream interpreter cannot see CUDA")
    started = time.perf_counter()
    event_time = []
    upstream_init = wandb.init
    get_initial_points = TestFunction.get_initial_points

    def observe_initial(self):
        result = get_initial_points(self)
        event_time.append(time.perf_counter() - started)
        return result

    def observe_init(*args, **kwargs):
        run = upstream_init(*args, **kwargs)
        upstream_log = wandb.log

        def observe_round(data, *args, **kwargs):
            result = upstream_log(data, *args, **kwargs)
            if "num_samples" in data:
                event_time.append(time.perf_counter() - started)
            return result

        wandb.log = observe_round
        return run

    TestFunction.get_initial_points = observe_initial
    wandb.init = observe_init
    parts = set(warm.split(","))
    if "proxy" in parts:
        warm_constructor(ProxyEnsemble, lambda name: name.startswith("models."))
    if "prior" in parts:
        warm_constructor(DiffusionModel, lambda name: name.startswith("policy."))
    if "posterior" in parts:
        warm_constructor(
            QFlow, lambda name: name.startswith("qflow.") and not name.startswith("qflow.q.")
        )
    sys.argv = ["dibo.py", *args]
    namespace = runpy.run_module("baselines.algorithms.dibo", run_name="__main__", alter_sys=True)
    np.savez_compressed(
        trace_path,
        unit_designs=namespace["X_total"],
        signed_rewards=namespace["Y_total"].reshape(-1),
        event_time=np.asarray(event_time),
    )


if __name__ == "__main__":
    main()
