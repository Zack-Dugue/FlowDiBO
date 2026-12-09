"""Load a pinned objective or launch the separately installed DiBO checkout."""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from filelock import FileLock

from .config import from_mapping
from .objectives import Box, Objective
from .storage import ORACLE_COLUMNS, csv_file, json_file, text_file

UPSTREAM_URL = "https://github.com/umkiyoung/DiBO"
UPSTREAM_REVISION = "31ff265563a01a13c34c3038cc13f84c60a9e5a0"
NAMES = {"Ackley", "Rastrigin", "Levy", "Rosenbrock", "RoverPlanning"}


@dataclass
class DiBOProfile:
    task: str = "Ackley"
    dim: int = 200
    train_batch_size: int = 256
    batch_size: int = 100
    n_init: int = 200
    max_evals: int = 10000
    num_proxy_epochs: int = 50
    num_prior_epochs: int = 50
    num_posterior_epochs: int = 50
    buffer_size: int = 500
    alpha: float = 1e-5
    beta: float = 1.0
    local_search: bool = True
    local_search_epochs: int = 10
    diffusion_steps: int = 30
    proxy_hidden_dim: int = 256
    gamma: float = 1.0
    num_ensembles: int = 5
    filtering: bool = True
    num_proposals: int = 10
    training_posterior: str = "both"

    def validate(self) -> None:
        if self.task not in NAMES:
            raise ValueError(f"Implemented upstream task profiles are {sorted(NAMES)}")
        integer_minimum = {
            "dim": 1,
            "batch_size": 1,
            "n_init": 2,
            "train_batch_size": 1,
            "buffer_size": 2,
            "proxy_hidden_dim": 1,
            "num_proposals": 1,
            "num_ensembles": 2,
            "diffusion_steps": 2,
        }
        for key, minimum in integer_minimum.items():
            if getattr(self, key) < minimum:
                raise ValueError(f"DiBO {key} must be at least {minimum}")
        for key in (
            "num_proxy_epochs",
            "num_prior_epochs",
            "num_posterior_epochs",
            "local_search_epochs",
        ):
            if getattr(self, key) < 0:
                raise ValueError(f"DiBO {key} cannot be negative")
        if self.task == "Rosenbrock" and self.dim < 2:
            raise ValueError("Rosenbrock requires at least two dimensions")
        if self.task == "RoverPlanning" and self.dim not in {60, 100}:
            raise ValueError("DiBO RoverPlanning requires dimension 60 or 100")
        remaining = self.max_evals - self.n_init
        if remaining < self.batch_size or remaining % self.batch_size:
            raise ValueError(
                "DiBO requires a positive, whole number of batches after initialization"
            )
        if self.training_posterior not in {"both", "on", "off"}:
            raise ValueError("DiBO training_posterior must be both, on or off")
        if self.alpha <= 0 or self.beta < 0 or self.gamma < 0:
            raise ValueError("DiBO alpha must be positive and beta/gamma nonnegative")


def checked_checkout(path: str | Path | None) -> Path:
    checkout = path or os.environ.get("FLOWDIBO_DIBO_CHECKOUT")
    if checkout is None:
        raise ValueError(
            "Supply the separately cloned DiBO checkout using --checkout or FLOWDIBO_DIBO_CHECKOUT."
        )
    root = Path(checkout).expanduser().resolve()
    if not (root / "baselines/algorithms/dibo.py").is_file():
        raise ValueError(f"{root} is not a DiBO checkout")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if commit != UPSTREAM_REVISION:
        raise ValueError(f"DiBO checkout is at {commit}. Check out {UPSTREAM_REVISION}.")
    clean = subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", "baselines"],
        cwd=root,
        check=False,
    )
    if clean.returncode:
        raise ValueError("The pinned DiBO source has tracked changes under baselines/")
    return root


def rover_objective(box: Box, checkout: str | None, seed: int) -> Objective:
    root = checked_checkout(checkout)
    spec = importlib.util.spec_from_file_location(
        "flowdibo_upstream_rover", root / "baselines/functions/rover_planning.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("Could not load the upstream RoverPlanning module")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install the rover extra to use the pinned RoverPlanning objective."
        ) from exc
    global_state = np.random.get_state()
    try:
        np.random.seed(seed)
        rover = module.Rover(box.dim, torch.float64, "cpu")
    finally:
        np.random.set_state(global_state)
    rng = rover._func.fn_instance.fn_instance.rnd_stream

    def evaluate(x):
        return torch.stack([rover(point).reshape(()) for point in x])

    def get_state() -> dict:
        algorithm, keys, index, has_gauss, cached = rng.get_state()
        return {
            "algorithm": algorithm,
            "keys": keys.tolist(),
            "index": index,
            "has_gauss": has_gauss,
            "cached": cached,
        }

    def set_state(state: dict) -> None:
        keys = np.asarray(state["keys"], dtype=np.uint32)
        rng.set_state(
            (state["algorithm"], keys, state["index"], state["has_gauss"], state["cached"])
        )

    return Objective(
        box, evaluate, minimize=False, optimum=None, state_dict=get_state, load_state_dict=set_state
    )


def _export_dibo(
    trace: Path, output: Path, profile: DiBOProfile, run_info: dict, wall: float
) -> dict:
    with np.load(trace, allow_pickle=False) as arrays:
        reward, designs, events = (
            arrays["signed_rewards"],
            arrays["unit_designs"],
            arrays["event_time"],
        )
    rounds = (profile.max_evals - profile.n_init) // profile.batch_size
    if designs.shape != (profile.max_evals, profile.dim) or reward.shape != (profile.max_evals,):
        raise RuntimeError("Upstream query count or design shape differs from its profile")
    if len(events) != rounds + 1 or not np.isfinite(reward).all():
        raise RuntimeError("Upstream trace is missing finite observations or round events")
    best = np.maximum.accumulate(reward)
    raw_sign = 1 if profile.task == "RoverPlanning" else -1
    task = "rover" if profile.task == "RoverPlanning" else profile.task.lower()
    rows = []
    for i, value in enumerate(reward):
        round_index = 0 if i < profile.n_init else 1 + (i - profile.n_init) // profile.batch_size
        rows.append(
            dict(
                run_id=run_info["run_id"],
                method=run_info["method"],
                task=task,
                dim=profile.dim,
                seed=run_info["seed"],
                round=round_index,
                query_index=i + 1,
                candidate_id=f"upstream:{i}",
                raw_objective=raw_sign * float(value),
                signed_reward=float(value),
                best_signed_reward=float(best[i]),
                elapsed_wall_seconds=float(events[round_index]),
            )
        )
    csv_file(output / "oracle_calls.csv", rows, ORACLE_COLUMNS)
    summary = dict(
        run_id=run_info["run_id"],
        method=run_info["method"],
        task=task,
        protocol="dibo",
        dim=profile.dim,
        seed=run_info["seed"],
        state="completed",
        query_count=len(reward),
        budget=profile.max_evals,
        last_round=rounds,
        best_signed_reward=float(best[-1]),
        wall_seconds=wall,
        oracle_seconds=None,
        simple_regret=float(max(0, -best[-1])) if raw_sign == -1 else None,
        upstream_revision=UPSTREAM_REVISION,
        upstream_settings=asdict(profile),
        warm=run_info["warm"],
    )
    json_file(output / "summary.json", summary)
    return summary


def load_dibo_profile(config: Path) -> DiBOProfile:
    mapping = yaml.safe_load(config.read_text())
    if not isinstance(mapping, dict):
        raise ValueError("The upstream configuration must be a YAML mapping")
    profile = from_mapping(DiBOProfile, mapping)
    profile.validate()
    return profile


def run_dibo(
    config: Path | DiBOProfile,
    checkout: str | None,
    output: Path | None,
    *,
    python: str,
    seed: int,
    device: str,
    threads: int,
    warm: tuple[str, ...] = (),
    dry_run: bool = False,
) -> dict:
    import uuid

    root = checked_checkout(checkout)
    profile = load_dibo_profile(config) if isinstance(config, Path) else config
    profile.validate()
    if not 0 <= seed < 2**32 or threads < 1:
        raise ValueError("DiBO seed must be in [0, 2**32) and threads must be positive")
    if not set(warm) <= {"proxy", "prior", "posterior"} or len(set(warm)) != len(warm):
        raise ValueError("Warm components must be unique names from proxy, prior, posterior")
    executable = shutil.which(python)
    if executable is None:
        raise ValueError(f"Cannot find the upstream Python interpreter {python!r}")
    executable = str(Path(executable).absolute())
    method = "dibo_warm" if warm else "dibo_official"
    output = (
        output or Path("runs") / f"dibo-{profile.task}-{profile.dim}" / method / str(seed)
    ).resolve()
    trace = output / "upstream_trace.npz"
    worker = Path(__file__).with_name("upstream_worker.py")
    command = [
        executable,
        "-u",
        str(worker),
        str(trace),
        device,
        ",".join(warm),
        "--seed",
        str(seed),
    ]
    for key, value in asdict(profile).items():
        command.extend((f"--{key}", str(value)))
    info = {
        "method": method,
        "seed": seed,
        "checkout": str(root),
        "revision": UPSTREAM_REVISION,
        "warm": list(warm),
        "command": command,
        "device": device,
        "threads": threads,
        "planned_evaluations": profile.max_evals,
    }
    if dry_run:
        return info

    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".run.lock", timeout=0):
        if (output / "status.json").exists():
            raise FileExistsError(f"Choose a new directory for an upstream run: {output}")
        info["run_id"] = uuid.uuid4().hex[:16]
        json_file(output / "upstream_command.json", info)
        text_file(output / "config_resolved.yaml", yaml.safe_dump(asdict(profile), sort_keys=False))
        workspace = output / "upstream_work"
        workspace.mkdir()
        env = dict(
            os.environ,
            WANDB_MODE="disabled",
            PYTHONPATH=str(root),
            OMP_NUM_THREADS=str(threads),
            MKL_NUM_THREADS=str(threads),
        )
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        json_file(output / "status.json", {"state": "running"})
        started = time.perf_counter()
        try:
            with (output / "stdout.log").open("w", encoding="utf-8") as log:
                result = subprocess.run(
                    command,
                    cwd=workspace,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if result.returncode:
                raise RuntimeError(
                    f"DiBO exited with code {result.returncode}. See {output / 'stdout.log'}."
                )
            wall = time.perf_counter() - started
            if not math.isfinite(wall):
                raise RuntimeError("DiBO wall time is not finite")
            summary = _export_dibo(trace, output, profile, info, wall)
        except (Exception, KeyboardInterrupt) as exc:
            json_file(output / "status.json", {"state": "failed", "error": str(exc)})
            raise
        json_file(
            output / "status.json",
            {"state": "completed", "queries_committed": summary["query_count"]},
        )
        return summary
