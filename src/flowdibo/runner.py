"""The online evaluation loop and its durable submission/receipt boundary."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from filelock import FileLock, Timeout

from . import __version__
from .config import Config
from .data import Archive
from .objectives import BudgetOracle, Observations, make_objective
from .optimizer import Proposal, design_seed, make_optimizer
from .runtime import RandomStreams, StageTimer, resolve_device
from .storage import RunStore, json_file, text_file, torch_file, torch_read

FORMAT = 1


def _revision() -> str | None:
    repository = Path(__file__).resolve().parents[2]
    if not (repository / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _environment(device: torch.device, config: Config) -> dict:
    attrs = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "device": str(device),
        "torch_cpu_threads": config.threads,
        "cpu_count": os.cpu_count(),
        "flowdibo": __version__,
        "flowdibo_revision": _revision(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        attrs.update({"gpu_name": properties.name, "gpu_memory": properties.total_memory})
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                attrs["nvidia_driver"] = result.stdout.splitlines()[0].strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return attrs


class EvaluationRun:
    def __init__(self, config: Config, output: Path, device: torch.device, *, resume: bool):
        self.config, self.device, self.resume = config, device, resume
        self.store = RunStore(output)
        self.session_start = time.perf_counter()
        self.prior_elapsed = 0.0
        self.oracle_seconds = 0.0
        self.commit_time = 0.0
        self.mapping = asdict(config)
        self.digest = hashlib.sha256(json.dumps(self.mapping, sort_keys=True).encode()).hexdigest()
        self.run_id = hashlib.sha256(f"{self.digest}:{output.name}".encode()).hexdigest()[:16]
        self.streams = RandomStreams(config.seed, device)
        self.task = make_objective(config.task, config.seed)
        self.oracle = BudgetOracle(
            self.task,
            config.budget.total,
            config.task.noise_std,
            self.streams.get("oracle", cpu=True),
        )
        self.optimizer = make_optimizer(config, self.task.box, self.streams)
        self.archive = Archive(self.task.box.dim)
        self.round = -1
        self.calls = []
        self.rounds = []
        self.tracker = None

    def elapsed(self) -> float:
        return self.prior_elapsed + time.perf_counter() - self.session_start

    def _prepare(self) -> None:
        cfg = self.store.path / "config_resolved.yaml"
        if cfg.exists():
            if not self.resume:
                raise FileExistsError(
                    f"{self.store.path} already has a run. Use --resume or a new output directory."
                )
            if yaml.safe_load(cfg.read_text()) != self.mapping:
                raise ValueError("Resume requires the original resolved configuration")
        elif self.resume:
            raise FileNotFoundError(f"No configuration to resume in {self.store.path}")
        else:
            text_file(cfg, yaml.safe_dump(self.mapping, sort_keys=False))
            json_file(self.store.path / "environment.json", _environment(self.device, self.config))
        state = self.store.read_checkpoint()
        if state is None:
            return
        if (
            state["format"] != FORMAT
            or state["digest"] != self.digest
            or state["device"] != str(self.device)
        ):
            raise ValueError(
                "Checkpoint format, configuration, or device differs from the current run"
            )
        self.archive.load_state_dict(state["archive"])
        self._restore_models_and_rng(state)
        self.round = state["round"]
        self.calls, self.rounds = state["calls"], state["rounds"]
        self.prior_elapsed = state["elapsed"]
        self.oracle_seconds = state["oracle_seconds"]
        if len(self.archive) != self.oracle.used or len(self.calls) != self.oracle.used:
            raise ValueError("Checkpoint query count is inconsistent with its observations")
        if self.store.checkpoint_timing.exists():
            timing = json.loads(self.store.checkpoint_timing.read_text())
            if timing["round"] == self.round:
                self.rounds[-1]["timings_seconds"]["checkpoint"] = timing["checkpoint_seconds"]
                self.prior_elapsed = max(self.prior_elapsed, timing["elapsed_wall_seconds"])
        summary_path = self.store.path / "summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            if summary["last_round"] == self.round:
                self.prior_elapsed = max(self.prior_elapsed, summary["wall_seconds"])

    def _restore_models_and_rng(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.streams.load_state_dict(state["rng"])
        self.oracle.load_state_dict(state["oracle"])

    def _snapshot(self) -> dict:
        return {
            "format": FORMAT,
            "digest": self.digest,
            "device": str(self.device),
            "round": self.round,
            "elapsed": self.elapsed(),
            "oracle_seconds": self.oracle_seconds,
            "archive": self.archive.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rng": self.streams.state_dict(),
            "oracle": self.oracle.state_dict(),
            "calls": self.calls,
            "rounds": self.rounds,
        }

    def _collect(self, count: int) -> dict:
        timer = StageTimer(self.device)
        started = time.perf_counter()
        round_index = self.round + 1
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if round_index == 0:
            with timer.measure("initial_design"):
                points = self.task.box.sobol(
                    count,
                    design_seed(self.config),
                    upstream=self.config.task.protocol == "dibo",
                )
                proposal = Proposal(points, metrics={"proposal_count": count})
        else:
            proposal = self.optimizer.ask(self.archive, count, timer)
        if len(proposal.x) != count:
            raise ValueError(f"Optimizer proposed {len(proposal.x)} designs instead of {count}")
        self.task.box.validate(proposal.x)
        if proposal.predictions is not None and (
            proposal.predictions.shape != (count, 3)
            or not torch.isfinite(proposal.predictions).all()
        ):
            raise ValueError("Optimizer returned invalid pre-query diagnostics")

        with timer.measure("submission_journal"):
            torch_file(
                self.store.pending,
                {
                    "phase": "submitted",
                    "start": len(self.archive),
                    "round": round_index,
                    "x": proposal.x,
                },
            )
        with timer.measure("oracle"):
            observations = self.oracle.query(proposal.x)
        elapsed_round = time.perf_counter() - started
        metrics = {
            "timings_seconds": dict(timer.seconds),
            "round_before_checkpoint_seconds": elapsed_round,
            "elapsed_wall_seconds": self.elapsed(),
            "elapsed_oracle_seconds": self.oracle_seconds + timer.seconds["oracle"],
        }
        if self.device.type == "cuda":
            metrics["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated(self.device)
        receipt = {
            "phase": "received",
            "start": len(self.archive),
            "round": round_index,
            "raw": observations.raw,
            "reward": observations.reward,
            "proposal": proposal.state_dict(),
            "diagnostics": metrics,
            "oracle": self.oracle.state_dict(),
            "rng": self.streams.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch_file(self.store.pending, receipt)
        return receipt

    def _commit(self, receipt: dict) -> None:
        if receipt["start"] != len(self.archive) or receipt["round"] != self.round + 1:
            raise RuntimeError("Evaluation receipt does not match the next committed query")
        proposal = Proposal(**receipt["proposal"])
        observation = Observations(receipt["raw"], receipt["reward"])
        previous_best = float(self.archive.reward.max()) if len(self.archive) else None
        self.archive.append(proposal.x, observation)
        self.round = receipt["round"]
        if self.round:
            started = time.perf_counter()
            self.optimizer.tell(proposal.x, observation.reward)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            receipt["diagnostics"]["timings_seconds"]["optimizer_tell"] = (
                time.perf_counter() - started
            )
        self.oracle_seconds = receipt["diagnostics"]["elapsed_oracle_seconds"]
        if self.oracle.used != len(self.archive):
            raise RuntimeError("Budget count differs from committed archive length")
        best = self.archive.reward.cummax(dim=0).values

        for i, (raw, reward) in enumerate(
            zip(observation.raw.tolist(), observation.reward.tolist())
        ):
            index = receipt["start"] + i + 1
            predictions = (
                [None] * 3 if proposal.predictions is None else proposal.predictions[i].tolist()
            )
            self.calls.append(
                dict(
                    run_id=self.run_id,
                    method=self.config.method,
                    task=self.config.task.name,
                    dim=self.config.task.dim,
                    seed=self.config.seed,
                    round=self.round,
                    query_index=index,
                    candidate_id=f"{self.round}:{i}",
                    raw_objective=raw,
                    signed_reward=reward,
                    best_signed_reward=float(best[index - 1]),
                    pre_query_mean=predictions[0],
                    pre_query_std=predictions[1],
                    pre_query_acquisition=predictions[2],
                    elapsed_wall_seconds=receipt["diagnostics"]["elapsed_wall_seconds"],
                    elapsed_oracle_seconds=self.oracle_seconds,
                )
            )

        best_now = float(best[-1])
        row = {
            "round": self.round,
            "query_count": len(self.archive),
            "best_signed_reward": best_now,
            "mean_queried_reward": float(observation.reward.mean()),
            "max_queried_reward": float(observation.reward.max()),
            "improvement": best_now - previous_best if previous_best is not None else None,
            "simple_regret": max(0.0, self.oracle.signed_optimum - best_now)
            if self.oracle.signed_optimum is not None
            else None,
            **receipt["diagnostics"],
            **proposal.metrics,
        }
        if proposal.predictions is not None:
            raw_error = proposal.predictions[:, 0] - observation.reward
            row["pre_query_rmse"] = float(raw_error.square().mean().sqrt())
            row["predicted_observed_gap"] = float(raw_error.mean())
        self.rounds.append(row)
        checkpoint_start = time.perf_counter()
        self.store.save_checkpoint(self._snapshot(), self.config.logging.keep_round_checkpoints)
        self.commit_time = time.perf_counter() - checkpoint_start
        row["timings_seconds"]["checkpoint"] = self.commit_time
        json_file(
            self.store.checkpoint_timing,
            {
                "round": self.round,
                "checkpoint_seconds": self.commit_time,
                "elapsed_wall_seconds": self.elapsed(),
            },
        )
        self.store.write_projections(self._snapshot())
        if proposal.particles is not None:
            torch_file(
                self.store.path / f"diagnostics/particles_{self.round:06d}.pt", proposal.particles
            )
        self.store.pending.unlink()
        if self.tracker is not None:
            self.tracker.log(row, step=self.round)

    def _recover_pending(self) -> None:
        if not self.store.pending.exists():
            return
        pending = torch_read(self.store.pending)
        if pending["start"] < len(self.archive):
            if pending["round"] != self.round or pending["phase"] != "received":
                raise RuntimeError("Pending evaluation disagrees with the committed checkpoint")
            if pending["proposal"]["particles"] is not None:
                torch_file(
                    self.store.path / f"diagnostics/particles_{self.round:06d}.pt",
                    pending["proposal"]["particles"],
                )
            self.store.pending.unlink()
            return
        if pending["phase"] != "received":
            raise RuntimeError(
                f"Round {pending['round']} has a submitted oracle batch without a durable receipt. "
                "The completion state is ambiguous, so the runner cannot safely replay the batch."
            )
        self._restore_models_and_rng(pending)
        self.prior_elapsed = max(
            self.prior_elapsed,
            pending["diagnostics"]["elapsed_wall_seconds"]
            - (time.perf_counter() - self.session_start),
        )
        self._commit(pending)

    def _status(self, status: str, **fields) -> None:
        json_file(
            self.store.path / "status.json",
            {"state": status, "queries_committed": len(self.archive), **fields},
        )

    def execute(self, stop_after_round: int | None) -> dict:
        self._prepare()
        # A completed resume repairs any projections without changing measured run time.
        complete = self.oracle.remaining == 0 and not self.store.pending.exists()
        if complete and (self.store.path / "summary.json").is_file():
            summary = json.loads((self.store.path / "summary.json").read_text())
            if (
                summary["state"] == "completed"
                and summary["query_count"] == len(self.archive)
                and summary["last_round"] == self.round
            ):
                self.store.write_projections(self._snapshot())
                self._status("completed")
                return summary
        self._status("running")
        try:
            if self.config.logging.wandb:
                import wandb

                self.tracker = wandb.init(
                    project=self.config.logging.wandb_project,
                    config=self.mapping,
                    id=self.run_id,
                    resume="allow" if self.resume else None,
                    dir=str(self.store.path),
                )
            self._recover_pending()
            while self.oracle.remaining and (
                stop_after_round is None or self.round < stop_after_round
            ):
                nominal = (
                    self.config.budget.initial if self.round == -1 else self.config.budget.batch
                )
                self._commit(self._collect(min(nominal, self.oracle.remaining)))

            self.store.write_projections(self._snapshot())
            status = "completed" if self.oracle.remaining == 0 else "paused"
            summary = {
                "run_id": self.run_id,
                "state": status,
                "method": self.config.method,
                "task": self.config.task.name,
                "protocol": self.config.task.protocol,
                "dim": self.config.task.dim,
                "seed": self.config.seed,
                "query_count": len(self.archive),
                "budget": self.config.budget.total,
                "last_round": self.round,
                "wall_seconds": self.elapsed(),
                "oracle_seconds": self.oracle_seconds,
                "best_signed_reward": self.rounds[-1]["best_signed_reward"],
                "simple_regret": self.rounds[-1]["simple_regret"],
            }
            json_file(self.store.path / "summary.json", summary)
            self._status(status)
            return summary
        except (Exception, KeyboardInterrupt) as exc:
            self._status("failed", error=str(exc), error_type=type(exc).__name__)
            raise
        finally:
            if self.tracker is not None:
                self.tracker.finish()


def run(
    config: Config, output: Path, *, resume: bool = False, stop_after_round: int | None = None
) -> dict:
    config.validate()
    if stop_after_round is not None and stop_after_round < 0:
        raise ValueError("--stop-after-round must be nonnegative, with 0 denoting initialization")
    device = resolve_device(config.device)
    torch.set_num_threads(config.threads)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output / ".run.lock", timeout=0):
            return EvaluationRun(config, output, device, resume=resume).execute(stop_after_round)
    except Timeout as exc:
        raise RuntimeError(f"A worker already holds the run lock for {output}") from exc
