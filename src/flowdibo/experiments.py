"""Paired experiment manifests and one-process-per-device dispatch."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from queue import Empty, Queue

import torch

from .config import from_mapping, load_config, make_config
from .runner import run
from .storage import json_file
from .upstream import UPSTREAM_REVISION, DiBOProfile, checked_checkout, load_dibo_profile, run_dibo


def make_manifest(
    config_path: Path,
    methods: list[str],
    seeds: list[int],
    tasks: list[str],
    output: Path,
    overrides: list[str],
    device: str | None,
) -> dict:
    rows = []
    for task in tasks or [""]:
        task_overrides = []
        if task:
            name, sep, dim = task.partition(":")
            if not sep:
                raise ValueError("Tasks use name:dimension, for example rastrigin:20")
            task_overrides = [f"task.name={name}", f"task.dim={int(dim)}"]
        for seed in seeds:
            for method in methods:
                config = load_config(
                    config_path,
                    [*overrides, *task_overrides],
                    seed=seed,
                    method=method,
                    device=device,
                )
                task_label = f"{config.task.name}-{config.task.dim}"
                path = (output / task_label / method / str(seed)).resolve()
                rows.append({"index": len(rows), "config": asdict(config), "output": str(path)})
    manifest = {"format": 1, "root": str(output.resolve()), "trials": rows}
    validate_manifest(manifest)
    return manifest


def make_dibo_manifest(
    config_path: Path,
    checkout: str | None,
    python: str,
    seeds: list[int],
    output: Path,
    device: str,
    threads: int,
    warm: tuple[str, ...],
) -> dict:
    profile = load_dibo_profile(config_path)
    root = checked_checkout(checkout)
    executable = shutil.which(python)
    if executable is None:
        raise ValueError(f"Cannot find the upstream Python interpreter {python!r}")
    task = "rover" if profile.task == "RoverPlanning" else profile.task.lower()
    variants = [("dibo_official", ())]
    if warm:
        variants.append(("dibo_warm", warm))
    rows = []
    for seed in seeds:
        for method, components in variants:
            path = (output / f"{task}-{profile.dim}" / method / str(seed)).resolve()
            rows.append(
                {
                    "kind": "dibo",
                    "index": len(rows),
                    "profile": asdict(profile),
                    "checkout": str(root),
                    "python": str(Path(executable).absolute()),
                    "seed": seed,
                    "device": device,
                    "threads": threads,
                    "warm": list(components),
                    "output": str(path),
                }
            )
    manifest = {"format": 1, "root": str(output.resolve()), "trials": rows}
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict) -> None:
    if manifest.get("format") != 1 or not manifest.get("trials"):
        raise ValueError("Manifest is empty or has an unsupported format")
    root = Path(manifest["root"]).resolve()
    outputs = set()
    for index, trial in enumerate(manifest["trials"]):
        output = Path(trial["output"]).resolve()
        if (
            trial["index"] != index
            or output in outputs
            or not output.is_relative_to(root)
            or output == root
        ):
            raise ValueError(
                "Manifest trial indices and output directories must be unique and under the root"
            )
        outputs.add(output)
        if trial.get("kind") != "dibo":
            make_config(trial["config"])
            continue
        from_mapping(DiBOProfile, trial["profile"]).validate()
        if not 0 <= trial["seed"] < 2**32 or trial["threads"] < 1:
            raise ValueError("Upstream trials require valid seeds and positive thread counts")
        if trial["device"] not in {"auto", "cpu", "cuda"}:
            raise ValueError("Upstream device must be auto, cpu or cuda")
        if not set(trial["warm"]) <= {"proxy", "prior", "posterior"} or len(
            set(trial["warm"])
        ) != len(trial["warm"]):
            raise ValueError("Warm components must be unique names from proxy, prior, posterior")


def read_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    validate_manifest(manifest)
    return manifest


def manifest_trial(
    manifest: dict, index: int, device: str | None, resume: bool, dry_run: bool
) -> dict:
    if not 0 <= index < len(manifest["trials"]):
        raise IndexError("Manifest index is outside the trial list")
    trial = manifest["trials"][index]
    if trial.get("kind") == "dibo":
        settings = dict(trial)
        if device is not None:
            settings["device"] = device
        if settings["device"] not in {"auto", "cpu", "cuda"}:
            raise ValueError("An upstream trial requires auto, cpu or cuda")
        if dry_run:
            return settings
        output = Path(trial["output"])
        status_path = output / "status.json"
        if (
            resume
            and status_path.is_file()
            and json.loads(status_path.read_text())["state"] == "completed"
        ):
            summary = json.loads((output / "summary.json").read_text())
            command = json.loads((output / "upstream_command.json").read_text())
            expected = {
                "upstream_settings": trial["profile"],
                "upstream_revision": UPSTREAM_REVISION,
                "warm": trial["warm"],
                "seed": trial["seed"],
                "query_count": trial["profile"]["max_evals"],
                "state": "completed",
            }
            if any(summary.get(k) != v for k, v in expected.items()) or any(
                command.get(k) != settings[k] for k in ("device", "threads")
            ):
                raise ValueError("Completed upstream run differs from the requested trial")
            return summary
        return run_dibo(
            from_mapping(DiBOProfile, trial["profile"]),
            trial["checkout"],
            output,
            python=trial["python"],
            device=settings["device"],
            seed=trial["seed"],
            threads=trial["threads"],
            warm=tuple(trial["warm"]),
        )

    settings = dict(trial["config"])
    if device is not None:
        settings["device"] = device
    config = make_config(settings)
    if dry_run:
        return {**trial, "config": asdict(config)}
    output = Path(trial["output"])
    return run(config, output, resume=resume and (output / "config_resolved.yaml").is_file())


def node_devices(count: int) -> list[str]:
    if count < 1:
        raise ValueError("At least one CUDA worker is required")
    visible = torch.cuda.device_count()
    if visible < count:
        raise RuntimeError(f"Requested {count} GPU workers but PyTorch sees {visible} CUDA devices")
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = mask.split(",") if mask else [str(i) for i in range(visible)]
    if len(devices) < count or len(set(devices[:count])) != count:
        raise RuntimeError("CUDA_VISIBLE_DEVICES does not resolve to one unique device per worker")
    return devices[:count]


def launch_node(path: Path, *, device: str, gpus: int, workers: int, resume: bool) -> dict:
    manifest = read_manifest(path)
    if workers < 1:
        raise ValueError("At least one CPU worker is required")
    labels = node_devices(gpus) if device == "cuda" else [None] * workers
    jobs: Queue = Queue()
    for trial in manifest["trials"]:
        jobs.put(trial)
    root = Path(manifest["root"])
    log_dir = root / "launcher_logs" / str(time.time_ns())
    log_dir.mkdir(parents=True)

    def consume(label):
        outcomes = []
        while True:
            try:
                trial = jobs.get_nowait()
            except Empty:
                return outcomes
            env = os.environ.copy()
            if device == "cuda":
                env["CUDA_VISIBLE_DEVICES"] = label
            else:
                env["CUDA_VISIBLE_DEVICES"] = ""
            threads = str(
                trial["threads"] if trial.get("kind") == "dibo" else trial["config"]["threads"]
            )
            env.update(
                {
                    "OMP_NUM_THREADS": threads,
                    "MKL_NUM_THREADS": threads,
                    "OPENBLAS_NUM_THREADS": threads,
                }
            )
            index = trial["index"]
            command = [
                sys.executable,
                "-u",
                "-m",
                "flowdibo",
                "run-manifest",
                "--manifest",
                str(path.resolve()),
                "--index",
                str(index),
                "--device",
                device,
            ]
            if resume:
                command.append("--resume")
            log_path = log_dir / f"trial_{index:05d}.log"
            with log_path.open("w", encoding="utf-8") as log:
                result = subprocess.run(
                    command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
                )
            outcomes.append(
                {
                    "index": index,
                    "gpu": label,
                    "returncode": result.returncode,
                    "log": str(log_path),
                }
            )
            print(
                f"Trial {index + 1}/{len(manifest['trials'])} exited {result.returncode} · {log_path.name}",
                flush=True,
            )

    with ThreadPoolExecutor(max_workers=len(labels)) as pool:
        outcomes = [result for group in pool.map(consume, labels) for result in group]
    summary = {
        "workers": len(labels),
        "device": device,
        "succeeded": sum(r["returncode"] == 0 for r in outcomes),
        "failed": sum(r["returncode"] != 0 for r in outcomes),
        "trials": sorted(outcomes, key=lambda r: r["index"]),
    }
    json_file(log_dir / "launch_summary.json", summary)
    if summary["failed"]:
        raise RuntimeError(
            f"{summary['failed']} trial(s) failed. See {log_dir / 'launch_summary.json'}."
        )
    return summary
