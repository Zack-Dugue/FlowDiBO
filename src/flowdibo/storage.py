"""Atomic run artifacts and checkpoint-backed log projections."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

import torch


def _atomic(path: Path, write: Callable) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", dir=path.parent, delete=False
        ) as handle:
            temp = Path(handle.name)
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        if hasattr(os, "O_DIRECTORY"):
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def text_file(path: Path, content: str) -> None:
    _atomic(path, lambda handle: handle.write(content.encode("utf-8")))


def json_file(path: Path, value) -> None:
    text_file(path, json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def csv_file(path: Path, rows: list[dict], columns: list[str]) -> None:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    text_file(path, output.getvalue())


def torch_file(path: Path, value) -> None:
    _atomic(path, lambda handle: torch.save(value, handle))


def torch_read(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


ORACLE_COLUMNS = [
    "run_id",
    "method",
    "task",
    "dim",
    "seed",
    "round",
    "query_index",
    "candidate_id",
    "raw_objective",
    "signed_reward",
    "best_signed_reward",
    "pre_query_mean",
    "pre_query_std",
    "pre_query_acquisition",
    "elapsed_wall_seconds",
    "elapsed_oracle_seconds",
]
PARTICLE_COLUMNS = [
    "round",
    "target_version",
    "bank",
    "count",
    "ess",
    "ess_fraction",
    "max_weight",
    "log_weight_min_finite",
    "log_weight_max",
    "weight_entropy",
    "zero_weight_count",
    "unique_ancestor_fraction",
    "duplicate_fraction",
]


class RunStore:
    def __init__(self, path: Path):
        self.path = path
        self.latest = path / "checkpoints/latest.pt"
        self.pending = path / "checkpoints/pending.pt"
        self.checkpoint_timing = path / "checkpoints/latest_timing.json"

    def save_checkpoint(self, state: dict, keep_round: bool) -> None:
        torch_file(self.latest, state)
        if keep_round:
            torch_file(self.latest.parent / f"round_{state['round']:06d}.pt", state)

    def read_checkpoint(self) -> dict | None:
        return torch_read(self.latest) if self.latest.is_file() else None

    def write_projections(self, state: dict) -> None:
        csv_file(self.path / "oracle_calls.csv", state["calls"], ORACLE_COLUMNS)
        text_file(
            self.path / "round_metrics.jsonl",
            "".join(
                json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in state["rounds"]
            ),
        )
        particle_rows = []
        for row in state["rounds"]:
            for key in ("proposal_pool", "particles"):
                if key in row:
                    particle_rows.append(
                        {
                            "round": row["round"],
                            "target_version": row["target_version"],
                            "bank": key,
                            **row[key],
                        }
                    )
        csv_file(self.path / "particle_metrics.csv", particle_rows, PARTICLE_COLUMNS)
