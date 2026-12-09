"""Aggregate paired runs and plot observable optimization trajectories."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .storage import csv_file, json_file

GROUP = ("protocol", "task", "dim", "budget")
RUN = (*GROUP, "method", "seed", "run_id")


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as data:
        return list(csv.DictReader(data))


def _paired(summaries: list[dict], reference: str, replicates: int) -> list[dict]:
    groups: dict = defaultdict(lambda: defaultdict(dict))
    for row in summaries:
        key = tuple(row[col] for col in GROUP)
        groups[key][row["method"]][row["seed"]] = row
    rng = np.random.default_rng(2405)
    pairs = []
    for key, methods in sorted(groups.items()):
        baseline = methods.get(reference, {})
        for method, trial in sorted(methods.items()):
            matched = sorted(baseline.keys() & trial.keys())
            if method == reference or not matched:
                continue
            diff = np.array(
                [
                    trial[s]["best_signed_reward"] - baseline[s]["best_signed_reward"]
                    for s in matched
                ]
            )
            low = high = None
            if len(diff) >= 2:
                bootstrap = rng.choice(diff, size=(replicates, len(diff)), replace=True).mean(
                    axis=1
                )
                low, high = np.quantile(bootstrap, [0.025, 0.975]).tolist()
            pairs.append(
                {
                    **dict(zip(GROUP, key)),
                    "method": method,
                    "reference": reference,
                    "paired_seeds": len(matched),
                    "mean_difference": float(diff.mean()),
                    "median_difference": float(np.median(diff)),
                    "bootstrap_low": low,
                    "bootstrap_high": high,
                }
            )
    return pairs


def aggregate(
    runs_dir: Path, output: Path, *, reference: str = "seq_resample", replicates: int = 2000
) -> dict:
    if not runs_dir.is_dir() or replicates < 1:
        raise ValueError(
            "Aggregation requires an existing runs directory and positive bootstrap replicates"
        )
    output.mkdir(parents=True, exist_ok=True)
    summaries, curves, stages, status_rows = [], [], [], []
    seen = set()
    for status_path in sorted(runs_dir.rglob("status.json")):
        status = json.loads(status_path.read_text())
        status_rows.append(
            {
                "run_directory": str(status_path.parent.relative_to(runs_dir)),
                "state": status["state"],
                "error": status.get("error"),
            }
        )
        if status["state"] != "completed":
            continue
        directory = status_path.parent
        summary = json.loads((directory / "summary.json").read_text())
        if summary["query_count"] != summary["budget"]:
            raise ValueError(f"Completed run {directory} does not match its budget")
        key = tuple(summary[col] for col in (*GROUP, "method", "seed"))
        if key in seen:
            raise ValueError(
                f"Repeated task/method/seed/budget in {runs_dir}. Aggregate one variant at a time or group it separately."
            )
        seen.add(key)
        identifiers = {col: summary[col] for col in RUN}
        query_rows = _read_csv(directory / "oracle_calls.csv")
        if [int(row["query_index"]) for row in query_rows] != list(range(1, summary["budget"] + 1)):
            raise ValueError(f"Incomplete oracle ledger in {directory}")
        columns = ["round", "query_index", "best_signed_reward", "elapsed_wall_seconds"]
        for row in query_rows:
            curves.append({**identifiers, **{col: row[col] for col in columns}})
        summaries.append(
            {
                **identifiers,
                **{
                    col: summary[col]
                    for col in (
                        "best_signed_reward",
                        "wall_seconds",
                        "oracle_seconds",
                        "simple_regret",
                    )
                },
            }
        )
        round_log = directory / "round_metrics.jsonl"
        if round_log.is_file():
            with round_log.open() as data:
                for line in data:
                    row = json.loads(line)
                    for phase, seconds in row["timings_seconds"].items():
                        stages.append(
                            {
                                **identifiers,
                                "round": row["round"],
                                "stage": phase,
                                "seconds": seconds,
                            }
                        )

    csv_file(output / "run_status.csv", status_rows, ["run_directory", "state", "error"])
    if not summaries:
        raise ValueError(f"No complete runs in {runs_dir}. See run_status.csv.")
    csv_file(
        output / "summary.csv",
        summaries,
        [*RUN, "best_signed_reward", "wall_seconds", "oracle_seconds", "simple_regret"],
    )
    csv_file(
        output / "curves.csv",
        curves,
        [*RUN, "round", "query_index", "best_signed_reward", "elapsed_wall_seconds"],
    )
    csv_file(output / "timings.csv", stages, [*RUN, "round", "stage", "seconds"])
    paired = _paired(summaries, reference, replicates)
    csv_file(
        output / "paired_differences.csv",
        paired,
        [
            *GROUP,
            "method",
            "reference",
            "paired_seeds",
            "mean_difference",
            "median_difference",
            "bootstrap_low",
            "bootstrap_high",
        ],
    )
    info = {
        "completed": len(summaries),
        "other_statuses": len(status_rows) - len(summaries),
        "observations": len(curves),
        "paired_comparisons": len(paired),
    }
    json_file(output / "aggregate.json", info)
    return info


def plot(input_dir: Path, output: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    groups: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in _read_csv(input_dir / "curves.csv"):
        key = tuple(row[col] for col in GROUP)
        groups[key][row["method"]][row["seed"]].append(row)
    phases: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for row in _read_csv(input_dir / "timings.csv"):
        key = tuple(row[col] for col in GROUP)
        phases[key][row["method"], row["seed"]][row["stage"]] += float(row["seconds"])
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, methods in sorted(groups.items()):
        fig, panels = plt.subplots(1, 2, figsize=(11.5, 4.6), layout="constrained")
        for palette_index, (method, seeds) in enumerate(sorted(methods.items())):
            color = plt.colormaps["tab20"](palette_index % 20)
            for ax, index, label in zip(
                panels, ("query_index", "elapsed_wall_seconds"), ("Oracle queries", "Wall time (s)")
            ):
                traces = []
                for rows in seeds.values():
                    points = sorted(rows, key=lambda row: int(row["query_index"]))
                    x = np.array([float(row[index]) for row in points])
                    y = np.array([float(row["best_signed_reward"]) for row in points])
                    ax.step(x, y, where="post", color=color, linewidth=0.8, alpha=0.22)
                    traces.append((x, y))
                start = max(x[0] for x, _ in traces)
                end = min(x[-1] for x, _ in traces)
                if end >= start:
                    grid = np.unique(np.linspace(start, end, num=min(400, len(traces[0][0]))))
                    values = np.stack(
                        [y[np.searchsorted(x, grid, side="right") - 1] for x, y in traces]
                    )
                    ax.step(
                        grid,
                        np.median(values, axis=0),
                        where="post",
                        color=color,
                        label=method,
                        linewidth=1.8,
                    )
                ax.set(xlabel=label, ylabel="Best signed reward")
                ax.grid(axis="y", alpha=0.2)
        protocol, task, dimension, budget = key
        panels[0].legend(fontsize=8, ncol=2, frameon=False)
        fig.suptitle(
            f"{task.capitalize()} · {dimension} dimensions · {budget} queries ({protocol})"
        )
        slug = "-".join(key)
        path = output / f"{slug}-reward.png"
        fig.savefig(path, dpi=170)
        plt.close(fig)
        paths.append(str(path))

        if phases[key]:
            paths.append(str(_timing_plot(plt, phases[key], output / f"{slug}-timings.png")))
    return paths


def _timing_plot(plt, runs: dict, path: Path) -> Path:
    totals: dict = defaultdict(list)
    for (method, _), stages in sorted(runs.items()):
        totals[method].append(stages)
    totals_by_phase: dict[str, float] = defaultdict(float)
    for stages in runs.values():
        for phase, value in stages.items():
            totals_by_phase[phase] += value
    labels = sorted(totals_by_phase, key=totals_by_phase.get, reverse=True)[:8]
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    left = np.zeros(len(totals))
    for phase in labels + ["other measured stages"]:
        values = []
        for stages in totals.values():
            if phase in labels:
                values.append(np.mean([r.get(phase, 0) for r in stages]))
            else:
                values.append(
                    np.mean([sum(v for k, v in r.items() if k not in labels) for r in stages])
                )
        ax.barh(list(totals), values, left=left, label=phase.replace("_", " "))
        left += values
    ax.invert_yaxis()
    ax.set(xlabel="Mean measured stage time per trial (s)")
    ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path
