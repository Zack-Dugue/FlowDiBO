"""Command-line entry points for experiments, analytic checks, and baselines."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .analytic import CASES
from .config import METHODS, load_config
from .diagnostics import SAMPLERS, sample_test
from .experiments import (
    launch_node,
    make_dibo_manifest,
    make_manifest,
    manifest_trial,
    read_manifest,
)
from .reporting import aggregate, plot
from .runner import run
from .storage import json_file
from .upstream import run_dibo


def _csv(value: str) -> list[str]:
    fields = [part.strip() for part in value.split(",")]
    if not all(fields):
        raise ValueError("Comma-separated lists cannot have empty entries")
    return fields


def _seeds(value: str) -> list[int]:
    result = []
    for part in _csv(value):
        if ":" in part:
            start, end = (int(i) for i in part.split(":"))
            result.extend(range(start, end))
        else:
            result.append(int(part))
    if not result or len(result) != len(set(result)):
        raise ValueError("Choose at least one unique seed")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flowdibo", description=__doc__)
    parser.add_argument("--debug", action="store_true", help="Show exception tracebacks")
    sub = parser.add_subparsers(dest="command", required=True)

    single = sub.add_parser("run", help="Run one online black-box optimization trial")
    single.add_argument("--config", type=Path, required=True)
    single.add_argument("--method", choices=METHODS)
    single.add_argument("--seed", type=int)
    single.add_argument("--device")
    single.add_argument("--output", type=Path)
    single.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    single.add_argument("--resume", action="store_true")
    single.add_argument(
        "--stop-after-round",
        type=int,
        help="Pause after committing this round (initial design is 0)",
    )
    single.add_argument("--dry-run", action="store_true")

    sweep = sub.add_parser(
        "sweep", help="Write a paired trial manifest, optionally running the trials serially"
    )
    sweep.add_argument("--config", type=Path, required=True)
    sweep.add_argument("--methods", required=True)
    sweep.add_argument(
        "--seeds", default="0:4", help="Comma-separated seeds and/or Python-style start:end ranges"
    )
    sweep.add_argument("--tasks", help="Comma-separated name:dimension pairs")
    sweep.add_argument("--device")
    sweep.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    sweep.add_argument("--output", type=Path, required=True)
    sweep.add_argument("--manifest", type=Path)
    sweep.add_argument("--execute", action="store_true")
    sweep.add_argument("--resume", action="store_true")
    sweep.add_argument("--dry-run", action="store_true")

    trial = sub.add_parser("run-manifest", help="Run one trial by zero-based manifest index")
    trial.add_argument("--manifest", type=Path, required=True)
    trial.add_argument("--index", type=int, required=True)
    trial.add_argument("--device")
    trial.add_argument("--resume", action="store_true")
    trial.add_argument("--dry-run", action="store_true")

    node = sub.add_parser("launch-node", help="Dispatch manifest trials to independent GPU workers")
    node.add_argument("--manifest", type=Path, required=True)
    node.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    node.add_argument("--gpus", type=int, default=8)
    node.add_argument("--workers", type=int, default=1, help="Worker count for CPU dispatch")
    node.add_argument("--resume", action="store_true")

    diagnostic = sub.add_parser(
        "sample-test", help="Compare a sampler with a known target distribution"
    )
    diagnostic.add_argument("--case", choices=CASES, required=True)
    diagnostic.add_argument("--method", choices=SAMPLERS, default="prior_is")
    diagnostic.add_argument("--config", type=Path)
    diagnostic.add_argument("--device")
    diagnostic.add_argument("--seed", type=int)
    diagnostic.add_argument("--drift", type=float, default=1.0)
    diagnostic.add_argument("--old-init", choices=("exact", "is"), default="exact")
    diagnostic.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    diagnostic.add_argument("--output", type=Path)

    stats = sub.add_parser("aggregate", help="Export CSV curves, timings and paired comparisons")
    stats.add_argument("--runs-dir", type=Path, required=True)
    stats.add_argument("--output", type=Path, required=True)
    stats.add_argument("--reference", default="seq_resample")
    stats.add_argument("--bootstrap-replicates", type=int, default=2000)

    matched = sub.add_parser(
        "matched-dibo", help="Compare DiBO RTB and CFM on a shared diffusion posterior"
    )
    matched.add_argument("--config", type=Path, required=True)
    matched.add_argument("--checkout")
    matched.add_argument("--case", choices=CASES, default="gaussian_tilt")
    matched.add_argument("--seed", type=int)
    matched.add_argument("--device")
    matched.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    matched.add_argument("--diffusion-steps", type=int, default=30)
    matched.add_argument("--width", type=int, default=256)
    matched.add_argument("--prior-updates", type=int, default=300)
    matched.add_argument("--rtb-updates", type=int, default=500)
    matched.add_argument("--rtb-mode", choices=("on", "off", "both"), default="both")
    matched.add_argument("--reference-count", type=int, default=32768)
    matched.add_argument("--beta", type=float, default=1.0)
    matched.add_argument("--output", type=Path)

    charts = sub.add_parser("plot", help="Plot the output of aggregate")
    charts.add_argument("--input", type=Path, required=True)
    charts.add_argument("--output", type=Path, required=True)

    dibo = sub.add_parser(
        "dibo-run", help="Run the pinned upstream DiBO or a documented parameter-reuse ablation"
    )
    dibo.add_argument("--config", type=Path, required=True, help="Upstream CLI settings in YAML")
    dibo.add_argument("--checkout")
    dibo.add_argument(
        "--python", default=sys.executable, help="Interpreter with upstream dependencies"
    )
    dibo.add_argument("--output", type=Path)
    dibo.add_argument("--seed", type=int, default=0)
    dibo.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    dibo.add_argument("--threads", type=int, default=4)
    dibo.add_argument("--warm", help="Reuse any of proxy,prior,posterior across rounds")
    dibo.add_argument("--dry-run", action="store_true")

    upstream = sub.add_parser(
        "dibo-sweep", help="Write a manifest for pinned DiBO and optional warm-start trials"
    )
    upstream.add_argument("--config", type=Path, required=True)
    upstream.add_argument("--checkout")
    upstream.add_argument("--python", default=sys.executable)
    upstream.add_argument("--output", type=Path, required=True)
    upstream.add_argument("--manifest", type=Path)
    upstream.add_argument("--seeds", default="0:4")
    upstream.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    upstream.add_argument("--threads", type=int, default=4)
    upstream.add_argument(
        "--warm", help="Include a paired warm-start variant using any of proxy,prior,posterior"
    )
    upstream.add_argument("--execute", action="store_true")
    upstream.add_argument("--resume", action="store_true")
    upstream.add_argument("--dry-run", action="store_true")
    return parser


def _run_sweep(args: argparse.Namespace) -> dict:
    methods = _csv(args.methods)
    seeds = _seeds(args.seeds)
    tasks = _csv(args.tasks) if args.tasks else []
    manifest = make_manifest(args.config, methods, seeds, tasks, args.output, args.set, args.device)
    return _dispatch_manifest(args, manifest)


def _dispatch_manifest(args: argparse.Namespace, manifest: dict) -> dict:
    if args.dry_run:
        return manifest
    path = (args.manifest or args.output / "manifest.json").resolve()
    if path.is_file() and read_manifest(path) != manifest:
        raise FileExistsError(f"{path} contains a different trial manifest")
    json_file(path, manifest)
    if args.execute:
        for trial in manifest["trials"]:
            summary = manifest_trial(manifest, trial["index"], args.device, args.resume, False)
            print(json.dumps(summary, allow_nan=False), flush=True)
    return {"manifest": str(path), "trials": len(manifest["trials"]), "executed": args.execute}


def _dispatch(args: argparse.Namespace):
    command = args.command
    if command == "run":
        config = load_config(
            args.config, args.set, method=args.method, seed=args.seed, device=args.device
        )
        output = args.output or Path(
            "runs"
        ) / f"{config.task.name}-{config.task.dim}" / config.method / str(config.seed)
        if args.dry_run:
            return {
                "config": asdict(config),
                "output": str(output.resolve()),
                "budget": config.budget.total,
            }
        return run(config, output, resume=args.resume, stop_after_round=args.stop_after_round)
    if command == "sweep":
        return _run_sweep(args)
    if command == "run-manifest":
        return manifest_trial(
            read_manifest(args.manifest), args.index, args.device, args.resume, args.dry_run
        )
    if command == "launch-node":
        return launch_node(
            args.manifest,
            device=args.device,
            gpus=args.gpus,
            workers=args.workers,
            resume=args.resume,
        )
    if command == "sample-test":
        from .config import Config, make_config

        if args.config:
            config = load_config(args.config, args.set, seed=args.seed, device=args.device)
        elif args.set:
            raise ValueError("Use --config when overriding analytic settings with --set")
        else:
            config = make_config(
                {
                    "device": args.device or "cpu",
                    "seed": args.seed if args.seed is not None else Config().seed,
                }
            )
        return sample_test(
            config,
            args.case,
            args.method,
            drift=args.drift,
            old_init=args.old_init,
            output=args.output,
        )
    if command == "aggregate":
        return aggregate(
            args.runs_dir,
            args.output,
            reference=args.reference,
            replicates=args.bootstrap_replicates,
        )
    if command == "matched-dibo":
        from .matched_dibo import MatchedSettings, compare_samplers

        settings = MatchedSettings(
            prior_updates=args.prior_updates,
            rtb_updates=args.rtb_updates,
            width=args.width,
            diffusion_steps=args.diffusion_steps,
            rtb_mode=args.rtb_mode,
            reference_count=args.reference_count,
            beta=args.beta,
        )
        config = load_config(args.config, args.set, seed=args.seed, device=args.device)
        return compare_samplers(config, settings, args.case, args.checkout, args.output)
    if command == "plot":
        return plot(args.input, args.output)
    if command == "dibo-sweep":
        manifest = make_dibo_manifest(
            args.config,
            args.checkout,
            args.python,
            _seeds(args.seeds),
            args.output,
            args.device,
            args.threads,
            tuple(_csv(args.warm)) if args.warm else (),
        )
        return _dispatch_manifest(args, manifest)
    if command == "dibo-run":
        return run_dibo(
            args.config,
            args.checkout,
            args.output,
            python=args.python,
            seed=args.seed,
            device=args.device,
            threads=args.threads,
            warm=tuple(_csv(args.warm)) if args.warm else (),
            dry_run=args.dry_run,
        )
    raise ValueError(f"Unknown command {command}")


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = _dispatch(args)
    except (ValueError, RuntimeError, OSError, ImportError, IndexError) as exc:
        if args.debug:
            raise
        parser.exit(2, f"flowdibo: {exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
