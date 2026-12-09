import json
from pathlib import Path

import numpy as np
import pytest
import torch

from flowdibo.cli import main
from flowdibo.config import P0_METHODS
from flowdibo.diagnostics import sample_test
from flowdibo.runner import run
from flowdibo.storage import torch_read

ROOT = Path(__file__).resolve().parents[1]


def test_sweep_cli_smoke_all_p0(tmp_path):
    config = ROOT / "configs/smoke.yaml"
    output = tmp_path / "runs"
    assert (
        main(
            [
                "sweep",
                "--config",
                str(config),
                "--output",
                str(output),
                "--seeds",
                "0",
                "--methods",
                ",".join(P0_METHODS),
                "--execute",
            ]
        )
        == 0
    )
    states = [
        torch_read(output / "rastrigin-2" / method / "0" / "checkpoints/latest.pt")
        for method in P0_METHODS
    ]
    first = states[0]["archive"]
    for state in states:
        archive = state["archive"]
        assert len(archive["reward"]) == 44
        torch.testing.assert_close(first["x"][:32], archive["x"][:32], rtol=0, atol=0)
        torch.testing.assert_close(first["raw"][:32], archive["raw"][:32], rtol=0, atol=0)
    results = tmp_path / "results"
    assert main(["aggregate", "--runs-dir", str(output), "--output", str(results)]) == 0
    assert main(["plot", "--input", str(results), "--output", str(results / "figures")]) == 0
    assert len(list((results / "figures").glob("*.png"))) == 2
    meta = json.loads((results / "aggregate.json").read_text())
    assert meta["completed"] == len(P0_METHODS)
    assert meta["observations"] == 44 * len(P0_METHODS)


@pytest.mark.parametrize(
    "method,overrides",
    [
        ("seq_resample_jitter", ()),
        ("seq_smc", ("prior.family=realnvp", "prior.update=adaptive")),
        ("seq_transport_smc", ("prior.family=realnvp",)),
        ("surrogate_multistart", ("selection.local_steps=2",)),
        ("cem", ()),
        ("cmaes", ()),
    ],
)
def test_additional_methods(tmp_path, smoke_config, method, overrides):
    config = smoke_config(method, *overrides)
    summary = run(config, tmp_path)
    assert np.isfinite(summary["best_signed_reward"])
    assert summary["query_count"] == config.budget.total


def test_turbo_smoke(tmp_path, smoke_config):
    pytest.importorskip("botorch")
    cfg = smoke_config("turbo", "classical.turbo_candidates=48", "budget.additional=4")
    assert run(cfg, tmp_path)["query_count"] == 36


def test_manifest_dry_run_and_cpu_worker_dispatch(tmp_path):
    config = ROOT / "configs/smoke.yaml"
    output = tmp_path / "dry"
    command = [
        "sweep",
        "--config",
        str(config),
        "--output",
        str(output),
        "--methods",
        "random,sobol",
        "--seeds",
        "0",
        "--set",
        "budget.additional=2",
    ]
    assert main([*command, "--dry-run"]) == 0
    assert not output.exists()
    assert main(command) == 0
    manifest = output / "manifest.json"
    assert (
        main(["launch-node", "--manifest", str(manifest), "--device", "cpu", "--workers", "2"]) == 0
    )
    for method in ("random", "sobol"):
        summary = json.loads((output / "rastrigin-2" / method / "0" / "summary.json").read_text())
        assert summary["query_count"] == 34


@pytest.mark.parametrize(
    "case,method",
    [
        ("gaussian_tilt", "prior_is"),
        ("quadratic_tilt", "seq_transport_smc"),
        ("mixture_reversal", "seq_smc"),
        ("bounded_grid", "seq_fm"),
    ],
)
def test_sample_harness(tmp_path, smoke_config, case, method):
    cfg = smoke_config("seq_fm", "particles.count=256", "particles.prior_proposal_count=768")
    metrics = sample_test(cfg, case, method, output=tmp_path)
    assert np.isfinite(metrics["mean_rmse"])
    assert np.isfinite(metrics["sliced_w2"])
    assert metrics["samples"] == 256
    assert (tmp_path / f"{case}-{method}-{cfg.seed}.png").is_file()


def test_severe_drift_has_visible_fallback(tmp_path, smoke_config):
    config = smoke_config(
        "seq_smc",
        "prior.family=normal",
        "acquisition.beta=2000",
        "particles.max_bridges=1",
        "particles.conditional_ess_fraction=0.99",
        "particles.adaptive_tempering=true",
    )
    run(config, tmp_path)
    log = [json.loads(line) for line in (tmp_path / "round_metrics.jsonl").read_text().splitlines()]
    assert any(row["fallback_count"] == 1 and not row["bridge_reached_target"] for row in log[1:])
