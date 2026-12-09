import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from flowdibo.config import TaskConfig
from flowdibo.objectives import make_objective
from flowdibo.upstream import UPSTREAM_REVISION, run_dibo

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = os.environ.get("FLOWDIBO_TEST_UPSTREAM")


@pytest.mark.parametrize("name", ["Ackley", "Rastrigin", "Levy", "Rosenbrock"])
def test_matched_synthetic_values(name):
    botorch = pytest.importorskip("botorch.test_functions")
    problem = make_objective(TaskConfig(name.lower(), 5, protocol="dibo"), 52)
    x = problem.box.sobol(64, 52, upstream=True)
    expectation = getattr(botorch, name)(dim=5).double()(x)
    torch.testing.assert_close(problem.evaluate(x), expectation, atol=1e-11, rtol=1e-12)


@pytest.mark.upstream
@pytest.mark.skipif(
    CHECKOUT is None, reason="Set FLOWDIBO_TEST_UPSTREAM to a pinned checkout with its dependencies"
)
@pytest.mark.parametrize("warm", [(), ("proxy", "prior", "posterior")])
def test_unmodified_upstream_launch_and_ledger(tmp_path, warm):
    summary = run_dibo(
        ROOT / "configs/paper_dibo/smoke.yaml",
        CHECKOUT,
        tmp_path,
        python=sys.executable,
        seed=0,
        device="cpu",
        threads=1,
        warm=warm,
    )
    assert summary["query_count"] == 12 and summary["upstream_revision"] == UPSTREAM_REVISION
    with np.load(tmp_path / "upstream_trace.npz") as trace:
        assert len(trace["event_time"]) == 3
        assert summary["best_signed_reward"] == float(trace["signed_rewards"].max())
        task = make_objective(TaskConfig("ackley", 2, protocol="dibo"), 0)
        x = task.box.sobol(8, 0, upstream=True)
        torch.testing.assert_close(task.box.to_unit(x), torch.from_numpy(trace["unit_designs"][:8]))
        torch.testing.assert_close(-task.evaluate(x), torch.from_numpy(trace["signed_rewards"][:8]))


@pytest.mark.upstream
@pytest.mark.skipif(
    CHECKOUT is None, reason="Set FLOWDIBO_TEST_UPSTREAM to a pinned checkout with its dependencies"
)
def test_rover_matches_upstream_and_saves_noise_rng(monkeypatch):
    monkeypatch.syspath_prepend(CHECKOUT)
    from baselines.functions.test_function import TestFunction

    np.random.seed(49)
    upstream = TestFunction("RoverPlanning", dim=100, n_init=3, seed=49, device="cpu")
    task = make_objective(TaskConfig("rover", 100, protocol="dibo", upstream_checkout=CHECKOUT), 49)
    x = task.box.sobol(3, 49, upstream=True)
    torch.testing.assert_close(task.evaluate(x), upstream.Y[:, 0])
    state = task.state_dict()
    first = task.evaluate(x)
    task.load_state_dict(state)
    torch.testing.assert_close(task.evaluate(x), first, atol=0, rtol=0)


@pytest.mark.upstream
@pytest.mark.skipif(
    CHECKOUT is None, reason="Set FLOWDIBO_TEST_UPSTREAM to a pinned checkout with its dependencies"
)
def test_shared_diffusion_target_uses_all_three_samplers(tmp_path, smoke_config):
    from flowdibo.matched_dibo import MatchedSettings, compare_samplers

    config = smoke_config("seq_fm", "flow.updates_initial=3", "flow.steps=2")
    settings = MatchedSettings(
        prior_updates=3, rtb_updates=4, diffusion_steps=4, width=16, reference_count=256
    )
    results = compare_samplers(
        config, settings, "gaussian_tilt", CHECKOUT, tmp_path / "result.json"
    )
    assert results["reference_is"]["ess"] > 1
    assert set(results["samplers"]) == {"prior_is", "fm_fresh", "dibo_rtb"}
    assert all(np.isfinite(metrics["mean_rmse"]) for metrics in results["samplers"].values())
    assert results["samplers"]["dibo_rtb"]["sample_nfe"] == 8
    assert results["samplers"]["fm_fresh"]["sample_nfe"] == 4


@pytest.mark.upstream
@pytest.mark.skipif(CHECKOUT is None, reason="Set FLOWDIBO_TEST_UPSTREAM to a pinned checkout")
def test_paired_dibo_manifest(tmp_path):
    from flowdibo.experiments import make_dibo_manifest, manifest_trial

    manifest = make_dibo_manifest(
        ROOT / "configs/paper_dibo/smoke.yaml",
        CHECKOUT,
        sys.executable,
        [0, 1],
        tmp_path,
        "cuda",
        1,
        ("prior", "posterior"),
    )
    assert len(manifest["trials"]) == 4
    for i, trial in enumerate(manifest["trials"]):
        dry = manifest_trial(manifest, i, "cpu", False, True)
        assert dry["seed"] == i // 2 and dry["device"] == "cpu"
        assert dry["warm"] == (["prior", "posterior"] if i % 2 else [])
        assert not Path(trial["output"]).exists()


def test_completed_manifest_requires_matching_upstream_settings(tmp_path):
    import json

    from flowdibo.experiments import manifest_trial

    profile = {"max_evals": 12}
    trial = dict(
        kind="dibo",
        output=str(tmp_path),
        seed=0,
        device="cpu",
        threads=1,
        warm=["prior"],
        profile=profile,
    )
    summary = dict(
        state="completed",
        upstream_settings=profile,
        upstream_revision=UPSTREAM_REVISION,
        seed=0,
        warm=["prior"],
        query_count=12,
    )
    for file, payload in [
        ("status.json", {"state": "completed"}),
        ("upstream_command.json", {"device": "cpu", "threads": 1}),
        ("summary.json", summary),
    ]:
        (tmp_path / file).write_text(json.dumps(payload))
    manifest = {"trials": [trial]}
    assert manifest_trial(manifest, 0, None, True, False) == summary
    trial["warm"] = ["posterior"]
    with pytest.raises(ValueError, match="differs from the requested trial"):
        manifest_trial(manifest, 0, None, True, False)
