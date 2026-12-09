import csv
import json

import pytest
import torch

from flowdibo import runner
from flowdibo.objectives import BudgetOracle
from flowdibo.storage import RunStore, torch_read


def _read(path):
    with path.open(newline="") as data:
        return list(csv.DictReader(data))


@pytest.mark.parametrize(
    "method,extra",
    [
        ("seq_fm", ()),
        (
            "seq_transport_smc",
            ("prior.family=realnvp", "prior.update=adaptive", "prior.warm_start=true"),
        ),
    ],
)
def test_resume_exact_with_noise_and_partial_batch(tmp_path, smoke_config, method, extra):
    cfg = smoke_config(method, "budget.additional=10", "task.noise_std=0.25", *extra)
    uninterrupted = tmp_path / "uninterrupted"
    resumed = tmp_path / "resumed"
    runner.run(cfg, uninterrupted)
    assert runner.run(cfg, resumed, stop_after_round=1)["state"] == "paused"
    assert runner.run(cfg, resumed, resume=True)["query_count"] == 42
    a, b = [torch_read(path / "checkpoints/latest.pt") for path in (uninterrupted, resumed)]
    for key in ("x", "raw", "reward"):
        torch.testing.assert_close(a["archive"][key], b["archive"][key], rtol=0, atol=0)
    for key in ("positions", "log_weights", "ancestry"):
        torch.testing.assert_close(
            a["optimizer"]["inference"][key], b["optimizer"]["inference"][key], rtol=0, atol=0
        )
    calls = _read(resumed / "oracle_calls.csv")
    assert [int(row["query_index"]) for row in calls] == list(range(1, 43))
    assert sum(row["round"] == "3" for row in calls) == 2
    assert json.loads((resumed / "summary.json").read_text())["simple_regret"] is None


def test_receipt_recovers_without_repeated_oracle_calls(tmp_path, smoke_config, monkeypatch):
    cfg = smoke_config("seq_fm", "budget.additional=6")
    oracle = BudgetOracle.query
    commit = RunStore.save_checkpoint
    calls = []

    def record(self, x):
        calls.append(len(x))
        return oracle(self, x)

    def fail_once(self, state, keep):
        if state["round"] == 1:
            raise OSError("simulated failure before committing returned evaluations")
        return commit(self, state, keep)

    monkeypatch.setattr(BudgetOracle, "query", record)
    monkeypatch.setattr(RunStore, "save_checkpoint", fail_once)
    with pytest.raises(OSError, match="simulated failure"):
        runner.run(cfg, tmp_path)
    assert calls == [32, 4]
    assert torch_read(tmp_path / "checkpoints/pending.pt")["phase"] == "received"
    monkeypatch.setattr(RunStore, "save_checkpoint", commit)
    summary = runner.run(cfg, tmp_path, resume=True)
    assert calls == [32, 4, 2]
    assert summary["query_count"] == sum(calls) == cfg.budget.total
    assert not (tmp_path / "checkpoints/pending.pt").exists()
    assert (tmp_path / "diagnostics/particles_000001.pt").is_file()


def test_submitted_batch_without_receipt_cannot_be_replayed(tmp_path, smoke_config, monkeypatch):
    cfg = smoke_config("random")
    calls = []

    def fail(self, x):
        calls.append(len(x))
        raise RuntimeError("simulated interrupted oracle")

    monkeypatch.setattr(BudgetOracle, "query", fail)
    with pytest.raises(RuntimeError, match="interrupted oracle"):
        runner.run(cfg, tmp_path)
    with pytest.raises(RuntimeError, match="without a durable receipt"):
        runner.run(cfg, tmp_path, resume=True)
    assert calls == [32]


def test_completed_resume_repairs_logs(tmp_path, smoke_config):
    cfg = smoke_config("sobol", "budget.additional=2")
    baseline = runner.run(cfg, tmp_path)
    (tmp_path / "oracle_calls.csv").unlink()
    assert runner.run(cfg, tmp_path, resume=True) == baseline
    assert len(_read(tmp_path / "oracle_calls.csv")) == 34
    with pytest.raises(FileExistsError):
        runner.run(cfg, tmp_path)
    with pytest.raises(ValueError, match="original resolved configuration"):
        runner.run(smoke_config("sobol", "budget.additional=3"), tmp_path, resume=True)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize(
    "method,extra", [("seq_fm", ()), ("seq_transport_smc", ("prior.family=realnvp",))]
)
def test_cuda_smoke(tmp_path, smoke_config, method, extra):
    cfg = smoke_config(method, *extra, device="cuda")
    summary = runner.run(cfg, tmp_path)
    assert summary["query_count"] == cfg.budget.total
    assert json.loads((tmp_path / "environment.json").read_text())["gpu_memory"] > 0


def test_resume_with_paused_summary_after_final_commit(tmp_path, smoke_config, monkeypatch):
    cfg = smoke_config("sobol", "budget.additional=2")
    paused = runner.run(cfg, tmp_path, stop_after_round=0)
    completed = runner.run(cfg, tmp_path, resume=True)
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(paused))

    def unexpected_query(*args):
        pytest.fail("The final checkpoint already contains every evaluation")

    monkeypatch.setattr(BudgetOracle, "query", unexpected_query)
    recovered = runner.run(cfg, tmp_path, resume=True)
    for field in ("state", "last_round", "query_count", "best_signed_reward"):
        assert recovered[field] == completed[field]
    assert json.loads(summary_path.read_text()) == recovered
