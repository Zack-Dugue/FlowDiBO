import pytest
import torch

from flowdibo.config import Config, TaskConfig, make_config
from flowdibo.objectives import FUNCTIONS, Box, BudgetOracle, Objective, make_objective


@pytest.mark.parametrize("name", list(FUNCTIONS))
def test_known_optimum_and_sign(name):
    task = make_objective(TaskConfig(name=name, dim=4), 0)
    x = torch.zeros((1, 4), dtype=torch.float64)
    if name == "mixture":
        x[0, 0] = -1.5
    elif name in {"rosenbrock", "levy"}:
        x.fill_(1)
    oracle = BudgetOracle(task, 1, 0, torch.Generator().manual_seed(0))
    observations = oracle.query(x)
    assert float(observations.reward[0]) == pytest.approx(oracle.signed_optimum, abs=1e-12)
    assert torch.equal(
        observations.reward, -observations.raw if task.minimize else observations.raw
    )
    assert oracle.remaining == 0


def test_box_jacobian_and_round_trip():
    box = Box(torch.tensor([-2.0, 3.0]), torch.tensor([5.0, 10.0]))
    z = torch.tensor([0.7, -1.1], dtype=torch.float64, requires_grad=True)
    x = box.decode(z)
    recovered, clip_count = box.encode(x.unsqueeze(0))
    torch.testing.assert_close(recovered[0], z, atol=1e-12, rtol=0)
    jacobian = torch.autograd.functional.jacobian(box.decode, z)
    torch.testing.assert_close(torch.linalg.slogdet(jacobian).logabsdet, box.log_abs_det_decode(z))
    assert clip_count == 0
    assert box.encode(box.lower.unsqueeze(0))[1] == box.dim


def test_rotation_and_shift_reproducible():
    config = TaskConfig("quadratic", 5, shift_seed=22, rotate=True)
    problem = make_objective(config, 0)
    same_problem = make_objective(config, 1)
    x = problem.box.sobol(12, 0)
    torch.testing.assert_close(problem.evaluate(x), same_problem.evaluate(x))
    different = make_objective(TaskConfig("quadratic", 5, shift_seed=23, rotate=True), 0)
    assert not torch.allclose(problem.evaluate(x), different.evaluate(x))
    assert not torch.equal(x, problem.box.sobol(12, 1))


def test_budget_and_input_errors_do_not_call_oracle():
    box = Box(torch.zeros(2), torch.ones(2))
    calls = []

    def metric(x):
        calls.append(len(x))
        return x.sum(-1)

    oracle = BudgetOracle(Objective(box, metric, False, 2.0), 3, 0, torch.Generator())
    for bad in (torch.ones((1, 3)), torch.full((1, 2), -1.0), torch.full((1, 2), torch.nan)):
        with pytest.raises(ValueError):
            oracle.query(bad)
    assert not calls and oracle.used == 0
    oracle.query(torch.zeros((2, 2)))
    with pytest.raises(ValueError, match="only 1 remaining"):
        oracle.query(torch.zeros((2, 2)))
    oracle.query(torch.ones((1, 2)))
    assert calls == [2, 1]
    assert oracle.remaining == 0


def test_configuration_rejects_wrong_density_and_types():
    with pytest.raises(ValueError, match="requires prior.update=fixed"):
        make_config({"method": "seq_fm", "prior": {"update": "adaptive"}})
    with pytest.raises(ValueError, match="requires a prior log density"):
        make_config({"method": "seq_smc"})
    with pytest.raises(ValueError, match="requires a prior log density"):
        make_config({"method": "fm_warm", "selection": {"name": "top_log_target"}})
    with pytest.raises(ValueError, match="invalid value"):
        make_config({"flow": {"batch_size": True}})
    with pytest.raises(ValueError, match="Unknown config"):
        make_config({"flow": {"psets": 5}})
    Config().validate()
