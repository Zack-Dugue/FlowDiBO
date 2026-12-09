import math

import pytest
import torch

from flowdibo.config import FlowConfig
from flowdibo.data import Archive
from flowdibo.models import CouplingFlow, Velocity
from flowdibo.objectives import Observations, make_objective
from flowdibo.ode import integrate
from flowdibo.optimizer import make_optimizer
from flowdibo.runtime import RandomStreams, StageTimer
from flowdibo.targets import Prior, target_delta
from flowdibo.training import flow_matching_loss

DEVICE = torch.device("cpu")


def test_weighted_pool_matches_endpoint_resampling():
    end = torch.tensor([[1.0, 0.0], [-1.0, 3.0], [0.0, 2.0]], dtype=torch.float64)
    wt = torch.tensor([0.1, 0.6, 0.3], dtype=end.dtype)
    zero = torch.zeros_like(end)

    def field(x, t):
        return torch.zeros_like(x)

    weighted = flow_matching_loss(field, zero, end, zero[:, :1], wt)
    indices = torch.multinomial(
        wt, 60000, replacement=True, generator=torch.Generator().manual_seed(82)
    )
    actual = flow_matching_loss(field, zero[indices], end[indices], zero[indices, :1])
    assert float(weighted) == pytest.approx(float(actual), abs=0.025)
    v = Velocity(2, FlowConfig(width=12, layers=1, time_frequencies=4)).double()
    loss = flow_matching_loss(v, zero, end, zero[:, :1])
    loss.backward()
    assert loss.dtype == torch.float64
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in v.parameters())


@pytest.mark.parametrize("solver,order,nfe", [("euler", 1, 1), ("heun", 2, 2), ("rk4", 4, 4)])
def test_ode_convergence_work_and_reverse(solver, order, nfe):
    def field(x, t):
        return x

    x = torch.ones(3, 2, dtype=torch.float64)
    coarse, work = integrate(field, x, steps=8, solver=solver, chunk=2)
    fine, fine_work = integrate(field, x, steps=16, solver=solver)
    error_coarse, error_fine = abs(float(coarse[0, 0]) - math.e), abs(float(fine[0, 0]) - math.e)
    assert 0.8 * 2**order < error_coarse / error_fine < 1.1 * 2**order
    assert work.nfe == 16 * nfe
    assert work.sample_evaluations == 24 * nfe
    assert fine_work.nfe == 16 * nfe
    recovered, _ = integrate(field, fine, steps=16, solver=solver, start=1, end=0)
    assert abs(float(recovered[0, 0]) - 1) < (0.1 if order == 1 else 0.001)


@pytest.mark.parametrize("dim", [1, 3, 4])
def test_coupling_forward_inverse_and_logdet(dim):
    model = CouplingFlow(dim, 10, 4).double()
    rng = torch.Generator().manual_seed(56)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(0.1 * torch.randn(p.shape, generator=rng, dtype=p.dtype))
    base = torch.randn((6, dim), dtype=torch.float64, generator=rng)
    x, logdet = model(base)
    restored, inverse = model.inverse(x)
    torch.testing.assert_close(restored, base, atol=1e-10, rtol=0)
    torch.testing.assert_close(inverse, -logdet, atol=1e-10, rtol=0)
    jacobian = torch.autograd.functional.jacobian(lambda p: model(p[None])[0][0], base[0])
    torch.testing.assert_close(
        torch.linalg.slogdet(jacobian).logabsdet, logdet[0], atol=1e-10, rtol=0
    )


def test_prior_mixture_sampling_and_density(smoke_config):
    cfg = smoke_config("prior_is", "prior.family=realnvp", "prior.broad_mixture=0.25")
    prior = Prior(2, cfg).double()
    with torch.no_grad():
        prior.model.shift.fill_(1.5)
    x, work = prior.sample(30000, torch.Generator().manual_seed(4))
    torch.testing.assert_close(
        x.mean(0), torch.full((2,), 1.125, dtype=x.dtype), atol=0.025, rtol=0
    )
    assert work.nfe == 0
    expected = torch.logaddexp(
        math.log(0.75) - ((x - 1.5).square().sum(-1) + 2 * math.log(2 * math.pi)) / 2,
        math.log(0.25) - (x.square().sum(-1) + 2 * math.log(2 * math.pi)) / 2,
    )
    torch.testing.assert_close(prior.log_prob(x), expected, atol=1e-10, rtol=0)


def test_checkpointed_target_survives_retraining(smoke_config):
    config = smoke_config(
        "seq_smc", "prior.family=realnvp", "prior.update=adaptive", "prior.warm_start=true"
    )
    task = make_objective(config.task, config.seed)
    optimizer = make_optimizer(config, task.box, RandomStreams(0, DEVICE))
    archive = Archive(task.box.dim)
    x = task.box.sobol(config.budget.initial, 12)
    y = task.evaluate(x)
    archive.append(x, Observations(y, -y))
    optimizer.ask(archive, config.budget.batch, StageTimer(DEVICE))
    old = optimizer.target
    test = torch.tensor([[0.1, -0.7], [-0.2, 0.1]])
    before = old.log_density(test)
    scale = optimizer.scale
    next_x = task.box.sobol(5, 14)
    next_y = task.evaluate(next_x)
    archive.append(next_x, Observations(next_y, -next_y))
    optimizer.ask(archive, config.budget.batch, StageTimer(DEVICE))
    torch.testing.assert_close(old.log_density(test), before, rtol=0, atol=0)
    torch.testing.assert_close(
        target_delta(old, optimizer.target, test), optimizer.target.log_density(test) - before
    )
    assert optimizer.target.prior is not old.prior
    assert optimizer.scale is scale
