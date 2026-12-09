import math

import pytest
import torch

from flowdibo.analytic import make_case
from flowdibo.weights import (
    bridge_step,
    conditional_size,
    effective_size,
    normalized,
    systematic,
    uniform_log_weights,
)

DTYPE = torch.float64


def test_normalization_and_ess_extremes():
    logits = torch.tensor([-1000.0, 1000.0, 999.0], dtype=DTYPE)
    weights = normalized(logits)
    torch.testing.assert_close(weights, normalized(logits + 1020))
    assert float(weights.exp().sum()) == pytest.approx(1)
    assert float(effective_size(normalized(torch.zeros(30)))) == pytest.approx(30)
    assert float(effective_size(normalized(torch.tensor([-torch.inf, 0.0])))) == pytest.approx(1)
    assert float(effective_size(weights)) < 2


@pytest.mark.parametrize("values", [[-torch.inf, -torch.inf], [1, torch.inf], [torch.nan, 0]])
def test_invalid_weights(values):
    with pytest.raises(ValueError, match="Log weights"):
        normalized(torch.tensor(values))


def test_cess_bisection_resolves_largest_step():
    log_weights = normalized(torch.linspace(-1, 1, 80, dtype=DTYPE))
    delta = torch.linspace(-9, 9, 80, dtype=DTYPE)
    fractions = [float(conditional_size(log_weights, delta, s)) for s in (0, 0.2, 0.4, 0.6, 1)]
    assert fractions == sorted(fractions, reverse=True)
    h = bridge_step(log_weights, delta, 1.0, 0.8)
    assert 0 < h < 1
    assert float(conditional_size(log_weights, delta, h)) == pytest.approx(
        0.8 * len(delta), abs=1e-6
    )
    assert bridge_step(log_weights, torch.zeros_like(delta), 1.0, 0.8) == 1.0
    assert torch.equal(
        systematic(uniform_log_weights(30, device=torch.device("cpu")), 30, torch.Generator()),
        torch.arange(30),
    )


@pytest.mark.parametrize("case", ["gaussian_tilt", "quadratic_tilt", "mixture_reversal"])
def test_analytic_density_and_normalizer(case):
    old, new = make_case(case, torch.device("cpu"), 1.0)
    for target in (old, new):
        x = target.prior.sample(100, torch.Generator().manual_seed(22))
        exact = target.exact.log_prob(x)
        difference = target.density(x) - exact
        torch.testing.assert_close(
            difference, torch.full_like(difference, target.log_normalizer), atol=1e-11, rtol=0
        )
    x = old.exact.sample(400, torch.Generator().manual_seed(2))
    log_ratio = new.density(x) - old.density(x)
    marginals = new.exact.log_prob(x) - old.exact.log_prob(x)
    torch.testing.assert_close(
        log_ratio - (new.log_normalizer - old.log_normalizer), marginals, atol=1e-11, rtol=0
    )


def test_quadrature_normalization_on_shifted_bounded_target():
    old, new = make_case("bounded_grid", torch.device("cpu"), 1.0)
    assert float(old.exact.mean[0]) < float(new.exact.mean[0])
    assert float(new.exact.weights.sum()) == pytest.approx(1)
    assert math.isfinite(new.log_normalizer)
