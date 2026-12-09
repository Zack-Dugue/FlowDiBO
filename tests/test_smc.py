import pytest
import torch

from flowdibo.analytic import Gaussian, make_case
from flowdibo.config import make_config
from flowdibo.particles import Particles
from flowdibo.runtime import RandomStreams, StageTimer
from flowdibo.smc import anneal, random_walk_mh, transport_increment

DEVICE = torch.device("cpu")
DTYPE = torch.float64


def test_corrected_affine_map_has_zero_increment_for_normalized_targets():
    old = Gaussian(torch.zeros(2, dtype=DTYPE), torch.eye(2, dtype=DTYPE))
    scales = torch.tensor([1.7, 0.62], dtype=DTYPE)
    mean = torch.tensor([2.0, -1.0], dtype=DTYPE)
    new = Gaussian(mean, torch.diag(scales.square()))
    x = old.sample(100, torch.Generator().manual_seed(0))
    logdet = scales.log().sum().expand(len(x))
    increment = transport_increment(x, x * scales + mean, logdet, old.log_prob, new.log_prob)
    torch.testing.assert_close(increment, torch.zeros(len(x), dtype=DTYPE), atol=1e-10, rtol=0)


def test_identity_transport_matches_ordinary_smc():
    cfg = make_config(
        {
            "method": "seq_transport_smc",
            "prior": {"family": "normal"},
            "particles": {
                "adaptive_tempering": False,
                "fixed_bridges": 3,
                "transport_updates": 0,
                "mh_steps": 0,
                "resample_ess_fraction": 0.0,
            },
            "flow": {"width": 8, "batch_size": 8},
        }
    )
    old, new = make_case("quadratic_tilt", DEVICE, 1)
    streams = RandomStreams(123, DEVICE)
    x = Particles.create(old.exact.sample(256, streams.get("test")), 0)
    train = Particles.create(old.exact.sample(256, streams.get("train")), 0)
    out = anneal(x, old.density, new.density, 1, cfg, streams, StageTimer(DEVICE), training=train)
    expected = x.reweight(new.density(x.positions) - old.density(x.positions))
    assert out.converged and out.inference.stage == 1
    torch.testing.assert_close(out.inference.positions, x.positions, rtol=0, atol=0)
    torch.testing.assert_close(out.inference.log_weights, expected.log_weights, atol=1e-11, rtol=0)


@pytest.mark.parametrize("seed", [31, 45, 52])
def test_gaussian_smc_moments_and_normalizer(seed):
    cfg = make_config(
        {
            "method": "seq_smc",
            "prior": {"family": "normal"},
            "particles": {"adaptive_tempering": False, "fixed_bridges": 4, "mh_steps": 1},
        }
    )
    old, new = make_case("gaussian_tilt", DEVICE, 1)
    streams = RandomStreams(seed, DEVICE)
    bank = Particles.create(old.exact.sample(6000, streams.get("old")), 0)
    result = anneal(bank, old.density, new.density, 1, cfg, streams, StageTimer(DEVICE))
    assert result.converged
    observed = result.inference
    weights = observed.log_weights.exp()
    mean = weights @ observed.positions
    torch.testing.assert_close(mean, new.exact.mean, atol=0.055, rtol=0)
    assert result.metrics["log_normalizer_ratio"] == pytest.approx(
        new.log_normalizer - old.log_normalizer, abs=0.035
    )


def test_random_walk_mh_retains_stationary_gaussian():
    gaussian = Gaussian(
        torch.tensor([0.5, -0.4], dtype=DTYPE),
        torch.tensor([[1.0, 0.38], [0.38, 0.8]], dtype=DTYPE),
    )
    rng = torch.Generator().manual_seed(42)
    initial = gaussian.sample(30000, rng)
    result, acceptance = random_walk_mh(initial, gaussian.log_prob, 5, 0.9, rng)
    assert 0.35 < acceptance < 0.75
    torch.testing.assert_close(result.mean(0), gaussian.mean, atol=0.022, rtol=0)
    torch.testing.assert_close(result.T.cov(), gaussian.covariance, atol=0.026, rtol=0)
    to = torch.flip(initial[:100], dims=(0,))
    log_x, log_y = gaussian.log_prob(initial[:100]), gaussian.log_prob(to)
    torch.testing.assert_close(
        log_x + (log_y - log_x).clamp(max=0), log_y + (log_x - log_y).clamp(max=0)
    )


def test_bridge_limit_is_explicit():
    cfg = make_config(
        {
            "method": "seq_smc",
            "prior": {"family": "normal"},
            "particles": {
                "adaptive_tempering": True,
                "conditional_ess_fraction": 0.99,
                "max_bridges": 1,
                "mh_steps": 0,
            },
        }
    )
    old, new = make_case("mixture_reversal", DEVICE, 3)
    streams = RandomStreams(12, DEVICE)
    inference = Particles.create(old.exact.sample(512, streams.get("test")), 0)
    result = anneal(inference, old.density, new.density, 1, cfg, streams, StageTimer(DEVICE))
    assert not result.converged
    assert result.inference.stage < 1
    assert result.metrics["log_normalizer_ratio"] is None
