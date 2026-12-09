"""Training for batched surrogates and straight-path flow matching."""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn

from .config import FlowConfig, SurrogateConfig
from .models import Ensemble, Velocity, frozen
from .runtime import RandomStreams
from .weights import multinomial, normalized


def flow_matching_loss(
    model: nn.Module, source: Tensor, endpoint: Tensor, time: Tensor, weights: Tensor | None = None
) -> Tensor:
    """For supplied weights, evaluate an expectation over an already-normalized pool."""
    if source.ndim != 2 or endpoint.shape != source.shape or time.shape != (len(source), 1):
        raise ValueError("CFM expects [n,d] source/endpoints and [n,1] times")
    prediction = model(torch.lerp(source, endpoint, time), time)
    losses = (prediction - (endpoint - source)).square().mean(-1)
    return losses.mean() if weights is None else (weights * losses).sum()


def _match_endpoints(source: Tensor, endpoint: Tensor) -> Tensor:
    from scipy.optimize import linear_sum_assignment

    cost = torch.cdist(source, endpoint).square().cpu().numpy()
    _, indices = linear_sum_assignment(cost)
    return endpoint[torch.as_tensor(indices, device=endpoint.device)]


def fit_velocity(
    dim: int,
    config: FlowConfig,
    streams: RandomStreams,
    label: str,
    endpoints: Tensor,
    endpoint_log_weights: Tensor,
    updates: int,
    *,
    previous: Velocity | None = None,
    source: Tensor | None = None,
    source_log_weights: Tensor | None = None,
    endpoint_noise: float = 0.0,
) -> tuple[Velocity, float | None]:
    if (source is None) != (source_log_weights is None):
        raise ValueError("Supply both empirical CFM source positions and source weights")
    if previous is None:
        model = streams.make_model(f"{label}-init", lambda: Velocity(dim, config))
        model.to(dtype=endpoints.dtype)
    else:
        model = copy.deepcopy(previous)
    model.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    rng = streams.get(f"{label}-fit")
    shape = (config.batch_size, dim)
    options = {"dtype": endpoints.dtype, "device": endpoints.device, "generator": rng}
    endpoint_indices = (
        multinomial(endpoint_log_weights, updates * config.batch_size, rng).reshape(
            updates, config.batch_size
        )
        if updates
        else None
    )
    source_indices = None
    if source is not None and updates:
        source_indices = multinomial(source_log_weights, updates * config.batch_size, rng).reshape(
            updates, config.batch_size
        )
    loss = None
    for step in range(updates):
        x0 = torch.randn(shape, **options) if source is None else source[source_indices[step]]
        x1 = endpoints[endpoint_indices[step]]
        if endpoint_noise:
            x1 = x1 + endpoint_noise * torch.randn(shape, **options)
        if config.coupling == "ot":
            x1 = _match_endpoints(x0, x1)
        time = torch.rand((config.batch_size, 1), **options)
        loss = flow_matching_loss(model, x0, x1, time)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    if loss is not None and not torch.isfinite(loss):
        raise FloatingPointError(f"{label} CFM loss became nonfinite")
    return frozen(model), None if loss is None else float(loss.detach())


def fit_ensemble(
    x: Tensor,
    y: Tensor,
    config: SurrogateConfig,
    streams: RandomStreams,
    updates: int,
    previous: Ensemble | None,
) -> tuple[Ensemble, dict]:
    if previous is None:
        model = streams.make_model("surrogate-init", lambda: Ensemble(x.shape[1], config))
    else:
        model = copy.deepcopy(previous)
    model.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    rng = streams.get("surrogate-fit")
    holdout_count = min(len(x) - 1, int(len(x) * config.holdout_fraction))
    order = torch.randperm(len(x), device=x.device, generator=rng)
    holdout = order[:holdout_count]
    train = order[holdout_count:]
    size = len(train)
    if config.bootstrap:
        bootstrap = torch.randint(size, (config.members, size), device=x.device, generator=rng)
        chosen = train[bootstrap]
    else:
        chosen = train.expand(config.members, -1)
    values = y[chosen]
    weights = (config.reward_weight_alpha * values.double()).softmax(dim=-1)
    loss = None
    for _ in range(updates):
        slots = torch.multinomial(weights, config.batch_size, generator=rng, replacement=True)
        indices = torch.gather(chosen, 1, slots)
        predictions = model(x[indices])
        loss = (predictions - y[indices]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    if loss is not None and not torch.isfinite(loss):
        raise FloatingPointError("Surrogate loss became nonfinite")
    metrics = {
        "surrogate_updates": updates,
        "surrogate_loss": None if loss is None else float(loss.detach()),
    }
    frozen(model)
    if holdout_count:
        with torch.no_grad():
            mean, spread = model.statistics(x[holdout])
            error = mean - y[holdout]
            metrics["round_holdout_rmse_standardized"] = float(error.square().mean().sqrt())
            metrics["round_holdout_95pct_fraction"] = float(
                (error.abs() <= 1.96 * spread).float().mean()
            )
    return model, metrics


def reward_log_weights(y: Tensor, alpha: float) -> Tensor:
    return normalized(alpha * y.double())
