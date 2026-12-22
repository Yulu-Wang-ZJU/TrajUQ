from __future__ import annotations

from collections.abc import Sequence

import numpy as np


DEFAULT_HORIZONS = (8, 16, 32, 64)


def validate_horizons(horizons: Sequence[int]) -> tuple[int, ...]:
    values = tuple(int(value) for value in horizons)
    if not values or any(value <= 0 for value in values):
        raise ValueError("Likelihood horizons must be positive.")
    if any(left >= right for left, right in zip(values, values[1:])):
        raise ValueError("Likelihood horizons must be strictly increasing.")
    return values


def cumulative_horizon_nll(
    token_nll: Sequence[float] | np.ndarray,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
) -> dict[int, float]:
    values = np.asarray(token_nll, dtype=float).reshape(-1)
    if values.size == 0:
        raise ValueError("A continuation must contain at least one token.")
    if not np.isfinite(values).all():
        raise ValueError("Token negative log probabilities must be finite.")
    horizon_values = validate_horizons(horizons)
    cumulative = np.cumsum(values)
    return {
        horizon: float(cumulative[min(horizon, values.size) - 1] / min(horizon, values.size))
        for horizon in horizon_values
    }
