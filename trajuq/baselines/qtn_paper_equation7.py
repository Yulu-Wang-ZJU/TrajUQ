"""Semantic Rényi-2 baseline with a Bernoulli KL penalty scaled by inverse uncertainty."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.optimize import brentq


PROBABILITY_EPS = 1e-15


def bernoulli_kl(p_hat: float, probability: float) -> float:
    """Full Bernoulli KL(p_hat || probability), including both outcomes."""

    p = float(np.clip(p_hat, PROBABILITY_EPS, 1.0 - PROBABILITY_EPS))
    q = float(np.clip(probability, PROBABILITY_EPS, 1.0 - PROBABILITY_EPS))
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def equation7_objective(p_hat: float, probability: float, uq_value: float, lambda_value: float) -> float:
    """Published binary Renyi-2 entropy minus inverse-UQ KL penalty."""

    p = float(np.clip(p_hat, PROBABILITY_EPS, 1.0 - PROBABILITY_EPS))
    q = float(np.clip(probability, PROBABILITY_EPS, 1.0 - PROBABILITY_EPS))
    uq = float(uq_value)
    lam = float(lambda_value)
    if not np.isfinite([p, q, uq, lam]).all() or uq < 0.0 or lam <= 0.0:
        raise ValueError("Eq.7 inputs must be finite with UQ>=0 and lambda>0")
    if uq == 0.0:
        return -math.log(p * p + (1.0 - p) ** 2) if p == q else -math.inf
    return -math.log(p * p + (1.0 - p) ** 2) - (lam / uq) * bernoulli_kl(p, q)


def _objective_derivative(p_hat: float, probability: float, penalty: float) -> float:
    p = float(p_hat)
    q = float(probability)
    denominator = p * p + (1.0 - p) ** 2
    entropy_derivative = (2.0 - 4.0 * p) / denominator
    kl_derivative = math.log(p / (1.0 - p)) - math.log(q / (1.0 - q))
    return entropy_derivative - penalty * kl_derivative


def maximize_equation7(probability: float, uq_value: float, lambda_value: float) -> float:
    """Return the unique global Eq.7 maximizer by a deterministic root solve.

    The objective is strictly concave on (0,1): binary Renyi-2 entropy is
    concave there and ``-lambda/UQ * KL`` is strictly concave.  Its derivative
    tends to +infinity and -infinity at the two boundaries, so Brent's fixed
    bracket returns the unique global maximizer.  UQ=0 is the KL-dominated
    limit. At or below PROBABILITY_EPS the function returns the clipped probability.
    """

    q = float(np.clip(probability, PROBABILITY_EPS, 1.0 - PROBABILITY_EPS))
    uq = float(uq_value)
    lam = float(lambda_value)
    if not np.isfinite([q, uq, lam]).all() or uq < 0.0 or lam <= 0.0:
        raise ValueError("Eq.7 inputs must be finite with UQ>=0 and lambda>0")
    if uq <= PROBABILITY_EPS:
        return q
    penalty = lam / uq
    lower = PROBABILITY_EPS
    upper = 1.0 - PROBABILITY_EPS
    return float(brentq(_objective_derivative, lower, upper, args=(q, penalty), xtol=1e-14, rtol=1e-14, maxiter=200))


def normalize_uq(values: Sequence[float]) -> np.ndarray:
    uq = np.asarray(values, dtype=np.float64)
    if uq.ndim != 1 or not np.isfinite(uq).all() or np.any(uq < 0.0):
        raise ValueError("QTN response UQ must be a finite nonnegative vector")
    span = float(uq.max() - uq.min())
    if span == 0.0:
        return np.zeros_like(uq)
    return (uq - uq.min()) / span


def adjusted_semantic_renyi2(
    sequence_nll: Sequence[float],
    response_uq: Sequence[float],
    semantic_ids: Sequence[int],
    lambda_value: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Apply Eq.7 per sequence, renormalize, cluster, and return semantic H2."""

    nll = np.asarray(sequence_nll, dtype=np.float64)
    uq = normalize_uq(response_uq)
    ids = np.asarray(semantic_ids, dtype=np.int64)
    if nll.ndim != 1 or len(nll) == 0 or nll.shape != uq.shape or ids.shape != nll.shape:
        raise ValueError("Eq.7 sequence inputs must be nonempty aligned vectors")
    if not np.isfinite(nll).all() or np.any(nll < 0.0):
        raise ValueError("sequence NLL must be finite and nonnegative")
    unique = np.unique(ids)
    if not np.array_equal(unique, np.arange(len(unique), dtype=np.int64)):
        raise ValueError("semantic ids must be contiguous from zero")
    probabilities = np.exp(-nll)
    adjusted = np.asarray(
        [maximize_equation7(probability, uq_value, lambda_value) for probability, uq_value in zip(probabilities, uq, strict=True)],
        dtype=np.float64,
    )
    adjusted /= adjusted.sum()
    semantic = np.bincount(ids, weights=adjusted, minlength=len(unique)).astype(np.float64)
    entropy = -math.log(float(np.sum(semantic * semantic)))
    return entropy, adjusted, semantic
