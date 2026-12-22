"""Count-weighted AUROC and deterministic QTN penalty selection."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np


QTN_LAMBDAS = (5, 15, 25, 50, 75, 100)


def fractional_auroc(
    score: Iterable[float],
    failures: Iterable[float],
    trials: Iterable[float],
    weight: Iterable[float],
) -> float:
    s = np.asarray(score, dtype=np.float64)
    c = np.asarray(failures, dtype=np.float64)
    k = np.asarray(trials, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    if not (s.ndim == c.ndim == k.ndim == w.ndim == 1 and len(s) == len(c) == len(k) == len(w) > 0):
        raise ValueError("fractional AUROC inputs must be aligned nonempty vectors")
    if not all(np.isfinite(value).all() for value in (s, c, k, w)):
        raise ValueError("fractional AUROC inputs must be finite")
    if np.any(c < 0.0) or np.any(k <= 0.0) or np.any(c > k) or np.any(w < 0.0):
        raise ValueError("invalid count-binomial AUROC input")
    order = np.argsort(s, kind="mergesort")
    ordered = s[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    positive = np.add.reduceat((w * c)[order], starts)
    negative = np.add.reduceat((w * (k - c))[order], starts)
    total_positive = float(positive.sum())
    total_negative = float(negative.sum())
    if total_positive <= 0.0 or total_negative <= 0.0:
        raise ValueError("fractional AUROC requires positive and negative outcome mass")
    negative_before = np.cumsum(negative) - negative
    return float(np.sum(positive * (negative_before + 0.5 * negative)) / (total_positive * total_negative))


def select_qtn_lambda(
    scores_by_lambda: Mapping[int, Iterable[float]],
    failures: Iterable[float],
    trials: Iterable[float],
    weight: Iterable[float],
    *, strata: Iterable[np.ndarray],
) -> tuple[int, dict[int, float]]:
    if tuple(sorted(int(value) for value in scores_by_lambda)) != QTN_LAMBDAS:
        raise ValueError("QTN lambda candidates differ from the frozen grid")
    c, n, w = [np.asarray(x, dtype=float) for x in (failures, trials, weight)]
    total = 0.0
    auroc = dict.fromkeys(QTN_LAMBDAS, 0.0)
    for ids in strata:
        if np.dot(w[ids], c[ids]) <= 0 or np.dot(w[ids], n[ids] - c[ids]) <= 0:
            continue
        mass = float(np.dot(w[ids], n[ids]))
        for value in QTN_LAMBDAS:
            scores = np.asarray(scores_by_lambda[value])[ids]
            auroc[value] += mass * fractional_auroc(scores, c[ids], n[ids], w[ids])
        total += mass
    if total <= 0:
        raise ValueError("No eligible training stratum for SRE-UQ selection")
    auroc = {value: score / total for value, score in auroc.items()}
    best = max(auroc.values())
    selected = min(value for value in QTN_LAMBDAS if auroc[value] == best)
    return selected, auroc
