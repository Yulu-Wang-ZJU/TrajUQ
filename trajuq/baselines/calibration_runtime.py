"""Positive-slope calibration for training-side scores.

This module is deliberately data-agnostic.  It neither opens experiment files nor
chooses folds.  Callers supply the allowed training/OOF rows explicitly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


EPS = 1e-12
NLL_TOLERANCE = 1e-4
METHODS = ("Identity", "Temperature", "positive-slope Platt")
COMPLEXITY = {"Identity": 0, "Temperature": 1, "positive-slope Platt": 2}


@dataclass(frozen=True)
class CalibrationFit:
    method: str
    intercept: float
    slope: float
    optimizer_success: bool
    optimizer_status: int
    optimizer_message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationSelection:
    selected_method: str
    selected_fit: CalibrationFit
    oof_nll: dict[str, float]
    oof_brier: dict[str, float]
    candidate_fits: dict[str, tuple[CalibrationFit, ...]]

    def to_dict(self) -> dict[str, object]:
        return {
            "selected_method": self.selected_method,
            "selected_fit": self.selected_fit.to_dict(),
            "oof_nll": self.oof_nll,
            "oof_brier": self.oof_brier,
            "candidate_fits": {
                name: [fit.to_dict() for fit in fits]
                for name, fits in self.candidate_fits.items()
            },
        }


def _arrays(
    score: Iterable[float],
    failures: Iterable[float],
    trials: Iterable[float],
    weight: Iterable[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = np.asarray(score, dtype=np.float64)
    c = np.asarray(failures, dtype=np.float64)
    k = np.asarray(trials, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    if not (s.ndim == c.ndim == k.ndim == w.ndim == 1):
        raise ValueError("calibration inputs must be one-dimensional")
    if not (len(s) == len(c) == len(k) == len(w)) or len(s) == 0:
        raise ValueError("calibration inputs must have equal positive length")
    if not all(np.isfinite(x).all() for x in (s, c, k, w)):
        raise ValueError("calibration inputs must be finite")
    if np.any(k <= 0.0) or np.any(c < 0.0) or np.any(c > k):
        raise ValueError("count-binomial targets require 0 <= failures <= trials and trials > 0")
    if np.any(w < 0.0) or not float(w.sum()) > 0.0:
        raise ValueError("calibration weights must be nonnegative with positive total")
    return s, c, k, w


def probability_to_score(probability: Iterable[float]) -> np.ndarray:
    """Map a native probability to the frozen logit score coordinate."""
    q = np.asarray(probability, dtype=np.float64)
    if q.ndim != 1 or not np.isfinite(q).all():
        raise ValueError("native probabilities must be a finite vector")
    q = np.clip(q, EPS, 1.0 - EPS)
    return np.log(q) - np.log1p(-q)


def predict_probability(fit: CalibrationFit, score: Iterable[float]) -> np.ndarray:
    s = np.asarray(score, dtype=np.float64)
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("calibration scores must be a finite vector")
    if not np.isfinite(fit.intercept) or not np.isfinite(fit.slope) or fit.slope <= 0.0:
        raise ValueError("calibration fit must have a finite positive slope")
    return expit(fit.intercept + fit.slope * s)


def weighted_count_binomial_nll(
    probability: Iterable[float],
    failures: Iterable[float],
    trials: Iterable[float],
    weight: Iterable[float],
) -> float:
    p = np.asarray(probability, dtype=np.float64)
    _, c, k, w = _arrays(np.zeros_like(p), failures, trials, weight)
    if p.ndim != 1 or len(p) != len(c) or not np.isfinite(p).all():
        raise ValueError("probability must be a finite vector matching targets")
    p = np.clip(p, EPS, 1.0 - EPS)
    loss = -(c * np.log(p) + (k - c) * np.log1p(-p))
    return float(np.dot(w, loss) / np.dot(w, k))


def weighted_brier(
    probability: Iterable[float],
    failures: Iterable[float],
    trials: Iterable[float],
    weight: Iterable[float],
) -> float:
    p = np.asarray(probability, dtype=np.float64)
    _, c, k, w = _arrays(np.zeros_like(p), failures, trials, weight)
    if p.ndim != 1 or len(p) != len(c) or not np.isfinite(p).all():
        raise ValueError("probability must be a finite vector matching targets")
    # Expected branch-outcome Brier, exactly equivalent to expanding each C/K
    # row into C failures and K-C successes.
    loss = c * (1.0 - p) ** 2 + (k - c) * p**2
    return float(np.dot(w, loss) / np.dot(w, k))


def _objective_gradient(
    theta: np.ndarray,
    method: str,
    score: np.ndarray,
    failures: np.ndarray,
    trials: np.ndarray,
    weight: np.ndarray,
) -> tuple[float, np.ndarray]:
    if method == "Temperature":
        intercept = 0.0
        # The frozen optimization coordinate is log(T), hence d(s/T)/dlog(T)=-s/T.
        slope = float(np.exp(-theta[0]))
        design = (-slope * score)[:, None]
    elif method == "positive-slope Platt":
        intercept = float(theta[0])
        slope = float(np.exp(theta[1]))
        design = np.column_stack((np.ones_like(score), slope * score))
    else:
        raise ValueError(f"unsupported optimized calibration method: {method}")
    linear = intercept + slope * score
    # log(1 + exp(linear)) - c*linear is stable for both signs of linear.
    normalizer = float(np.dot(weight, trials))
    objective = float(np.dot(weight, trials * np.logaddexp(0.0, linear) - failures * linear) / normalizer)
    residual = weight * (trials * expit(linear) - failures) / normalizer
    gradient = design.T @ residual
    return objective, np.asarray(gradient, dtype=np.float64)


def fit_calibrator(
    method: str,
    score: Iterable[float],
    failures: Iterable[float],
    trials: Iterable[float],
    weight: Iterable[float],
) -> CalibrationFit:
    s, c, k, w = _arrays(score, failures, trials, weight)
    if method == "Identity":
        return CalibrationFit(method, 0.0, 1.0, True, 0, "closed-form identity")
    if method == "Temperature":
        initial = np.array([0.0], dtype=np.float64)
        bounds = [(float(np.log(1e-3)), float(np.log(1e3)))]
    elif method == "positive-slope Platt":
        initial = np.array([0.0, 0.0], dtype=np.float64)
        bounds = [(-50.0, 50.0), (float(np.log(1e-6)), float(np.log(1e3)))]
    else:
        raise ValueError(f"unknown calibration method: {method}")
    options = {"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-9}
    result = minimize(
        lambda theta: _objective_gradient(theta, method, s, c, k, w),
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=options,
    )
    fallback_used = False
    if (
        not result.success
        and int(result.status) == 2
        and str(result.message).strip().startswith("ABNORMAL")
    ):
        # L-BFGS-B can exhaust its default 20 line-search steps on a finite
        # objective plateau extremely close to the optimum.  Retry from the
        # original initialization with a larger line-search budget; never
        # reinterpret a non-success result as successful.
        result = minimize(
            lambda theta: _objective_gradient(theta, method, s, c, k, w),
            initial,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={**options, "maxls": 100},
        )
        fallback_used = True
    if not result.success:
        raise RuntimeError(
            f"{method} calibration optimization failed: status={result.status}, message={result.message}"
        )
    if method == "Temperature":
        intercept, slope = 0.0, float(np.exp(-result.x[0]))
    else:
        intercept, slope = float(result.x[0]), float(np.exp(result.x[1]))
    return CalibrationFit(
        method=method,
        intercept=intercept,
        slope=slope,
        optimizer_success=True,
        optimizer_status=int(result.status),
        optimizer_message=(
            f"fallback maxls=100 after status=2 ABNORMAL; {result.message}"
            if fallback_used
            else str(result.message)
        ),
    )


def select_and_refit_oof(
    score: Iterable[float],
    failures: Iterable[float],
    trials: Iterable[float],
    weight: Iterable[float],
    fold_id: Iterable[object],
    methods: Iterable[str] = METHODS,
    *, scores_by_fold: dict[object, np.ndarray] | None = None,
) -> CalibrationSelection:
    """Select from strictly OOF predictions, then refit the winner on all rows."""
    s, c, k, w = _arrays(score, failures, trials, weight)
    folds = np.asarray(list(fold_id), dtype=object)
    if folds.ndim != 1 or len(folds) != len(s):
        raise ValueError("fold_id must be a vector matching calibration rows")
    unique_folds = sorted(set(folds.tolist()), key=str)
    if len(unique_folds) < 2:
        raise ValueError("OOF calibration selection requires at least two folds")
    requested = tuple(methods)
    if not requested or len(set(requested)) != len(requested) or any(name not in METHODS for name in requested):
        raise ValueError("methods must be unique members of the frozen candidate set")
    nll: dict[str, float] = {}
    brier: dict[str, float] = {}
    fitted: dict[str, tuple[CalibrationFit, ...]] = {}
    for method in requested:
        predictions = np.empty(len(s), dtype=np.float64)
        method_fits = []
        for fold in unique_folds:
            held_out = folds == fold
            if not held_out.any() or held_out.all():
                raise ValueError("each OOF fold must have nonempty train and held-out rows")
            scores = s if scores_by_fold is None else scores_by_fold[fold]
            fit = fit_calibrator(method, scores[~held_out], c[~held_out], k[~held_out], w[~held_out])
            predictions[held_out] = predict_probability(fit, scores[held_out])
            method_fits.append(fit)
        nll[method] = weighted_count_binomial_nll(predictions, c, k, w)
        brier[method] = weighted_brier(predictions, c, k, w)
        fitted[method] = tuple(method_fits)
    minimum = min(nll.values())
    eligible = [name for name in requested if nll[name] <= minimum + NLL_TOLERANCE]
    selected = min(eligible, key=lambda name: (brier[name], COMPLEXITY[name], name))
    refit = fit_calibrator(selected, s, c, k, w)
    return CalibrationSelection(selected, refit, nll, brier, fitted)
