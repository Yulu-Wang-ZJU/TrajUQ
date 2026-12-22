#!/usr/bin/env python3
"""Frozen node-local Endpoint/SEP probe fitting primitives.

This module has no file access and no experiment-split logic.  Callers must
provide only permitted fit targets and may apply the fitted transformation to
held-out hidden vectors.  The separation keeps target access auditable.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ProbeFit:
    scaler: StandardScaler
    projection: PCA
    classifier: LogisticRegression
    target_name: str
    audit: dict[str, object]

    def predict_probability(self, matrix: np.ndarray) -> np.ndarray:
        values = np.asarray(matrix, dtype=np.float32)
        coordinates = self.projection.transform(self.scaler.transform(values))
        classes = self.classifier.classes_.astype(int)
        positions = np.flatnonzero(classes == 1)
        if len(positions) != 1:
            raise AssertionError("probe classifier does not expose risk class 1")
        probability = self.classifier.predict_proba(coordinates)[:, int(positions[0])]
        if not np.isfinite(probability).all() or np.any((probability < 0.0) | (probability > 1.0)):
            raise ArithmeticError("probe produced invalid probabilities")
        return np.asarray(probability, dtype=np.float64)


def _array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def fit_probe(
    matrix: np.ndarray,
    target: np.ndarray,
    branch_weight: np.ndarray,
    *,
    target_name: str,
) -> ProbeFit:
    values = np.asarray(matrix, dtype=np.float32)
    labels = np.asarray(target, dtype=np.int64)
    weights = np.asarray(branch_weight, dtype=np.float64)
    if values.ndim != 2 or len(values) != len(labels) or len(values) != len(weights):
        raise ValueError("probe fit inputs have incompatible shapes")
    if values.shape[0] <= 32 or values.shape[1] < 32 or not np.isfinite(values).all():
        raise ValueError("probe fit cannot support frozen PCA32")
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("probe fit requires both target classes")
    if not np.isfinite(weights).all() or np.any(weights <= 0.0):
        raise ValueError("probe branch weights must be finite and positive")
    scaler = StandardScaler(with_mean=True, with_std=True)
    standardized = scaler.fit_transform(values)
    projection = PCA(
        n_components=32,
        whiten=True,
        svd_solver="randomized",
        random_state=0,
        n_oversamples=10,
        iterated_power=4,
        power_iteration_normalizer="QR",
    )
    coordinates = projection.fit_transform(standardized)
    classifier = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        fit_intercept=True,
        max_iter=1000,
        tol=1e-4,
        class_weight=None,
        random_state=None,
    )
    classifier.fit(coordinates, labels, sample_weight=weights)
    audit = {
        "target_name": target_name,
        "fit_branches": int(len(values)),
        "input_dimension": int(values.shape[1]),
        "classes": classifier.classes_.astype(int).tolist(),
        "target_sha256": _array_sha(labels),
        "branch_weight_sha256": _array_sha(weights),
        "scaler_mean_sha256": _array_sha(np.asarray(scaler.mean_, dtype=np.float64)),
        "scaler_scale_sha256": _array_sha(np.asarray(scaler.scale_, dtype=np.float64)),
        "pca_components_sha256": _array_sha(np.asarray(projection.components_, dtype=np.float64)),
        "pca_explained_variance_sha256": _array_sha(np.asarray(projection.explained_variance_, dtype=np.float64)),
        "classifier_coefficient_sha256": _array_sha(np.asarray(classifier.coef_, dtype=np.float64)),
        "classifier_intercept_sha256": _array_sha(np.asarray(classifier.intercept_, dtype=np.float64)),
        "frozen_parameters": {
            "pca_components": 32,
            "pca_whiten": True,
            "pca_solver": "randomized",
            "pca_random_state": 0,
            "pca_n_oversamples": 10,
            "pca_iterated_power": 4,
            "pca_power_iteration_normalizer": "QR",
            "logistic_C": 1.0,
            "logistic_penalty": "sklearn default l2 (deprecated explicit argument omitted)",
            "logistic_solver": "lbfgs",
            "logistic_max_iter": 1000,
            "logistic_tol": 1e-4,
        },
    }
    return ProbeFit(scaler=scaler, projection=projection, classifier=classifier, target_name=target_name, audit=audit)


def sep_weighted_two_class_sse_threshold(
    entropy: np.ndarray,
    question_weight: np.ndarray,
) -> tuple[float, np.ndarray, dict[str, object]]:
    values = np.asarray(entropy, dtype=np.float64)
    weights = np.asarray(question_weight, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(weights) or len(values) < 2:
        raise ValueError("SEP threshold inputs have incompatible shapes")
    if not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights <= 0.0):
        raise ValueError("SEP threshold inputs must be finite with positive weights")
    distinct = np.unique(values)
    if len(distinct) < 2:
        raise ValueError("SEP training entropy has no nontrivial threshold")
    candidates = (distinct[:-1] + distinct[1:]) / 2.0
    scored = []
    for threshold in candidates:
        high = values > threshold
        if not high.any() or high.all():
            continue
        sse = 0.0
        for mask in (~high, high):
            mean = float(np.average(values[mask], weights=weights[mask]))
            sse += float(np.sum(weights[mask] * (values[mask] - mean) ** 2))
        scored.append((sse, float(threshold), format(float(threshold), ".17g")))
    if not scored:
        raise ValueError("SEP threshold search has no two-class candidate")
    best_sse, threshold, canonical = sorted(scored, key=lambda item: (item[0], item[1], item[2]))[0]
    label = (values > threshold).astype(np.int64)
    audit = {
        "threshold": threshold,
        "threshold_canonical": canonical,
        "weighted_within_class_sse": best_sse,
        "candidate_thresholds": len(scored),
        "low_prefixes": int(np.sum(label == 0)),
        "high_prefixes": int(np.sum(label == 1)),
        "entropy_sha256": _array_sha(values),
        "question_weight_sha256": _array_sha(weights),
        "rule": "distinct adjacent midpoint; minimum weighted two-class SSE; lowest threshold then lexical",
    }
    return threshold, label, audit


def repeated_prefix_targets(prefix_target: np.ndarray, branches_per_prefix: int = 10) -> np.ndarray:
    values = np.asarray(prefix_target, dtype=np.int64)
    if branches_per_prefix != 10 or not set(values.tolist()).issubset({0, 1}):
        raise ValueError("SEP repeated target requires binary prefixes and F_A=10")
    return np.repeat(values, branches_per_prefix)


def canonical_audit_sha(audit: dict[str, object]) -> str:
    return hashlib.sha256(json.dumps(audit, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
