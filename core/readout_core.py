"""Selected equation-level reference routines for TrajUQ.

Inputs are probe scores and training-side transforms, not language-model states.
This module evaluates representations, kernels, and the final mixture; it does
not collect observations, fit probes/readouts, select candidates, or reproduce
the experiment tables. See README.md for the input contract.
"""

import numpy as np


def level_and_center(endpoint_scores, depth_scores):
    """Return O (n,) and U points (n,K,d); empirical masses are all 1/K.

    Endpoint scores are provided separately because S need not contain H.
    Branch order must agree between the two input arrays.
    """
    endpoint = np.asarray(endpoint_scores, dtype=float)
    scores = np.asarray(depth_scores, dtype=float)
    if scores.ndim != 3 or scores.shape[1] == 0 or endpoint.shape != scores.shape[:2]:
        raise ValueError("Expected endpoint (n,K) and depth scores (n,K,d), K >= 1.")
    for values in (endpoint, scores):
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Probe scores must be finite probabilities.")
    return endpoint.mean(axis=1), scores - scores.mean(axis=1, keepdims=True)


def _positive(value, name="Squared bandwidth"):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(name + " must be finite and positive.")
    return value


def _standardize(values, center, scale):
    center, scale = np.asarray(center, dtype=float), np.asarray(scale, dtype=float)
    if not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale < 0):
        raise ValueError("Training transform must be finite with nonnegative scales.")
    return (values - center) / np.where(scale <= 1e-12, 1.0, scale)


def _gaussian(left, right, bandwidth_sq):
    distances = np.sum((left[:, None, :] - right[None, :, :]) ** 2, axis=-1)
    return np.exp(-distances / (2.0 * _positive(bandwidth_sq)))


def mean_kernel(left_O, right_O, *, logit_center, logit_scale, bandwidth_sq):
    """K_O, using the SAME training-fitted logit transform on both inputs."""
    logit_scale = _positive(logit_scale, "Effective training logit scale")
    def transform(values):
        p = np.clip(np.asarray(values, dtype=float), 1e-6, 1 - 1e-6)
        return ((np.log(p / (1 - p)) - logit_center) / logit_scale)[:, None]
    return _gaussian(transform(left_O), transform(right_O), bandwidth_sq)


def distribution_kernel(left_U, right_U, *, point_center, point_scale,
                        point_bandwidth_sq, distribution_bandwidth_sq):
    """K_U from centered bags (n,K,d); left and right K may differ.

    The inner products average all K_left*K_right point similarities, including
    diagonal pairs in self-inner-products. All scales/bandwidths are supplied
    from the training scope; this function estimates none from query inputs.
    """
    left, right = np.asarray(left_U, dtype=float), np.asarray(right_U, dtype=float)
    if (left.ndim != 3 or right.ndim != 3 or left.shape[2] != right.shape[2]
            or left.shape[1] == 0 or right.shape[1] == 0):
        raise ValueError("Expected nonempty centered bags with matching coordinates.")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Centered scores must be finite.")
    left = _standardize(left, point_center, point_scale)
    right = _standardize(right, point_center, point_scale)
    point_bandwidth_sq = _positive(point_bandwidth_sq)
    distribution_bandwidth_sq = _positive(distribution_bandwidth_sq)

    def inner(a, b):
        return _gaussian(a, b, point_bandwidth_sq).mean()

    left_self = np.array([inner(a, a) for a in left])
    right_self = np.array([inner(b, b) for b in right])
    cross = np.array([[inner(a, b) for b in right] for a in left])
    distance = left_self[:, None] + right_self[None, :] - 2 * cross
    if not np.isfinite(distance).all() or np.any(distance <= -1e-10):
        raise ValueError("Materially negative embedding distance.")
    return np.exp(-np.maximum(distance, 0.0) / (2 * distribution_bandwidth_sq))


def joint_kernel(K_O, K_U):
    """K_A = 0.5 * K_O * (1 + K_U), with elementwise multiplication."""
    K_O, K_U = np.asarray(K_O, dtype=float), np.asarray(K_U, dtype=float)
    if K_O.shape != K_U.shape:
        raise ValueError("Kernel matrices must have the same shape.")
    return 0.5 * K_O * (1 + K_U)


def blend_prediction(O, raw_readout, alpha):
    """Clip a supplied readout output, then blend with O using fitted alpha."""
    O, raw = np.asarray(O, dtype=float), np.asarray(raw_readout, dtype=float)
    if O.shape != raw.shape or not 0 <= alpha <= 1:
        raise ValueError("Prediction shapes must agree and alpha must lie in [0,1].")
    return (1 - alpha) * O + alpha * np.clip(raw, 0.0, 1.0)
