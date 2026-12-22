"""Frozen Table 2 scalar, spectral and semantic transformations."""
import math
import unicodedata
from typing import Any

import numpy as np
from scipy.linalg import expm


LABEL_ENTAILMENT = 2
LABEL_NEUTRAL = 1


def canonical_answer(value: Any) -> str:
    text = unicodedata.normalize("NFC", str(value or ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = " ".join(text.split())
    return text if text else "<UNPARSED>"


def eigenscore_official_cache_interface(matrix: np.ndarray, alpha: float = 1e-3) -> float:
    """Compute the mean log10 spectrum of the regularized endpoint covariance."""
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != 10 or not np.isfinite(values).all():
        raise ValueError("EigenScore requires a finite 10xd matrix")
    covariance = np.cov(values)
    singular_values = np.linalg.svd(covariance + alpha * np.eye(10), compute_uv=False)
    score = float(np.mean(np.log10(singular_values)))
    if not math.isfinite(score):
        raise ArithmeticError("non-finite EigenScore")
    return score


def effective_rank_official(matrix: np.ndarray) -> float:
    """Apply the Appendix C.1 floor to singular values before normalization."""
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != 10 or not np.isfinite(values).all():
        raise ValueError("Effective-Rank requires a finite 10xd matrix")
    singular_values = np.linalg.svd(values, full_matrices=False, compute_uv=False)
    singular_values = np.maximum(singular_values.astype(np.float64), 1e-8)
    denominator = singular_values.sum()
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ArithmeticError("invalid Effective-Rank singular-value mass")
    probabilities = singular_values / denominator
    entropy = -np.dot(probabilities, np.log(probabilities))
    if not math.isfinite(entropy):
        raise ArithmeticError("non-finite Effective-Rank score")
    return float(entropy)


def strict_greedy_semantic_ids(labels: np.ndarray) -> list[int]:
    """Assign semantic groups by greedy bidirectional entailment.

    A later representative can overwrite an earlier assignment when it
    revisits subsequent answers.
    """

    if labels.shape != (10, 10):
        raise AssertionError("semantic label matrix must be 10x10")
    semantic_ids = [-1] * 10
    next_id = 0
    for left in range(10):
        if semantic_ids[left] == -1:
            semantic_ids[left] = next_id
            for right in range(left + 1, 10):
                if labels[left, right] == LABEL_ENTAILMENT and labels[right, left] == LABEL_ENTAILMENT:
                    semantic_ids[right] = next_id
            next_id += 1
    if -1 in semantic_ids:
        raise AssertionError("semantic id assignment incomplete")
    unique = sorted(set(semantic_ids))
    if unique != list(range(len(unique))):
        raise AssertionError("semantic ids are not contiguous")
    return semantic_ids


def semantic_entropy(semantic_ids: list[int], average_nll: np.ndarray) -> float:
    if average_nll.shape != (10,) or not np.isfinite(average_nll).all():
        raise AssertionError("semantic entropy requires ten finite average NLLs")
    log_weights = -average_nll
    weights = np.exp(log_weights - float(np.max(log_weights)))
    weights /= float(weights.sum())
    cluster_probabilities = np.zeros(max(semantic_ids) + 1, dtype=np.float64)
    for semantic_id, weight in zip(semantic_ids, weights, strict=True):
        cluster_probabilities[semantic_id] += float(weight)
    positive = cluster_probabilities > 0.0
    value = -float(np.sum(cluster_probabilities[positive] * np.log(cluster_probabilities[positive])))
    if not math.isfinite(value):
        raise AssertionError("non-finite semantic entropy")
    return value


def weighted_heat_kle(labels: np.ndarray) -> float:
    """Compute heat-kernel entropy on the weighted graph at t=0.3."""

    if labels.shape != (10, 10):
        raise AssertionError("KLE label matrix must be 10x10")
    adjacency = np.zeros((10, 10), dtype=np.float64)
    for left in range(10):
        for right in range(left + 1, 10):
            pair = (int(labels[left, right]), int(labels[right, left]))
            weight = float(sum(label == LABEL_ENTAILMENT for label in pair))
            weight += 0.5 * float(sum(label == LABEL_NEUTRAL for label in pair))
            adjacency[left, right] = adjacency[right, left] = weight
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    kernel = expm(-0.3 * laplacian)
    diagonal = np.sqrt(np.diag(kernel)) + 1e-12
    normalized = kernel / np.outer(diagonal, diagonal) / 10.0
    eigenvalues = np.linalg.eigvalsh(normalized)
    value = -float(np.sum(eigenvalues[np.abs(eigenvalues) > 1e-8] * np.log(eigenvalues[np.abs(eigenvalues) > 1e-8])))
    if not math.isfinite(value):
        raise AssertionError("non-finite Weighted Heat KLE")
    return value


def semantic_density(
    responses: list[dict],
    probabilities: np.ndarray,
) -> tuple[float, float, int, int]:
    """Compute risk and density using the first occurrence of each distinct answer."""

    if len(responses) != 10 or probabilities.shape != (10, 10, 3):
        raise AssertionError("semantic density requires a ten-response matrix")
    nll = np.asarray([float(row["raw_model_avg_nll"]) for row in responses], dtype=np.float64)
    branches = np.asarray([int(row["branch_id"]) for row in responses], dtype=np.int64)
    if not np.isfinite(nll).all():
        raise AssertionError("semantic density average NLL is non-finite")
    target = min(range(10), key=lambda index: (float(nll[index]), int(branches[index])))
    seen: set[str] = set()
    unique_indices: list[int] = []
    for index, row in enumerate(responses):
        answer = str(row["canonical_answer"])
        if answer not in seen:
            seen.add(answer)
            unique_indices.append(index)
    candidate_log_weights = -nll[unique_indices]
    candidate_weights = np.exp(candidate_log_weights - float(np.max(candidate_log_weights)))
    similarities = []
    for index in unique_indices:
        forward = float(probabilities[index, target, LABEL_ENTAILMENT] + 0.5 * probabilities[index, target, LABEL_NEUTRAL])
        reverse = float(probabilities[target, index, LABEL_ENTAILMENT] + 0.5 * probabilities[target, index, LABEL_NEUTRAL])
        similarities.append(0.5 * (forward + reverse))
    density = float(np.dot(candidate_weights, np.asarray(similarities, dtype=np.float64)) / candidate_weights.sum())
    risk = 1.0 - density
    if not math.isfinite(risk) or risk < -2e-5 or risk > 1.0 + 2e-5:
        raise AssertionError("semantic density risk outside probability range")
    return risk, density, int(branches[target]), len(unique_indices)


def clean_text(value: Any) -> str:
    return " ".join(str(value or "").replace("\r\n", "\n").replace("\r", "\n").split())


def format_options(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        pieces = [f"{clean_text(key)}. {clean_text(item)}" for key, item in value.items()]
    elif isinstance(value, (list, tuple)):
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        pieces = [f"{letters[index] if index < len(letters) else index}. {clean_text(item)}" for index, item in enumerate(value)]
    else:
        pieces = [clean_text(value)]
    pieces = [piece for piece in pieces if piece.strip()]
    return "\nOptions:\n" + "\n".join(pieces) if pieces else ""
