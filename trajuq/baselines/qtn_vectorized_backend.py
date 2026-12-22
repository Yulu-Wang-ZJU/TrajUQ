"""Vectorized symmetrized covariance and mode selection for the QTN baseline."""

from __future__ import annotations


import numpy as np


IDENTITY_EPS = 1e-10


def _stack_is_hermitian_chunked(values: np.ndarray) -> bool:
    """Apply NumPy's default allclose per matrix to avoid stack-size temporaries."""

    return all(np.allclose(matrix, matrix.conj().T) for matrix in values)


def vectorized_qcm_upper_triangular(hamiltonians: list[np.ndarray] | np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Evaluate the symmetrized covariance matrix in bulk.

    Let ``v_i = H_i psi`` and ``mu_i = psi^* H_i psi / (psi^* psi)``.  Each
    matrix element is

    ``0.5 * (v_i^* v_j + v_j^* v_i)/(psi^*psi) - mu_i mu_j``.

    The lower triangle copies the upper triangle by plain transpose.
    """
    operators = np.asarray(hamiltonians, dtype=np.complex128)
    state = np.asarray(psi, dtype=np.complex128)
    if operators.ndim != 3 or operators.shape[1] != operators.shape[2]:
        raise ValueError("hamiltonians must have shape (operators, dimension, dimension)")
    if state.ndim == 1:
        state = state.reshape(-1, 1)
    if state.shape != (operators.shape[1], 1):
        raise ValueError(f"psi must have shape ({operators.shape[1]}, 1), got {state.shape}")
    denominator = (state.conj().T @ state)[0, 0]
    if not np.isfinite(denominator) or abs(denominator) <= 0.0:
        raise ValueError("QTN state has zero or non-finite norm")
    h_psi = np.einsum("aij,jk->aik", operators, state, optimize=True)
    gram = np.einsum("aik,bik->ab", h_psi.conj(), h_psi, optimize=True) / denominator
    means = np.einsum("ik,aij,jk->a", state.conj(), operators, state, optimize=True) / denominator
    candidate = 0.5 * (gram + gram.T) - np.outer(means, means)
    upper = np.triu(candidate)
    return upper + np.triu(candidate, 1).T


def mini_mae_mode_slice(eigenvectors: np.ndarray, psi: np.ndarray, modes: int) -> tuple[int, int]:
    """Choose a mode window around the minimum mean absolute error."""
    vector_count = len(eigenvectors)
    if vector_count != eigenvectors.shape[0] or modes <= 0:
        raise ValueError("invalid eigensystem/mode count")
    slice_post = int(modes / 2)
    slice_pre = int(modes / 2)
    # In a tie, use the first minimum.
    mae = np.mean(np.abs(eigenvectors - psi.reshape(-1, 1)), axis=0)
    location = int(np.argmin(mae))
    diff_location = vector_count - location
    adjustment = 0 if diff_location >= int(modes / 2) else modes - diff_location
    if location - adjustment - slice_pre < 0:
        slice_pre = location - adjustment
        slice_post = modes - slice_pre
    elif location + slice_post - adjustment >= vector_count:
        slice_post = vector_count - (location - adjustment)
        slice_pre = modes - slice_post
    start = location - adjustment - slice_pre
    end = location + slice_post - adjustment
    if end - start != modes or start < 0 or end > vector_count:
        raise AssertionError("source mini_mae mode slice is invalid")
    return int(start), int(end)
