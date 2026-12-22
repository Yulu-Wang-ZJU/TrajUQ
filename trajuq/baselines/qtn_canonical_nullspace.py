"""Deterministic completion for QTN's underspecified degenerate nullspace basis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from threadpoolctl import threadpool_limits


@dataclass(frozen=True)
class CanonicalNullspace:
    eigenvalues: np.ndarray
    projector: np.ndarray
    basis: np.ndarray
    pivots: tuple[int, ...]


@dataclass(frozen=True)
class CanonicalHamiltonian:
    hamiltonian: np.ndarray
    coefficient_vector: np.ndarray
    basis_position: int
    energy: float


def _fixed_pivot_sign(vector: np.ndarray, pivot: int, tolerance: float) -> np.ndarray:
    """Fix sign from the selected coordinate pivot, never a near-zero entry."""

    pivot_value = float(vector[pivot])
    if not np.isfinite(pivot_value) or abs(pivot_value) <= tolerance:
        raise ArithmeticError("canonical nullspace pivot is numerically zero")
    return -vector if pivot_value < 0.0 else vector


def canonical_basis_from_projector(
    projector: np.ndarray,
    *,
    rank: int | None = None,
    pivot_tolerance: float = 1e-13,
    vector_tolerance: float = 1e-12,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return a coordinate-canonical orthonormal basis of a projector range.

    At each step the standard coordinate whose residual projected norm is
    largest is selected.  Ties within ``pivot_tolerance`` go to the lowest
    coordinate index.  Two fixed modified-Gram-Schmidt passes and a fixed
    selected-pivot-positive sign convention remove basis rotation/sign freedom.
    """

    value = np.asarray(projector, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or not np.isfinite(value).all():
        raise ValueError("projector must be a finite square real matrix")
    value = 0.5 * (value + value.T)
    inferred = int(round(float(np.trace(value))))
    expected = inferred if rank is None else int(rank)
    if expected <= 0 or expected > value.shape[0] or inferred != expected:
        raise ValueError(f"invalid projector rank: trace implies {inferred}, requested {expected}")
    if not np.allclose(value @ value, value, rtol=0.0, atol=2e-8):
        raise ValueError("input is not an idempotent projector")
    basis: list[np.ndarray] = []
    pivots: list[int] = []
    residual = value.copy()
    for _ in range(expected):
        diagonal = np.diag(residual).copy()
        maximum = float(np.max(diagonal))
        if maximum <= vector_tolerance:
            raise ArithmeticError("projector residual exhausted before requested rank")
        tie = pivot_tolerance * max(1.0, abs(maximum))
        candidates = np.flatnonzero(maximum - diagonal <= tie)
        pivot = int(candidates[0])
        vector = residual[:, pivot].copy()
        for _pass in range(2):
            for previous in basis:
                vector -= previous * float(previous @ vector)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= vector_tolerance:
            raise ArithmeticError("canonical pivot produced a zero residual vector")
        vector = _fixed_pivot_sign(vector / norm, pivot, vector_tolerance)
        basis.append(vector)
        pivots.append(pivot)
        matrix = np.column_stack(basis)
        residual = 0.5 * ((value - matrix @ matrix.T) + (value - matrix @ matrix.T).T)
    matrix = np.column_stack(basis)
    if not np.allclose(matrix.T @ matrix, np.eye(expected), rtol=0.0, atol=2e-10):
        raise AssertionError("canonical nullspace columns are not orthonormal")
    if not np.allclose(matrix @ matrix.T, value, rtol=0.0, atol=2e-8):
        raise AssertionError("canonical basis projector differs from input projector")
    return matrix, tuple(pivots)


def canonical_nullspace_from_qcm(
    qcm: np.ndarray,
    *,
    eigenvalue_threshold: float = 1e-10,
    blas_threads: int = 1,
) -> CanonicalNullspace:
    """Construct a canonical QCM nullspace under a fixed internal BLAS runtime."""

    value = np.asarray(qcm, dtype=np.float64)
    if value.ndim != 2 or value.shape[0] != value.shape[1] or not np.isfinite(value).all():
        raise ValueError("QCM must be a finite square real matrix")
    value = 0.5 * (value + value.T)
    with threadpool_limits(limits=blas_threads, user_api="blas"):
        eigenvalues, eigenvectors = np.linalg.eigh(value)
        indices = np.flatnonzero(np.abs(eigenvalues) < eigenvalue_threshold)
        if not len(indices):
            indices = np.asarray([int(np.argmin(np.abs(eigenvalues)))], dtype=np.int64)
        raw_basis = eigenvectors[:, indices]
        projector = raw_basis @ raw_basis.T
        basis, pivots = canonical_basis_from_projector(projector, rank=len(indices))
    residual = value @ basis
    if float(np.max(np.abs(residual))) > 5e-8:
        raise AssertionError("canonical QTN basis does not lie in the numerical nullspace")
    return CanonicalNullspace(eigenvalues=eigenvalues, projector=projector, basis=basis, pivots=pivots)
