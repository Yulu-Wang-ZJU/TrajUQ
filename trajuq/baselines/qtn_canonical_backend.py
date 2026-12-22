"""QTN perturbations and first-order corrections for the selected modes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .qtn_vectorized_backend import _stack_is_hermitian_chunked, mini_mae_mode_slice


@dataclass(frozen=True)
class FrozenPerturbations:
    delta: np.ndarray
    sha256_input_note: str


def precompute_frozen_perturbations(
    operators: np.ndarray,
    *,
    lambda_value: float = 1.0,
    perturbation_amplitude: float = 0.001,
    perturbations: int = 200,
    random_seed: int = 42,
) -> FrozenPerturbations:
    """Precompute source perturbations, which do not depend on a prefix."""

    values = np.asarray(operators, dtype=np.complex128)
    if values.ndim != 3 or values.shape[1] != values.shape[2]:
        raise ValueError("operators must have shape (m,d,d)")
    rng = np.random.RandomState(random_seed)
    weights = lambda_value * perturbation_amplitude * rng.normal(0.0, 1.0, size=(perturbations, values.shape[0]))
    delta = np.einsum("tm,mij->tij", weights, values, optimize=True)
    integrals = delta.sum(axis=(1, 2))
    if np.any(np.abs(integrals) <= 0.0) or not np.isfinite(integrals).all():
        raise ArithmeticError("source perturbation normalization is zero/non-finite")
    np.divide(delta, integrals[:, None, None], out=delta)
    if not _stack_is_hermitian_chunked(delta):
        raise AssertionError("frozen QTN perturbations are not Hermitian")
    return FrozenPerturbations(
        delta=delta,
        sha256_input_note=f"lambda={lambda_value};amplitude={perturbation_amplitude};repeats={perturbations};seed={random_seed}",
    )


def selected_only_mean_first_order_modes(
    hamiltonian: np.ndarray,
    state: np.ndarray,
    frozen: FrozenPerturbations,
    *,
    number_of_modes: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Compute corrections for the requested modes using the full eigensystem."""

    base = np.asarray(hamiltonian, dtype=np.complex128)
    psi = np.asarray(state, dtype=np.complex128)
    delta = np.asarray(frozen.delta, dtype=np.complex128)
    if base.ndim != 3 or base.shape[0] != 1 or base.shape[1] != base.shape[2]:
        raise ValueError("Hamiltonian must have source shape (1,d,d)")
    dimension = base.shape[1]
    if psi.shape != (dimension, 1) or delta.ndim != 3 or delta.shape[1:] != (dimension, dimension):
        raise ValueError("canonical selected-mode inputs have incompatible shapes")
    _eigenvalues, eigenvectors = np.linalg.eigh(base[0])
    start, end = mini_mae_mode_slice(eigenvectors, psi, number_of_modes)
    selected_indices = np.arange(start, end, dtype=np.int64)
    selected_vectors = eigenvectors[:, selected_indices]
    # Preserve the source transpose (not conjugate transpose) convention.
    energies = np.einsum("di,tdk,ki->ti", eigenvectors, delta, eigenvectors, optimize=True)
    couplings = np.einsum("dj,tdl,lk->tjk", eigenvectors, delta, selected_vectors, optimize=True)
    denominator = energies[:, None, selected_indices] - energies[:, :, None]
    valid = np.ones(denominator.shape, dtype=bool)
    for column, mode_index in enumerate(selected_indices):
        valid[:, mode_index, column] = False
    coefficients = np.divide(couplings, denominator, out=np.zeros_like(couplings), where=valid)
    corrections = np.einsum("dj,tjk->tkd", eigenvectors, coefficients, optimize=True)
    selected = corrections.astype(np.complex64, copy=False)
    mean_perturbed = np.mean(selected, axis=0)
    mean_unperturbed = np.mean(
        np.broadcast_to(selected_vectors.astype(np.complex64, copy=False), (delta.shape[0], dimension, number_of_modes)),
        axis=0,
    )
    return mean_unperturbed, mean_perturbed, {
        "dimension": int(dimension),
        "perturbations": int(delta.shape[0]),
        "start_idx": int(start),
        "end_idx": int(end),
        "modes": int(number_of_modes),
    }
