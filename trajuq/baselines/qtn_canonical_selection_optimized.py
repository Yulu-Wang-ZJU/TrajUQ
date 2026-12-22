"""Low-memory algebraic form of QTN canonical Hamiltonian selection."""

from __future__ import annotations

import numpy as np
from threadpoolctl import threadpool_limits

from .qtn_canonical_nullspace import CanonicalHamiltonian


def select_canonical_hamiltonian_optimized(
    operators: np.ndarray,
    null_basis: np.ndarray,
    state: np.ndarray,
    *,
    tie_tolerance: float = 1e-13,
) -> CanonicalHamiltonian:
    """Select without materializing every basis-weighted 128x128 candidate.

    Linearity gives ``<psi|sum_m c_m H_m|psi> = sum_m c_m
    <psi|H_m|psi>``.  The full matrix is constructed only for the selected
    coefficient column.  The source transpose (not conjugate transpose) is
    retained exactly.
    """

    hamiltonians = np.asarray(operators, dtype=np.complex128)
    basis = np.asarray(null_basis, dtype=np.float64)
    psi = np.asarray(state, dtype=np.complex128)
    if psi.ndim == 1:
        psi = psi.reshape(-1, 1)
    if hamiltonians.ndim != 3 or basis.shape[0] != hamiltonians.shape[0] or psi.shape != (hamiltonians.shape[1], 1):
        raise ValueError("canonical Hamiltonian inputs have incompatible shapes")
    state_vector = psi[:, 0]
    with threadpool_limits(limits=1, user_api="blas"):
        operator_energies = np.einsum("i,mij,j->m", state_vector, hamiltonians, state_vector, optimize=True)
        energies_complex = basis.T @ operator_energies
    if float(np.max(np.abs(energies_complex.imag))) > 1e-8:
        raise ArithmeticError("canonical Hamiltonian target energies are unexpectedly complex")
    energies = energies_complex.real
    minimum = float(np.min(energies))
    tie = tie_tolerance * max(1.0, abs(minimum))
    positions = np.flatnonzero(energies - minimum <= tie)
    position = int(positions[0])
    coefficients = basis[:, position].copy()
    with threadpool_limits(limits=1, user_api="blas"):
        selected = np.dot(hamiltonians.T, coefficients.T).T
    return CanonicalHamiltonian(
        hamiltonian=selected.reshape(1, selected.shape[0], selected.shape[1]),
        coefficient_vector=coefficients,
        basis_position=position,
        energy=float(energies[position]),
    )
