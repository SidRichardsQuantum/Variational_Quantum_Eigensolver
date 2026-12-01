"""Dense small-system references in a fixed particle-number and spin sector."""

import numpy as np

from .encoding import occupation_bits


def sector_spectrum(matrix, num_qubits, *, electrons, twice_ms, mapping):
    """Diagonalize an invariant (N, 2 M_s) block and embed its eigenvectors.

    Spin orbitals alternate alpha and beta in occupation order. Columns of the
    returned vectors use the same encoded computational basis as the matrix.
    """
    matrix = np.asarray(matrix)
    dimension = 2**num_qubits
    if matrix.shape != (dimension, dimension) or not np.allclose(
        matrix, matrix.T.conj()
    ):
        raise ValueError("Expected a Hermitian matrix for the specified register")
    indices = []
    for index in range(dimension):
        encoded = (index >> np.arange(num_qubits)[::-1]) & 1
        bits = occupation_bits(encoded, mapping)
        if bits.sum() == electrons and bits[::2].sum() - bits[1::2].sum() == twice_ms:
            indices.append(index)
    if not indices:
        raise ValueError("Requested sector is empty")
    outside = np.setdiff1d(np.arange(dimension), indices)
    if not np.allclose(matrix[np.ix_(indices, outside)], 0, atol=1e-10):
        raise ValueError("Hamiltonian couples the requested sector to other states")
    energies, vectors = np.linalg.eigh(matrix[np.ix_(indices, indices)])
    embedded = np.zeros((dimension, len(indices)), dtype=vectors.dtype)
    embedded[indices] = vectors
    return energies, embedded
