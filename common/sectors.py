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
    if (
        not np.all(np.isfinite(matrix))
        or matrix.shape != (dimension, dimension)
        or not np.allclose(matrix, matrix.T.conj(), atol=1e-10, rtol=0)
    ):
        raise ValueError("Expected a Hermitian matrix for the specified register")
    indices = []
    for index in range(dimension):
        encoded = (index >> np.arange(num_qubits)[::-1]) & 1
        bits = occupation_bits(encoded, mapping)
        spin_difference = int(bits[::2].sum()) - int(bits[1::2].sum())
        if bits.sum() == electrons and spin_difference == twice_ms:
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


def reference_spectrum(problem, *, electrons=None, twice_ms=None):
    """Exact small-register reference in Ha, in encoded wire order 0..n-1.

    Eigenvectors are columns, embedded in the full register for either scope.
    Set both quantum numbers to select a particle-number and spin-projection block.
    """
    import pennylane as qml

    matrix = np.asarray(
        qml.matrix(problem.hamiltonian, wire_order=range(problem.num_qubits))
    )
    if (electrons is None) != (twice_ms is None):
        raise ValueError("Supply both electrons and twice_ms for a sector reference")
    if electrons is None:
        if not np.all(np.isfinite(matrix)) or not np.allclose(
            matrix, matrix.conj().T, atol=1e-10, rtol=0
        ):
            raise ValueError("Expected a Hermitian Hamiltonian")
        energies, vectors = np.linalg.eigh(matrix)
        scope = {"kind": "full"}
    else:
        energies, vectors = sector_spectrum(
            matrix,
            problem.num_qubits,
            electrons=electrons,
            twice_ms=twice_ms,
            mapping=problem.mapping,
        )
        scope = {"kind": "sector", "electrons": electrons, "twice_ms": twice_ms}
    return {"scope": scope, "energies_Ha": energies, "eigenvectors": vectors}


def energy_variance(problem, state):
    """Energy variance in Ha² of a normalized statevector or density matrix."""
    import pennylane as qml

    matrix = np.asarray(
        qml.matrix(problem.hamiltonian, wire_order=range(problem.num_qubits))
    )
    if not np.all(np.isfinite(matrix)) or not np.allclose(
        matrix, matrix.conj().T, atol=1e-10, rtol=0
    ):
        raise ValueError("Expected a Hermitian Hamiltonian")
    dim = len(matrix)
    state = _validated_state(state, dim)
    if state.ndim == 1:
        evolved = matrix @ state
        return float(np.linalg.norm(evolved - np.vdot(state, evolved) * state) ** 2)
    centered = matrix - np.trace(state @ matrix).real * np.eye(dim)
    return max(0.0, float(np.trace(centered @ state @ centered).real))


def _validated_state(state, dim):
    state = np.asarray(state, dtype=complex)
    if not np.all(np.isfinite(state)):
        raise ValueError("State amplitudes must be finite")
    if state.shape == (dim,):
        if not np.isclose(np.vdot(state, state), 1, atol=1e-8, rtol=0):
            raise ValueError("Expected a normalized statevector")
        return state
    if state.shape != (dim, dim) or not np.allclose(
        state, state.conj().T, atol=1e-10, rtol=0
    ):
        raise ValueError(
            "Expected a register-sized statevector or Hermitian density matrix"
        )
    if (
        not np.isclose(np.trace(state), 1, atol=1e-8, rtol=0)
        or np.linalg.eigvalsh(state).min() < -1e-10
    ):
        raise ValueError("Expected a positive, unit-trace density matrix")
    return state


def state_diagnostics(state, num_qubits, *, mapping, electrons, twice_ms):
    """Measure N, Sz, S² (ℏ=1) and the weight in the selected (N, 2Ms) sector.

    Supply a normalized encoded statevector or density matrix in wire order.
    Spatial orbitals have adjacent alpha and beta spin orbitals.
    """
    from scipy.sparse import csr_matrix

    if num_qubits < 2 or num_qubits % 2:
        raise ValueError("Expected paired alpha and beta spin orbitals")
    dim = 2**num_qubits
    state = _validated_state(state, dim)
    indices = np.arange(dim)
    shifts = np.arange(num_qubits)[::-1]
    bits = np.array([occupation_bits((i >> shifts) & 1, mapping) for i in indices])
    number = bits.sum(axis=1)
    spin = (bits[:, ::2].sum(axis=1) - bits[:, 1::2].sum(axis=1)) / 2
    sector = (number == electrons) & (2 * spin == twice_ms)
    if not np.any(sector):
        raise ValueError("Requested sector is empty")
    encoded = np.empty(dim, dtype=int)
    occupation = bits @ (1 << shifts)
    encoded[occupation] = indices
    # S+ flips beta to alpha within one adjacent pair; no fermionic sign.
    sources, orbitals = np.nonzero((bits[:, ::2] == 0) & (bits[:, 1::2] == 1))
    targets = encoded[occupation[sources] ^ (3 << shifts[2 * orbitals + 1])]
    raising = csr_matrix((np.ones(len(sources)), (targets, sources)), shape=(dim, dim))
    if state.ndim == 1:
        prob = abs(state) ** 2
        raised_norm = np.linalg.norm(raising @ state) ** 2
    else:
        prob = state.diagonal().real
        raised_norm = (raising.T @ raising).multiply(state.T).sum().real
    return {
        "particle_number": float(prob @ number),
        "spin_projection": float(prob @ spin),
        "spin_squared": float(prob @ (spin * (spin + 1)) + raised_norm),
        "sector_weight": float(prob[sector].sum()),
    }


def spin_summed_1rdm(problem, state):
    """Return the active spatial-orbital one-particle density matrix.

    Entry (p, q) is the sum over spins of <a†_{p,s} a_{q,s}>. Spatial
    orbitals follow the resolved register order, with adjacent alpha and beta
    wires before encoding. Supply a normalized statevector or density matrix
    in the problem's mapped wire order. The trace counts active electrons and
    the eigenvalues are natural occupations (electrons per spatial orbital).
    """
    import pennylane as qml

    n = problem.num_qubits
    if n < 2 or n % 2:
        raise ValueError("Expected paired alpha and beta spin orbitals")
    state = _validated_state(state, 2**n)

    def annihilator(wire):
        fermion = qml.FermiA(wire)
        if problem.mapping == "jordan_wigner":
            op = qml.jordan_wigner(fermion)
        elif problem.mapping == "parity":
            op = qml.parity_transform(fermion, n)
        elif problem.mapping == "bravyi_kitaev":
            op = qml.bravyi_kitaev(fermion, n)
        else:
            raise ValueError(f"Unsupported fermion mapping: {problem.mapping}")
        return op.sparse_matrix(wire_order=range(n)).tocsr()

    gamma = np.zeros((n // 2, n // 2), dtype=complex)
    for spin in (0, 1):
        ops = [annihilator(wire) for wire in range(spin, n, 2)]
        if state.ndim == 1:
            removed = np.stack([op @ state for op in ops])
            gamma += removed.conj() @ removed.T
        else:
            for p, left in enumerate(ops):
                for q, right in enumerate(ops):
                    gamma[p, q] += (left.conj().T @ right).multiply(state.T).sum()
    return gamma


def identify_excitation(problem, state, *, electrons, twice_ms, energy_Ha):
    """Compare a normalized ket and reported energy to a small exact sector.

    Sum probabilities across degenerate levels (within 1e-8 Ha). A label
    requires 90% of the *full* ket weight and a reported energy consistent
    with its Rayleigh quotient within 1e-8 Ha. This identifies the dominant
    level, without implying that the ket is an exact eigenstate.
    """
    import pennylane as qml

    state = _validated_state(state, 2**problem.num_qubits)
    if state.ndim != 1 or not np.isfinite(energy_Ha):
        raise ValueError("Expected a statevector and finite reported energy")
    sector = dict(electrons=electrons, twice_ms=twice_ms)
    exact = reference_spectrum(problem, **sector)
    weights = abs(exact["eigenvectors"].conj().T @ state) ** 2
    levels: list[float] = []
    overlaps: list[float] = []
    for energy, weight in zip(exact["energies_Ha"], weights):
        if not levels or energy - levels[-1] > 1e-8:
            levels.append(float(energy))
            overlaps.append(0.0)
        overlaps[-1] += float(weight)
    action = (
        qml.matrix(problem.hamiltonian, wire_order=range(problem.num_qubits)) @ state
    )
    expectation = float(np.vdot(state, action).real)
    diagnostics = state_diagnostics(
        state, problem.num_qubits, mapping=problem.mapping, **sector
    )
    assignment = f"E{np.argmax(overlaps)}" if max(overlaps) >= 0.9 else "mixed"
    if diagnostics["sector_weight"] < 0.9 or abs(expectation - energy_Ha) > 1e-8:
        assignment = "unverified"
    return dict(
        **diagnostics,
        levels_Ha=levels,
        overlaps=overlaps,
        assignment=assignment,
        expectation_Ha=expectation,
        variance_Ha2=float(np.linalg.norm(action - expectation * state) ** 2),
    )
