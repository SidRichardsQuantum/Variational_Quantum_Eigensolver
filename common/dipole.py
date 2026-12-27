"""Permanent and transition electric dipoles in molecular orbital registers."""

import numpy as np
import pennylane as qml
from scipy.constants import c, elementary_charge, physical_constants

from .persist import canonical_hamiltonian
from .problem import ResolvedProblem
from .sectors import _validated_state
from .units import convert_coordinates, convert_length

# 1 debye = 10^-21 / c coulomb metres.
_DEBYE_PER_AU = elementary_charge * physical_constants["Bohr radius"][0] * c * 1e21


def _position_integrals(problem, coords):
    mol = qml.qchem.Molecule(
        problem.symbols, coords, basis_name=problem.basis, charge=problem.charge
    )
    core, active = qml.qchem.active_space(
        mol.n_electrons,
        mol.n_orbitals,
        1,
        problem.active_electrons,
        problem.active_orbitals,
    )
    if 2 * len(active) != problem.num_qubits:
        raise ValueError("Active space differs from the molecular register")
    rebuilt = qml.qchem.diff_hamiltonian(
        mol, core=core, active=active, mapping=problem.mapping
    )()
    if canonical_hamiltonian(rebuilt) != canonical_hamiltonian(problem.hamiltonian):
        raise ValueError(
            "Resolved Hamiltonian differs from the reconstructed molecular orbitals"
        )

    core_positions, positions = qml.qchem.dipole_integrals(
        mol, core=core, active=active
    )()
    return core_positions, positions, len(core), mol.nuclear_charges


def _mapped_one_body(problem, matrix):
    fermion = qml.qchem.fermionic_observable(np.zeros(1), matrix)
    if problem.mapping == "jordan_wigner":
        operator = qml.jordan_wigner(fermion)
    elif problem.mapping == "parity":
        operator = qml.parity_transform(fermion, problem.num_qubits)
    else:
        operator = qml.bravyi_kitaev(fermion, problem.num_qubits)
    return operator


def _one_body_operator(problem, matrix):
    operator = _mapped_one_body(problem, matrix)
    return operator.sparse_matrix(wire_order=range(problem.num_qubits)).tocsr()


def transition_dipole(
    problem: ResolvedProblem, initial_state, final_state
) -> np.ndarray:
    """Cartesian <final|μ|initial> in atomic units (e a₀), ordered x, y, z.

    Use orthogonal normalized statevectors in the resolved closed-shell
    molecular orbital basis and qubit mapping. Active spatial orbitals follow
    the Hamiltonian order, with adjacent alpha and beta wires before encoding.
    The nuclear and frozen-core constants vanish between orthogonal states.
    Components carry the relative state phase. The squared norm is invariant.
    """
    if not problem.symbols or problem.multiplicity != 1:
        raise ValueError(
            "Expected a molecular problem with closed-shell reference orbitals"
        )
    if np.ndim(initial_state) != 1 or np.ndim(final_state) != 1:
        raise ValueError("Transition dipoles require two statevectors")
    initial = _validated_state(initial_state, 2**problem.num_qubits)
    final = _validated_state(final_state, 2**problem.num_qubits)
    if abs(np.vdot(final, initial)) > 1e-8:
        raise ValueError("Transition dipoles require orthogonal statevectors")
    coords = convert_coordinates(
        problem.coordinates, from_unit=problem.unit, to_unit="bohr"
    )
    _, positions, _, _ = _position_integrals(problem, coords)
    return np.array(
        [
            np.vdot(final, _one_body_operator(problem, -matrix) @ initial)
            for matrix in positions
        ]
    )


def lih_dipole(problem: ResolvedProblem, state) -> dict:
    """Signed permanent dipole in debye for neutral singlet LiH.

    Supply a normalized, mapped statevector or density matrix in the resolved
    Hamiltonian's wire order. Components use Li as origin and point toward H.
    The Hamiltonian must match the reconstructed PennyLane molecular orbitals.
    """
    if sorted(problem.symbols) != ["H", "Li"] or (
        problem.charge,
        problem.multiplicity,
    ) != (0, 1):
        raise ValueError("Expected neutral LiH with singlet molecular reference")
    coords = convert_coordinates(
        problem.coordinates, from_unit=problem.unit, to_unit="bohr"
    )
    if coords.shape != (2, 3) or not np.all(np.isfinite(coords)):
        raise ValueError("Expected two finite LiH coordinates")
    origin = coords[problem.symbols.index("Li")]
    bond = coords[problem.symbols.index("H")] - origin
    length = float(np.linalg.norm(bond))
    if not length:
        raise ValueError("Li and H must have distinct positions")
    axis = bond / length
    state = _validated_state(state, 2**problem.num_qubits)
    core_positions, positions, num_core, charges = _position_integrals(problem, coords)
    # Transform the integrals to the Li origin after SCF to preserve the orbital gauge.
    offset = float(axis @ origin)
    matrix = np.tensordot(axis, positions, axes=1) - offset * np.eye(
        problem.num_qubits // 2
    )
    observable = _one_body_operator(problem, -matrix)
    if state.ndim == 1:
        electronic = np.vdot(state, observable @ state).real
    else:
        electronic = observable.multiply(state.T).sum().real
    frozen = -(axis @ np.asarray(core_positions).reshape(3) - 2 * num_core * offset)
    active_D, core_D, nuclear_D = (
        float(value * _DEBYE_PER_AU) for value in (electronic, frozen, length)
    )
    return {
        "axis": "Li to H",
        "origin": "Li",
        "unit": "debye",
        "bond_length_angstrom": convert_length(
            length, from_unit="bohr", to_unit="angstrom"
        ),
        "active_electrons": sum(charges) - problem.charge - 2 * num_core,
        "active_orbitals": problem.num_qubits // 2,
        "active_electronic": active_D,
        "frozen_core": core_D,
        "nuclear": nuclear_D,
        "total": active_D + core_D + nuclear_D,
    }


def _dipole_terms(problem, positions, origin):
    """Collect the three coefficients of each distinct mapped Pauli in debye."""
    offset = np.zeros(3)
    terms: dict[qml.pauli.PauliWord, np.ndarray] = {}
    identity = np.eye(problem.num_qubits // 2)
    for axis, position in enumerate(positions):
        # Shift after SCF so the orbital gauge still matches the supplied state.
        matrix = origin[axis] * identity - np.asarray(position)
        operator = _mapped_one_body(problem, matrix)
        for word, coefficient in qml.pauli.pauli_sentence(operator).items():
            value = float(np.real_if_close(coefficient)) * _DEBYE_PER_AU
            if not word:
                offset[axis] += value
            elif value:
                terms.setdefault(word, np.zeros(3))[axis] = value
    return offset, terms


def _allocate_shots(budget, scores):
    """Reserve two samples per word and apportion the rest by largest remainder."""
    remaining = budget - 2 * len(scores)
    quotas = remaining * (scores / scores.sum())
    counts = np.floor(quotas).astype(int)
    order = np.argsort(counts - quotas, kind="stable")
    counts[order[: remaining - counts.sum()]] += 1
    return counts + 2


def _plus_probability(word, state, wires):
    operator = word.operation().sparse_matrix(wire_order=wires)
    if state.ndim == 1:
        mean = np.vdot(state, operator @ state).real
    else:
        mean = operator.multiply(state.T).sum().real
    return np.clip((1 + mean) / 2, 0, 1)


def _sample_dipole(state, num_qubits, terms, shots, seed, allocation, pilot_shots):
    """Simulate independent ±1 readouts, shared across Cartesian components."""
    if not terms:
        return np.zeros(3), np.zeros((3, 3)), np.zeros(3), []
    size = len(terms)
    pilot = 0
    if allocation == "variance_aware":
        pilot = (
            max(2, shots // (10 * size)) if pilot_shots is None else int(pilot_shots)
        )
    minimum = (pilot + 2) * size
    if shots < minimum:
        raise ValueError(
            f"Need at least {minimum} shots ({pilot} pilot and two estimation shots per Pauli term)"
        )

    rng = np.random.default_rng(seed)
    wires = range(num_qubits)
    # Stable ordering fixes remainder allocation and the seeded random stream.
    words = sorted(terms, key=lambda w: tuple(sorted(w.items())))
    probabilities = [_plus_probability(word, state, wires) for word in words]
    scores = np.ones(size)
    if allocation != "uniform":
        scores = np.array([np.linalg.norm(terms[word]) for word in words])
    pilot_plus: np.ndarray = np.zeros(size, dtype=int)
    if pilot:
        # Half a pseudocount per outcome keeps an all-equal pilot from
        # eliminating a term. The target is the trace of the covariance.
        pilot_plus = rng.binomial(pilot, probabilities, size=size)
        p = (pilot_plus + 0.5) / (pilot + 1)
        scores *= 2 * np.sqrt(p * (1 - p))
    counts = _allocate_shots(shots - pilot * size, scores)

    # Fresh samples keep the estimates and intervals valid conditional on
    # the pilot, even though its outcomes determined the allocation.
    estimate = np.zeros(3)
    covariance = np.zeros((3, 3))
    scale = np.zeros(3)
    measurements = []
    for index, word in enumerate(words):
        count = int(counts[index])
        plus = int(rng.binomial(count, probabilities[index]))
        observed = 2 * plus / count - 1
        weights = terms[word]
        estimate += weights * observed
        # Unbiased sample variance of the mean for ±1 outcomes.
        covariance += np.outer(weights, weights) * (1 - observed**2) / (count - 1)
        scale += weights**2 / count
        measurements.append(
            dict(
                pauli="".join(word.get(wire, "I") for wire in wires),
                coefficients=weights.tolist(),
                shots=count,
                plus_count=plus,
                pilot_shots=pilot,
                pilot_plus_count=int(pilot_plus[index]),
            )
        )
    # Two-sided marginal Hoeffding bounds remain valid for constant samples.
    radius = np.sqrt(2 * np.log(2 / 0.05) * scale)
    return estimate, covariance, radius, measurements


def estimate_dipole(
    problem: ResolvedProblem,
    state,
    *,
    shots: int,
    seed: int = 0,
    origin=None,
    allocation: str = "uniform",
    pilot_shots: int | None = None,
) -> dict:
    """Estimate the signed permanent molecular dipole in debye, ordered x, y, z.

    Supply a mapped normalized statevector or density matrix of a closed-shell
    molecular register. The origin defaults to the coordinate zero and uses
    the geometry's length unit. Choose ``uniform``, ``coefficient_weighted``
    or ``variance_aware`` allocation. Each nonidentity Pauli word gets at
    least two estimation shots. Variance-aware allocation also uses
    ``pilot_shots`` per word from the same budget (default approximately
    10% overall, at least two per word). Only fresh estimation shots
    contribute to the reported dipole and uncertainty.

    Standard errors and covariance use the sampled counts. Confidence intervals
    are conservative, componentwise 95% Hoeffding intervals for the total
    dipole on this fixed state. They include only measurement uncertainty.
    """
    if not problem.symbols or problem.multiplicity != 1:
        raise ValueError(
            "Expected a molecular problem with closed-shell reference orbitals"
        )
    if allocation not in ("uniform", "coefficient_weighted", "variance_aware"):
        raise ValueError(
            "Expected uniform, coefficient_weighted or variance_aware allocation"
        )
    checks = [("shots", shots, 1), ("seed", seed, 0)]
    if pilot_shots is not None:
        if allocation != "variance_aware":
            raise ValueError("pilot_shots requires variance_aware allocation")
        checks.append(("pilot_shots", pilot_shots, 2))
    for name, value, minimum in checks:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    state = _validated_state(state, 2**problem.num_qubits)
    origin = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected three finite origin coordinates")
    coords = convert_coordinates(
        problem.coordinates, from_unit=problem.unit, to_unit="bohr"
    )
    center = convert_coordinates(origin, from_unit=problem.unit, to_unit="bohr")
    core, positions, num_core, charges = _position_integrals(problem, coords)
    frozen = (2 * num_core * center - np.asarray(core).reshape(3)) * _DEBYE_PER_AU
    nuclear = (np.asarray(charges) @ (coords - center)) * _DEBYE_PER_AU
    offset, terms = _dipole_terms(problem, positions, center)
    sampled, covariance, radius, measurements = _sample_dipole(
        state, problem.num_qubits, terms, int(shots), int(seed), allocation, pilot_shots
    )
    active = offset + sampled
    total = active + frozen + nuclear
    estimation_used = sum(m["shots"] for m in measurements)
    pilot_used = sum(m["pilot_shots"] for m in measurements)
    return dict(
        unit="debye",
        axes=["x", "y", "z"],
        origin=origin.tolist(),
        origin_unit=problem.unit,
        active_electronic=active.tolist(),
        frozen_core=frozen.tolist(),
        nuclear=nuclear.tolist(),
        total=total.tolist(),
        standard_error=np.sqrt(np.diag(covariance)).tolist(),
        covariance=covariance.tolist(),
        confidence_interval_95=np.column_stack(
            (total - radius, total + radius)
        ).tolist(),
        shots=int(shots),
        allocation=allocation,
        shots_used=estimation_used + pilot_used,
        estimation_shots_used=estimation_used,
        pilot_shots_used=pilot_used,
        seed=int(seed),
        identity_offset=offset.tolist(),
        measurements=measurements,
    )
