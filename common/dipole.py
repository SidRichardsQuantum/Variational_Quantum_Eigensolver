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
    return core_positions, positions, len(core), mol.n_electrons - 2 * len(core)


def _one_body_operator(problem, matrix):
    fermion = qml.qchem.fermionic_observable(np.zeros(1), matrix)
    if problem.mapping == "jordan_wigner":
        operator = qml.jordan_wigner(fermion)
    elif problem.mapping == "parity":
        operator = qml.parity_transform(fermion, problem.num_qubits)
    else:
        operator = qml.bravyi_kitaev(fermion, problem.num_qubits)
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
    core_positions, positions, num_core, active_electrons = _position_integrals(
        problem, coords
    )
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
        "active_electrons": active_electrons,
        "active_orbitals": problem.num_qubits // 2,
        "active_electronic": active_D,
        "frozen_core": core_D,
        "nuclear": nuclear_D,
        "total": active_D + core_D + nuclear_D,
    }
