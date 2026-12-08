"""
common.problem
==============

Shared problem-resolution helpers for chemistry and expert-mode workflows.
"""

# ruff: noqa: I001

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from . import mpl_env as _mpl_env  # noqa: F401

import pennylane as qml

from .hamiltonian import _normalise_static_key, build_hamiltonian, resolve_active_space
from .molecules import get_molecule_config, registry_active_space


@dataclass(frozen=True)
class ResolvedProblem:
    """
    Normalized problem description shared by solver entrypoints.

    ``cacheable`` is true for registry and explicit-geometry chemistry inputs.
    Expert-mode Hamiltonian inputs are normalized by ``resolve_problem`` but
    callers decide how to include the Hamiltonian fingerprint in their cache
    signature.
    """

    hamiltonian: qml.Hamiltonian
    num_qubits: int
    reference_state: np.ndarray | None
    molecule_label: str
    symbols: list[str]
    coordinates: np.ndarray
    basis: str
    charge: int
    multiplicity: int
    mapping: str
    unit: str
    active_electrons: int | None
    active_orbitals: int | None
    cacheable: bool


def resolve_problem(
    *,
    molecule: str = "H2",
    symbols=None,
    coordinates=None,
    basis: str = "sto-3g",
    charge: int = 0,
    multiplicity: int = 1,
    mapping: str = "jordan_wigner",
    unit: str = "angstrom",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    hamiltonian: qml.Hamiltonian | None = None,
    num_qubits: int | None = None,
    reference_state=None,
    default_reference_state: bool = False,
    require_reference_state: bool = False,
    reference_name: str = "reference_state",
) -> ResolvedProblem:
    """
    Resolve molecule, explicit-geometry, or expert-mode inputs.

    Registry mode uses ``molecule`` to look up symbols, coordinates, basis,
    charge, multiplicity, and active-space defaults. Explicit-geometry mode
    uses caller-provided ``symbols`` and ``coordinates`` with the supplied
    chemistry settings. Expert mode uses a prebuilt PennyLane ``hamiltonian``
    and optional ``reference_state``. Integer wires within the resolved register
    retain their labels; otherwise labels map to integers in first-appearance order.
    Reference bits follow integer wire order after that normalization.

    Parameters
    ----------
    molecule:
        Registry key in chemistry modes, or a label for expert-mode runs.
    symbols, coordinates:
        Explicit molecular geometry. Both are required when bypassing the
        molecule registry.
    basis, charge, multiplicity, mapping, unit:
        Chemistry settings forwarded to the shared Hamiltonian builder.
    active_electrons, active_orbitals:
        Optional active-space controls.
    hamiltonian:
        Prebuilt qubit Hamiltonian for expert mode.
    num_qubits:
        Number of system qubits in expert mode. If omitted, it is inferred from
        the Hamiltonian wires.
    reference_state:
        Computational-basis bitstring used by solvers that need an initial
        state.
    default_reference_state:
        In expert mode, create an all-zero reference state when no
        ``reference_state`` is provided.
    require_reference_state:
        In expert mode, raise when no reference state is provided.
    reference_name:
        Name used in validation error messages.

    Returns
    -------
    ResolvedProblem
        Normalized Hamiltonian, qubit count, reference state, chemistry
        metadata, active-space metadata, and cacheability flag.
    """
    mapping_norm = str(mapping).strip().lower()
    basis_norm = str(basis).strip().lower()
    unit_norm = str(unit).strip().lower()
    charge_int = int(charge)
    multiplicity_int = int(multiplicity)

    if (symbols is None) != (coordinates is None):
        raise ValueError("symbols and coordinates must be provided together.")

    if hamiltonian is not None:
        H = hamiltonian
        wire_order = list(H.wires)
        inferred_qubits = len(wire_order)
        resolved_num_qubits = (
            int(num_qubits) if num_qubits is not None else inferred_qubits
        )
        integer_wires = all(
            isinstance(w, (int, np.integer)) and 0 <= w < resolved_num_qubits
            for w in wire_order
        )
        if resolved_num_qubits < inferred_qubits:
            raise ValueError(
                "num_qubits cannot be smaller than the register required by the "
                "provided Hamiltonian."
            )
        if not integer_wires:
            H = H.map_wires({w: i for i, w in enumerate(wire_order)})

        if reference_state is None:
            if require_reference_state:
                raise ValueError(
                    f"{reference_name} is required when hamiltonian is provided."
                )
            resolved_reference: np.ndarray | None = (
                np.zeros(resolved_num_qubits, dtype=int)
                if default_reference_state
                else None
            )
        else:
            resolved_reference = np.array(reference_state, dtype=int)

        if (
            resolved_reference is not None
            and len(resolved_reference) != resolved_num_qubits
        ):
            raise ValueError(
                f"{reference_name} length must match num_qubits in Hamiltonian mode."
            )

        return ResolvedProblem(
            hamiltonian=H,
            num_qubits=resolved_num_qubits,
            reference_state=resolved_reference,
            molecule_label=str(molecule).strip() or "hamiltonian",
            symbols=list(symbols) if symbols is not None else [],
            coordinates=(
                np.array(coordinates, dtype=float)
                if coordinates is not None
                else np.array([], dtype=float)
            ),
            basis=basis_norm,
            charge=charge_int,
            multiplicity=multiplicity_int,
            mapping=mapping_norm,
            unit=unit_norm,
            active_electrons=(
                None if active_electrons is None else int(active_electrons)
            ),
            active_orbitals=(None if active_orbitals is None else int(active_orbitals)),
            cacheable=False,
        )

    if num_qubits is not None:
        raise ValueError("num_qubits is only supported when hamiltonian is provided.")
    if reference_state is not None:
        raise ValueError(
            f"{reference_name} is only supported when hamiltonian is provided."
        )

    if symbols is not None and coordinates is not None:
        (
            H,
            resolved_num_qubits,
            hf_state,
            symbols_out,
            coordinates_out,
            basis_out,
            charge_out,
            unit_out,
        ) = build_hamiltonian(
            molecule=None,
            symbols=list(symbols),
            coordinates=np.array(coordinates, dtype=float),
            charge=charge_int,
            multiplicity=multiplicity_int,
            basis=basis_norm,
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            mapping=mapping_norm,
            unit=unit_norm,
            return_metadata=True,
        )
        molecule_label = str(molecule).strip() or "molecule"
    else:
        active_electrons, active_orbitals = registry_active_space(
            molecule, active_electrons, active_orbitals
        )
        requested_multiplicity = None if multiplicity_int == 1 else multiplicity_int
        (
            H,
            resolved_num_qubits,
            hf_state,
            symbols_out,
            coordinates_out,
            basis_out,
            charge_out,
            unit_out,
        ) = build_hamiltonian(
            molecule=str(molecule),
            multiplicity=requested_multiplicity,
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            mapping=mapping_norm,
            unit=unit_norm,
            return_metadata=True,
        )
        molecule_label = str(molecule).strip()

        try:
            cfg = get_molecule_config(_normalise_static_key(str(molecule).strip()))
        except KeyError:
            cfg = None
        if cfg is not None and multiplicity_int == 1:
            multiplicity_int = int(cfg.get("multiplicity", 1))

    _, _, (resolved_active_electrons, resolved_active_orbitals) = resolve_active_space(
        symbols=list(symbols_out),
        coordinates=np.array(coordinates_out, dtype=float),
        charge=int(charge_out),
        multiplicity=multiplicity_int,
        basis=str(basis_out).strip().lower(),
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
    )

    return ResolvedProblem(
        hamiltonian=H,
        num_qubits=int(resolved_num_qubits),
        reference_state=np.array(hf_state, dtype=int),
        molecule_label=molecule_label,
        symbols=list(symbols_out),
        coordinates=np.array(coordinates_out, dtype=float),
        basis=str(basis_out).strip().lower(),
        charge=int(charge_out),
        multiplicity=multiplicity_int,
        mapping=mapping_norm,
        unit=str(unit_out).strip().lower(),
        active_electrons=resolved_active_electrons,
        active_orbitals=resolved_active_orbitals,
        cacheable=True,
    )


def problem_metadata(problem: ResolvedProblem) -> dict:
    """Resolved physical inputs for result provenance and scientific cache keys."""
    from .persist import canonical_hamiltonian

    return {
        "symbols": list(problem.symbols),
        "geometry": np.asarray(problem.coordinates).tolist(),
        "basis": problem.basis,
        "charge": problem.charge,
        "multiplicity": problem.multiplicity,
        "unit": problem.unit,
        "mapping": problem.mapping,
        "active_electrons": problem.active_electrons,
        "active_orbitals": problem.active_orbitals,
        "num_qubits": problem.num_qubits,
        "hamiltonian": canonical_hamiltonian(problem.hamiltonian),
        "reference_state": (
            None
            if problem.reference_state is None
            else problem.reference_state.tolist()
        ),
    }


def solver_inputs(problem: ResolvedProblem) -> dict:
    """Reuse exactly the resolved Hamiltonian, register and chemistry conventions."""
    return dict(
        symbols=problem.symbols,
        coordinates=problem.coordinates,
        basis=problem.basis,
        charge=problem.charge,
        multiplicity=problem.multiplicity,
        unit=problem.unit,
        active_electrons=problem.active_electrons,
        active_orbitals=problem.active_orbitals,
        hamiltonian=problem.hamiltonian,
        num_qubits=problem.num_qubits,
        reference_state=problem.reference_state,
    )
