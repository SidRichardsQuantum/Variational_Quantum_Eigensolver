"""Small lattice Hamiltonians with integer wires in site order."""

from math import isfinite
from operator import index

import pennylane as qml


def transverse_field_ising(num_sites: int, *, j=1.0, g=1.0, boundary="open"):
    """Return -J Σ ZZ - g Σ X. Each distinct bond is counted once."""
    sites = index(num_sites)
    if sites < 2 or isinstance(num_sites, bool):
        raise ValueError("An Ising chain requires at least two sites")
    if boundary not in ("open", "periodic"):
        raise ValueError("boundary must be open or periodic")
    if not all(isfinite(x) for x in (j, g)):
        raise ValueError("j and g must be finite")
    bonds = [(i, i + 1) for i in range(sites - 1)]
    if boundary == "periodic" and sites > 2:
        bonds.append((sites - 1, 0))
    return qml.Hamiltonian(
        [-j] * len(bonds) + [-g] * sites,
        [qml.Z(i) @ qml.Z(k) for i, k in bonds] + [qml.X(i) for i in range(sites)],
    )


def hubbard_dimer(*, t=1.0, u=4.0):
    """Two spinful sites, unshifted on-site repulsion, Jordan–Wigner encoding.

    Wire order is left up, left down, right up, right down. Energies are in
    the units of t and u. Restrict to two particles for the half-filled model.
    """
    if not all(isfinite(x) for x in (t, u)):
        raise ValueError("t and u must be finite")
    ops = []
    for i in (0, 1):
        for pauli in (qml.X, qml.Y):
            ops.append(pauli(i) @ qml.Z(i + 1) @ pauli(i + 2))
    # n_up n_down = (I - Z_up - Z_down + Z_up Z_down) / 4.
    ops.extend(
        [
            qml.Identity(0),
            *(qml.Z(i) for i in range(4)),
            qml.Z(0) @ qml.Z(1),
            qml.Z(2) @ qml.Z(3),
        ]
    )
    return qml.Hamiltonian([-t / 2] * 4 + [u / 2] + [-u / 4] * 4 + [u / 4] * 2, ops)
