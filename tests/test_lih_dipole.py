"""Signed dipole regression against independent PySCF CASCI(2,2) values."""

from dataclasses import replace

import numpy as np
import pennylane as qml
import pytest

from common import lih_dipole, reference_spectrum, resolve_problem
from common.units import convert_coordinates


@pytest.mark.parametrize("length,expected", [(1.6, -4.81985431), (2.4, -4.60406383)])
@pytest.mark.parametrize("mapping", ["jordan_wigner", "parity", "bravyi_kitaev"])
def test_lih_dipole_against_casci(length, expected, mapping):
    # Rotate the axis, translate the molecule and supply the geometry in bohr.
    xyz = [[length + 0.5, -0.3, 0.2], [0.5, -0.3, 0.2]]
    problem = resolve_problem(
        molecule="LiH",
        symbols=["H", "Li"],
        coordinates=convert_coordinates(xyz, from_unit="angstrom", to_unit="bohr"),
        unit="bohr",
        active_electrons=2,
        active_orbitals=2,
        mapping=mapping,
    )
    psi = reference_spectrum(problem, electrons=2, twice_ms=0)["eigenvectors"][:, 0]
    state = np.outer(psi, psi.conj()) if mapping == "parity" else psi
    d = lih_dipole(problem, state)
    assert d["total"] == pytest.approx(expected, abs=1e-5)
    assert d["total"] == pytest.approx(
        d["active_electronic"] + d["frozen_core"] + d["nuclear"]
    )
    assert d["bond_length_angstrom"] == pytest.approx(length)
    assert d["nuclear"] == pytest.approx(7.68512754 * length / 1.6, abs=1e-6)
    if length == 1.6 and mapping == "jordan_wigner":
        with pytest.raises(ValueError, match="differs"):
            lih_dipole(replace(problem, hamiltonian=qml.Z(0)), state)
        with pytest.raises(ValueError, match="normalized"):
            lih_dipole(problem, state * 2)
