"""H2 absorption at 0.7414 Å against PySCF FCI transition densities."""

import numpy as np
import pytest

from common import reference_spectrum, resolve_problem, transition_dipole


@pytest.mark.parametrize("mapping", ["jordan_wigner", "parity", "bravyi_kitaev"])
def test_h2_bright_and_dark_transitions(mapping):
    # Rotate the parity case to exercise all three components in laboratory axes.
    axis = np.array([1, 2, 2]) / 3 if mapping == "parity" else np.array([0, 0, 1])
    problem = resolve_problem(
        molecule="H2",
        mapping=mapping,
        symbols=["H", "H"],
        coordinates=[np.zeros(3), 0.7414 * axis],
    )
    spectrum = reference_spectrum(problem, electrons=2, twice_ms=0)
    energies = spectrum["energies_Ha"]
    ground, triplet, bright, _ = spectrum["eigenvectors"].T
    dark = transition_dipole(problem, ground, triplet)
    np.testing.assert_allclose(dark, 0, atol=1e-9)
    moment = transition_dipole(problem, ground, bright)
    np.testing.assert_allclose(abs(moment), 1.16007319 * axis, atol=1e-7, rtol=0)
    strength = (2 / 3) * (energies[2] - energies[0]) * np.vdot(moment, moment).real
    assert strength == pytest.approx(0.86790380055, abs=1e-7)
    np.testing.assert_allclose(
        transition_dipole(problem, ground, 1j * bright), -1j * moment
    )
    with pytest.raises(ValueError, match="orthogonal"):
        transition_dipole(problem, ground, ground)
