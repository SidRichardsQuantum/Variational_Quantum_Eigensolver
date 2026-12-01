import numpy as np
import pennylane as qml
import pytest

from common.sectors import sector_spectrum
from vqe.measurement import estimate_energy, measurement_settings


def test_shared_readout_preserves_perfect_anticorrelation():
    # On the singlet, Y0 and Y1 always cancel when measured together.
    singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)
    hamiltonian = 2 * qml.I(0) + qml.Y(0) + qml.Y(1)
    offset, groups = measurement_settings(hamiltonian, singlet, 2, grouped=True)
    assert len(groups) == 1
    assert estimate_energy(offset, groups, 7, np.random.default_rng(42)) == (2, (7,))
    offset, terms = measurement_settings(hamiltonian, singlet, 2, grouped=False)
    assert estimate_energy(offset, terms, 7, np.random.default_rng(42))[1] == (4, 3)


@pytest.mark.parametrize(
    "mapping,index", [("jordan_wigner", 8), ("parity", 15), ("bravyi_kitaev", 13)]
)
def test_sector_spectrum_decodes_occupations(mapping, index):
    # Occupied alpha orbital zero in each encoding.
    energies, vectors = sector_spectrum(
        np.diag(np.arange(16)), 4, electrons=1, twice_ms=1, mapping=mapping
    )
    assert len(energies) == 2
    state = np.eye(16)[index]
    assert np.linalg.norm(vectors.T @ state) ** 2 == pytest.approx(1)
    np.testing.assert_allclose(np.diag(np.arange(16)) @ vectors, vectors * energies)
