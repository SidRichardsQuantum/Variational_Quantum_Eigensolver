import numpy as np
import pennylane as qml
import pytest

from common.problem import resolve_problem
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


def test_published_h2_grouped_measurement_rmse():
    # Finite_Shot_VQE.ipynb: H2 UCCSD, Adam, 25 updates, seed 0 (JW order).
    problem = resolve_problem(molecule="H2")
    state = np.zeros(16)
    state[0b0011] = -0.09091851742662162
    state[0b1100] = 0.9958583348995705
    offset, groups = measurement_settings(problem.hamiltonian, state, 4, grouped=True)
    _, allocation = estimate_energy(offset, groups, 1000, np.random.default_rng(0))
    assert allocation == (200,) * 5
    variances = [p @ (outcomes - p @ outcomes) ** 2 for p, outcomes in groups]
    rmse = np.sqrt(np.sum(np.asarray(variances) / allocation))
    # finite_shot_vqe.csv, analytic_rmse_Ha. Allow 1 nHa for numerical drift.
    assert rmse == pytest.approx(0.011896829243844472, abs=1e-9, rel=0)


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


def test_resolved_reference_scope_and_energy_variance():
    from common import energy_variance, reference_spectrum

    problem = resolve_problem(hamiltonian=-qml.Z(0) - qml.Z(1), num_qubits=2)
    full = reference_spectrum(problem)
    sector = reference_spectrum(problem, electrons=1, twice_ms=1)
    assert full["scope"] == {"kind": "full"}
    assert sector["scope"] == {"kind": "sector", "electrons": 1, "twice_ms": 1}
    assert full["energies_Ha"][0] == -2
    assert sector["energies_Ha"].tolist() == [0]
    assert energy_variance(problem, sector["eigenvectors"][:, 0]) == pytest.approx(0)
    psi = np.array([1, 0, 0, 1j]) / np.sqrt(2)
    assert energy_variance(problem, psi) == pytest.approx(4)
    assert energy_variance(problem, np.diag([0.5, 0, 0, 0.5])) == pytest.approx(4)


@pytest.mark.parametrize("mapping", ["jordan_wigner", "parity", "bravyi_kitaev"])
def test_spin_and_leakage(mapping):
    from common import state_diagnostics
    from common.encoding import encoding_cnots

    def ket(occupation):
        bits = [int(bit) for bit in occupation]
        for control, target in encoding_cnots(4, mapping):
            bits[target] ^= bits[control]
        index = sum(bit << (3 - i) for i, bit in enumerate(bits))
        return np.eye(16)[index]

    a, b = ket("1001"), ket("0110")
    singlet = (a - b) / np.sqrt(2)
    triplet = (a + b) / np.sqrt(2)
    polarized = ket("1000")

    def check(state, expected):
        result = state_diagnostics(state, 4, mapping=mapping, electrons=2, twice_ms=0)
        assert result == pytest.approx(
            dict(
                zip(
                    (
                        "particle_number",
                        "spin_projection",
                        "spin_squared",
                        "sector_weight",
                    ),
                    expected,
                )
            )
        )

    for psi, expected in (
        (singlet, (2, 0, 0, 1)),
        (triplet, (2, 0, 2, 1)),
        ((triplet + 1j * polarized) / np.sqrt(2), (1.5, 0.25, 1.375, 0.5)),
    ):
        check(psi, expected)
        check(np.outer(psi, psi.conj()), expected)
    check(
        (np.outer(singlet, singlet) + np.outer(polarized, polarized)) / 2,
        (1.5, 0.25, 0.375, 0.5),
    )


@pytest.mark.parametrize(
    "mapping,closed,split",
    [("jordan_wigner", 12, 6), ("parity", 8, 4), ("bravyi_kitaev", 8, 6)],
)
def test_spin_summed_1rdm(mapping, closed, split):
    from common import spin_summed_1rdm

    # Encoded determinants |1100> and |0110>. Moving the alpha electron
    # past the occupied beta wire introduces a minus sign.
    problem = resolve_problem(hamiltonian=qml.Z(0), num_qubits=4, mapping=mapping)
    determinant = np.eye(16)[closed]
    psi = (determinant + 1j * np.eye(16)[split]) / np.sqrt(2)
    closed_shell = np.diag([2, 0])
    coherent = np.array([[1.5, -0.5j], [0.5j, 0.5]])
    mixture = (np.outer(psi, psi.conj()) + np.outer(determinant, determinant)) / 2
    for state, expected in (
        (determinant, closed_shell),
        (psi, coherent),
        (mixture, (coherent + closed_shell) / 2),
    ):
        gamma = spin_summed_1rdm(problem, state)
        np.testing.assert_allclose(gamma, expected, atol=1e-12)
        np.testing.assert_allclose(gamma, gamma.conj().T, atol=1e-12)
        assert gamma.trace() == pytest.approx(2)
