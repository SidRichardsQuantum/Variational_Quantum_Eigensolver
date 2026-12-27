from types import SimpleNamespace

import numpy as np
import pennylane as qml
import pytest

from common import identify_excitation, resolve_problem
from vqe import run_eom_qse, run_eom_vqe, run_lr_vqe


@pytest.mark.parametrize("solver", [run_lr_vqe, run_eom_vqe, run_eom_qse])
def test_response_vectors_are_opt_in_and_follow_root_order(solver):
    config = dict(molecule="H2", ansatz_name="UCCSD", k=3, steps=4, seed=0)
    plain = solver(**config, force=True)
    result = solver(**config, return_states=True)
    assert "states_real" not in plain
    assert result["config"]["return_states"]
    assert result["eigenvalues"] == pytest.approx(plain["eigenvalues"], abs=1e-9)
    states = np.array(result["states_real"]) + 1j * np.array(result["states_imag"])
    assert states.shape == (len(result["eigenvalues"]), 16)
    assert len(states) > 0
    np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1)
    cached = solver(**config, return_states=True)
    assert cached["states_real"] == result["states_real"]
    problem = resolve_problem(molecule="H2")
    for energy, state in zip(result["eigenvalues"], states):
        report = identify_excitation(
            problem, state, electrons=2, twice_ms=0, energy_Ha=energy
        )
        assert sum(report["overlaps"]) == pytest.approx(report["sector_weight"])
        if solver is run_lr_vqe:
            assert report["expectation_Ha"] == pytest.approx(energy)
        elif solver is run_eom_vqe:
            assert report["assignment"] == "unverified"


def test_sector_assignment_groups_degeneracies_and_rejects_leakage():
    problem = SimpleNamespace(
        num_qubits=4, mapping="jordan_wigner", hamiltonian=qml.Z(0)
    )
    basis = np.eye(16)

    def identify(ket, energy):
        return identify_excitation(
            problem, ket, energy_Ha=energy, electrons=2, twice_ms=0
        )

    state = (basis[3] + 1j * basis[6]) / np.sqrt(2)
    report = identify(state, 1)
    assert report["overlaps"] == pytest.approx([0, 1])
    assert report["assignment"] == "E1"
    assert identify(state, 0)["assignment"] == "unverified"
    assert identify(basis[0], 1)["assignment"] == "unverified"
    assert identify((basis[3] + basis[12]) / np.sqrt(2), 0)["assignment"] == "mixed"
    with pytest.raises(ValueError):
        identify(2 * state, 1)
