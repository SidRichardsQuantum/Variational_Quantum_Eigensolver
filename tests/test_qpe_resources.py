import json
from copy import deepcopy

import numpy as np
import pennylane as qml
import pytest

from qpe import repetitions_for_success, run_qpe
from qpe.core import _make_qpe_circuit, _canonical_evolution_hamiltonian
from qpe.resources import _decompose


@pytest.mark.parametrize(
    "p,confidence,expected",
    [
        (0, 0.95, None),
        (1, 0.95, 1),
        (0.1, 0.95, 29),
        (0.5, 0.75, 2),
        (0.5, 0.750001, 3),
        (0.9, 0.99, 2),
    ],
)
def test_minimum_trials(p, confidence, expected):
    assert repetitions_for_success(p, confidence) == expected


def test_rare_target():
    assert repetitions_for_success(1e-20) == 299573227355399099343


@pytest.mark.parametrize(
    "p,c", [(-0.1, 0.95), (1.1, 0.9), (np.nan, 0.9), (0.5, 1), (0.5, 0), (0.5, np.nan)]
)
def test_bad_probabilities(p, c):
    with pytest.raises(ValueError):
        repetitions_for_success(p, c)


@pytest.mark.parametrize("bits", ["", "0", "ab", "101", 1])
def test_invalid_target(bits):
    with pytest.raises(ValueError, match="target_bin"):
        run_qpe(n_ancilla=2, target_bin=bits)


def spin(**options):
    cfg = dict(
        hamiltonian=qml.Z(0),
        hf_state=[1],
        t=np.pi / 2,
        n_ancilla=2,
        shots=None,
        plot=False,
        target_bin="01",
    )
    return run_qpe(**{**cfg, **options})


def test_analytic_and_sampled_cost():
    fresh = spin(force=True)
    report = fresh["resources"]
    assert report["target_probability"] == pytest.approx(1)
    assert report["repetitions"] == 1
    assert spin()["resources"] == report
    assert spin()["cache_hit"]
    assert "resources" not in spin(target_bin=None)
    sampled = spin(shots=10, target_bin="11")["resources"]
    assert sampled["probability_source"] == "sample_frequency"
    assert sampled["repetitions"] is None and sampled["total_gates"] is None
    assert spin(confidence=0.8)["resources"]["confidence"] == 0.8
    json.dumps(report, allow_nan=False)


def test_preparation_channel_after_x_only():
    result = spin(preparation_depolarizing_prob=0.3)
    r = result["resources"]
    assert r["target_probability"] == pytest.approx(0.8)
    assert r["repetitions"] == 2
    assert r["total_gates"] == 2 * r["per_shot"]["gates"]
    assert r["per_shot"]["stages"]["preparation"]["gates"] == 1
    assert spin(preparation_depolarizing_prob=0.3)["cache_hit"]
    assert spin(hf_state=[0], target_bin="11", preparation_depolarizing_prob=0.3)[
        "resources"
    ]["target_probability"] == pytest.approx(1)


def test_cost_matches_full_tape():
    H = qml.Hamiltonian([0.1, 0.6, -0.2], [qml.I(0), qml.X(0) @ qml.Z(1), qml.Y(1)])
    result = run_qpe(
        hamiltonian=H,
        hf_state=[1, 0],
        n_ancilla=3,
        t=0.7,
        trotter_steps=2,
        shots=None,
        plot=False,
        target_bin="010",
    )
    shot = result["resources"]["per_shot"]
    node = _make_qpe_circuit(
        _canonical_evolution_hamiltonian(H),
        [1, 0],
        3,
        0.7,
        2,
        {},
        None,
        gates=[qml.X(0)],
    )
    ops = _decompose(node.construct((), {}))
    assert shot["gates"] == len(ops)
    assert shot["depth"] == qml.tape.QuantumScript(ops).graph.get_depth()
    assert shot["two_qubit"] == sum(len(op.wires) == 2 for op in ops)
    assert shot["controlled_evolutions"] == 7
    assert shot["trotter_slices"] == 14
    assert shot["total_qubits"] == 5
    assert shot["controlled_gates"] == 7 * shot["stages"]["power_0"]["gates"]


@pytest.mark.parametrize("method", ["vqe", "varqite"])
def test_saved_gate_replay(method):
    from qite import run_qite
    from vqe import run_vqe

    run = run_qite if method == "varqite" else run_vqe
    source = run(
        hamiltonian=qml.Z(0),
        reference_state=[1],
        num_qubits=1,
        ansatz_name="RY-CZ",
        steps=1,
        plot=False,
        seed=41,
    )
    gate = spin(preparation=source)
    ideal = spin(preparation=source, target_bin=None)
    assert gate["probs"] == pytest.approx(ideal["probs"], abs=1e-9)
    assert gate["resources"]["per_shot"]["stages"]["preparation"]["gates"] > 1
    assert gate["preparation"]["method"] == method
    assert spin(preparation=source)["cache_hit"]
    changed = deepcopy(source)
    changed["final_params"][0] += 1.0
    with pytest.raises(ValueError, match="differs"):
        spin(preparation=changed)


def test_cli_resource_controls(tmp_path, monkeypatch, capsys):
    from qpe import __main__ as cli

    saved = tmp_path / "source.json"
    saved.write_text(json.dumps({"result": {"steps": 1}}))

    def run(**kwargs):
        assert kwargs["preparation"] == {"steps": 1}
        assert kwargs["target_bin"] == "01" and kwargs["confidence"] == 0.8
        assert kwargs["shots"] is None
        assert kwargs["preparation_depolarizing_prob"] == 0.05
        return {
            "best_bitstring": "01",
            "energy": -1.0,
            "hf_energy": -1.0,
            "resources": {"repetitions": 3},
        }

    monkeypatch.setattr(cli, "run_qpe", run)
    cli.main(
        [
            "--analytic",
            "--ancillas",
            "2",
            "--target-bin",
            "01",
            "--confidence",
            "0.8",
            "--preparation",
            str(saved),
            "--preparation-depolarizing-prob",
            "0.05",
        ]
    )
    assert '"repetitions": 3' in capsys.readouterr().out
