import json

import numpy as np
import pennylane as qml
import pytest

from qite import qite_step, run_qite
from qite.diagnostics import step_diagnostics, summarize


def model(**kwargs):
    return run_qite(
        molecule="diagnostic_spin",
        hamiltonian=qml.Hamiltonian([1.0], [qml.Z(0)]),
        num_qubits=1,
        reference_state=[1],
        ansatz_name="RY-CZ",
        plot=False,
        seed=103,
        **kwargs,
    )


def test_metric_before_regularization():
    row = step_diagnostics(
        np.diag([2.0, 0.0]), [3.0, 1.0], [1.0, 1.0], 0.5, 1.0, "solve"
    )
    assert row["effective_rank"] == 1
    assert row["condition_number"] is None
    assert row["residual_norm"] == 0
    assert row["unregularized_residual_norm"] == pytest.approx(np.sqrt(2))
    assert row["update_norm"] == pytest.approx(np.sqrt(0.5))
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("solver", ["solve", "lstsq", "pinv"])
def test_diagnostics_cache_and_history(solver):
    cfg = dict(steps=2, solver=solver)
    plain = model(force=True, **cfg)
    assert "diagnostics" not in plain["varqite"]
    result = model(force=True, diagnostics=True, **cfg)
    assert result["energies"] == plain["energies"]
    assert result["config"] != plain["config"]
    diag = result["varqite"]["diagnostics"]
    assert len(diag["history"]) == result["steps"] == 2
    assert diag["eigenstate_residual"] == pytest.approx(
        np.sqrt(1 - result["energy"] ** 2), abs=1e-8
    )
    for i, row in enumerate(diag["history"]):
        assert row["solver"] == result["varqite"]["solver_history"][i]
        assert row["energy_change"] == pytest.approx(np.diff(result["energies"])[i])
        assert row["update_norm"] == pytest.approx(
            np.linalg.norm(np.diff(result["params_history"], axis=0)[i])
        )
    cached = model(diagnostics=True, **cfg)
    assert cached["cache_hit"] and cached["varqite"]["diagnostics"] == diag
    json.dumps(diag, allow_nan=False)


def test_stationary_energy_and_eigenstate_are_distinct():
    run = model(
        steps=4, dtau=0.0, diagnostics=True, energy_tol=1e-9, patience=2, force=True
    )
    assert run["steps"] == 2
    assert run["varqite"]["diagnostics"]["status"] == "stalled"
    eigen = model(
        steps=0,
        initial_params=np.zeros(run["final_params_shape"]),
        diagnostics=True,
        force=True,
    )
    assert eigen["varqite"]["diagnostics"]["status"] == "eigenstate"
    assert eigen["varqite"]["diagnostics"]["history"] == []


def test_instability_and_failed_candidate(monkeypatch):
    diag = summarize([{}], [0.0, 1.0], {"reason": "budget_exhausted"}, 0.1)
    assert diag["energy_increases"] == 1 and diag["status"] == "energy_increase"

    def reject(**kwargs):
        return np.full_like(qite_step(**kwargs), np.nan)

    monkeypatch.setattr("qite.core.qite_step", reject)
    run = model(steps=2, diagnostics=True, force=True)
    diag = run["varqite"]["diagnostics"]
    assert diag["status"] == "numerical_failure"
    assert diag["history"] == []


def test_cli_diagnostics_json(monkeypatch, capsys):
    from qite import __main__ as cli

    def run(**kwargs):
        print("Saving run")
        assert kwargs["diagnostics"]
        return {"varqite": {"diagnostics": {"history": []}}}

    monkeypatch.setattr(cli, "run_qite", run)
    cli.main(["run", "--diagnostics", "--no-plot"])
    streams = capsys.readouterr()
    assert json.loads(streams.out)["varqite"]["diagnostics"]["history"] == []
    assert "Saving run" in streams.err


def test_redundant_parameters_and_fallback():
    # The unused second parameter gives an exactly zero row and column.
    cache = {"diagnostics": []}

    def state(params):
        angle = float(params[0]) / 2
        return np.array([np.cos(angle), np.sin(angle)], dtype=complex)

    qite_step(
        params=np.zeros(2),
        energy_qnode=lambda p: float(np.sin(p[0])),
        state_qnode=state,
        dtau=0.1,
        num_wires=1,
        hamiltonian=qml.Hamiltonian([1.0], [qml.X(0)]),
        solver="solve",
        reg=0.0,
        cache=cache,
    )
    row = cache["diagnostics"][0]
    assert row["effective_rank"] == 1 and row["metric_dimension"] == 2
    assert row["condition_number"] is None
    assert row["solver"] == "lstsq"
    assert row["residual_norm"] < 1e-12
