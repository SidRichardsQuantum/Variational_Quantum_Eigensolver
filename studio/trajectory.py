"""Reconstruct saved four-qubit H₂ dynamics on demand."""

import numpy as np
import pennylane as qml

from common import resolve_problem
from qite import StateTrajectory, reconstruct_trajectory
from qite.engine import build_ansatz, make_device, make_state_qnode


def saved_trajectory(row):
    cfg, result = row["resolved_config"], row["result"]
    if (
        cfg.get("hamiltonian") is not None
        or cfg["symbols"] != ["H", "H"]
        or cfg["basis"] != "sto-3g"
        or result["num_qubits"] != 4
    ):
        raise ValueError("Exact replay supports four-qubit H₂ in STO-3G.")
    inputs = {
        key: cfg[key]
        for key in (
            "symbols",
            "basis",
            "charge",
            "multiplicity",
            "mapping",
            "active_electrons",
            "active_orbitals",
        )
    }
    inputs["coordinates"] = np.asarray(cfg["geometry"], dtype=float)
    problem = resolve_problem(**inputs, unit=cfg["unit"], default_reference_state=True)
    if problem.num_qubits != 4:
        raise ValueError("Saved and resolved registers differ.")
    ansatz, _ = build_ansatz(
        cfg["ansatz"],
        4,
        **inputs,
        seed=cfg["seed"],
        ansatz_kwargs=cfg["ansatz_kwargs"],
        requires_grad=False,
        hf_state=np.asarray(problem.reference_state, dtype=int),
    )
    qnode = make_state_qnode(make_device(4, noisy=False), ansatz, 4, noisy=False)
    path = reconstruct_trajectory(result, qnode, wire_order=range(4))
    if not np.array_equal(path.times, np.arange(cfg["steps"] + 1) * cfg["dtau"]):
        raise ValueError("Recorded times disagree with the evolution settings.")
    final = np.asarray(result["final_state_real"]) + 1j * np.asarray(
        result["final_state_imag"]
    )
    if final.shape != path.states[-1].shape or not np.allclose(
        path.states[-1], final, atol=1e-8, rtol=0
    ):
        raise ValueError("Replayed final state disagrees with the saved run.")
    H = problem.hamiltonian
    energy = path.expectation(H)
    if not np.allclose(energy, result["energies"], atol=1e-8, rtol=0):
        raise ValueError("Replayed energies disagree with the saved run.")
    levels, vectors = np.linalg.eigh(qml.matrix(H, wire_order=path.wire_order))
    amplitudes = vectors.conj().T @ path.states[0]
    phases = np.exp(-1j * np.outer(path.times, levels))
    exact = StateTrajectory(
        path.times, (phases * amplitudes) @ vectors.T, path.wire_order
    )

    def observables(states):
        return dict(
            energy_Ha=states.expectation(H).tolist(),
            Z0=states.expectation(qml.Z(0)).tolist(),
            Z0Z1=states.expectation(qml.Z(0) @ qml.Z(1)).tolist(),
        )

    return dict(
        states_real=path.states.real.tolist(),
        states_imag=path.states.imag.tolist(),
        times_au=path.times.tolist(),
        variational=observables(path),
        exact=observables(exact),
        fidelity=path.fidelity_to(exact).tolist(),
        max_drift_Ha=float(np.max(np.abs(energy - energy[0]))),
    )
