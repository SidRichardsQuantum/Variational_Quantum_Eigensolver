"""Regenerate the Studio gallery with python -m studio.replays."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pennylane as qml
from scipy.optimize import minimize_scalar

from common import resolve_problem
from common.geometry import generate_geometry
from qite.core import run_qite, run_qrte
from qite.engine import build_ansatz, make_device, make_state_qnode
from vqe import run_vqe
from vqe.adapt import run_adapt_vqe

from .history import artifacts
from .trajectory import saved_trajectory


def preparation():
    """Compare a common UCCSD start against the exact four-qubit eigensystem."""
    symbols, coordinates = generate_geometry("H2_BOND", 0.74)
    problem = dict(symbols=symbols, coordinates=coordinates, basis="sto-3g")
    settings = dict(**problem, initial_params=[0.8, -0.6, -1.4], steps=40, plot=False)
    vqe = {
        name: run_vqe(**settings, optimizer_name=name, stepsize=step)["energies"]
        for name, step in (("Adam", 0.15), ("GradientDescent", 0.35))
    }
    result = run_qite(**settings, dtau=0.12)
    ansatz, _ = build_ansatz("UCCSD", 4, **problem, hf_state=np.array([1, 1, 0, 0]))
    node = make_state_qnode(make_device(4), ansatz, 4, noisy=False)
    states = np.array([node(np.asarray(p)) for p in result["params_history"]])
    levels, vectors = np.linalg.eigh(matrix(0.74))
    weights = abs(states @ vectors.conj()) ** 2
    if not np.allclose(weights @ levels, result["energies"], atol=1e-8, rtol=0):
        raise ValueError("Reconstructed VarQITE energies disagree with the solver")
    times = np.arange(len(states)) * result["dtau"]
    exact = weights[0] * np.exp(-2 * np.outer(times, levels - levels[0]))
    exact /= exact.sum(axis=1, keepdims=True)
    return dict(
        reference=levels[0],
        vqe=vqe,
        times=times.tolist(),
        energies=result["energies"],
        exact_energies=(exact @ levels).tolist(),
        ground=weights[:, 0].tolist(),
        exact_ground=exact[:, 0].tolist(),
    )


def dynamics():
    result = run_qrte(
        steps=64, dt=0.05, ansatz_name="StronglyEntanglingLayers", plot=False
    )
    row = next(
        r
        for r in artifacts().values()
        if r["method"] == "varqrte"
        and r["result"]["params_history"] == result["params_history"]
        and r["result"]["energies"] == result["energies"]
    )
    return saved_trajectory(row)


def growth():
    result = run_adapt_vqe(
        "H4_RECTANGLE", max_ops=4, inner_steps=12, inner_stepsize=0.05, plot=False
    )
    return {
        k: result[k]
        for k in (
            "inner_energies",
            "selected_operators",
            "max_gradients",
            "pool_scores",
            "num_qubits",
        )
    }


def matrix(distance):
    symbols, coordinates = generate_geometry("H2_BOND", distance)
    h = resolve_problem(symbols=symbols, coordinates=coordinates).hamiltonian
    return qml.matrix(h, wire_order=range(4))


def energy(h, a, b):
    # |1100> after SingleExcitation(a, [0,2]) and DoubleExcitation(b, [0,1,2,3]).
    c = np.cos(a / 2)
    state = np.array([c * np.cos(b / 2), -np.sin(a / 2), -c * np.sin(b / 2)])
    return float((state @ h @ state).real)


def scan():
    rows = []
    for d in range(34, 235, 4):
        h = matrix(d / 100)
        block = h[np.ix_([12, 6, 3], [12, 6, 3])]
        optimum = minimize_scalar(
            lambda b: energy(block, 0, b), bounds=(-np.pi, np.pi), method="bounded"
        )
        rows.append([d / 100, optimum.fun, energy(block, 0, 0)])
    return rows


def landscape():
    h = matrix(0.74)[np.ix_([12, 6, 3], [12, 6, 3])]
    grid = np.linspace(-np.pi, np.pi, 41)
    surface = [[energy(h, a, b) for a in grid] for b in grid]
    return dict(
        surface=surface, paths=[descent(h, [2.2, -1.4]), descent(h, [2.6, -2.2])]
    )


def descent(h, initial):
    path = []
    x = np.array(initial)
    for _ in range(51):
        path.append([*x, energy(h, *x)])
        gradient = [
            (energy(h, *(x + e)) - energy(h, *(x - e))) / 2e-5 for e in np.eye(2) * 1e-5
        ]
        x -= 0.45 * np.array(gradient)
    return path


if __name__ == "__main__":
    with TemporaryDirectory(prefix="studio-gallery-") as directory:
        os.environ["VQE_PENNYLANE_DATA_DIR"] = directory
        data = dict(
            adapt=growth(),
            dynamics=dynamics(),
            scan=scan(),
            landscape=landscape(),
            preparation=preparation(),
        )
    Path(__file__).with_name("replays.json").write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"
    )
