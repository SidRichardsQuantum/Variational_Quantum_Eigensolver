"""
vqe.lr_vqe
---------
Linear-Response VQE (LR-VQE) for excited states.

True Stage-1 implementation: tangent-space TDA generalized EVP.

Given converged VQE parameters θ* and reference state |ψ(θ*)⟩ with energy E0:

    |∂i⟩ ≈ (|ψ(θ*+δ e_i)⟩ - |ψ(θ*-δ e_i)⟩) / (2δ)

Metric:
    S_ij = ⟨∂i|∂j⟩

Response (TDA):
    A_ij = ⟨∂i|(H - E0)|∂j⟩

Solve:
    A c = ω S c

Return ω_k and energies E0 + ω_k.

Noiseless only (statevector reference).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pennylane as qml

from common.problem import problem_metadata, resolve_problem, solver_inputs

from .core import run_vqe
from .engine import build_ansatz as engine_build_ansatz
from .engine import make_device, make_state_qnode
from .io_utils import (
    ensure_dirs,
    load_run_record,
    make_filename_prefix,
    make_run_config_dict,
    run_signature,
    save_run_record,
)
from .optimizer import get_optimizer_stepsize
from .response import response_states


def _json_safe_complex_matrix(M: np.ndarray, *, tol: float = 1e-14):
    out: list[list[float | list[float]]] = []
    for row in M.tolist():
        r: list[float | list[float]] = []
        for x in row:
            z = complex(x)
            if abs(z.imag) < float(tol):
                r.append(float(z.real))
            else:
                r.append([float(z.real), float(z.imag)])
        out.append(r)
    return out


def _solve_generalized_evp(
    A: np.ndarray,
    S: np.ndarray,
    *,
    eps: float,
    k: int,
    return_states: bool = False,
) -> Tuple[List[float], Dict[str, Any], np.ndarray | None]:
    A = 0.5 * (A + A.conj().T)
    S = 0.5 * (S + S.conj().T)

    s_evals, s_evecs = np.linalg.eigh(S)
    s_evals = np.real(s_evals)

    keep = np.where(s_evals > float(eps))[0]
    if keep.size == 0:
        raise RuntimeError(
            f"All overlap eigenvalues are <= eps={eps}. "
            "Try lowering eps or increasing VQE convergence / fd_eps."
        )

    Uk = s_evecs[:, keep]
    sk = s_evals[keep]

    X = Uk @ np.diag(1.0 / np.sqrt(sk))
    At = X.conj().T @ A @ X
    At = 0.5 * (At + At.conj().T)

    if return_states:
        w_sorted, vectors = np.linalg.eigh(At)
    else:
        w_sorted = np.linalg.eigvalsh(At)

    k_eff = int(max(1, k))
    w_out = [float(x) for x in w_sorted[:k_eff]]

    diag: Dict[str, Any] = {
        "eps": float(eps),
        "subspace_dim": int(A.shape[0]),
        "kept_rank": int(keep.size),
        "S_eigs": [float(x) for x in s_evals.tolist()],
        "S_eig_min_kept": float(sk.min()),
        "S_eig_max_kept": float(sk.max()),
        "S_condition_kept": float((sk.max() / sk.min()) if sk.min() > 0 else np.inf),
    }
    coefficients = X @ vectors[:, :k_eff] if return_states else None
    return w_out, diag, coefficients


def _state_to_ket(state_or_rho: np.ndarray) -> np.ndarray:
    st = np.asarray(state_or_rho)
    if st.ndim == 1:
        return st
    raise ValueError(
        "LR-VQE requires a statevector backend (noiseless). "
        "Got a density matrix; noisy LR is not implemented in this stage."
    )


def _exact_evals_from_hamiltonian(H: Any, n_qubits: int) -> np.ndarray:
    Hmat = np.asarray(
        qml.matrix(H, wire_order=list(range(int(n_qubits)))), dtype=complex
    )
    return np.sort(np.linalg.eigvalsh(Hmat).real)


def run_lr_vqe(
    molecule: str = "H2",
    *,
    k: int = 3,
    ansatz_name: str = "UCCSD",
    optimizer_name: str = "Adam",
    steps: int = 50,
    stepsize: float | None = None,
    seed: int = 0,
    mapping: str = "jordan_wigner",
    symbols=None,
    coordinates=None,
    basis: str = "sto-3g",
    charge: int = 0,
    multiplicity: int = 1,
    unit: str = "angstrom",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    hamiltonian=None,
    num_qubits: int | None = None,
    reference_state=None,
    ansatz_kwargs=None,
    fd_eps: float = 1e-3,
    eps: float = 1e-10,
    return_states: bool = False,
    force: bool = False,
    plot: bool = False,
    show: bool = True,
    save: bool = False,
) -> Dict[str, Any]:
    """
    Estimate low-lying excitation energies with a linear-response VQE model.

    The routine first obtains a VQE reference with the requested ansatz and
    optimizer settings, then builds finite-difference tangent vectors around
    the optimized parameters. It solves a projected generalized eigenvalue
    problem in that tangent space and reports excitation energies above the VQE
    reference.

    Parameters
    ----------
    molecule:
        Molecule registry key.
    k:
        Maximum number of positive excitation roots to return.
    ansatz_name, optimizer_name, steps, stepsize, seed:
        Settings for the underlying VQE reference calculation. When
        ``stepsize`` is omitted, the calibrated optimizer default is used.
    mapping:
        Fermion-to-qubit mapping passed to the shared Hamiltonian builder.
    fd_eps:
        Finite-difference displacement used to estimate tangent vectors.
    eps:
        Numerical cutoff used when conditioning the overlap matrix.
    return_states:
        Include normalized tangent D c directions in
        states_real and states_imag, one row per root. Check overlaps and
        Rayleigh energies independently before interpreting these as states.
    force:
        Recompute instead of reusing a matching cached result.
    plot, show, save:
        Controls for the optional spectrum comparison plot.

    Returns
    -------
    dict
        Result dictionary with ``reference_energy``, ``excitations``,
        ``eigenvalues``, solver ``diagnostics``, the cache ``config``, and
        serialized tangent-space matrices ``S`` and ``A``.
    """
    ensure_dirs()
    resolved_stepsize = (
        get_optimizer_stepsize(str(optimizer_name))
        if stepsize is None
        else float(stepsize)
    )

    mapping_norm = str(mapping).strip().lower()
    molecule_label = str(molecule).strip()

    problem = resolve_problem(
        molecule=molecule,
        symbols=symbols,
        coordinates=coordinates,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
        unit=unit,
        mapping=mapping,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        hamiltonian=hamiltonian,
        num_qubits=num_qubits,
        reference_state=reference_state,
    )
    H = problem.hamiltonian
    symbols, coordinates = problem.symbols, problem.coordinates
    basis, charge, multiplicity = problem.basis, problem.charge, problem.multiplicity
    active_electrons, active_orbitals = (
        problem.active_electrons,
        problem.active_orbitals,
    )
    num_qubits = problem.num_qubits

    cfg = make_run_config_dict(
        symbols=symbols,
        coordinates=coordinates,
        basis=str(basis).strip().lower(),
        ansatz_desc=str(ansatz_name),
        optimizer_name=str(optimizer_name),
        stepsize=resolved_stepsize,
        max_iterations=int(steps),
        seed=int(seed),
        mapping=mapping_norm,
        noisy=False,
        depolarizing_prob=0.0,
        amplitude_damping_prob=0.0,
        molecule_label=molecule_label,
    )
    cfg.update(problem_metadata(problem))
    cfg["ansatz_kwargs"] = dict(ansatz_kwargs or {})
    cfg["lr"] = {
        "k": int(k),
        "fd_eps": float(fd_eps),
        "eps": float(eps),
        "approx": "tangent_tda",
    }

    if return_states:
        cfg["return_states"] = True
    sig = run_signature(cfg)
    prefix = make_filename_prefix(
        cfg, noisy=False, seed=int(seed), hash_str=sig, algo="lr"
    )

    want_plot = bool(plot) or bool(save)
    show_plot = bool(show) or bool(save)

    if not force:
        record = load_run_record(prefix)
        if record is not None:
            res = record["result"]
            if want_plot:
                from .visualize import plot_lr_vqe_spectrum

                exact_evals = _exact_evals_from_hamiltonian(H, int(num_qubits))
                plot_lr_vqe_spectrum(
                    exact_evals,
                    res,
                    molecule_label=molecule_label,
                    show=show_plot,
                    save=bool(save),
                )
            return res

    vqe_res = run_vqe(
        molecule=str(molecule),
        seed=int(seed),
        steps=int(steps),
        stepsize=resolved_stepsize,
        plot=False,
        ansatz_name=str(ansatz_name),
        optimizer_name=str(optimizer_name),
        noisy=False,
        depolarizing_prob=0.0,
        amplitude_damping_prob=0.0,
        force=True,
        mapping=mapping_norm,
        **solver_inputs(problem),
        ansatz_kwargs=ansatz_kwargs,
    )

    theta_star = np.asarray(vqe_res["final_params"], dtype=float).ravel()
    if theta_star.size < 1:
        raise ValueError("LR-VQE requires at least 1 variational parameter.")

    E0 = float(vqe_res["energy"])

    dev = make_device(int(num_qubits), noisy=False)

    ansatz_fn, _ = engine_build_ansatz(
        str(ansatz_name),
        int(num_qubits),
        mapping=mapping_norm,
        seed=int(seed),
        symbols=symbols,
        coordinates=coordinates,
        charge=int(charge),
        multiplicity=multiplicity,
        basis=str(basis).strip().lower(),
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        reference_state=problem.reference_state,
        ansatz_kwargs=ansatz_kwargs,
    )

    state_qnode = make_state_qnode(
        dev,
        ansatz_fn,
        int(num_qubits),
        noisy=False,
        symbols=symbols,
        coordinates=coordinates,
        charge=int(charge),
        multiplicity=multiplicity,
        basis=str(basis).strip().lower(),
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        reference_state=problem.reference_state,
        ansatz_kwargs=ansatz_kwargs,
    )

    p = int(theta_star.size)
    dpsi: list[np.ndarray] = []
    for i in range(p):
        e = np.zeros_like(theta_star)
        e[i] = 1.0
        psi_p = _state_to_ket(state_qnode(theta_star + float(fd_eps) * e))
        psi_m = _state_to_ket(state_qnode(theta_star - float(fd_eps) * e))
        dpsi.append((psi_p - psi_m) / (2.0 * float(fd_eps)))

    D = np.stack(dpsi, axis=1)

    Hmat = np.asarray(
        qml.matrix(H, wire_order=list(range(int(num_qubits)))), dtype=complex
    )
    Heff = Hmat - float(E0) * np.eye(Hmat.shape[0], dtype=complex)

    S = D.conj().T @ D
    A = D.conj().T @ (Heff @ D)

    S = 0.5 * (S + S.conj().T)
    A = 0.5 * (A + A.conj().T)

    omegas, diag, coefficients = _solve_generalized_evp(
        A, S, return_states=return_states, eps=float(eps), k=int(k)
    )
    energies = [float(E0 + w) for w in omegas]

    result: Dict[str, Any] = {
        "num_qubits": int(num_qubits),
        "reference_energy": float(E0),
        "excitations": omegas,
        "eigenvalues": energies,
        "diagnostics": {
            **diag,
            "fd_eps": float(fd_eps),
            "reference": {
                "ansatz": str(ansatz_name),
                "optimizer": str(optimizer_name),
                "steps": int(steps),
                "stepsize": resolved_stepsize,
                "seed": int(seed),
                "mapping": mapping_norm,
            },
        },
        "config": cfg,
        "matrices": {
            "S": _json_safe_complex_matrix(S),
            "A": _json_safe_complex_matrix(A),
        },
    }

    if coefficients is not None:
        result.update(response_states(D @ coefficients, "tangent"))
    save_run_record(prefix, {"config": cfg, "result": result})

    if want_plot:
        from .visualize import plot_lr_vqe_spectrum

        exact_evals = _exact_evals_from_hamiltonian(H, int(num_qubits))
        plot_lr_vqe_spectrum(
            exact_evals,
            result,
            molecule_label=molecule_label,
            show=show_plot,
            save=bool(save),
        )

    return result
