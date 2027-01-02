"""
vqe.adapt
---------

Adaptive Derivative-Assembled Pseudo-Trotter VQE (ADAPT-VQE).

This implementation is chemistry-oriented:
- reference state: Hartree–Fock determinant
- operator pool: UCC singles/doubles excitations (UCCS / UCCD / UCCSD)

Algorithm
----------------------
Iterate:
  1) (inner loop) optimize parameters for the current operator list
  2) (outer loop) score each remaining pool operator by |dE/dθ| at θ=0 if appended
  3) append the max-gradient operator if above tolerance
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import pennylane as qml
from pennylane import numpy as np

from common.encoding import apply_encoding
from common.persist import cached_compute_runtime
from common.problem import problem_metadata, resolve_problem
from common.termination import stopping_config

from .ansatz import _build_ucc_data
from .engine import apply_optional_noise, build_optimizer, make_device
from .io_utils import (
    ensure_dirs,
    load_run_record,
    make_filename_prefix,
    make_run_config_dict,
    run_signature,
    save_run_record,
)


@dataclass(frozen=True)
class PoolOp:
    kind: str  # "single" | "double"
    wires: Tuple[int, ...]


def _make_ucc_pool(
    *,
    symbols: Sequence[str],
    coordinates,
    basis: str,
    charge: int,
    pool: str,
    multiplicity: int = 1,
    active_electrons=None,
    active_orbitals=None,
) -> Tuple[List[PoolOp], np.ndarray]:
    singles, doubles, hf_state = _build_ucc_data(
        symbols,
        coordinates,
        basis=basis,
        charge=int(charge),
        multiplicity=multiplicity,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
    )

    pool_key = str(pool).strip().lower()
    if pool_key in {"uccsd", "ucc-sd", "sd", "both"}:
        ops = [PoolOp("single", tuple(ex)) for ex in singles] + [
            PoolOp("double", tuple(ex)) for ex in doubles
        ]
    elif pool_key in {"uccs", "ucc-s", "s", "singles"}:
        ops = [PoolOp("single", tuple(ex)) for ex in singles]
    elif pool_key in {"uccd", "ucc-d", "uccdoubles", "d", "doubles"}:
        ops = [PoolOp("double", tuple(ex)) for ex in doubles]
    else:
        raise ValueError("pool must be one of: 'uccsd', 'uccs', 'uccd'")

    return ops, np.array(hf_state, dtype=int)


def _apply_selected_ops(
    theta,
    *,
    hf_state: np.ndarray,
    ops: Sequence[PoolOp],
    num_wires: int,
) -> None:
    qml.BasisState(np.array(hf_state, dtype=int), wires=range(int(num_wires)))

    if len(ops) == 0:
        return

    if len(theta) != len(ops):
        raise ValueError(
            f"theta length {len(theta)} does not match ops length {len(ops)}"
        )

    for t, op in zip(theta, ops):
        if op.kind == "single":
            qml.SingleExcitation(t, wires=list(op.wires))
        elif op.kind == "double":
            qml.DoubleExcitation(t, wires=list(op.wires))
        else:
            raise ValueError(f"Unknown op kind: {op.kind!r}")


def _energy_qnode_factory(
    *,
    H,
    dev,
    hf_state: np.ndarray,
    ops: Sequence[PoolOp],
    num_wires: int,
    noisy: bool,
    depolarizing_prob: float,
    amplitude_damping_prob: float,
    phase_damping_prob: float,
    bit_flip_prob: float,
    phase_flip_prob: float,
    noise_model: Optional[Callable[[list[int]], None]],
    diff_method: str,
    mapping: str = "jordan_wigner",
):
    @qml.qnode(dev, diff_method=diff_method)
    def energy(theta):
        _apply_selected_ops(theta, hf_state=hf_state, ops=ops, num_wires=num_wires)
        apply_encoding(range(int(num_wires)), mapping)
        apply_optional_noise(
            bool(noisy),
            float(depolarizing_prob),
            float(amplitude_damping_prob),
            float(phase_damping_prob),
            float(bit_flip_prob),
            float(phase_flip_prob),
            int(num_wires),
            noise_model=noise_model,
        )
        return qml.expval(H)

    return energy


def _inner_optimize(
    *,
    energy_qnode,
    theta_init,
    optimizer_name: str,
    stepsize: float,
    steps: int,
    progress_callback: Optional[Callable[[dict], None]] = None,
) -> Tuple[np.ndarray, List[float]]:
    theta = np.array(theta_init, requires_grad=True)

    # Empty-ansatz case:
    # the circuit contains no variational parameters, so the energy is
    # independent of theta and there is nothing to optimize.
    if len(theta) == 0:
        e0 = float(energy_qnode(theta))
        if progress_callback is not None:
            progress_callback({"iteration": 0, "total_iterations": 0, "energy": e0})
        return theta, [e0]

    opt = build_optimizer(str(optimizer_name), stepsize=float(stepsize))

    energies: List[float] = [float(energy_qnode(theta))]
    if progress_callback is not None:
        progress_callback(
            {"iteration": 0, "total_iterations": int(steps), "energy": energies[0]}
        )

    for step in range(int(steps)):
        try:
            theta, _ = opt.step_and_cost(energy_qnode, theta)
        except AttributeError:
            theta = opt.step(energy_qnode, theta)
        e = float(energy_qnode(theta))
        energies.append(e)
        if progress_callback is not None:
            progress_callback(
                {"iteration": step + 1, "total_iterations": int(steps), "energy": e}
            )

    return theta, energies


def run_adapt_vqe(
    molecule: str = "H2",
    *,
    pool: str = "uccsd",
    max_ops: int = 20,
    grad_tol: float = 1e-3,
    inner_steps: int = 50,
    inner_stepsize: float = 0.2,
    optimizer_name: str = "Adam",
    seed: int = 0,
    mapping: str = "jordan_wigner",
    noisy: bool = False,
    depolarizing_prob: float = 0.0,
    amplitude_damping_prob: float = 0.0,
    phase_damping_prob: float = 0.0,
    bit_flip_prob: float = 0.0,
    phase_flip_prob: float = 0.0,
    noise_model: Optional[Callable[[list[int]], None]] = None,
    plot: bool = True,
    force: bool = False,
    progress_callback: Optional[Callable[[dict], None]] = None,
    symbols=None,
    coordinates=None,
    basis="sto-3g",
    charge=0,
    multiplicity=1,
    unit="angstrom",
    active_electrons=None,
    active_orbitals=None,
    hamiltonian=None,
    num_qubits=None,
    reference_state=None,
):
    """
    Run ADAPT-VQE with a UCC excitation pool.

    ``progress_callback`` optionally observes synchronous ``inner_optimization``,
    ``outer_completed``, and ``pool_scored`` events containing computed energies,
    outer iteration and selected-operator count. Inner events also contain
    ``iteration`` and ``total_iterations``. A cache hit emits only ``cache_hit``.
    Callback exceptions propagate; callbacks never affect the cache signature.
    Runtime/cache metadata are additive. Legacy cached results without a stored
    compute runtime remain reusable and omit that unavailable measurement.

    Returns
    -------
    dict
        {
          "energy": float,
          "energies": [float],                 # per outer iteration (post inner-opt)
          "inner_energies": [[float]],         # per outer iteration
          "pool_scores": [[{"kind":..., "wires":[...], "magnitude":...}]],
          "max_gradients": [float],            # per outer iteration (pre-append)
          "selected_operators": [{"kind":..., "wires":[...]}],
          "final_params": [float],
          "num_qubits": int,
          "config": dict,
        }
    """
    start_time = time.perf_counter()
    ensure_dirs()
    np.random.seed(int(seed))

    mapping_norm = str(mapping).strip().lower()

    stopping_config(max_ops)
    stopping_config(inner_steps)
    if not np.isfinite(grad_tol) or grad_tol < 0:
        raise ValueError("grad_tol must be finite and non-negative")
    if hamiltonian is not None:
        raise ValueError(
            "ADAPT's UCC pool requires chemistry inputs; expert Hamiltonians are unsupported"
        )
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
        num_qubits=num_qubits,
        reference_state=reference_state,
    )
    H, num_wires = problem.hamiltonian, problem.num_qubits
    symbols, coordinates = problem.symbols, problem.coordinates
    basis, charge, multiplicity = problem.basis, problem.charge, problem.multiplicity
    pool_ops, hf_state = _make_ucc_pool(
        symbols=symbols,
        coordinates=coordinates,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
        pool=str(pool),
        active_electrons=problem.active_electrons,
        active_orbitals=problem.active_orbitals,
    )
    if len(hf_state) != num_wires:
        raise ValueError("ADAPT pool and resolved Hamiltonian registers differ")

    from common.persist import canonical_noise

    noise = canonical_noise(
        noisy=bool(noisy),
        p_dep=float(depolarizing_prob),
        p_amp=float(amplitude_damping_prob),
        p_phase_damp=float(phase_damping_prob),
        p_bit_flip=float(bit_flip_prob),
        p_phase_flip=float(phase_flip_prob),
        model=(None if noise_model is None else "custom"),
    )
    effective_noisy = bool(noise)

    if not bool(effective_noisy):
        depolarizing_prob = 0.0
        amplitude_damping_prob = 0.0
        phase_damping_prob = 0.0
        bit_flip_prob = 0.0
        phase_flip_prob = 0.0

    # Config + caching
    cfg = make_run_config_dict(
        symbols=symbols,
        coordinates=coordinates,
        basis=basis,
        ansatz_desc=f"ADAPT-VQE({str(pool).strip().lower()})",
        optimizer_name=str(optimizer_name),
        stepsize=float(inner_stepsize),
        max_iterations=int(inner_steps),
        seed=int(seed),
        mapping=mapping_norm,
        noisy=bool(effective_noisy),
        depolarizing_prob=float(depolarizing_prob),
        amplitude_damping_prob=float(amplitude_damping_prob),
        phase_damping_prob=float(phase_damping_prob),
        bit_flip_prob=float(bit_flip_prob),
        phase_flip_prob=float(phase_flip_prob),
        molecule_label=str(molecule).strip(),
    )
    cfg.update(problem_metadata(problem))
    cfg["termination_schema"] = 1
    cfg["adapt_pool"] = str(pool).strip().lower()
    cfg["adapt_max_ops"] = int(max_ops)
    cfg["adapt_grad_tol"] = float(grad_tol)
    cfg["adapt_inner_steps"] = int(inner_steps)
    cfg["adapt_inner_stepsize"] = float(inner_stepsize)
    cfg["noise_model"] = (
        getattr(noise_model, "__name__", str(noise_model))
        if noise_model is not None
        else None
    )

    sig = run_signature(cfg)
    base_prefix = make_filename_prefix(
        cfg,
        noisy=bool(effective_noisy),
        seed=int(seed),
        hash_str=sig,
        algo=None,
    )
    prefix = f"{base_prefix}_adapt"

    if not force:
        record = load_run_record(prefix)
        if record is not None:
            cached = dict(record["result"])
            compute_runtime = cached_compute_runtime(cached)
            if compute_runtime is not None:
                cached["compute_runtime_s"] = compute_runtime
            cached["runtime_s"] = float(time.perf_counter() - start_time)
            cached["cache_hit"] = True
            if progress_callback is not None:
                progress_callback(
                    {"phase": "cache_hit", "energy": float(cached["energy"])}
                )
            return cached

    # Device + diff method
    dev = make_device(int(num_wires), noisy=bool(effective_noisy))
    diff_method = "finite-diff" if bool(effective_noisy) else "parameter-shift"

    # ADAPT state
    selected: List[PoolOp] = []
    selected_set: set[PoolOp] = set()

    theta = np.array([], requires_grad=True)

    energies_outer: List[float] = []
    inner_energies: List[List[float]] = []
    max_gradients: List[float] = []
    pool_scores: List[list[dict]] = []

    termination = {
        "reason": "operator_budget_exhausted",
        "criterion": "pool_gradient",
        "threshold": float(grad_tol),
        "diagnostic": None,
        "budget": int(max_ops),
    }
    # Outer loop
    for _outer in range(int(max_ops) + 1):

        def report_inner(event):
            if progress_callback is not None:
                progress_callback(
                    {
                        **event,
                        "phase": "inner_optimization",
                        "outer_iteration": _outer,
                        "selected_operators": len(selected),
                    }
                )

        # Inner optimization for current ansatz
        energy_qnode = _energy_qnode_factory(
            mapping=mapping_norm,
            H=H,
            dev=dev,
            hf_state=hf_state,
            ops=selected,
            num_wires=int(num_wires),
            noisy=bool(effective_noisy),
            depolarizing_prob=float(depolarizing_prob),
            amplitude_damping_prob=float(amplitude_damping_prob),
            phase_damping_prob=float(phase_damping_prob),
            bit_flip_prob=float(bit_flip_prob),
            phase_flip_prob=float(phase_flip_prob),
            noise_model=noise_model,
            diff_method=diff_method,
        )

        theta, traj = _inner_optimize(
            energy_qnode=energy_qnode,
            theta_init=theta,
            optimizer_name=str(optimizer_name),
            stepsize=float(inner_stepsize),
            steps=int(inner_steps),
            progress_callback=report_inner if progress_callback is not None else None,
        )

        e_now = float(traj[-1])
        if not np.isfinite(e_now) or not np.all(np.isfinite(theta)):
            raise FloatingPointError("ADAPT numerical failure: non-finite iterate")
        energies_outer.append(e_now)
        inner_energies.append([float(x) for x in traj])
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "outer_completed",
                    "outer_iteration": _outer,
                    "selected_operators": len(selected),
                    "energy": e_now,
                }
            )

        # Stop if we've already hit the operator budget
        if len(selected) >= int(max_ops):
            break

        # Score pool operators by gradient magnitude at theta_new=0 when appended
        best_op: Optional[PoolOp] = None
        best_grad_abs: float = -1.0

        scores = []
        for cand in pool_ops:
            if cand in selected_set:
                continue

            ops_plus = list(selected) + [cand]
            energy_plus = _energy_qnode_factory(
                mapping=mapping_norm,
                H=H,
                dev=dev,
                hf_state=hf_state,
                ops=ops_plus,
                num_wires=int(num_wires),
                noisy=bool(effective_noisy),
                depolarizing_prob=float(depolarizing_prob),
                amplitude_damping_prob=float(amplitude_damping_prob),
                phase_damping_prob=float(phase_damping_prob),
                bit_flip_prob=float(bit_flip_prob),
                phase_flip_prob=float(phase_flip_prob),
                noise_model=noise_model,
                diff_method=diff_method,
            )

            theta_plus = np.concatenate([np.array(theta, dtype=float), np.array([0.0])])
            theta_plus = np.array(theta_plus, requires_grad=True)

            g = qml.grad(energy_plus)(theta_plus)
            g_last = float(np.abs(g[-1]))
            if not np.isfinite(g_last):
                raise FloatingPointError(
                    "ADAPT numerical failure: non-finite pool gradient"
                )

            scores.append(
                dict(kind=cand.kind, wires=list(map(int, cand.wires)), magnitude=g_last)
            )
            if g_last > best_grad_abs:
                best_grad_abs = g_last
                best_op = cand

        pool_scores.append(scores)
        max_gradients.append(float(best_grad_abs))
        if progress_callback is not None:
            progress_callback(
                {
                    "phase": "pool_scored",
                    "outer_iteration": _outer,
                    "selected_operators": len(selected),
                    "energy": e_now,
                    "max_gradient": (
                        float(best_grad_abs) if best_op is not None else None
                    ),
                }
            )

        # Convergence check
        if best_op is None:
            termination["reason"] = "pool_exhausted"
            break
        termination["diagnostic"] = float(best_grad_abs)
        if float(best_grad_abs) < float(grad_tol):
            termination["reason"] = "tolerance_satisfied"
            break

        # Append best operator with initial parameter 0
        selected.append(best_op)
        selected_set.add(best_op)
        theta = np.array(
            np.concatenate([np.array(theta, dtype=float), np.array([0.0])]),
            requires_grad=True,
        )

    termination["updates"] = sum(max(0, len(values) - 1) for values in inner_energies)
    result = {
        "termination": termination,
        "steps": termination["updates"],
        "energy": float(energies_outer[-1]) if energies_outer else float("nan"),
        "energies": [float(x) for x in energies_outer],
        "inner_energies": inner_energies,
        "pool_scores": pool_scores,
        "max_gradients": [float(x) for x in max_gradients],
        "selected_operators": [
            {"kind": op.kind, "wires": [int(w) for w in op.wires]} for op in selected
        ],
        "final_params": [float(x) for x in np.array(theta, dtype=float).tolist()],
        "num_qubits": int(num_wires),
        "config": cfg,
        "compute_runtime_s": float(time.perf_counter() - start_time),
        "cache_hit": False,
    }
    result["runtime_s"] = result["compute_runtime_s"]

    save_run_record(prefix, {"config": cfg, "result": result})
    print(f"\n💾 Saved ADAPT-VQE run record: results/vqe/{prefix}.json\n")

    if plot:
        try:
            import matplotlib.pyplot as plt

            from common.plotting import build_filename, save_plot

            plt.figure(figsize=(8, 5))
            plt.plot(range(len(energies_outer)), energies_outer, lw=2)
            plt.xlabel("ADAPT iteration")
            plt.ylabel("Energy (Ha)")
            plt.grid(True, alpha=0.35)
            plt.title(f"{molecule} — ADAPT-VQE ({str(pool).strip().upper()})")
            plt.tight_layout()

            fname = build_filename(
                topic="adapt_conv",
                ansatz=f"ADAPT_{str(pool).strip().upper()}",
                optimizer=str(optimizer_name),
                mapping=mapping_norm,
                seed=int(seed),
                dep=float(depolarizing_prob) if bool(effective_noisy) else None,
                amp=float(amplitude_damping_prob) if bool(effective_noisy) else None,
                noise_scan=False,
                multi_seed=False,
            )
            save_plot(fname, kind="vqe", molecule=str(molecule).strip(), show=True)
        except Exception as exc:
            print(f"⚠️ ADAPT-VQE plotting failed (non-fatal): {exc}")

    return result
