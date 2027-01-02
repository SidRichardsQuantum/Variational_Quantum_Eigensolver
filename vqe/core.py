"""
vqe.core
--------
High-level orchestration of Variational Quantum Eigensolver (VQE) workflows.

Includes:
- Main VQE runner (`run_vqe`)
- Noise studies and multi-seed averaging
- Optimizer / ansatz comparisons
- Geometry scans (bond lengths, angles)
- Fermion-to-qubit mapping comparisons
"""

from __future__ import annotations

import time
from typing import Any, Callable

import pennylane as qml
from pennylane import numpy as np

from common.metrics import compute_fidelity
from common.molecules import MOLECULES, registry_active_space
from common.persist import cached_compute_runtime, canonical_hamiltonian
from common.problem import problem_metadata, resolve_problem
from common.termination import optimize, stopping_config, supplied_parameters
from common.units import coordinate_unit_label

from .auto_ansatz import resolve_auto_ansatz
from .engine import (
    build_ansatz as engine_build_ansatz,
)
from .engine import (
    build_optimizer as engine_build_optimizer,
)
from .engine import (
    make_device,
    make_energy_qnode,
    make_state_qnode,
)
from .hamiltonian import build_hamiltonian, generate_geometry
from .io_utils import (
    ensure_dirs,
    load_run_record,
    make_filename_prefix,
    make_run_config_dict,
    run_signature,
    save_run_record,
)
from .optimizer import get_optimizer_stepsize
from .visualize import (
    plot_convergence,
    plot_energy_traces,
    plot_error_points,
    plot_noise_statistics,
)


def _noise_probs_for_type(noise_type: str, level: float) -> dict[str, float]:
    level_f = float(level)
    noise_type_norm = str(noise_type).strip().lower()

    out = {
        "depolarizing_prob": 0.0,
        "amplitude_damping_prob": 0.0,
        "phase_damping_prob": 0.0,
        "bit_flip_prob": 0.0,
        "phase_flip_prob": 0.0,
    }

    if noise_type_norm == "depolarizing":
        out["depolarizing_prob"] = level_f
    elif noise_type_norm in {"amplitude", "amplitude_damping"}:
        out["amplitude_damping_prob"] = level_f
    elif noise_type_norm in {"phase", "phase_damping"}:
        out["phase_damping_prob"] = level_f
    elif noise_type_norm in {"bit", "bit_flip"}:
        out["bit_flip_prob"] = level_f
    elif noise_type_norm in {"phase_flip", "phaseflip"}:
        out["phase_flip_prob"] = level_f
    elif noise_type_norm == "combined":
        out["depolarizing_prob"] = level_f
        out["amplitude_damping_prob"] = level_f
    else:
        raise ValueError(
            "Unknown noise_type "
            f"{noise_type!r} (use depolarizing, amplitude_damping, phase_damping, "
            "bit_flip, phase_flip, or combined)."
        )

    return out


def _format_noise_point(noise_kwargs: dict[str, float]) -> str:
    parts: list[str] = []
    mapping = (
        ("depolarizing_prob", "dep"),
        ("amplitude_damping_prob", "amp"),
        ("phase_damping_prob", "phase"),
        ("bit_flip_prob", "bit"),
        ("phase_flip_prob", "phase_flip"),
    )
    for key, label in mapping:
        val = float(noise_kwargs.get(key, 0.0))
        if val > 0.0:
            parts.append(f"{label}={val:g}")
    return ", ".join(parts)


def _hamiltonian_term_count(H: qml.Hamiltonian) -> int | None:
    try:
        return int(len(H.ops))
    except Exception:
        pass

    try:
        return int(len(H))
    except Exception:
        return None


def _select_low_qubit_molecules(
    *,
    molecules=None,
    max_qubits: int,
    mapping: str,
    unit: str,
):
    names = list(molecules) if molecules is not None else list(MOLECULES.keys())
    selected: list[dict[str, Any]] = []

    for mol in names:
        problem = resolve_problem(molecule=str(mol), mapping=mapping, unit=unit)
        qubits = int(problem.num_qubits)
        if qubits > int(max_qubits):
            continue

        H = problem.hamiltonian
        matrix = np.asarray(
            qml.matrix(H, wire_order=list(range(qubits))),
            dtype=complex,
        )
        exact_eigs = np.linalg.eigvalsh(matrix)

        selected.append(
            {
                "molecule": str(mol),
                "num_qubits": qubits,
                "exact_ground_energy": float(np.min(exact_eigs).real),
                "hamiltonian_terms": _hamiltonian_term_count(H),
            }
        )

    selected.sort(key=lambda row: (row["num_qubits"], row["molecule"]))
    return selected


# ================================================================
# MAIN VQE EXECUTION
# ================================================================
def _scan_layout(config):
    # For built-in ansatzes these inputs determine wire, gate and parameter order.
    keys = (
        "ansatz",
        "ansatz_kwargs",
        "symbols",
        "basis",
        "charge",
        "multiplicity",
        "mapping",
        "active_electrons",
        "active_orbitals",
        "num_qubits",
        "reference_state",
    )
    return {key: config[key] for key in keys}


def run_vqe(
    molecule: str = "H2",
    seed: int = 0,
    steps: int = 75,
    stepsize: float | None = None,
    plot: bool = True,
    ansatz_name: str = "UCCSD",
    ansatz_kwargs: dict[str, Any] | None = None,
    optimizer_name: str = "Adam",
    noisy: bool = False,
    depolarizing_prob: float = 0.0,
    amplitude_damping_prob: float = 0.0,
    phase_damping_prob: float = 0.0,
    bit_flip_prob: float = 0.0,
    phase_flip_prob: float = 0.0,
    force: bool = False,
    symbols=None,
    coordinates=None,
    basis: str = "sto-3g",
    charge: int = 0,
    multiplicity: int = 1,
    unit: str = "angstrom",
    mapping: str = "jordan_wigner",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    hamiltonian: qml.Hamiltonian | None = None,
    num_qubits: int | None = None,
    reference_state=None,
    *,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    energy_tol: float | None = None,
    patience: int = 1,
    initial_params=None,
    initialization_source: dict | None = None,
    interface: str = "autograd",
):
    """
    Run a ground-state VQE optimization.

    Set interface="torch" for CPU float64 backpropagation and torch.optim
    on noiseless simulations. The default uses PennyLane optimizers.

    The input problem can be provided in three modes:

    - registry mode with ``molecule="H2"`` or another registered name
    - explicit-geometry mode with ``symbols`` and ``coordinates``
    - expert mode with a prebuilt ``hamiltonian``, ``num_qubits``, and an
      optional computational-basis ``reference_state``

    Parameters
    ----------
    molecule:
        Molecule registry key or label used for explicit/expert-mode runs.
    seed:
        Random seed used when initializing ansatz parameters.
    steps:
        Number of optimizer steps. The returned energy history includes the
        initial energy, so ``len(result["energies"]) == steps + 1``.
    stepsize:
        Optimizer step size. When omitted, the calibrated package default for
        ``optimizer_name`` is used.
    ansatz_name:
        Ansatz name from the VQE registry. ``"auto"`` selects a conservative
        ansatz from the Hamiltonian structure for supported model problems.
    ansatz_kwargs:
        Extra ansatz-specific keyword arguments included in cache signatures.
    optimizer_name:
        Optimizer registry key, for example ``"Adam"``.
    noisy:
        Whether to use a mixed-state device and insert configured noise
        channels during energy evaluation.
    depolarizing_prob, amplitude_damping_prob, phase_damping_prob,
    bit_flip_prob, phase_flip_prob:
        Per-operation noise probabilities. They are ignored unless ``noisy`` is
        true, but remain part of normalized run metadata.
    force:
        Recompute even when a matching cached JSON result exists.
    progress_callback:
        Optional synchronous observer receiving fresh dictionaries with ``phase``,
        ``iteration``, ``total_iterations``, and computed ``energy``. Iteration zero
        is the initial energy. A cache hit emits one ``cache_hit`` event, never a
        replay of optimization. The observer is excluded from cache signatures;
        its exceptions propagate to the caller and abort the run.
    symbols, coordinates:
        Explicit molecular geometry. Use with ``basis``, ``charge``,
        ``multiplicity``, ``unit``, and optional active-space settings.
    mapping:
        Fermion-to-qubit mapping passed to the shared Hamiltonian builder.
    active_electrons, active_orbitals:
        Optional active-space controls for chemistry Hamiltonians.
    hamiltonian, num_qubits, reference_state:
        Expert-mode problem definition. Non-contiguous Hamiltonian wires are
        remapped to ``range(num_qubits)`` by the shared resolver.

    Returns
    -------
    dict
        Result dictionary containing ``energy``, ``energies``, ``steps``,
        ``final_state_real``, ``final_state_imag``, ``num_qubits``, active-space
        metadata, resolved ``ansatz``, ``ansatz_kwargs``, ``final_params``,
        ``params_history``, ``runtime_s``, ``compute_runtime_s``,
        ``cache_hit``, and ``ansatz_selection`` when auto-selection was used.
    """
    stopping = stopping_config(steps, energy_tol, patience)
    if initial_params is not None and not np.all(
        np.isfinite(np.asarray(initial_params, dtype=float))
    ):
        raise ValueError("initial_params must be finite")
    if initialization_source is not None and initial_params is None:
        raise ValueError("initialization_source requires initial_params")
    start_time = time.perf_counter()
    ensure_dirs()
    np.random.seed(int(seed))
    if interface == "torch":
        if noisy:
            raise ValueError("Torch VQE requires a noiseless simulation")
        from .torch_backend import optimizer_config

        backend, resolved_stepsize = optimizer_config(optimizer_name, stepsize)
    elif interface == "autograd":
        resolved_stepsize = (
            get_optimizer_stepsize(str(optimizer_name))
            if stepsize is None
            else float(stepsize)
        )

    else:
        raise ValueError("interface must be 'autograd' or 'torch'")

    mapping_norm = str(mapping).strip().lower()
    problem = resolve_problem(
        molecule=molecule,
        symbols=symbols,
        coordinates=coordinates,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
        mapping=mapping,
        unit=unit,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        hamiltonian=hamiltonian,
        num_qubits=num_qubits,
        reference_state=reference_state,
        reference_name="reference_state",
    )
    H = problem.hamiltonian
    qubits = problem.num_qubits
    molecule_label = problem.molecule_label
    symbols_out = problem.symbols
    coordinates_out = problem.coordinates
    basis_out = problem.basis
    charge_out = problem.charge
    multiplicity_out = problem.multiplicity
    unit_out = problem.unit
    resolved_active_electrons = problem.active_electrons
    resolved_active_orbitals = problem.active_orbitals
    hamiltonian_mode = hamiltonian is not None
    cache_enabled = bool(problem.cacheable or hamiltonian_mode)
    resolved_ansatz_name, resolved_ansatz_kwargs, ansatz_selection = (
        resolve_auto_ansatz(
            str(ansatz_name),
            H,
            int(qubits),
            ansatz_kwargs=ansatz_kwargs,
        )
    )

    # --- Configuration & caching ---
    cfg = make_run_config_dict(
        symbols=symbols_out,
        coordinates=coordinates_out,
        basis=basis_out,
        ansatz_desc=str(resolved_ansatz_name),
        optimizer_name=str(optimizer_name),
        stepsize=resolved_stepsize,
        max_iterations=int(steps),
        seed=int(seed),
        mapping=mapping_norm,
        noisy=bool(noisy),
        depolarizing_prob=float(depolarizing_prob),
        amplitude_damping_prob=float(amplitude_damping_prob),
        phase_damping_prob=float(phase_damping_prob),
        bit_flip_prob=float(bit_flip_prob),
        phase_flip_prob=float(phase_flip_prob),
        molecule_label=molecule_label,
        charge=charge_out,
        unit=unit_out,
        active_electrons=resolved_active_electrons,
        active_orbitals=resolved_active_orbitals,
        ansatz_kwargs=resolved_ansatz_kwargs,
    )
    if interface == "torch":
        cfg["backend"] = backend
    cfg["multiplicity"] = int(multiplicity_out)
    cfg.update(problem_metadata(problem))
    cfg["initialization_source"] = initialization_source
    cfg["termination_schema"] = 1
    cfg["stopping"] = stopping
    cfg["initial_params"] = (
        None
        if initial_params is None
        else np.asarray(initial_params, dtype=float).tolist()
    )
    if ansatz_selection is not None:
        cfg["ansatz_selection"] = dict(ansatz_selection)
    if hamiltonian_mode:
        cfg["hamiltonian"] = canonical_hamiltonian(H)
        cfg["num_qubits"] = int(qubits)
        cfg["reference_state"] = (
            None
            if reference_state is None
            else np.array(reference_state, dtype=int).tolist()
        )

    if (
        initialization_source
        and initialization_source.get("kind") in ("geometry_scan", "torch_initializer")
        and "layout" in initialization_source
    ):
        if initialization_source["layout"] != _scan_layout(cfg):
            raise ValueError(
                "Initialization source has an incompatible ansatz or register"
            )

    prefix = None
    if cache_enabled:
        sig = run_signature(cfg)
        prefix = make_filename_prefix(
            cfg,
            noisy=bool(cfg.get("noise")),
            seed=int(seed),
            hash_str=sig,
            algo="vqe",
        )

        if not force:
            record = load_run_record(prefix)
            cached: dict[str, Any] | None = None
            if record is not None:
                cached = dict(record["result"])
                cached_compute = cached_compute_runtime(cached)
                if cached_compute is None:
                    cached = None
                else:
                    cached["compute_runtime_s"] = cached_compute
            if record is not None and cached is not None:
                cached["runtime_s"] = float(time.perf_counter() - start_time)
                cached["cache_hit"] = True
                if progress_callback is not None:
                    progress_callback(
                        {
                            "phase": "cache_hit",
                            "iteration": int(cached["steps"]),
                            "total_iterations": int(steps),
                            "energy": cached["energy"],
                        }
                    )
                return cached

    # --- Device, ansatz, optim, QNodes ---
    dev = make_device(int(qubits), noisy=bool(cfg.get("noise")))

    ansatz_fn, params0 = engine_build_ansatz(
        str(resolved_ansatz_name),
        int(qubits),
        mapping=mapping_norm,
        seed=int(seed),
        symbols=symbols_out,
        coordinates=coordinates_out,
        charge=charge_out,
        multiplicity=multiplicity_out,
        basis=basis_out,
        active_electrons=resolved_active_electrons,
        active_orbitals=resolved_active_orbitals,
        reference_state=reference_state,
        ansatz_kwargs=resolved_ansatz_kwargs,
    )

    energy_qnode = make_energy_qnode(
        H,
        dev,
        ansatz_fn,
        int(qubits),
        diff_method="backprop" if interface == "torch" else None,
        noisy=bool(cfg.get("noise")),
        depolarizing_prob=float(depolarizing_prob),
        amplitude_damping_prob=float(amplitude_damping_prob),
        phase_damping_prob=float(phase_damping_prob),
        bit_flip_prob=float(bit_flip_prob),
        phase_flip_prob=float(phase_flip_prob),
        symbols=symbols_out,
        coordinates=coordinates_out,
        charge=charge_out,
        multiplicity=multiplicity_out,
        basis=basis_out,
        active_electrons=resolved_active_electrons,
        active_orbitals=resolved_active_orbitals,
        reference_state=reference_state,
        ansatz_kwargs=resolved_ansatz_kwargs,
    )

    state_qnode = make_state_qnode(
        dev,
        ansatz_fn,
        int(qubits),
        noisy=bool(cfg.get("noise")),
        depolarizing_prob=float(depolarizing_prob),
        amplitude_damping_prob=float(amplitude_damping_prob),
        phase_damping_prob=float(phase_damping_prob),
        bit_flip_prob=float(bit_flip_prob),
        phase_flip_prob=float(phase_flip_prob),
        symbols=symbols_out,
        coordinates=coordinates_out,
        charge=charge_out,
        multiplicity=multiplicity_out,
        basis=basis_out,
        active_electrons=resolved_active_electrons,
        active_orbitals=resolved_active_orbitals,
        reference_state=reference_state,
        ansatz_kwargs=resolved_ansatz_kwargs,
    )

    if initial_params is not None:
        params0 = supplied_parameters(initial_params, params0)
    if interface == "torch":
        from .torch_backend import optimizer_loop

        params, objective, update = optimizer_loop(
            energy_qnode, params0, optimizer_name, resolved_stepsize
        )
    else:
        opt = engine_build_optimizer(str(optimizer_name), stepsize=resolved_stepsize)
        params = np.array(params0, requires_grad=True)
        objective = energy_qnode

        def update(current):
            if hasattr(opt, "step_and_cost"):
                return opt.step_and_cost(energy_qnode, current)[0]
            return opt.step(energy_qnode, current)

    params, energies, params_history, termination = optimize(
        params,
        objective,
        update,
        steps=steps,
        energy_tol=energy_tol,
        patience=patience,
        progress_callback=progress_callback,
    )
    final_energy = energies[-1] if energies else None
    final_params = np.asarray(params, dtype=float).ravel().tolist()
    final_state = state_qnode(params) if energies else None
    if final_state is not None and not np.all(np.isfinite(final_state)):
        termination.update(reason="numerical_failure", message="Non-finite final state")
        final_state = None

    # --- Optional plot ---
    if plot and energies:
        plot_convergence(
            energies,
            molecule_label,
            optimizer=str(optimizer_name),
            ansatz=str(resolved_ansatz_name),
            dep_prob=float(depolarizing_prob),
            amp_prob=float(amplitude_damping_prob),
            phase_prob=float(phase_damping_prob),
            bit_flip_prob=float(bit_flip_prob),
            phase_flip_prob=float(phase_flip_prob),
        )

    # --- Save ---
    compute_runtime_s = float(time.perf_counter() - start_time)
    result = {
        "energy": final_energy,
        "energies": [float(e) for e in energies],
        "steps": termination["updates"],
        "termination": termination,
        "config": cfg,
        "initialization": {
            "source": "supplied" if initial_params is not None else "seed",
            "seed": int(seed),
            "provenance": initialization_source,
        },
        "final_params_shape": list(np.shape(params)),
        "final_state_real": (
            None if final_state is None else np.real(final_state).tolist()
        ),
        "final_state_imag": (
            None if final_state is None else np.imag(final_state).tolist()
        ),
        "num_qubits": int(qubits),
        "active_electrons": resolved_active_electrons,
        "active_orbitals": resolved_active_orbitals,
        "ansatz": str(resolved_ansatz_name),
        "ansatz_kwargs": dict(cfg.get("ansatz_kwargs", {})),
        "final_params": final_params,
        "params_history": params_history,
        "runtime_s": compute_runtime_s,
        "compute_runtime_s": compute_runtime_s,
        "cache_hit": False,
    }
    if ansatz_selection is not None:
        result["ansatz_selection"] = dict(ansatz_selection)

    if cache_enabled and prefix is not None:
        save_run_record(prefix, {"config": cfg, "result": result})
        print(f"\n💾 Saved run record: {prefix}.json\n")

    return result


# ================================================================
# OPTIMIZER COMPARISON
# ================================================================
def run_vqe_optimizer_comparison(
    molecule: str = "H2",
    ansatz_name: str = "RY-CZ",
    optimizers=None,
    steps: int = 50,
    stepsize=None,
    noisy: bool = True,
    depolarizing_prob: float = 0.05,
    amplitude_damping_prob: float = 0.05,
    phase_damping_prob: float = 0.0,
    bit_flip_prob: float = 0.0,
    phase_flip_prob: float = 0.0,
    seed: int = 0,
    mode: str = "convergence",
    noise_type: str = "depolarizing",
    noise_levels=None,
    seeds=None,
    reference: str = "per_seed_noiseless",
    force: bool = False,
    mapping: str = "jordan_wigner",
    unit: str = "angstrom",
    show: bool = True,
    plot: bool = True,
):
    """
    Compare classical optimizers for a fixed VQE instance.

    This function supports two modes:

    1) mode="convergence"
       - Runs each optimizer once (single seed, single noise point).
       - Returns energy trajectories vs iteration.

    2) mode="noise_stats" (new; for Noisy_Optimizer_Comparison)
       - Sweeps noise_levels and averages over seeds for each optimizer.
       - Computes:
           ΔE = E_noisy - E_ref   (reference from noiseless runs)
           Fidelity vs noiseless final state
         and returns mean/std vs noise level per optimizer.

    Parameters
    ----------
    stepsize : float | dict | None
        If omitted, use the calibrated default stepsize for each optimizer.
    noise_type : str
        Built-in channel to sweep in `mode="noise_stats"`.
        Supported values:
        `depolarizing`, `amplitude_damping`, `phase_damping`,
        `bit_flip`, `phase_flip`, `combined`.
    reference : str
        Currently only "per_seed_noiseless" is supported:
        compute noiseless reference energy/state for each seed (and optimizer).
    """
    import matplotlib.pyplot as plt

    from common.plotting import build_filename, save_plot

    optimizers = optimizers or ["Adam", "GradientDescent", "Momentum"]

    # -----------------------------
    # Helper: resolve stepsize
    # -----------------------------
    def _stepsize_for(opt_name: str) -> float:
        if stepsize is None:
            return get_optimizer_stepsize(opt_name)
        if isinstance(stepsize, dict):
            if opt_name not in stepsize:
                raise ValueError(
                    f"stepsize dict missing entry for optimizer '{opt_name}'. "
                    f"Provided keys: {list(stepsize.keys())}"
                )
            return float(stepsize[opt_name])
        return float(stepsize)

    # ============================================================
    # MODE 1: Legacy convergence comparison (single run per optimizer)
    # ============================================================
    if mode == "convergence":
        results = {}
        final_vals = {}

        for opt_name in optimizers:
            print(f"\n⚙️ Running optimizer: {opt_name}")
            res = run_vqe(
                molecule=molecule,
                steps=steps,
                stepsize=_stepsize_for(opt_name),
                plot=False,
                ansatz_name=ansatz_name,
                optimizer_name=opt_name,
                noisy=noisy,
                depolarizing_prob=depolarizing_prob,
                amplitude_damping_prob=amplitude_damping_prob,
                phase_damping_prob=phase_damping_prob,
                bit_flip_prob=bit_flip_prob,
                phase_flip_prob=phase_flip_prob,
                mapping=mapping,
                force=force,
                unit=unit,
                seed=int(seed),
            )
            results[opt_name] = res["energies"]
            final_vals[opt_name] = res["energy"]

        if plot:
            plt.figure(figsize=(8, 5))
            min_len = min(len(v) for v in results.values())
            for opt, energies in results.items():
                plt.plot(range(min_len), energies[:min_len], label=opt)

            title_noise = ""
            if noisy:
                noise_point = {
                    "depolarizing_prob": depolarizing_prob,
                    "amplitude_damping_prob": amplitude_damping_prob,
                    "phase_damping_prob": phase_damping_prob,
                    "bit_flip_prob": bit_flip_prob,
                    "phase_flip_prob": phase_flip_prob,
                }
                title_noise = f" ({_format_noise_point(noise_point)})"
            plt.title(f"{molecule} – Optimizer Comparison ({ansatz_name}){title_noise}")
            plt.xlabel("Iteration")
            plt.ylabel("Energy (Ha)")
            plt.grid(True, alpha=0.4)
            plt.legend()
            plt.tight_layout()

            multi = bool(seeds) and (len(seeds) > 1)

            fname = build_filename(
                topic="optimizer_conv",
                ansatz=ansatz_name,
                dep=depolarizing_prob if noisy else None,
                amp=amplitude_damping_prob if noisy else None,
                seed=None if multi else seed,
                multi_seed=multi,
            )
            save_plot(fname, kind="vqe", molecule=molecule, show=show)

        return {
            "mode": "convergence",
            "energies": results,
            "final_energies": final_vals,
        }

    # ============================================================
    # MODE 2: Noise sweep + multi-seed statistics
    # ============================================================
    if mode != "noise_stats":
        raise ValueError(f"Unknown mode '{mode}'. Use 'convergence' or 'noise_stats'.")

    if reference != "per_seed_noiseless":
        raise ValueError(
            f"Unknown reference '{reference}'. Only 'per_seed_noiseless' is supported."
        )

    if seeds is None:
        seeds = np.arange(0, 10)
    else:
        seeds = np.asarray(seeds)

    if noise_levels is None:
        noise_levels = np.arange(0.0, 0.11, 0.02)
    else:
        noise_levels = np.asarray(noise_levels)

    noise_type = str(noise_type).lower()
    _noise_probs_for_type(noise_type, 0.0)

    optimizer_results: dict[str, dict[str, Any]] = {}
    out: dict[str, Any] = {
        "mode": "noise_stats",
        "molecule": molecule,
        "ansatz_name": ansatz_name,
        "steps": int(steps),
        "mapping": mapping,
        "noise_type": noise_type,
        "noise_levels": [float(x) for x in noise_levels],
        "seeds": [int(s) for s in seeds],
        "optimizers": optimizer_results,
    }

    for opt_name in optimizers:
        lr = _stepsize_for(opt_name)
        print(f"\n⚙️ Optimizer: {opt_name} (stepsize={lr})")

        deltaE_mean, deltaE_std = [], []
        fid_mean, fid_std = [], []

        # Reference runs per seed for this optimizer (noiseless)
        print("  🔹 Computing noiseless references per seed...")
        ref_E = {}
        ref_state = {}
        for s in seeds:
            s_int = int(s)
            np.random.seed(s_int)
            ref = run_vqe(
                molecule=molecule,
                steps=steps,
                stepsize=lr,
                plot=False,
                unit=unit,
                ansatz_name=ansatz_name,
                optimizer_name=opt_name,
                noisy=False,
                mapping=mapping,
                force=force,
                seed=s_int,
            )
            ref_E[s_int] = float(ref["energy"])
            psi = np.array(ref["final_state_real"]) + 1j * np.array(
                ref["final_state_imag"]
            )
            # Normalise defensively
            psi = psi / np.linalg.norm(psi)
            ref_state[s_int] = psi

        # Noisy sweep
        print("  🔹 Sweeping noise levels...")
        for level in noise_levels:
            noise_kwargs = _noise_probs_for_type(noise_type, float(level))

            dEs = []
            Fs = []
            for s in seeds:
                s_int = int(s)
                np.random.seed(s_int)
                res = run_vqe(
                    molecule=molecule,
                    steps=steps,
                    stepsize=lr,
                    unit=unit,
                    plot=False,
                    ansatz_name=ansatz_name,
                    optimizer_name=opt_name,
                    noisy=True,
                    depolarizing_prob=noise_kwargs["depolarizing_prob"],
                    amplitude_damping_prob=noise_kwargs["amplitude_damping_prob"],
                    phase_damping_prob=noise_kwargs["phase_damping_prob"],
                    bit_flip_prob=noise_kwargs["bit_flip_prob"],
                    phase_flip_prob=noise_kwargs["phase_flip_prob"],
                    mapping=mapping,
                    force=force,
                    seed=s_int,
                )

                E_noisy = float(res["energy"])
                rho_or_state = np.array(res["final_state_real"]) + 1j * np.array(
                    res["final_state_imag"]
                )
                rho_or_state = (
                    rho_or_state.reshape(ref_state[s_int].shape)
                    if rho_or_state.shape == ref_state[s_int].shape
                    else rho_or_state
                )

                # Normalise statevector case (density matrix case handled in compute_fidelity)
                if rho_or_state.ndim == 1:
                    rho_or_state = rho_or_state / np.linalg.norm(rho_or_state)

                dEs.append(E_noisy - ref_E[s_int])
                Fs.append(compute_fidelity(ref_state[s_int], rho_or_state))

            dEs = np.asarray(dEs, dtype=float)
            Fs = np.asarray(Fs, dtype=float)

            deltaE_mean.append(float(np.mean(dEs)))
            deltaE_std.append(float(np.std(dEs)))
            fid_mean.append(float(np.mean(Fs)))
            fid_std.append(float(np.std(Fs)))

            print(
                f"    {_format_noise_point(noise_kwargs)}: "
                f"ΔE={deltaE_mean[-1]:.6f} ± {deltaE_std[-1]:.6f}, "
                f"⟨F⟩={fid_mean[-1]:.4f} ± {fid_std[-1]:.4f}"
            )

        optimizer_results[opt_name] = {
            "stepsize": lr,
            "deltaE_mean": deltaE_mean,
            "deltaE_std": deltaE_std,
            "fidelity_mean": fid_mean,
            "fidelity_std": fid_std,
        }

    if plot:
        # ΔE overlay
        plt.figure(figsize=(8, 5))
        for opt_name in optimizers:
            data = optimizer_results[opt_name]
            plt.errorbar(
                noise_levels,
                data["deltaE_mean"],
                yerr=data["deltaE_std"],
                fmt="o-",
                capsize=3,
                label=opt_name,
            )
        plt.title(f"{molecule} — ΔE vs Noise ({noise_type}, {ansatz_name})")
        plt.xlabel("Noise Probability")
        plt.ylabel("ΔE (Ha)")
        plt.grid(True, alpha=0.4)
        plt.legend()
        plt.tight_layout()

        fname = build_filename(
            topic="noisy_optimizer_comparison_deltaE",
            ansatz=ansatz_name,
            noise_scan=True,
            noise_type=noise_type,
            multi_seed=True,
        )
        save_plot(fname, kind="vqe", molecule=molecule, show=show)

        # Fidelity overlay
        plt.figure(figsize=(8, 5))
        for opt_name in optimizers:
            data = optimizer_results[opt_name]
            plt.errorbar(
                noise_levels,
                data["fidelity_mean"],
                yerr=data["fidelity_std"],
                fmt="s-",
                capsize=3,
                label=opt_name,
            )
        plt.title(f"{molecule} — Fidelity vs Noise ({noise_type}, {ansatz_name})")
        plt.xlabel("Noise Probability")
        plt.ylabel("Fidelity")
        plt.grid(True, alpha=0.4)
        plt.legend()
        plt.tight_layout()

        fname = build_filename(
            topic="noisy_optimizer_comparison_fidelity",
            ansatz=ansatz_name,
            noise_scan=True,
            noise_type=noise_type,
            multi_seed=True,
        )
        save_plot(fname, kind="vqe", molecule=molecule, show=show)

    return out


# ================================================================
# ANSATZ COMPARISON
# ================================================================
def run_vqe_ansatz_comparison(
    molecule: str = "H2",
    optimizer_name: str = "Adam",
    ansatzes=None,
    steps: int = 50,
    stepsize: float | None = None,
    noisy: bool = True,
    depolarizing_prob: float = 0.05,
    amplitude_damping_prob: float = 0.05,
    phase_damping_prob: float = 0.0,
    bit_flip_prob: float = 0.0,
    phase_flip_prob: float = 0.0,
    seed: int = 0,
    mode: str = "convergence",
    noise_type: str = "depolarizing",
    noise_levels=None,
    seeds=None,
    reference: str = "per_seed_noiseless",
    force: bool = False,
    mapping: str = "jordan_wigner",
    unit: str = "angstrom",
    show: bool = True,
    plot: bool = True,
):
    """
    Compare ansatz families for a fixed optimizer.

    If `stepsize` is omitted, use the calibrated default for `optimizer_name`.

    mode="convergence":
        - single run per ansatz
        - returns energy trajectories vs iteration

    mode="noise_stats":
        - sweeps noise_levels and averages over seeds for each ansatz
        - computes ΔE (vs per-seed noiseless reference) and fidelity mean/std vs noise
        - sweeps one built-in channel selected by `noise_type`
    """
    import matplotlib.pyplot as plt

    from common.plotting import build_filename, save_plot

    ansatzes = ansatzes or [
        "UCCSD",
        "RY-CZ",
        "TwoQubit-RY-CNOT",
        "StronglyEntanglingLayers",
    ]
    resolved_stepsize = (
        get_optimizer_stepsize(optimizer_name) if stepsize is None else float(stepsize)
    )

    if mode == "convergence":
        results = {}
        final_vals = {}

        for ans_name in ansatzes:
            print(f"\n🔹 Running ansatz: {ans_name}")
            res = run_vqe(
                molecule=molecule,
                steps=steps,
                stepsize=resolved_stepsize,
                plot=False,
                ansatz_name=ans_name,
                optimizer_name=optimizer_name,
                noisy=noisy,
                depolarizing_prob=float(depolarizing_prob),
                amplitude_damping_prob=float(amplitude_damping_prob),
                phase_damping_prob=float(phase_damping_prob),
                bit_flip_prob=float(bit_flip_prob),
                phase_flip_prob=float(phase_flip_prob),
                mapping=mapping,
                unit=unit,
                force=force,
                seed=int(seed),
            )
            results[ans_name] = res["energies"]
            final_vals[ans_name] = res["energy"]

        if plot:
            import matplotlib.pyplot as plt

            plt.figure(figsize=(8, 5))
            from common import get_exact_spectrum

            exact = (
                get_exact_spectrum(molecule, k=1, mapping=mapping, unit=unit)[0]
                if molecule == "H2"
                else None
            )
            plot_energy_traces(plt.gca(), results, exact)

            plt.title(f"{molecule} – Ansatz Comparison (opt={optimizer_name})")
            plt.xlabel("Iteration")
            plt.ylabel("Energy (Ha)")
            plt.grid(True, alpha=0.4)
            plt.legend()
            plt.tight_layout()

            fname = build_filename(
                topic="ansatz_conv",
                optimizer=optimizer_name,
                dep=depolarizing_prob if noisy else None,
                amp=amplitude_damping_prob if noisy else None,
                seed=seed,
                multi_seed=bool(seeds) and (len(seeds) > 1),
            )
            save_plot(fname, kind="vqe", molecule=molecule, show=show)

        return {
            "mode": "convergence",
            "energies": results,
            "final_energies": final_vals,
            "optimizer_name": optimizer_name,
            "steps": int(steps),
            "stepsize": resolved_stepsize,
        }

    if mode != "noise_stats":
        raise ValueError(f"Unknown mode '{mode}'. Use 'convergence' or 'noise_stats'.")

    if reference != "per_seed_noiseless":
        raise ValueError(
            f"Unknown reference '{reference}'. Only 'per_seed_noiseless' is supported."
        )

    if seeds is None:
        seeds = np.arange(0, 10)
    else:
        seeds = np.asarray(seeds)

    if noise_levels is None:
        noise_levels = np.arange(0.0, 0.11, 0.02)
    else:
        noise_levels = np.asarray(noise_levels)

    noise_type_l = str(noise_type).lower()
    _noise_probs_for_type(noise_type_l, 0.0)

    ansatz_results: dict[str, dict[str, list[float]]] = {}
    out: dict[str, Any] = {
        "mode": "noise_stats",
        "molecule": molecule,
        "optimizer_name": optimizer_name,
        "steps": int(steps),
        "stepsize": resolved_stepsize,
        "mapping": mapping,
        "noise_type": noise_type_l,
        "noise_levels": [float(x) for x in noise_levels],
        "seeds": [int(s) for s in seeds],
        "ansatzes": ansatz_results,
    }

    for ans_name in ansatzes:
        print(
            f"\n🔹 Ansatz: {ans_name} (optimizer={optimizer_name}, stepsize={resolved_stepsize})"
        )

        deltaE_mean, deltaE_std = [], []
        fid_mean, fid_std = [], []

        print("  🔹 Computing noiseless references per seed...")
        ref_E = {}
        ref_state = {}
        for s in seeds:
            s_int = int(s)
            np.random.seed(s_int)
            ref = run_vqe(
                molecule=molecule,
                steps=steps,
                stepsize=resolved_stepsize,
                plot=False,
                ansatz_name=ans_name,
                optimizer_name=optimizer_name,
                noisy=False,
                mapping=mapping,
                unit=unit,
                force=force,
                seed=s_int,
            )
            ref_E[s_int] = float(ref["energy"])
            psi = np.array(ref["final_state_real"]) + 1j * np.array(
                ref["final_state_imag"]
            )
            psi = psi / np.linalg.norm(psi)
            ref_state[s_int] = psi

        print("  🔹 Sweeping noise levels...")
        for level in noise_levels:
            noise_kwargs = _noise_probs_for_type(noise_type_l, float(level))

            dEs = []
            Fs = []
            for s in seeds:
                s_int = int(s)
                np.random.seed(s_int)
                res = run_vqe(
                    molecule=molecule,
                    steps=steps,
                    stepsize=resolved_stepsize,
                    plot=False,
                    ansatz_name=ans_name,
                    optimizer_name=optimizer_name,
                    noisy=True,
                    depolarizing_prob=noise_kwargs["depolarizing_prob"],
                    amplitude_damping_prob=noise_kwargs["amplitude_damping_prob"],
                    phase_damping_prob=noise_kwargs["phase_damping_prob"],
                    bit_flip_prob=noise_kwargs["bit_flip_prob"],
                    phase_flip_prob=noise_kwargs["phase_flip_prob"],
                    mapping=mapping,
                    unit=unit,
                    force=force,
                    seed=s_int,
                )

                E_noisy = float(res["energy"])
                state_or_rho = np.array(res["final_state_real"]) + 1j * np.array(
                    res["final_state_imag"]
                )

                if state_or_rho.ndim == 1:
                    state_or_rho = state_or_rho / np.linalg.norm(state_or_rho)

                dEs.append(E_noisy - ref_E[s_int])
                Fs.append(compute_fidelity(ref_state[s_int], state_or_rho))

            dEs = np.asarray(dEs, dtype=float)
            Fs = np.asarray(Fs, dtype=float)

            deltaE_mean.append(float(np.mean(dEs)))
            deltaE_std.append(float(np.std(dEs)))
            fid_mean.append(float(np.mean(Fs)))
            fid_std.append(float(np.std(Fs)))

            print(
                f"    {_format_noise_point(noise_kwargs)}: "
                f"ΔE={deltaE_mean[-1]:.6f} ± {deltaE_std[-1]:.6f}, "
                f"⟨F⟩={fid_mean[-1]:.4f} ± {fid_std[-1]:.4f}"
            )

        ansatz_results[ans_name] = {
            "deltaE_mean": deltaE_mean,
            "deltaE_std": deltaE_std,
            "fidelity_mean": fid_mean,
            "fidelity_std": fid_std,
        }

    if plot:
        plt.figure(figsize=(8, 5))
        for ans_name in ansatzes:
            data = ansatz_results[ans_name]
            plt.errorbar(
                noise_levels,
                data["deltaE_mean"],
                yerr=data["deltaE_std"],
                fmt="o-",
                capsize=3,
                label=ans_name,
            )
        plt.title(f"{molecule} — ΔE vs Noise ({noise_type_l}, opt={optimizer_name})")
        plt.xlabel("Noise Probability")
        plt.ylabel("ΔE (Ha)")
        plt.grid(True, alpha=0.4)
        plt.legend()
        plt.tight_layout()

        fname = build_filename(
            topic="noisy_ansatz_comparison_deltaE",
            optimizer=optimizer_name,
            noise_scan=True,
            noise_type=noise_type_l,
            multi_seed=True,
        )
        save_plot(fname, kind="vqe", molecule=molecule, show=show)

        plt.figure(figsize=(8, 5))
        for ans_name in ansatzes:
            data = ansatz_results[ans_name]
            plt.errorbar(
                noise_levels,
                data["fidelity_mean"],
                yerr=data["fidelity_std"],
                fmt="s-",
                capsize=3,
                label=ans_name,
            )
        plt.title(
            f"{molecule} — Fidelity vs Noise ({noise_type_l}, opt={optimizer_name})"
        )
        plt.xlabel("Noise Probability")
        plt.ylabel("Fidelity")
        plt.grid(True, alpha=0.4)
        plt.legend()
        plt.tight_layout()

        fname = build_filename(
            topic="noisy_ansatz_comparison_fidelity",
            optimizer=optimizer_name,
            noise_scan=True,
            noise_type=noise_type_l,
            multi_seed=True,
        )
        save_plot(fname, kind="vqe", molecule=molecule, show=show)

    return out


# ================================================================
# MULTI-SEED NOISE STUDIES
# ================================================================
def run_vqe_multi_seed_noise(
    molecule="H2",
    ansatz_name="RY-CZ",
    optimizer_name="Adam",
    steps=30,
    stepsize=None,
    seeds=None,
    noise_type="depolarizing",
    depolarizing_probs=None,
    amplitude_damping_probs=None,
    force=False,
    mapping: str = "jordan_wigner",
    unit: str = "angstrom",
    show: bool = True,
):
    """
    Multi-seed noise statistics for a given molecule and ansatz.
    """
    if seeds is None:
        seeds = np.arange(0, 5)

    if depolarizing_probs is None:
        depolarizing_probs = np.arange(0.0, 0.11, 0.02)

    if amplitude_damping_probs is None:
        amplitude_damping_probs = np.zeros_like(depolarizing_probs)
    resolved_stepsize = (
        get_optimizer_stepsize(optimizer_name) if stepsize is None else float(stepsize)
    )
    noise_type_norm = str(noise_type).strip().lower()
    _noise_probs_for_type(noise_type_norm, 0.0)

    print("\n🔹 Computing noiseless reference runs...")
    ref_energies, ref_states = [], []
    for s in seeds:
        np.random.seed(int(s))
        res = run_vqe(
            molecule=molecule,
            steps=steps,
            stepsize=resolved_stepsize,
            plot=False,
            ansatz_name=ansatz_name,
            optimizer_name=optimizer_name,
            noisy=False,
            mapping=mapping,
            unit=unit,
            force=force,
            seed=int(s),
        )
        ref_energies.append(res["energy"])
        state = np.array(res["final_state_real"]) + 1j * np.array(
            res["final_state_imag"]
        )
        ref_states.append(state)

    reference_energy = float(np.mean(ref_energies))
    reference_state = ref_states[0] / np.linalg.norm(ref_states[0])
    print(f"Reference mean energy = {reference_energy:.6f} Ha")

    # --- Noisy sweeps ---
    energy_means, energy_stds = [], []
    fidelity_means, fidelity_stds = [], []

    for level in depolarizing_probs:
        noise_kwargs = _noise_probs_for_type(noise_type_norm, float(level))
        noisy_energies, fidelities = [], []
        for s in seeds:
            np.random.seed(int(s))
            res = run_vqe(
                molecule=molecule,
                steps=steps,
                stepsize=resolved_stepsize,
                plot=False,
                ansatz_name=ansatz_name,
                optimizer_name=optimizer_name,
                noisy=True,
                depolarizing_prob=noise_kwargs["depolarizing_prob"],
                amplitude_damping_prob=noise_kwargs["amplitude_damping_prob"],
                phase_damping_prob=noise_kwargs["phase_damping_prob"],
                bit_flip_prob=noise_kwargs["bit_flip_prob"],
                phase_flip_prob=noise_kwargs["phase_flip_prob"],
                mapping=mapping,
                unit=unit,
                force=force,
                seed=int(s),
            )
            noisy_energies.append(res["energy"])
            state = np.array(res["final_state_real"]) + 1j * np.array(
                res["final_state_imag"]
            )
            state = state / np.linalg.norm(state)
            fidelities.append(compute_fidelity(reference_state, state))

        noisy_energies = np.array(noisy_energies)
        dE = noisy_energies - reference_energy

        energy_means.append(float(np.mean(dE)))
        energy_stds.append(float(np.std(dE)))
        fidelity_means.append(float(np.mean(fidelities)))
        fidelity_stds.append(float(np.std(fidelities)))

        print(
            f"Noise {_format_noise_point(noise_kwargs)}: "
            f"ΔE={energy_means[-1]:.6f} ± {energy_stds[-1]:.6f}, "
            f"⟨F⟩={fidelity_means[-1]:.4f}"
        )

    noise_levels = depolarizing_probs

    plot_noise_statistics(
        molecule,
        noise_levels,
        energy_means,
        energy_stds,
        fidelity_means,
        fidelity_stds,
        optimizer_name=optimizer_name,
        ansatz_name=ansatz_name,
        noise_type=noise_type_norm,
        show=show,
    )

    print(f"\n✅ Multi-seed noise study complete for {molecule}")


def run_vqe_low_qubit_benchmark(
    molecules=None,
    max_qubits: int = 10,
    ansatz_name: str = "UCCSD",
    optimizer_name: str = "Adam",
    steps: int = 75,
    stepsize=None,
    seeds=None,
    force: bool = False,
    mapping: str = "jordan_wigner",
    unit: str = "angstrom",
    skip_failures: bool = True,
    show: bool = True,
):
    """
    Benchmark noiseless VQE across supported low-qubit registry molecules.

    The benchmark auto-selects molecules whose resolved qubit count is
    ``<= max_qubits`` unless ``molecules`` is provided explicitly. It reports
    mean / standard deviation for runtime and absolute error against an exact
    diagonalization of the same qubit Hamiltonian.
    """
    import matplotlib.pyplot as plt

    from common.plotting import build_filename, format_molecule_title, save_plot

    ensure_dirs()

    if seeds is None:
        seeds = [0, 1, 2]

    resolved_stepsize = (
        get_optimizer_stepsize(optimizer_name) if stepsize is None else float(stepsize)
    )
    benchmark_specs = _select_low_qubit_molecules(
        molecules=molecules,
        max_qubits=int(max_qubits),
        mapping=str(mapping),
        unit=str(unit),
    )
    if not benchmark_specs:
        raise ValueError(
            "No molecules matched the requested low-qubit benchmark filter "
            f"(max_qubits={int(max_qubits)})."
        )

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    print(
        "\n🔹 Running low-qubit VQE benchmark "
        f"(max_qubits={int(max_qubits)}, ansatz={ansatz_name}, optimizer={optimizer_name})"
    )

    for spec in benchmark_specs:
        molecule = str(spec["molecule"])
        exact_ground = float(spec["exact_ground_energy"])
        runtimes: list[float] = []
        energies: list[float] = []
        param_counts: list[int] = []

        print(
            f"\n⚙️ Benchmarking {molecule} "
            f"({int(spec['num_qubits'])} qubits, exact={exact_ground:.8f} Ha)"
        )

        try:
            for seed in seeds:
                t0 = time.perf_counter()
                res = run_vqe(
                    molecule=molecule,
                    seed=int(seed),
                    steps=int(steps),
                    stepsize=resolved_stepsize,
                    plot=False,
                    ansatz_name=ansatz_name,
                    optimizer_name=optimizer_name,
                    noisy=False,
                    force=force,
                    mapping=mapping,
                    unit=unit,
                )
                runtimes.append(
                    float(res.get("compute_runtime_s", time.perf_counter() - t0))
                )
                energies.append(float(res["energy"]))
                param_counts.append(len(res.get("final_params", [])))
        except Exception as exc:
            if not skip_failures:
                raise
            note = {"molecule": molecule, "reason": f"{type(exc).__name__}: {exc}"}
            skipped.append(note)
            print(f"  ↷ Skipped: {note['reason']}")
            continue

        energy_arr = np.asarray(energies, dtype=float)
        runtime_arr = np.asarray(runtimes, dtype=float)
        abs_error_arr = np.abs(energy_arr - exact_ground)
        row = {
            "molecule": molecule,
            "num_qubits": int(spec["num_qubits"]),
            "hamiltonian_terms": spec["hamiltonian_terms"],
            "exact_ground_energy": exact_ground,
            "seeds": [int(s) for s in seeds],
            "energy_mean": float(np.mean(energy_arr)),
            "energy_std": float(np.std(energy_arr)),
            "abs_error_mean": float(np.mean(abs_error_arr)),
            "abs_error_std": float(np.std(abs_error_arr)),
            "runtime_mean_s": float(np.mean(runtime_arr)),
            "runtime_std_s": float(np.std(runtime_arr)),
            "parameter_count": int(max(param_counts) if param_counts else 0),
        }
        rows.append(row)

        print(
            "  → "
            f"E = {row['energy_mean']:.8f} ± {row['energy_std']:.2e} Ha, "
            f"|Δ| = {row['abs_error_mean']:.2e} ± {row['abs_error_std']:.2e} Ha, "
            f"t = {row['runtime_mean_s']:.3f} ± {row['runtime_std_s']:.3f} s"
        )

    if not rows:
        raise ValueError(
            "Low-qubit benchmark produced no successful runs. "
            "Adjust the molecule list, ansatz, or set skip_failures=False to inspect the first error."
        )

    labels = [format_molecule_title(str(row["molecule"])) for row in rows]
    runtime_means = [float(row["runtime_mean_s"]) for row in rows]
    runtime_stds = [float(row["runtime_std_s"]) for row in rows]
    error_means = [float(row["abs_error_mean"]) for row in rows]
    error_stds = [float(row["abs_error_std"]) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].bar(labels, runtime_means, yerr=runtime_stds, capsize=4, alpha=0.85)
    axes[0].set_title("Low-qubit VQE benchmark: runtime")
    axes[0].set_ylabel("Runtime (s)")
    axes[0].grid(True, axis="y", alpha=0.3)

    plot_error_points(axes[1], labels, error_means, error_stds)

    title = (
        f"Low-qubit molecule benchmark ({ansatz_name}, {optimizer_name}, "
        f"max_qubits={int(max_qubits)})"
    )
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    fname = build_filename(
        topic="low_qubit_benchmark",
        ansatz=ansatz_name,
        optimizer=optimizer_name,
        mapping=mapping,
        multi_seed=True,
        tag=f"max{int(max_qubits)}q",
    )
    plot_path = save_plot(fname, kind="vqe", molecule="multi_molecule", show=show)

    print(f"\n✅ Low-qubit VQE benchmark complete for {len(rows)} molecule(s)")
    return {
        "rows": rows,
        "skipped": skipped,
        "plot_path": plot_path,
        "max_qubits": int(max_qubits),
        "ansatz_name": str(ansatz_name),
        "optimizer_name": str(optimizer_name),
        "steps": int(steps),
        "stepsize": float(resolved_stepsize),
        "mapping": str(mapping).strip().lower(),
        "unit": str(unit).strip().lower(),
        "skip_failures": bool(skip_failures),
    }


# ================================================================
# GEOMETRY SCAN
# ================================================================
def run_vqe_geometry_scan(
    molecule="H2_BOND",
    param_name="bond",
    param_values=None,
    ansatz_name="UCCSD",
    optimizer_name="Adam",
    steps=30,
    stepsize=None,
    seeds=None,
    force=False,
    mapping: str = "jordan_wigner",
    unit: str = "angstrom",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    show: bool = True,
    *,
    continuation: str = "independent",
    return_details: bool = False,
    energy_tol: float | None = None,
    patience: int = 1,
):
    """
    Geometry scan using run_vqe + generate_geometry, mirroring the H₂O and LiH notebooks.

    Parameters
    ----------
    show : bool
        Whether to display the generated plot.
    continuation : str
        Independent seeds at every point (default), or transfer the last parameters
        per seed in supplied ("forward") or reversed ("reverse") grid order.
    return_details : bool
        Return per-seed records including direction, predecessor, and update count.
    energy_tol, patience
        Optional absolute energy-change stopping rule, restarted at every geometry.

    Returns
    -------
    list
        By default, (parameter value, mean energy, standard deviation) tuples.
        With return_details, one dictionary per point and seed, in traversal order.
    """
    import matplotlib.pyplot as plt

    from common.plotting import (
        build_filename,
        save_plot,
    )

    active_electrons, active_orbitals = registry_active_space(
        molecule, active_electrons, active_orbitals
    )
    if param_values is None:
        raise ValueError("param_values must be specified")

    if continuation not in {"independent", "forward", "reverse"}:
        raise ValueError("continuation must be independent, forward, or reverse")
    values = [float(value) for value in param_values]
    if not values or not np.all(np.isfinite(values)):
        raise ValueError("param_values must contain finite geometry values")
    if continuation == "reverse":
        values.reverse()
    seeds = [int(seed) for seed in seeds] if seeds is not None else []
    seeds = seeds or [0]
    predecessors: dict[int, tuple[float, dict]] = {}
    details = []
    resolved_stepsize = (
        get_optimizer_stepsize(optimizer_name) if stepsize is None else float(stepsize)
    )
    results = []

    for val in values:
        print(f"\n⚙️ Geometry: {param_name} = {val:.3f}")
        symbols, coordinates = generate_geometry(molecule, val, unit=unit)

        energies_for_val = []
        for chain, s in enumerate(seeds):
            previous = predecessors.get(chain)
            source = None
            params0 = None
            if previous is not None:
                prev_val, prev_run = previous
                params0 = np.asarray(prev_run["final_params"]).reshape(
                    prev_run["final_params_shape"]
                )
                source = dict(
                    kind="geometry_scan",
                    direction=continuation,
                    parameter=param_name,
                    predecessor=prev_val,
                    signature=run_signature(prev_run["config"]),
                    layout=_scan_layout(prev_run["config"]),
                )

            res = run_vqe(
                molecule=molecule,
                steps=steps,
                stepsize=resolved_stepsize,
                ansatz_name=ansatz_name,
                optimizer_name=optimizer_name,
                symbols=symbols,
                coordinates=coordinates,
                noisy=False,
                plot=False,
                seed=int(s),
                initial_params=params0,
                initialization_source=source,
                energy_tol=energy_tol,
                patience=patience,
                force=force,
                mapping=mapping,
                unit=unit,
                active_electrons=active_electrons,
                active_orbitals=active_orbitals,
            )
            if continuation != "independent":
                if res["termination"]["reason"] == "numerical_failure":
                    raise ValueError(f"Continuation failed at {val} for seed {s}")
                predecessors[chain] = (val, res)
                start = "seed" if previous is None else f"{param_name}={previous[0]:g}"
                print(
                    f"  {continuation}, seed {s}, start {start}, updates={res['steps']}"
                )
            if return_details:
                details.append(
                    dict(
                        value=val,
                        seed=s,
                        direction=continuation,
                        predecessor=source["predecessor"] if source else None,
                        signature=run_signature(res["config"]),
                        energy=res["energy"],
                        energies=res["energies"],
                        updates=res["steps"],
                        termination=res["termination"]["reason"],
                    )
                )
            energies_for_val.append(res["energy"])

        mean_E = float(np.mean(energies_for_val))
        std_E = float(np.std(energies_for_val))
        results.append((val, mean_E, std_E))
        print(f"  → Mean E = {mean_E:.6f} ± {std_E:.6f} Ha")

    # --- Plot ---
    params, means, stds = zip(*results)

    plt.errorbar(params, means, yerr=stds, fmt="o-", capsize=4)
    if molecule.strip().upper() == "H4_RECTANGLE":
        xlabel = "Aspect ratio (width/height)"
    elif str(param_name).strip().lower() == "angle":
        xlabel = f"{param_name.capitalize()} (deg)"
    else:
        xlabel = f"{param_name.capitalize()} ({coordinate_unit_label(unit)})"
    plt.xlabel(xlabel)
    plt.ylabel("Ground-State Energy (Ha)")
    plt.title(
        f"{molecule} Energy vs {param_name.capitalize()} ({ansatz_name}, {optimizer_name})"
    )
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    fname = build_filename(
        topic=f"vqe_geometry_scan_{param_name}"
        + (f"_{continuation}" if continuation != "independent" else ""),
        ansatz=ansatz_name,
        optimizer=optimizer_name,
        multi_seed=True,
    )
    save_plot(fname, kind="vqe", molecule=molecule, show=show)

    min_idx = int(np.argmin(means))
    print(
        f"Minimum energy: {means[min_idx]:.6f} ± {stds[min_idx]:.6f} "
        f"at {param_name}={params[min_idx]:.3f}"
    )

    return details if return_details else results


# ================================================================
# MAPPING COMPARISON
# ================================================================
def run_vqe_mapping_comparison(
    molecule="H2",
    ansatz_name="UCCSD",
    optimizer_name="Adam",
    mappings=None,
    steps=50,
    stepsize=None,
    noisy=False,
    depolarizing_prob=0.0,
    amplitude_damping_prob=0.0,
    force=False,
    show=True,
    seed=0,
    unit: str = "angstrom",
):
    """
    Compare different fermion-to-qubit mappings by:

    - Building qubit Hamiltonians via build_hamiltonian
    - Running VQE (re-using caching) via run_vqe for each mapping
    - Plotting energy convergence curves and printing summary

    Parameters
    ----------
    show : bool
        Whether to display the generated plot.

    Returns
    -------
    dict
        {
            mapping_name: {
                "final_energy": float,
                "energies": [...],
                "num_qubits": int,
                "num_terms": int or None,
            },
            ...
        }
    """
    import matplotlib.pyplot as plt

    from common.plotting import build_filename, save_plot

    np.random.seed(seed)
    resolved_stepsize = (
        get_optimizer_stepsize(optimizer_name) if stepsize is None else float(stepsize)
    )

    mappings = mappings or ["jordan_wigner", "bravyi_kitaev", "parity"]
    results = {}

    print(f"\n🔍 Comparing mappings for {molecule} ({ansatz_name}, {optimizer_name})")

    for mapping in mappings:
        print(f"\n⚙️ Running mapping: {mapping}")

        # Build Hamiltonian once to inspect complexity
        H, qubits, hf_state, symbols, coordinates, basis, charge, unit_out = (
            build_hamiltonian(molecule, mapping=mapping, unit=unit)
        )
        basis = basis.lower()

        try:
            num_terms: int | None = len(H.ops)
        except AttributeError:
            try:
                num_terms = len(H.terms()[0]) if callable(H.terms) else len(H.data)
            except Exception:
                num_terms = len(getattr(H, "data", [])) if hasattr(H, "data") else None

        # Run VQE using the high-level entrypoint (handles ansatz + noise plumbing)
        res = run_vqe(
            molecule=molecule,
            ansatz_name=ansatz_name,
            optimizer_name=optimizer_name,
            steps=steps,
            stepsize=resolved_stepsize,
            unit=unit,
            noisy=noisy,
            depolarizing_prob=depolarizing_prob,
            amplitude_damping_prob=amplitude_damping_prob,
            mapping=mapping,
            force=force,
            plot=False,
            seed=seed,
        )

        results[mapping] = {
            "final_energy": res["energy"],
            "energies": res["energies"],
            "num_qubits": qubits,
            "num_terms": num_terms,
        }

    # --- Plot mappings ---
    plt.figure(figsize=(8, 5))
    exact = float(np.linalg.eigvalsh(qml.matrix(H))[0]) if molecule == "H2" else None
    plot_energy_traces(
        plt.gca(),
        {
            key.replace("_", "-").title(): data["energies"]
            for key, data in results.items()
        },
        exact,
    )

    plt.xlabel("Iteration")
    plt.ylabel("Energy (Ha)")
    plt.title(f"{molecule} VQE: Energy Convergence by Mapping ({ansatz_name})")
    plt.legend(frameon=False, fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout(pad=2)

    fname = build_filename(
        topic="mapping_comparison",
        ansatz=ansatz_name,
        optimizer=optimizer_name,
        multi_seed=True,
    )
    path = save_plot(fname, kind="vqe", molecule=molecule, show=show)

    print(f"\n📉 Saved mapping comparison plot → {path}\nResults Summary:")

    for mapping, data in results.items():
        print(
            f"  {mapping:15s} → E = {data['final_energy']:.8f} Ha, "
            f"Qubits = {data['num_qubits']}, Terms = {data['num_terms']}"
        )

    return results
