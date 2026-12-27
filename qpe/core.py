"""
qpe.core
========
Core Quantum Phase Estimation (QPE) implementation.

This module is deliberately focused on:
    • Circuit construction (QPE, with optional noise)
    • Classical post-processing (bitstrings → phases → energies)
    • A thin caching layer for "run" entrypoints, so notebooks/CLI stay clean

It does **not**:
    • Build Hamiltonians (see qpe.hamiltonian)
    • Plot (see qpe.visualize)
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from typing import Any, Dict, Optional

import pennylane as qml
from pennylane import numpy as np

from common.persist import (
    cached_compute_runtime,
    canonical_hamiltonian,
    canonical_noise,
    to_serializable,
)
from common.problem import problem_metadata, resolve_problem
from qpe.noise import apply_noise_all
from qpe.resources import circuit_cost, preparation_gates, resource_report


def _canonical_evolution_hamiltonian(hamiltonian):
    """Match Trotter ordering to the order-independent Hamiltonian cache key."""
    terms = sorted(
        qml.pauli.pauli_sentence(hamiltonian).items(),
        key=lambda item: sorted(item[0].items()),
    )
    # Combine repeated Pauli words and remove exact cancellations before
    # constructing the product formula. Keep the original coefficient precision.
    terms = [(word, coeff) for word, coeff in terms if coeff != 0]
    if not terms:
        return qml.Hamiltonian([0.0], [qml.I(hamiltonian.wires[0])])
    return qml.Hamiltonian(
        [coeff for _, coeff in terms],
        [word.operation(wire_order=hamiltonian.wires) for word, _ in terms],
    )


# ---------------------------------------------------------------------
# Inverse Quantum Fourier Transform
# ---------------------------------------------------------------------
def inverse_qft(wires: list[int]) -> None:
    """
    Apply the inverse Quantum Fourier Transform (QFT) on a list of wires.

    The input is assumed to be ordered [a_0, a_1, ..., a_{n-1}]
    with a_0 the most-significant ancilla.
    """
    n = len(wires)

    # Mirror ordering
    for i in range(n // 2):
        qml.SWAP(wires=[wires[i], wires[n - i - 1]])

    # Controlled phase ladder + Hadamards
    for j in range(n):
        k = n - j - 1
        qml.Hadamard(wires=wires[k])
        for m in range(k):
            angle = -np.pi / (2 ** (k - m))
            qml.ControlledPhaseShift(angle, wires=[wires[m], wires[k]])


# ---------------------------------------------------------------------
# Controlled powered evolution U^(2^power)
# ---------------------------------------------------------------------
def controlled_powered_evolution(
    hamiltonian: qml.Hamiltonian,
    system_wires: list[int],
    control_wire: int,
    t: float,
    power: int,
    trotter_steps: int = 1,
    noise_params: Optional[Dict[str, float]] = None,
) -> None:
    """
    Apply controlled-U^(2^power) = controlled exp(-i H t 2^power).

    Uses ApproxTimeEvolution in PennyLane, with optional noise applied
    after each controlled segment.

    Args
    ----
    hamiltonian:
        Molecular Hamiltonian acting on the *system* wires.
        (Already mapped onto system_wires.)
    system_wires:
        Wires of the system register.
    control_wire:
        Ancilla controlling the evolution.
    t:
        Base evolution time in exp(-i H t).
    power:
        Exponent; this block implements U^(2^power).
    trotter_steps:
        Number of Trotter steps per exp(-i H t).
    noise_params:
        Optional dict {"p_dep": float, "p_amp": float}.
    """
    n_repeat = 2**power
    # ApproxTimeEvolution omits identity terms as global phases. Under
    # control that phase is relative to |0> and is essential to QPE.
    identity_coeff = sum(
        coeff
        for word, coeff in qml.pauli.pauli_sentence(hamiltonian).items()
        if not word
    )

    for _ in range(n_repeat):
        qml.PhaseShift(-identity_coeff * t, wires=control_wire)
        # Controlled ApproxTimeEvolution
        qml.ctrl(qml.ApproxTimeEvolution, control=control_wire)(
            hamiltonian, t, trotter_steps
        )

        # Noise on all active wires
        if noise_params:
            apply_noise_all(
                wires=system_wires + [control_wire],
                p_dep=noise_params.get("p_dep", 0.0),
                p_amp=noise_params.get("p_amp", 0.0),
                p_phase_damp=noise_params.get("p_phase_damp", 0.0),
                p_bit_flip=noise_params.get("p_bit_flip", 0.0),
                p_phase_flip=noise_params.get("p_phase_flip", 0.0),
            )


def _make_qpe_circuit(
    H,
    hf_bits,
    n_ancilla,
    t,
    trotter_steps,
    norm_noise,
    shots_i,
    state=None,
    gates=None,
    prep_noise=0.0,
):
    """Build the solver QNode from a Hamiltonian in canonical evolution order."""
    num_qubits = len(hf_bits)

    ancilla_wires = list(range(int(n_ancilla)))
    system_wires = list(range(int(n_ancilla), int(n_ancilla) + num_qubits))

    dev_name = "default.mixed" if norm_noise or prep_noise else "default.qubit"
    dev = qml.device(dev_name, wires=int(n_ancilla) + num_qubits)

    wire_map = {i: system_wires[i] for i in range(num_qubits)}
    H_sys = H.map_wires(wire_map)
    mapped_gates = (
        None if gates is None else [gate.map_wires(wire_map) for gate in gates]
    )

    analytic_mode = shots_i is None

    @qml.qnode(dev)
    def circuit():
        if mapped_gates is not None:
            for mapped in mapped_gates:
                qml.apply(mapped)
                if prep_noise:
                    apply_noise_all(mapped.wires, p_dep=prep_noise)
        elif state is None:
            qml.BasisState(np.array(hf_bits, dtype=int), wires=system_wires)
        else:
            qml.StatePrep(state, wires=system_wires)

        for a in ancilla_wires:
            qml.Hadamard(wires=a)

        for k, a in enumerate(ancilla_wires):
            power = int(n_ancilla) - 1 - k
            controlled_powered_evolution(
                hamiltonian=H_sys,
                system_wires=system_wires,
                control_wire=a,
                t=float(t),
                power=power,
                trotter_steps=int(trotter_steps),
                noise_params=(norm_noise or None),
            )

        inverse_qft(ancilla_wires)
        if analytic_mode:
            return qml.probs(wires=ancilla_wires)
        return qml.sample(wires=ancilla_wires)

    if shots_i is not None:
        circuit = qml.set_shots(circuit, shots=shots_i)

    return circuit


# ---------------------------------------------------------------------
# Hartree–Fock Reference Energy
# ---------------------------------------------------------------------
def hartree_fock_energy(hamiltonian: qml.Hamiltonian, hf_state: np.ndarray) -> float:
    """Compute ⟨HF|H|HF⟩ in Hartree."""
    num_qubits = len(hf_state)
    dev = qml.device("default.qubit", wires=num_qubits)

    @qml.qnode(dev)
    def circuit():
        qml.BasisState(hf_state, wires=range(num_qubits))
        return qml.expval(hamiltonian)

    return float(circuit())


# ---------------------------------------------------------------------
# Phase / Energy utilities
# ---------------------------------------------------------------------
def bitstring_to_phase(bits: str, msb_first: bool = True) -> float:
    """
    Convert bitstring → fractional phase in [0, 1).

    Args
    ----
    bits:
        String of "0"/"1", e.g. "0110".
    msb_first:
        If False, interpret the string as LSB-first.

    Returns
    -------
    float
        Phase in [0, 1).
    """
    b = bits if msb_first else bits[::-1]
    return float(sum((ch == "1") * (0.5**i) for i, ch in enumerate(b, start=1)))


def phase_to_energy_unwrapped(
    phase: float,
    t: float,
    ref_energy: Optional[float] = None,
) -> float:
    """
    Convert a phase in [0, 1) into an energy, unwrapped around a reference.

    The base relation is:
        E ≈ -2π * phase / t   (mod 2π / t)

    Without a reference, wrap E into (-π/t, π/t]. Otherwise choose the
    closest branch to ref_energy across all integer multiples of 2π/t.
    """
    if not np.isfinite(t) or t <= 0:
        raise ValueError("t must be finite and positive.")
    if not np.isfinite(phase):
        raise ValueError("phase must be finite.")
    spaced = 2 * np.pi / t
    base = -spaced * phase
    if ref_energy is not None:
        if not np.isfinite(ref_energy):
            raise ValueError("ref_energy must be finite.")
        base += spaced * round(float((ref_energy - base) / spaced))
    else:
        base = spaced / 2 - ((spaced / 2 - base) % spaced)

    return float(base)


# ---------------------------------------------------------------------
# QPE main runner (cached)
# ---------------------------------------------------------------------
def _saved_preparation(problem, result):
    """Read a pure VQE/VarQITE result in the resolved Hamiltonian's wire order."""
    if not isinstance(result, dict) or not isinstance(result.get("config"), dict):
        raise ValueError("Expected a VQE or VarQITE result with its resolved config")
    cfg = result["config"]
    if (
        cfg.get("noise")
        or result.get("termination", {}).get("reason") == "numerical_failure"
    ):
        raise ValueError("Expected a successful noiseless preparation")
    target = problem_metadata(problem)
    for key in ("mapping", "num_qubits", "hamiltonian"):
        if cfg.get(key) != target[key]:
            raise ValueError(f"Preparation {key} differs from the QPE problem")
    real, imag = (
        np.asarray(result.get(key), dtype=float)
        for key in ("final_state_real", "final_state_imag")
    )
    if real.shape != (2**problem.num_qubits,) or imag.shape != real.shape:
        raise ValueError(
            "Preparation must contain a complete statevector in wire order 0..n-1"
        )
    state = real + 1j * imag
    if not np.isclose(np.linalg.norm(state), 1, atol=1e-8, rtol=0):
        raise ValueError("Preparation statevector must be finite and normalized")
    return state, {
        "method": "varqite" if "varqite" in result else "vqe",
        "config_sha256": hashlib.sha256(
            json.dumps(to_serializable(cfg), sort_keys=True, allow_nan=False).encode()
        ).hexdigest(),
        "state_sha256": hashlib.sha256(state.astype("<c16").tobytes()).hexdigest(),
        "final_params": result.get("final_params"),
        "steps": result.get("steps"),
        "compute_runtime_s": result.get("compute_runtime_s"),
    }


def run_qpe(
    molecule: str = "H2",
    seed: int = 0,
    n_ancilla: int = 4,
    t: float = 1.0,
    trotter_steps: int = 2,
    shots: int | None = 1000,
    plot: bool = True,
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
    unit: str = "angstrom",
    mapping: str = "jordan_wigner",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    hamiltonian: qml.Hamiltonian | None = None,
    hf_state: np.ndarray | None = None,
    system_qubits: int | None = None,
    multiplicity: int = 1,
    preparation: dict | None = None,
    unwrap_reference_Ha: float | None = None,
    target_bin: str | None = None,
    confidence: float = 0.95,
    preparation_depolarizing_prob: float = 0.0,
) -> Dict[str, Any]:
    """
    Run a (noisy or noiseless) Quantum Phase Estimation simulation with caching.

    High-level API mirrors run_vqe():
    - registry mode via `molecule=...`
    - explicit geometry mode via `symbols=..., coordinates=..., charge=..., basis=...`
    - optional expert override via precomputed `hamiltonian` and `hf_state`
    - optional `preparation` from a saved noiseless VQE/VarQITE result, in the
      same encoded system-wire order. Default state loading is ideal for simulation.
    - `target_bin` requests logical costs and independent repetitions for at
      least one hit at `confidence`. This replays saved preparation gates.
      Optional preparation depolarization acts after each such gate.
    - `unwrap_reference_Ha` selects a decoding branch independently of the
      prepared state. The default reference is the Hartree–Fock energy.
    """
    start_time = time.perf_counter()
    if any(
        isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1
        for x in (n_ancilla, trotter_steps)
    ):
        raise ValueError("n_ancilla and trotter_steps must be positive integers")
    if target_bin is not None and (
        not isinstance(target_bin, str)
        or len(target_bin) != n_ancilla
        or set(target_bin) - set("01")
    ):
        raise ValueError("target_bin must contain one binary digit per ancilla")
    if not 0 < confidence < 1 or (target_bin is None and confidence != 0.95):
        raise ValueError("confidence must be in (0,1) and requires target_bin")
    if not 0 <= preparation_depolarizing_prob <= 1:
        raise ValueError("preparation_depolarizing_prob must be between zero and one")
    if not np.isfinite(t) or t <= 0:
        raise ValueError("t must be finite and positive.")
    # Local import to keep qpe.core usable without I/O side effects at import time
    from qpe.io_utils import ensure_dirs, load_qpe_result, save_qpe_result

    ensure_dirs()
    np.random.seed(int(seed))
    if (hamiltonian is None) != (hf_state is None):
        raise ValueError(
            "QPE expert mode requires both hamiltonian and hf_state together."
        )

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
        num_qubits=system_qubits,
        reference_state=hf_state,
        require_reference_state=hamiltonian is not None,
        reference_name="hf_state",
    )
    state, provenance = (
        (None, None)
        if preparation is None
        else _saved_preparation(problem, preparation)
    )
    if unwrap_reference_Ha is not None and not np.isfinite(unwrap_reference_Ha):
        raise ValueError("unwrap_reference_Ha must be finite")
    H = _canonical_evolution_hamiltonian(problem.hamiltonian)
    hf_bits = np.array(problem.reference_state, dtype=int)
    molecule_label = problem.molecule_label
    symbols_out = problem.symbols
    coordinates_out = problem.coordinates
    basis_out = problem.basis
    charge_out = problem.charge
    unit_out = problem.unit
    qubits = problem.num_qubits
    resolved_active_electrons = problem.active_electrons
    resolved_active_orbitals = problem.active_orbitals
    mapping_norm = problem.mapping
    hamiltonian_mode = hamiltonian is not None
    cache_enabled = bool(problem.cacheable or hamiltonian_mode)
    hamiltonian_fingerprint = canonical_hamiltonian(H) if hamiltonian_mode else None
    reference_bits = np.array(hf_bits, dtype=int).tolist()

    # -------------------------
    # Normalise noise
    # -------------------------
    norm_noise = canonical_noise(
        noisy=bool(noisy),
        p_dep=float(depolarizing_prob),
        p_amp=float(amplitude_damping_prob),
        p_phase_damp=float(phase_damping_prob),
        p_bit_flip=float(bit_flip_prob),
        p_phase_flip=float(phase_flip_prob),
        model=None,
    )

    shots_i = None if shots is None else int(shots)

    gates = None
    resource_config = None
    if target_bin is not None or preparation_depolarizing_prob:
        gates = preparation_gates(problem, preparation, state)
        resource_config = {
            "schema": 1,
            "pennylane": qml.__version__,
            "target_bin": target_bin,
            "confidence": float(confidence),
            "preparation_depolarizing_prob": float(preparation_depolarizing_prob),
            "preparation_mode": "circuit",
        }
        if provenance is not None and preparation is not None:
            provenance.update(
                ansatz=preparation["config"]["ansatz"],
                final_params_shape=preparation["final_params_shape"],
            )
        np.random.seed(int(seed))

    # -------------------------
    # Cache lookup
    # -------------------------
    if cache_enabled and not force:
        cached = load_qpe_result(
            molecule=molecule_label,
            symbols=list(symbols_out),
            geometry=np.array(coordinates_out, dtype=float),
            basis=str(basis_out),
            charge=int(charge_out),
            multiplicity=problem.multiplicity,
            n_ancilla=int(n_ancilla),
            t=float(t),
            seed=int(seed),
            shots=shots_i,
            noise=(norm_noise or None),
            trotter_steps=int(trotter_steps),
            mapping=mapping_norm,
            unit=unit_out,
            active_electrons=resolved_active_electrons,
            active_orbitals=resolved_active_orbitals,
            hamiltonian=hamiltonian_fingerprint,
            reference_state=reference_bits if hamiltonian_mode else None,
            preparation=provenance,
            resource_config=resource_config,
            unwrap_reference_Ha=unwrap_reference_Ha,
        )
        res: Dict[str, Any] | None = None
        if cached is not None:
            res = dict(cached)
            cached_compute = cached_compute_runtime(res)
            if cached_compute is None:
                res = None
            else:
                res["compute_runtime_s"] = cached_compute
        if cached is not None and res is not None:
            res["runtime_s"] = float(time.perf_counter() - start_time)
            res["cache_hit"] = True
            return res

    # -------------------------
    # Compute
    # -------------------------
    circuit = _make_qpe_circuit(
        H,
        hf_bits,
        n_ancilla,
        t,
        trotter_steps,
        norm_noise,
        shots_i,
        state=state,
        gates=gates,
        prep_noise=preparation_depolarizing_prob,
    )

    simulation_start = time.perf_counter()
    if shots_i is None:
        prob_vector = np.array(circuit(), dtype=float).reshape(-1)
        probs = {
            format(idx, f"0{int(n_ancilla)}b"): float(prob)
            for idx, prob in enumerate(prob_vector)
            if float(prob) > 0.0
        }
        counts = dict(probs)
    else:
        samples = np.array(circuit(), dtype=int)
        samples = np.atleast_2d(samples)

        bitstrings = ["".join(str(int(b)) for b in s) for s in samples]
        counts = dict(Counter(bitstrings))
        probs = {b: c / len(bitstrings) for b, c in counts.items()}

    simulation_s = time.perf_counter() - simulation_start
    E_hf = hartree_fock_energy(H, hf_bits)

    rows = []
    for b, weight in probs.items():
        ph_m = bitstring_to_phase(b, msb_first=True)
        e_m = phase_to_energy_unwrapped(
            ph_m,
            float(t),
            ref_energy=E_hf if unwrap_reference_Ha is None else unwrap_reference_Ha,
        )
        rows.append((b, float(weight), ph_m, e_m))

    if not rows:
        raise RuntimeError("QPE returned no measurement outcomes.")

    best_row = max(rows, key=lambda r: r[1])
    best_b = best_row[0]

    best_phase = best_row[2]
    best_energy = best_row[3]

    result: Dict[str, Any] = {
        "molecule": molecule_label,
        "symbols": list(symbols_out),
        "geometry": np.array(coordinates_out, dtype=float).tolist(),
        "basis": basis_out,
        "charge": charge_out,
        "multiplicity": problem.multiplicity,
        "unit": unit_out,
        "counts": counts,
        "probs": probs,
        "best_bitstring": best_b,
        "phase": float(best_phase),
        "energy": float(best_energy),
        "hf_energy": float(E_hf),
        "unwrap_reference_Ha": unwrap_reference_Ha,
        "preparation": provenance,
        "n_ancilla": int(n_ancilla),
        "trotter_steps": int(trotter_steps),
        "t": float(t),
        "seed": int(seed),
        "noise": dict(norm_noise),
        "shots": shots_i,
        "mapping": mapping_norm,
        "active_electrons": resolved_active_electrons,
        "active_orbitals": resolved_active_orbitals,
        "num_qubits": int(qubits),
        "hf_state": reference_bits,
        "hamiltonian": hamiltonian_fingerprint,
        "cache_hit": False,
    }

    if resource_config is not None:
        result["resource_config"] = resource_config
        result["simulation_s"] = simulation_s
        if target_bin is not None:
            cost = circuit_cost(
                H, gates, int(qubits), int(n_ancilla), float(t), int(trotter_steps)
            )
            result["resources"] = resource_report(cost, probs, resource_config, shots_i)

    result["runtime_s"] = result["compute_runtime_s"] = float(
        time.perf_counter() - start_time
    )
    if plot:
        from qpe.visualize import plot_qpe_distribution

        plot_qpe_distribution(result, show=False, save=True)

    if cache_enabled:
        save_qpe_result(result)
    return result
