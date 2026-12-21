"""Optional analytic checks for small VQE, VQD and QPE workloads against Qiskit Aer."""

from __future__ import annotations

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pennylane as qml
from qiskit.quantum_info import Pauli
from qiskit_aer import AerSimulator
from quantum_backend_bench.backends.qiskit_backend import QiskitAerBackend
from quantum_backend_bench.core.benchmark_spec import (
    BenchmarkSpec,
    CircuitOperation,
    InternalCircuit,
)
from quantum_backend_bench.core.neutral_circuit import internal_circuit_to_payload
from quantum_backend_bench.core.observable_translate import (
    PauliHamiltonian,
    PauliTerm,
    emit_hamiltonian_source,
    translate_hamiltonian_source,
)

from common.benchmarks import timed_call
from common.problem import problem_metadata, resolve_problem, solver_inputs
from qpe.core import (
    _canonical_evolution_hamiltonian,
    _make_qpe_circuit,
    bitstring_to_phase,
    phase_to_energy_unwrapped,
    run_qpe,
)
from vqe.ansatz import get_ansatz
from vqe.core import run_vqe
from vqe.cross_sdk_profile import profile_execution
from vqe.engine import make_device, make_state_qnode

ATOL = 1e-9
GATES = {
    "PauliX": "X",
    "Hadamard": "H",
    "CNOT": "CNOT",
    "CZ": "CZ",
    "SWAP": "SWAP",
    "ControlledPhaseShift": "CPHASE",
    "RX": "RX",
    "RY": "RY",
    "RZ": "RZ",
}


def _pauli_json(hamiltonian, num_qubits):
    terms = tuple(
        PauliTerm(float(np.real_if_close(coeff)), tuple(sorted(word.items())))
        for word, coeff in qml.pauli.pauli_sentence(hamiltonian).items()
    )
    return emit_hamiltonian_source(PauliHamiltonian(num_qubits, terms), "pauli-json")


def _translated_operator(problem):
    source = _pauli_json(problem.hamiltonian, problem.num_qubits)
    translation = translate_hamiltonian_source(
        source, from_format="pauli-json", to_format="qiskit_aer", verify="matrix"
    )
    # Only run the installed emitter's code generated from numeric Pauli terms.
    namespace: dict[str, Any] = {}
    exec(translation.source, namespace)
    return json.loads(source), namespace["hamiltonian"], translation.verification.passed


def _bound_circuit(problem, run, qiskit_wires):
    node = make_state_qnode(
        make_device(problem.num_qubits),
        get_ansatz(run["ansatz"]),
        problem.num_qubits,
        symbols=problem.symbols,
        coordinates=problem.coordinates,
        basis=problem.basis,
        charge=problem.charge,
        multiplicity=problem.multiplicity,
        active_electrons=problem.active_electrons,
        active_orbitals=problem.active_orbitals,
        reference_state=problem.reference_state,
        ansatz_kwargs=run["ansatz_kwargs"],
    )
    params = np.reshape(run["final_params"], run["final_params_shape"])
    tape = qml.workflow.construct_tape(node)(params)
    return _export_tape(tape, qiskit_wires)


def _export_tape(tape, qiskit_wires):
    tape = tape.expand(depth=12, stop_at=lambda op: op.name in GATES)
    operations = []
    for op in tape.operations:
        if op.name not in GATES:
            raise ValueError(
                f"Unsupported decomposed operation {op.name} on {op.wires}"
            )
        angles = {"theta": float(op.data[0])} if op.data else {}
        wires = tuple(qiskit_wires[w] for w in op.wires)
        operations.append(CircuitOperation(GATES[op.name], wires, angles))
    return InternalCircuit(len(qiskit_wires), operations), tape


def _replay(problem, ansatz, qiskit_wires, operator, matrix, repeats):
    run, solver_s = timed_call(
        run_vqe,
        molecule=problem.molecule_label,
        **solver_inputs(problem),
        ansatz_name=ansatz,
        steps=25,
        seed=0,
        optimizer_name="Adam",
        plot=False,
        force=True,
    )
    start = perf_counter()
    circuit, expanded = _bound_circuit(problem, run, qiskit_wires)
    export_s = perf_counter() - start
    native = QiskitAerBackend().build_native_circuit(
        BenchmarkSpec(ansatz, problem.num_qubits, {}, circuit)
    )
    native.remove_final_measurements()
    native.save_statevector()
    result = AerSimulator(method="statevector").run(native, shots=None).result()
    state = result.get_statevector()
    energy = float(state.expectation_value(operator).real)
    reference = np.array(run["final_state_real"]) + 1j * np.array(
        run["final_state_imag"]
    )
    wires = list(range(problem.num_qubits))
    fidelity = float(abs(np.vdot(reference, state.data)) ** 2)
    diagnostics = []
    max_pauli_difference = 0.0
    for word in qml.pauli.pauli_sentence(problem.hamiltonian):
        label = "".join(word.get(w, "I") for w in wires)
        pl_value = float(
            np.vdot(reference, word.to_mat(wire_order=wires) @ reference).real
        )
        aer_value = float(state.expectation_value(Pauli(label)).real)
        max_pauli_difference = max(max_pauli_difference, abs(pl_value - aer_value))
        diagnostics.append(dict(label=label, pennylane=pl_value, qiskit_aer=aer_value))
    exact = float(np.linalg.eigvalsh(matrix)[0])
    delta = abs(run["energy"] - energy)
    passed = (
        delta <= ATOL and max_pauli_difference <= ATOL and abs(1 - fidelity) <= ATOL
    )
    report = dict(
        ansatz=ansatz,
        solver_config=run["config"],
        final_params=run["final_params"],
        final_params_shape=run["final_params_shape"],
        circuit=internal_circuit_to_payload(circuit),
        shots=None,
        noise=False,
        pennylane_device="default.qubit",
        aer_method="statevector",
        pennylane_energy_ha=run["energy"],
        aer_energy_ha=energy,
        energy_difference_ha=delta,
        exact_ground_energy_ha=exact,
        variational_error_ha=run["energy"] - exact,
        state_fidelity=fidelity,
        max_pauli_difference=max_pauli_difference,
        pauli_expectations=diagnostics,
        passed=passed,
    )

    if repeats and passed:
        profile = profile_execution(
            circuit,
            expanded,
            qml.expval(problem.hamiltonian),
            run["energy"],
            repeats,
            ATOL,
            aer_observable=operator,
            aer_qargs=list(range(problem.num_qubits)),
        )
        profile.update(
            solver_wall_s=solver_s,
            solver_cache_hit=run["cache_hit"],
            circuit_export_s=export_s,
        )
        report["profile"] = profile
        report["passed"] &= profile["passed"]
    return report


def _qpe_comparison(problem, repeats):
    ancillas = [0, 1]
    t = 1.0
    trotter_steps = 1
    canonical = _canonical_evolution_hamiltonian(problem.hamiltonian)
    pl, solver_s = timed_call(
        run_qpe,
        molecule=problem.molecule_label,
        hamiltonian=canonical,
        system_qubits=problem.num_qubits,
        hf_state=problem.reference_state,
        n_ancilla=len(ancillas),
        t=t,
        trotter_steps=trotter_steps,
        shots=None,
        plot=False,
        force=True,
    )
    start = perf_counter()
    node = _make_qpe_circuit(
        canonical, problem.reference_state, len(ancillas), t, trotter_steps, None, None
    )
    tape = qml.workflow.construct_tape(node)()
    width = len(ancillas) + problem.num_qubits
    qiskit_wires = list(reversed(range(width)))
    circuit, expanded = _export_tape(tape, qiskit_wires)
    export_s = perf_counter() - start
    native = QiskitAerBackend().build_native_circuit(
        BenchmarkSpec("QPE", width, {}, circuit)
    )
    native.remove_final_measurements()
    # Aer orders qargs from least to most significant. The solver prints ancilla 0 first.
    qargs = [qiskit_wires[w] for w in reversed(ancillas)]
    native.save_probabilities(qargs, label="ancillas")
    result = AerSimulator(method="statevector").run(native, shots=None).result()
    aer_probs = {
        format(i, f"0{len(ancillas)}b"): float(p)
        for i, p in enumerate(result.data(0)["ancillas"])
    }
    pl_probs = {bits: pl["probs"].get(bits, 0.0) for bits in aer_probs}
    tvd = 0.5 * sum(abs(p - pl_probs[bits]) for bits, p in aer_probs.items())
    peak = max(aer_probs, key=aer_probs.__getitem__)
    phase = bitstring_to_phase(peak)
    energy = phase_to_energy_unwrapped(phase, t, pl["hf_energy"])
    difference = abs(energy - pl["energy"])
    report = dict(
        n_ancilla=len(ancillas),
        t=t,
        trotter_steps=trotter_steps,
        shots=None,
        noise=False,
        evolution_hamiltonian=json.loads(_pauli_json(canonical, problem.num_qubits)),
        ancilla_wires_msb_first=ancillas,
        qiskit_qubit_for_wire=qiskit_wires,
        aer_probability_qargs=qargs,
        circuit=internal_circuit_to_payload(circuit),
        pennylane_device="default.qubit",
        aer_method="statevector",
        pennylane_probabilities=pl_probs,
        aer_probabilities=aer_probs,
        total_variation_distance=tvd,
        hf_reference_energy_ha=pl["hf_energy"],
        pennylane_peak=pl["best_bitstring"],
        aer_peak=peak,
        pennylane_phase=pl["phase"],
        aer_phase=phase,
        pennylane_energy_ha=pl["energy"],
        aer_energy_ha=energy,
        energy_difference_ha=difference,
        passed=tvd <= ATOL and difference <= ATOL,
    )

    if repeats and report["passed"]:
        profile = profile_execution(
            circuit,
            expanded,
            qml.probs(wires=ancillas),
            list(pl_probs.values()),
            repeats,
            ATOL,
            aer_qargs=qargs,
        )
        profile.update(
            solver_wall_s=solver_s,
            solver_cache_hit=pl["cache_hit"],
            circuit_export_s=export_s,
        )
        report["profile"] = profile
        report["passed"] &= profile["passed"]
    return report


def _vqd_comparison(problem, qiskit_wires):
    """Compare the VQD overlap term with independent inverse-circuit replay."""
    from vqe.vqd import _state_overlap_metric, run_vqd

    run = run_vqd(
        molecule="H2",
        **solver_inputs(problem),
        ansatz_name="UCCSD",
        optimizer_name="Adam",
        steps=60,
        stepsize=0.15,
        seed=0,
        num_states=2,
        beta=4,
        beta_start=4,
        plot=False,
        force=True,
    )
    node = make_state_qnode(
        make_device(4),
        get_ansatz("UCCSD"),
        4,
        symbols=problem.symbols,
        coordinates=problem.coordinates,
        basis=problem.basis,
        reference_state=problem.reference_state,
    )
    # Two singles followed by one double excitation of the HF determinant.
    parameters = {
        "HF": [0.0, 0.0, 0.0],
        "double": [0.0, 0.0, np.pi],
        "balanced": [0.0, 0.0, np.pi / 2],
        "ground": run["final_params"][0],
        "deflated": run["final_params"][1],
    }
    states, circuits = {}, {}
    for name, values in parameters.items():
        params = np.asarray(values)
        states[name] = node(params)
        tape = qml.workflow.construct_tape(node)(params)
        circuit, _ = _export_tape(tape, qiskit_wires)
        native = QiskitAerBackend().build_native_circuit(
            BenchmarkSpec(name, problem.num_qubits, {}, circuit)
        )
        native.remove_final_measurements()
        circuits[name] = native

    backend = AerSimulator(method="statevector")
    checks = []
    for first, second, expected in (
        ("ground", "ground", 1.0),
        ("HF", "double", 0.0),
        ("HF", "balanced", 0.5),
        ("ground", "deflated", None),
    ):
        pair = circuits[first].compose(circuits[second].inverse())
        pair.save_statevector()
        state = backend.run(pair, shots=None).result().get_statevector()
        probability = float(abs(state.data[0]) ** 2)
        metric = float(
            _state_overlap_metric(states[first], states[second], noisy=False)
        )
        delta = abs(probability - metric)
        checks.append(
            dict(
                first=first,
                second=second,
                expected=expected,
                pennylane_overlap_squared=metric,
                aer_zero_probability=probability,
                absolute_difference=delta,
                passed=delta <= ATOL
                and (
                    expected is None
                    or max(abs(metric - expected), abs(probability - expected)) <= ATOL
                ),
            )
        )
    return dict(
        parameters=parameters,
        solver_config=run["config"],
        shots=None,
        pairs=checks,
        passed=all(item["passed"] for item in checks),
    )


def validate(case, *, replay=False, qpe=False, vqd=False, profile_repeats=0):
    """Build a fresh workload and return a JSON-serializable comparison report."""
    if vqd and case != "h2":
        raise ValueError("VQD validation requires H2")
    if profile_repeats and (profile_repeats < 2 or not (replay or qpe)):
        raise ValueError("Profiling needs replay or qpe and at least two repetitions")
    start = perf_counter()
    if case == "toy":
        problem = resolve_problem(
            molecule="RY-CZ toy",
            hamiltonian=0.15 * qml.I(0)
            + 0.7 * qml.Z(0)
            - 0.2 * qml.X(1)
            + 0.3 * qml.X(0) @ qml.Z(1),
            num_qubits=2,
            reference_state=[1, 0],
        )
        ansatz = "RY-CZ"
    elif case == "h2":
        problem = resolve_problem(molecule="H2")
        ansatz = "UCCSD"
    else:
        raise ValueError(f"Unknown case {case!r}")

    problem_setup_s = perf_counter() - start
    start = perf_counter()
    paulis, operator, translation_passed = _translated_operator(problem)
    translation_s = perf_counter() - start
    wires = list(range(problem.num_qubits))
    # Bench 0.2.15 emits wire 0 at the left of each SparsePauliOp label.
    # Assign circuit wire 0 to Qiskit's most significant qubit as well.
    qiskit_wires = wires[::-1]
    matrix = qml.matrix(problem.hamiltonian, wire_order=wires)
    difference = float(np.max(np.abs(matrix - operator.to_matrix())))
    metadata = problem_metadata(problem)
    metadata["hamiltonian"] = paulis
    report = dict(
        case=case,
        problem=metadata,
        wire_order=wires,
        qiskit_qubit_for_wire=qiskit_wires,
        qiskit_pauli_terms=[
            (label, float(coeff.real)) for label, coeff in operator.to_list()
        ],
        absolute_tolerance=ATOL,
        max_matrix_difference_ha=difference,
        passed=bool(translation_passed and difference <= ATOL),
        python=platform.python_version(),
        versions={
            name: version(name)
            for name in (
                "vqe-pennylane",
                "pennylane",
                "quantum-backend-bench",
                "qiskit",
                "qiskit-aer",
                "numpy",
            )
        },
    )
    if profile_repeats:
        report["problem_setup_s"] = problem_setup_s
        report["hamiltonian_translation_s"] = translation_s
    repeats = profile_repeats if report["passed"] else 0
    if replay:
        report["replay"] = _replay(
            problem, ansatz, qiskit_wires, operator, matrix, repeats
        )
        report["passed"] &= report["replay"]["passed"]
    if vqd:
        report["vqd"] = _vqd_comparison(problem, qiskit_wires)
        report["passed"] &= report["vqd"]["passed"]
    if qpe:
        report["qpe"] = _qpe_comparison(problem, repeats)
        report["passed"] &= report["qpe"]["passed"]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=["hamiltonian", "replay", "qpe", "vqd"])
    parser.add_argument("--case", choices=["h2", "toy"], default="h2")
    parser.add_argument(
        "--profile-repeats",
        type=int,
        metavar="N",
        help="measure N executions per SDK after one warm-up (N >= 2)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.profile_repeats is not None and (
        args.profile_repeats < 2 or args.check not in {"qpe", "replay"}
    ):
        parser.error("--profile-repeats requires replay or qpe and N >= 2")
    if args.check == "vqd" and args.case != "h2":
        parser.error("vqd requires --case h2")
    report = validate(
        args.case,
        replay=args.check == "replay",
        qpe=args.check == "qpe",
        vqd=args.check == "vqd",
        profile_repeats=args.profile_repeats or 0,
    )
    payload = json.dumps(report, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(payload + "\n", encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'} {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
