"""Matched analytic execution timings for validated, decomposed circuits."""

import os
import platform
from collections import Counter
from time import perf_counter

import numpy as np
import pennylane as qml
from qiskit_aer import AerSimulator
from quantum_backend_bench.backends.qiskit_backend import QiskitAerBackend
from quantum_backend_bench.core.benchmark_spec import BenchmarkSpec

from common.benchmarks import timed_call


def profile_execution(
    circuit,
    expanded,
    measurement,
    expected,
    repeats,
    atol,
    *,
    aer_observable=None,
    aer_qargs,
):
    """Time native calls through result retrieval, checking every returned value."""
    start = perf_counter()
    tape = qml.tape.QuantumScript(expanded.operations, [measurement], shots=None)
    device = qml.device("default.qubit", wires=circuit.n_qubits)
    transforms, config = device.preprocess()
    batch, postprocess = transforms((tape,))
    pl_setup = perf_counter() - start

    start = perf_counter()
    simulator = AerSimulator(method="statevector")
    native = QiskitAerBackend().build_native_circuit(
        BenchmarkSpec("profile", circuit.n_qubits, {}, circuit)
    )
    native.remove_final_measurements()
    # Depth excludes the terminal analytic readout.
    depth = native.depth()
    if aer_observable is None:
        native.save_probabilities(aer_qargs, label="value")
        task = "ancilla probabilities (MSB first)"
    else:
        native.save_expectation_value(aer_observable, aer_qargs, label="value")
        task = "Hamiltonian expectation (Ha)"
    aer_setup = perf_counter() - start

    def pennylane():
        return postprocess(device.execute(batch, execution_config=config))[0]

    def aer():
        return simulator.run(native, shots=None).result().data(0)["value"]

    runners = {"pennylane": pennylane, "qiskit_aer": aer}
    samples: dict[str, list[float]] = {name: [] for name in runners}
    max_errors = dict.fromkeys(runners, 0.0)
    last_values = {}
    # One untimed warm-up, then alternate which SDK goes first on each pair.
    for iteration in range(repeats + 1):
        names = list(runners) if iteration % 2 else list(reversed(runners))
        for name in names:
            value, elapsed = timed_call(runners[name])
            value = np.asarray(value, dtype=float)
            if value.shape != np.shape(expected) or not np.all(np.isfinite(value)):
                raise ValueError(f"Invalid {name} result for {task}: {value}")
            max_errors[name] = max(
                max_errors[name], float(np.max(np.abs(value - expected)))
            )
            last_values[name] = value.tolist()
            if iteration:
                samples[name].append(elapsed)

    return dict(
        measurement=task,
        shots=None,
        noise=False,
        warmups_per_sdk=1,
        repeats=repeats,
        platform=platform.platform(),
        thread_environment={
            k: os.getenv(k)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
        decomposed_unitary_depth=depth,
        gate_count=len(circuit.operations),
        two_qubit_gate_count=sum(len(op.qubits) == 2 for op in circuit.operations),
        gate_counts=dict(Counter(op.gate for op in circuit.operations)),
        sdk_setup_s={"pennylane": pl_setup, "qiskit_aer": aer_setup},
        execution_samples_s=samples,
        median_execution_s={
            name: float(np.median(times)) for name, times in samples.items()
        },
        expected_value=np.asarray(expected).tolist(),
        last_value=last_values,
        max_absolute_error=max_errors,
        passed=all(error <= atol for error in max_errors.values()),
    )
