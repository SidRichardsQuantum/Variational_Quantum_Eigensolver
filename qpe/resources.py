"""Logical circuit costs and independent target-bin observations for QPE."""

from __future__ import annotations

import math
from decimal import ROUND_CEILING, Decimal, localcontext

import numpy as np
import pennylane as qml

BASIS = {"RX", "RY", "RZ", "Hadamard", "PauliX", "PhaseShift", "CNOT"}


def repetitions_for_success(probability: float, confidence: float = 0.95) -> int | None:
    """Minimum independent trials for at least one hit, or None for zero probability."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one")
    if not 0 <= probability <= 1:
        raise ValueError("probability must be between zero and one")
    if probability == 0:
        return None
    if probability == 1 or probability >= confidence:
        return 1
    # Keep tiny probabilities and exact integer boundaries (e.g. 0.5, 0.75).
    with localcontext() as ctx:
        ctx.prec = 40 + max(0, -math.floor(math.log10(probability)))
        miss = 1 - Decimal(str(float(probability)))
        threshold = 1 - Decimal(str(float(confidence)))
        n = int((threshold.ln() / miss.ln()).to_integral_value(rounding=ROUND_CEILING))
        return n - 1 if miss ** (n - 1) <= threshold else n


def _decompose(tape):
    scripts, _ = qml.transforms.decompose(
        tape, gate_set=BASIS | {"GlobalPhase"}, max_expansion=32
    )
    gates = []
    for op in scripts[0].operations:
        if op.name == "GlobalPhase":
            continue
        if op.name not in BASIS:
            raise ValueError(f"Cannot count undecomposed operation {op.name}")
        gates.append(op)
    return gates


def preparation_gates(problem, source, state):
    """Rebuild, decompose and check the actual source circuit before adding noise."""
    from common.termination import supplied_parameters

    n = problem.num_qubits
    if source is None:
        return [qml.X(i) for i, bit in enumerate(problem.reference_state) if bit]
    cfg = source["config"]
    if not cfg.get("ansatz") or source.get("final_params_shape") is None:
        raise ValueError("Gate preparation requires a saved ansatz and parameter shape")
    from qite import engine as imaginary_time
    from vqe import engine as variational

    varqite = "varqite" in source
    engine = imaginary_time if varqite else variational
    inputs = dict(
        symbols=cfg.get("symbols"),
        coordinates=np.asarray(cfg.get("geometry")),
        basis=cfg.get("basis"),
        charge=cfg.get("charge", 0),
        multiplicity=cfg.get("multiplicity", 1),
        active_electrons=cfg.get("active_electrons"),
        active_orbitals=cfg.get("active_orbitals"),
        ansatz_kwargs=cfg.get("ansatz_kwargs"),
    )
    inputs["hf_state" if varqite else "reference_state"] = cfg.get("reference_state")
    ansatz, template = engine.build_ansatz(
        cfg["ansatz"],
        n,
        seed=cfg.get("seed", 0),
        mapping=cfg["mapping"],
        requires_grad=False,
        **inputs,
    )
    params = np.asarray(source.get("final_params"), dtype=float).reshape(
        source["final_params_shape"]
    )
    supplied_parameters(params, template)
    node = engine.make_state_qnode(
        qml.device("default.qubit", wires=n), ansatz, n, **({} if varqite else inputs)
    )
    gates = _decompose(node.construct((params,), {}))

    @qml.qnode(qml.device("default.qubit", wires=n))
    def replay():
        for gate in gates:
            qml.apply(gate)
        return qml.state()

    if not np.isclose(abs(np.vdot(state, replay())), 1, rtol=0, atol=1e-9):
        raise ValueError("Reconstructed preparation differs from the saved state")
    return gates


def circuit_cost(H, prep, n, m, t, steps):
    """Schedule gates as soon as their wires are free, without routing or cancellation."""
    from qpe.core import controlled_powered_evolution, inverse_qft

    # Expand a single controlled base evolution. Relabel its control for each power.
    segment = _decompose(
        qml.tape.make_qscript(controlled_powered_evolution)(
            H, list(range(n)), n, t, 0, steps
        )
    )
    readout = _decompose(qml.tape.make_qscript(inverse_qft)(list(range(n, n + m))))
    layers = [0] * (n + m)
    counts = {}

    def schedule(name, gates, repeat=1, control=None):
        two = sum(len(g.wires) == 2 for g in gates)
        counts[name] = {
            "one_qubit": repeat * (len(gates) - two),
            "two_qubit": repeat * two,
            "gates": repeat * len(gates),
        }
        for _ in range(repeat):
            for gate in gates:
                wires = [
                    control if control is not None and w == n else w for w in gate.wires
                ]
                layer = max(layers[w] for w in wires) + 1
                for w in wires:
                    layers[w] = layer

    schedule("preparation", prep)
    schedule("ancilla_hadamards", [qml.Hadamard(n + i) for i in range(m)])
    for i in range(m):
        schedule(f"power_{m-i-1}", segment, 2 ** (m - i - 1), n + i)
    schedule("inverse_qft", readout)
    repeats = 2**m - 1
    return {
        "system_qubits": n,
        "ancillas": m,
        "total_qubits": n + m,
        "basis": sorted(BASIS),
        "depth": max(layers),
        "controlled_evolutions": repeats,
        "trotter_slices": repeats * steps,
        "controlled_gates": repeats * len(segment),
        "stages": counts,
        **{
            k: sum(c[k] for c in counts.values())
            for k in ("one_qubit", "two_qubit", "gates")
        },
    }


def resource_report(cost, probs, config, shots):
    target = config["target_bin"]
    p = min(float(probs.get(target, 0)), 1.0)
    count = repetitions_for_success(p, config["confidence"])
    return {
        "target_bin": target,
        "confidence": config["confidence"],
        "target_probability": p,
        "probability_source": "analytic" if shots is None else "sample_frequency",
        "repetitions": count,
        "per_shot": cost,
        "total_gates": None if count is None else count * cost["gates"],
        "total_two_qubit": None if count is None else count * cost["two_qubit"],
    }
