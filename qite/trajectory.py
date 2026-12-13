"""Dense state and observable trajectories for small-register dynamics."""

from dataclasses import dataclass

import numpy as np
import pennylane as qml

from common.metrics import compute_fidelity
from common.sectors import _validated_state


@dataclass(frozen=True)
class StateTrajectory:
    """Time-major statevectors or density matrices in the supplied basis wire order."""

    times: np.ndarray
    states: np.ndarray
    wire_order: tuple

    def __post_init__(self):
        times = np.asarray(self.times, dtype=float)
        states = np.asarray(self.states, dtype=complex)
        wires = tuple(self.wire_order)
        if not wires or len(set(wires)) != len(wires):
            raise ValueError("wire_order must contain distinct register wires")
        if times.ndim != 1 or not times.size or not np.isfinite(times).all():
            raise ValueError("Expected a finite, nonempty time grid")
        if states.ndim not in (2, 3) or len(states) != len(times):
            raise ValueError("Expected one state per time")
        for state in states:
            _validated_state(state, 2 ** len(wires))
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "wire_order", wires)

    def expectation(self, observable):
        """Evaluate a Hermitian PennyLane observable at each recorded time."""
        matrix = np.asarray(qml.matrix(observable, wire_order=self.wire_order))
        if not np.allclose(matrix, matrix.conj().T, rtol=0, atol=1e-10):
            raise ValueError("Expected a Hermitian observable")
        if self.states.ndim == 2:
            return np.einsum(
                "ti,ij,tj->t", self.states.conj(), matrix, self.states
            ).real
        return np.einsum("tij,ji->t", self.states, matrix).real

    def fidelity_to(self, reference: "StateTrajectory"):
        """Squared fidelity at matching times against a pure reference trajectory."""
        if self.wire_order != reference.wire_order or not np.array_equal(
            self.times, reference.times
        ):
            raise ValueError("Reference times and wire order must match")
        if reference.states.ndim != 2:
            raise ValueError("Expected a pure reference trajectory")
        return np.array(
            [
                compute_fidelity(ref, state)
                for ref, state in zip(reference.states, self.states)
            ]
        )


def reconstruct_trajectory(result, state_qnode, *, wire_order):
    """Replay a run_qrte result with its matching state QNode in device wire order."""
    wires = tuple(wire_order)
    if len(wires) != result["num_qubits"]:
        raise ValueError("wire_order must cover the run register")
    history = result["params_history"]
    times = result["times"]
    if len(history) != len(times):
        raise ValueError("Parameter history and time grid lengths differ")
    shape = tuple(result["final_params_shape"])
    states = [
        state_qnode(np.asarray(row, dtype=float).reshape(shape)) for row in history
    ]
    return StateTrajectory(times, np.asarray(states), wires)
