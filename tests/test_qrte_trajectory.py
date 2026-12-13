import numpy as np
import pennylane as qml
import pytest

from qite import StateTrajectory, reconstruct_trajectory


@pytest.mark.parametrize("mixed", [False, True])
def test_replay_preserves_shape_wire_order_and_physical_times(mixed):
    times = [0.0, 0.05, 0.2]
    angles = [0.0, np.pi / 4, np.pi]
    run = dict(
        num_qubits=2,
        times=times,
        params_history=[[a] for a in angles],
        final_params_shape=[1, 1],
    )
    wires = ("right", "left")
    device = qml.device("default.mixed" if mixed else "default.qubit", wires=wires)

    @qml.qnode(device)
    def circuit(params):
        qml.RY(params[0, 0], wires="left")
        return qml.state()

    trajectory = reconstruct_trajectory(run, circuit, wire_order=wires)
    reference = StateTrajectory(times, [[1, 0, 0, 0]] * 3, wires)
    np.testing.assert_array_equal(trajectory.times, times)
    np.testing.assert_allclose(trajectory.expectation(qml.Z("left")), np.cos(angles))
    np.testing.assert_allclose(trajectory.expectation(qml.Z("right")), 1)
    np.testing.assert_allclose(
        trajectory.fidelity_to(reference), np.cos(np.array(angles) / 2) ** 2, atol=1e-15
    )
    with pytest.raises(ValueError, match="time grid"):
        reconstruct_trajectory(dict(run, times=times[1:]), circuit, wire_order=wires)
    for incompatible in [
        StateTrajectory([0, 1, 2], reference.states, wires),
        StateTrajectory(times, reference.states, wires[::-1]),
    ]:
        with pytest.raises(ValueError, match="must match"):
            trajectory.fidelity_to(incompatible)
