"""Independent finite-shot measurements on small, frozen simulator states."""

import numpy as np
import pennylane as qml


def measurement_settings(hamiltonian, state, num_qubits, *, grouped):
    """Return identity offset and joint outcome distributions for each setting.

    Wires 0..n-1 follow PennyLane statevector order. Each setting contains
    probabilities and the weighted energy contribution of each bitstring.
    """
    wires = list(range(num_qubits))
    device = qml.device("default.qubit", wires=wires)
    words = qml.pauli.pauli_sentence(hamiltonian)
    offset = sum(float(np.real_if_close(c)) for w, c in words.items() if not w)
    terms = [word for word in words if word]
    groups = [(i,) for i in range(len(terms))]
    if grouped and terms:
        groups = qml.pauli.compute_partition_indices(
            [word.operation() for word in terms], grouping_type="qwc", method="lf"
        )
    # Each bitstring is measured once and contributes to every term in its group.
    bits = (np.arange(2**num_qubits)[:, None] >> np.arange(num_qubits)[::-1]) & 1

    @qml.qnode(device)
    def probabilities(basis):
        qml.StatePrep(state, wires=wires)
        for wire, axis in basis.items():
            if axis == "Y":
                qml.adjoint(qml.S)(wire)
            if axis in ("X", "Y"):
                qml.Hadamard(wire)
        return qml.probs(wires=wires)

    settings = []
    for group in groups:
        basis = {}
        outcomes = np.zeros(len(bits))
        for index in group:
            word = terms[index]
            basis.update(word)
            parity = bits[:, list(word)].sum(axis=1) % 2
            outcomes += float(np.real_if_close(words[word])) * (1 - 2 * parity)
        settings.append((np.asarray(probabilities(basis)), outcomes))
    return offset, settings


def estimate_energy(offset, settings, shots, rng):
    """Split total shots evenly, allocating remainders in setting order."""
    if not settings:
        return offset, ()
    if shots < len(settings):
        raise ValueError("Each setting requires at least one shot")
    base, remainder = divmod(shots, len(settings))
    allocation = tuple(base + (i < remainder) for i in range(len(settings)))
    energy = offset
    for (probabilities, outcomes), count in zip(settings, allocation):
        energy += rng.multinomial(count, probabilities) @ outcomes / count
    return float(energy), allocation
