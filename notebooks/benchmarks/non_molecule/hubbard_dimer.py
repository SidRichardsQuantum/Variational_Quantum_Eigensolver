"""Half-filled Hubbard dimer sweep, with total double occupancy summed over sites."""

import json
from math import hypot

import numpy as np

from common.models import hubbard_dimer
from vqe import run_vqe


def benchmark(t, u):
    result = run_vqe(
        molecule="Hubbard dimer",
        hamiltonian=hubbard_dimer(t=t, u=u),
        num_qubits=4,
        reference_state=[1, 0, 0, 1],
        basis="model",
        ansatz_name="NumberPreservingGivens",
        ansatz_kwargs={"layers": 4},
        steps=75,
        seed=0,
        plot=False,
    )
    state = np.array(result["final_state_real"]) + 1j * np.array(
        result["final_state_imag"]
    )
    # At half filling, 1100 and 0011 are the only doubly occupied configurations.
    double = float(np.sum(np.abs(state[[12, 3]]) ** 2))
    gap = hypot(u, 4 * t)
    return dict(
        t=t,
        u=u,
        vqe_energy=result["energy"],
        exact_energy=(u - gap) / 2,
        vqe_double_occupancy=double,
        exact_double_occupancy=(1 - u / gap) / 2,
    )


if __name__ == "__main__":
    for interaction in (0.0, 2.0, 4.0, 8.0):
        print(json.dumps(benchmark(1.0, interaction)), flush=True)
