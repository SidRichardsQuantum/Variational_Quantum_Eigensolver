"""Regenerate Studio's first-excitation replay with python -m studio.spectrum."""

import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np

from common import (
    identify_excitation,
    reference_spectrum,
    resolve_problem,
    state_diagnostics,
    transition_dipole,
)
from common.problem import solver_inputs
from vqe import run_eom_qse, run_eom_vqe, run_lr_vqe, run_qse, run_ssvqe, run_vqd
from vqe.ansatz import get_ansatz
from vqe.engine import make_device, make_state_qnode

methods = {
    "VQD": (run_vqd, dict(num_states=2, beta=4, beta_start=4, plot=False)),
    "SSVQE": (
        run_ssvqe,
        dict(
            num_states=2,
            weights=[2, 1],
            plot=False,
            reference_states=[[1, 1, 0, 0], [1, 0, 0, 1]],
        ),
    ),
    "QSE": (run_qse, dict(k=2, max_ops=24, eps=1e-8, return_states=True)),
    "LR-VQE": (run_lr_vqe, dict(return_states=True, k=1)),
    "EOM-VQE": (run_eom_vqe, dict(return_states=True, k=1)),
    "EOM-QSE": (run_eom_qse, dict(return_states=True, k=1, max_ops=24)),
}


def spectrum_row(problem, name, seed, steps):
    solver, settings = methods[name]

    with redirect_stdout(StringIO()):
        result = solver(
            molecule=problem.molecule_label,
            **solver_inputs(problem),
            mapping=problem.mapping,
            ansatz_name="UCCSD",
            optimizer_name="Adam",
            steps=steps,
            stepsize=0.15,
            seed=seed,
            force=False,
            **settings,
        )

    initial = None
    if name in ("VQD", "SSVQE"):
        ground, excited = [history[-1] for history in result["energies_per_state"]]
        reference = (
            problem.reference_state
            if name == "VQD"
            else settings["reference_states"][1]
        )
        params = result["final_params"]

        def prepare(reference_state, index):
            node = make_state_qnode(
                make_device(4),
                get_ansatz("UCCSD"),
                4,
                symbols=problem.symbols,
                coordinates=problem.coordinates,
                basis=problem.basis,
                active_electrons=2,
                active_orbitals=2,
                reference_state=reference_state,
            )
            return np.asarray(
                node(np.asarray(params[index] if name == "VQD" else params))
            )

        state = prepare(reference, 1)
        initial = prepare(problem.reference_state, 0)
    elif name == "QSE":
        ground, excited = result["eigenvalues"]
        initial, state = np.asarray(result["states_real"]) + 1j * np.asarray(
            result["states_imag"]
        )
    else:
        ground, excited = result["reference_energy"], result["eigenvalues"][0]

        state = np.asarray(result["states_real"][0]) + 1j * np.asarray(
            result["states_imag"][0]
        )
    report = identify_excitation(problem, state, **SECTOR, energy_Ha=excited)
    levels = report.pop("levels_Ha")
    gap = excited - ground
    strength = None
    if initial is not None and abs(np.vdot(initial, state)) <= 1e-8 and gap > 0:
        strength = oscillator(problem, initial, state, gap)
    return dict(
        method=name,
        seed=seed,
        steps=steps,
        ground_Ha=ground,
        excited_Ha=excited,
        gap_Ha=gap,
        gap_error_mHa=1000 * abs(gap - (levels[1] - levels[0])),
        oscillator_strength=strength,
        state_kind=result.get(
            "state_kind", "variational" if name != "QSE" else "projected"
        ),
        **report,
    )


SECTOR = dict(electrons=2, twice_ms=0)


def oscillator(problem, initial, final, gap):
    dipole = transition_dipole(problem, initial, final)
    return float(2 / 3 * gap * np.vdot(dipole, dipole).real)


def replay(molecule):
    problem = resolve_problem(molecule=molecule, active_electrons=2, active_orbitals=2)
    exact = reference_spectrum(problem, **SECTOR)
    energies = exact["energies_Ha"]
    vectors = exact["eigenvectors"].T
    if len(energies) != 4 or min(np.diff(energies)) <= 1e-8:
        raise ValueError("Expected four distinct sector levels")
    levels = []
    for i, (energy, state) in enumerate(zip(energies, vectors)):
        spin = state_diagnostics(state, 4, mapping=problem.mapping, **SECTOR)[
            "spin_squared"
        ]
        levels.append(
            dict(
                energy_Ha=float(energy),
                spin_squared=spin,
                oscillator_strength=(
                    oscillator(problem, vectors[0], state, energy - energies[0])
                    if i
                    else None
                ),
            )
        )
    rows = []
    for seed in range(3):
        for steps in (60, 30):
            for name in methods:
                rows.append(spectrum_row(problem, name, seed, steps))
    return dict(
        molecule=molecule,
        bond_length_A=float(
            np.linalg.norm(problem.coordinates[1] - problem.coordinates[0])
        ),
        sector=SECTOR,
        basis=problem.basis,
        mapping=problem.mapping,
        active_orbitals=2,
        ansatz="UCCSD",
        optimizer="Adam",
        stepsize=0.15,
        levels=levels,
        rows=rows,
    )


if __name__ == "__main__":
    data = {key: replay(key) for key in ("H2", "LiH")}
    Path(__file__).with_name("spectrum.json").write_text(
        json.dumps(data, allow_nan=False, indent=2) + "\n"
    )
