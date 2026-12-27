"""Paired finite-shot measurements on the four-qubit LiH stretch."""

from time import perf_counter

import numpy as np
import pandas as pd
from active_space_stretch import BONDS, ci_reference, optimize_state
from pyscf import gto, scf

from common import estimate_dipole, lih_dipole, reference_spectrum, resolve_problem
from common.dipole import _dipole_terms, _position_integrals, _sample_dipole
from common.units import convert_coordinates

BUDGETS = (1_000, 10_000, 100_000)
METHODS = ("uniform", "coefficient_weighted", "variance_aware")
SEEDS = range(30)


def measure_bond(bond):
    """Rebuild one preparation and reuse the same integrals for all 270 trials."""
    xyz = [[0.0, 0.0, 0.0], [0.0, 0.0, bond]]
    problem = resolve_problem(
        molecule="LiH",
        symbols=["Li", "H"],
        coordinates=xyz,
        active_electrons=2,
        active_orbitals=2,
    )
    mol = gto.M(
        atom=list(zip(problem.symbols, xyz)), unit="angstrom", basis="sto-3g", verbose=0
    )
    hf = scf.RHF(mol).run(conv_tol=1e-12)
    if not hf.converged:
        raise RuntimeError(f"RHF failed at {bond} Å")
    _, fci = ci_reference(hf, mol.nao, mol.nelectron)
    cas_energy, casci = ci_reference(hf, 2, 2)
    exact = reference_spectrum(problem, electrons=2, twice_ms=0)
    np.testing.assert_allclose(exact["energies_Ha"][0], cas_energy, atol=1e-6, rtol=0)
    exact_d = lih_dipole(problem, exact["eigenvectors"][:, 0])["total"]
    np.testing.assert_allclose(exact_d, casci, atol=1e-5, rtol=0)

    fit, state, fit_seconds = optimize_state(problem)
    if not fit.success:
        raise RuntimeError(f"UCCSD failed at {bond} Å: {fit.message}")
    dipole = lih_dipole(problem, state)
    prepared = dipole["total"]
    coords = convert_coordinates(xyz, from_unit="angstrom", to_unit="bohr")
    _, positions, _, _ = _position_integrals(problem, coords)
    offset, terms = _dipole_terms(problem, positions, np.zeros(3))
    constant = offset[2] + dipole["frozen_core"] + dipole["nuclear"]
    # Check the batched calculation against the public single-run API.
    check = estimate_dipole(
        problem, state, shots=BUDGETS[0], seed=0, allocation="variance_aware"
    )
    for shots in BUDGETS:
        for method in METHODS:
            for seed in SEEDS:
                start = perf_counter()
                sample, cov, radius, counts = _sample_dipole(
                    state, problem.num_qubits, terms, shots, seed, method, None
                )
                runtime = perf_counter() - start
                estimate = float(constant + sample[2])
                if (shots, method, seed) == (BUDGETS[0], "variance_aware", 0):
                    np.testing.assert_allclose(
                        estimate, check["total"][2], atol=1e-10, rtol=0
                    )
                    assert counts == check["measurements"]
                pilot = sum(c["pilot_shots"] for c in counts)
                fresh = sum(c["shots"] for c in counts)
                assert pilot + fresh == shots
                yield dict(
                    benchmark_id="lih_finite_shot_dipole",
                    system="LiH",
                    method="VQE",
                    bond_A=bond,
                    basis=problem.basis,
                    mapping=problem.mapping,
                    charge=0,
                    multiplicity=1,
                    active_electrons=2,
                    active_orbitals=2,
                    num_qubits=problem.num_qubits,
                    hamiltonian_terms=len(problem.hamiltonian.terms()[0]),
                    ansatz="UCCSD",
                    optimizer="BFGS",
                    steps=fit.nit,
                    noise_model="none",
                    fit_runtime_s=fit_seconds,
                    runtime_s=runtime,
                    allocation=method,
                    seed=seed,
                    shots=shots,
                    pilot_shots=pilot,
                    estimation_shots=fresh,
                    pauli_words=len(counts),
                    fci_D=fci,
                    casci_D=casci,
                    exact_active_D=exact_d,
                    prepared_D=prepared,
                    estimate_D=estimate,
                    standard_error_D=float(np.sqrt(cov[2, 2])),
                    lower_D=float(estimate - radius[2]),
                    upper_D=float(estimate + radius[2]),
                    covered=bool(
                        estimate - radius[2] <= prepared <= estimate + radius[2]
                    ),
                    sampling_D=estimate - prepared,
                    preparation_D=prepared - exact_d,
                    reference_delta_D=exact_d - casci,
                    active_space_D=casci - fci,
                    total_D=estimate - fci,
                )


def study():
    rows = pd.DataFrame(row for bond in BONDS for row in measure_bond(bond))
    keys = ["bond_A", "shots", "allocation"]
    assert len(rows) == 1350 and not rows.duplicated(keys + ["seed"]).any()
    np.testing.assert_allclose(
        rows.sampling_D
        + rows.preparation_D
        + rows.reference_delta_D
        + rows.active_space_D,
        rows.total_D,
        atol=1e-12,
        rtol=0,
    )
    summary = (
        rows.groupby(keys, sort=False)
        .agg(
            n_runs=("seed", "size"),
            bias_D=("sampling_D", "mean"),
            rmse_D=("sampling_D", lambda v: np.sqrt(np.mean(v**2))),
            coverage=("covered", "mean"),
            mean_width_D=(
                "upper_D",
                lambda v: (v - rows.loc[v.index, "lower_D"]).mean(),
            ),
            total_rmse_D=("total_D", lambda v: np.sqrt(np.mean(v**2))),
            pilot_shots=("pilot_shots", "first"),
            estimation_shots=("estimation_shots", "first"),
            mean_runtime_s=("runtime_s", "mean"),
        )
        .reset_index()
    )
    assert len(summary) == 45 and (summary.n_runs == 30).all()
    return rows, summary
