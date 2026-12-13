"""Fixed-symmetry virtual orbital selections for the LiH stretch."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pennylane as qml
from active_space_stretch import optimize_state
from pyscf import ao2mo, gto, scf, symm
from pyscf.mcscf.casci import CASCI

from common import resolve_problem, spin_summed_1rdm, state_diagnostics
from common.sectors import sector_spectrum

VIRTUALS = ("sigma_low", "sigma_high", "pi_x", "pi_y")


def orbital_frame(bond):
    mol = gto.M(
        atom=[("Li", (0, 0, 0)), ("H", (0, 0, bond))],
        basis="sto-3g",
        unit="angstrom",
        symmetry="C2v",
        verbose=0,
    )
    hf = scf.RHF(mol).run(conv_tol=1e-12)
    if not hf.converged:
        raise RuntimeError(f"RHF did not converge at {bond} Å")
    irreps = symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, hf.mo_coeff)
    np.testing.assert_array_equal(irreps[:2], ["A1", "A1"])
    virtual = np.arange(2, mol.nao)
    sigma = virtual[irreps[virtual] == "A1"]
    sigma = sigma[np.argsort(hf.mo_energy[sigma])]
    px = virtual[irreps[virtual] == "B1"]
    py = virtual[irreps[virtual] == "B2"]
    if (len(sigma), len(px), len(py)) != (2, 1, 1):
        raise ValueError(f"Unexpected virtual orbital symmetries at {bond} Å")
    return hf, dict(zip(VIRTUALS, [*sigma, *px, *py]))


def solve_ci(hf, indices, electrons):
    # Use the full M_s=0 block of the selected orbitals. Symmetry labels
    # identify orbitals but do not restrict the CI wavefunction to an irrep.
    ci = CASCI(hf, len(indices), (electrons // 2, electrons // 2))
    ci.canonicalization = False
    ci.fcisolver.conv_tol = 1e-12
    coeff = ci.sort_mo(indices, base=0)
    ci.kernel(coeff)
    if not ci.converged:
        raise RuntimeError(f"CI did not converge for orbitals {indices}")
    return ci


def axial_dipole(hf, ao_density):
    return float(hf.dip_moment(dm=ao_density, unit="Debye", verbose=0)[2])


def scan_selections(bond):
    hf, virtual = orbital_frame(bond)
    full = solve_ci(hf, list(range(hf.mol.nao)), 4)
    full_d = axial_dipole(hf, full.make_rdm1())
    rows = []
    for count in (1, 2, 3, 4):
        for labels in combinations(VIRTUALS, count):
            indices = [1, *(virtual[label] for label in labels)]
            start = perf_counter()
            ci = solve_ci(hf, indices, 2)
            dipole = axial_dipole(hf, ci.make_rdm1())
            if ci.e_tot < full.e_tot - 1e-9:
                raise RuntimeError("Active-space energy below full FCI")
            rows.append(
                dict(
                    bond_A=bond,
                    selection="+".join(labels),
                    active_mo_indices=",".join(map(str, indices)),
                    num_qubits=2 * len(indices),
                    active_electrons=2,
                    system="LiH",
                    method="CASCI",
                    basis="sto-3g",
                    charge=0,
                    multiplicity=1,
                    fci_Ha=full.e_tot,
                    fci_D=full_d,
                    casci_Ha=ci.e_tot,
                    casci_D=dipole,
                    error_mHa=1000 * abs(ci.e_tot - full.e_tot),
                    error_D=dipole - full_d,
                    compute_runtime_s=perf_counter() - start,
                    cache_hit=False,
                )
            )
    if min(row["casci_Ha"] for row in rows) < rows[-1]["casci_Ha"] - 1e-9:
        raise RuntimeError("Subset energy below the complete frozen-core space")
    return rows


def validate_selection(row):
    hf, virtual = orbital_frame(row.bond_A)
    indices = [1, *(virtual[label] for label in row.selection.split("+"))]
    orbitals = len(indices)
    ci = solve_ci(hf, indices, 2)
    one, constant = ci.get_h1eff()
    eri = ao2mo.restore(1, ci.get_h2eff(), orbitals)
    # (pq|rs) multiplies a†_p a†_r a_s a_q in the spin-summed operator.
    fermion = qml.qchem.fermionic_observable(
        np.array([constant]), one, eri.transpose(0, 2, 3, 1)
    )
    n = 2 * orbitals
    problem = resolve_problem(
        molecule="LiH",
        hamiltonian=qml.jordan_wigner(fermion),
        num_qubits=n,
        symbols=["Li", "H"],
        coordinates=[[0, 0, 0], [0, 0, row.bond_A]],
        active_electrons=2,
        active_orbitals=orbitals,
        reference_state=qml.qchem.hf_state(2, n),
    )
    matrix = problem.hamiltonian.sparse_matrix(wire_order=range(n)).toarray()
    energies, states = sector_spectrum(
        matrix, n, electrons=2, twice_ms=0, mapping=problem.mapping
    )

    def dipole(state):
        gamma = spin_summed_1rdm(problem, state)
        active = hf.mo_coeff[:, indices]
        core = hf.mo_coeff[:, :1]
        density = 2 * core @ core.T + active @ gamma.T.real @ active.T
        return axial_dipole(hf, density)

    np.testing.assert_allclose(energies[0], row.casci_Ha, rtol=0, atol=1e-8)
    np.testing.assert_allclose(dipole(states[:, 0]), row.casci_D, rtol=0, atol=1e-6)
    fit, state, runtime = optimize_state(problem)
    diag = state_diagnostics(state, n, mapping=problem.mapping, electrons=2, twice_ms=0)
    np.testing.assert_allclose(diag["sector_weight"], 1, atol=1e-9, rtol=0)
    measured = dipole(state)
    return dict(
        system="LiH",
        method="VQE",
        ansatz="UCCSD",
        optimizer="BFGS",
        shots="analytic",
        noise_model="none",
        mapping=problem.mapping,
        basis=problem.basis,
        bond_A=row.bond_A,
        selection=row.selection,
        active_mo_indices=row.active_mo_indices,
        num_qubits=n,
        active_electrons=2,
        charge=0,
        multiplicity=1,
        hamiltonian_terms=len(problem.hamiltonian.terms()[0]),
        fci_Ha=row.fci_Ha,
        fci_D=row.fci_D,
        casci_Ha=row.casci_Ha,
        casci_D=row.casci_D,
        vqe_Ha=fit.fun,
        vqe_D=measured,
        solver_mHa=1000 * abs(fit.fun - energies[0]),
        total_mHa=1000 * abs(fit.fun - row.fci_Ha),
        solver_D=measured - row.casci_D,
        total_D=measured - row.fci_D,
        converged=bool(fit.success),
        steps=fit.nit,
        evaluations=fit.nfev,
        termination=str(fit.message),
        sector_weight=diag["sector_weight"],
        spin_squared=diag["spin_squared"],
        compute_runtime_s=runtime,
        cache_hit=False,
    )
