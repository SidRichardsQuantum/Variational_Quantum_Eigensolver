"""Energy and signed dipole of LiH on a fixed STO-3G bond-stretch grid."""

from time import perf_counter

import numpy as np
import pennylane as qml
from pyscf import gto, mcscf, scf
from scipy.optimize import minimize

from common import lih_dipole, reference_spectrum, resolve_problem, state_diagnostics
from vqe.ansatz import uccsd_ansatz

BONDS = (1.2, 1.6, 2.0, 2.4, 3.0)
ACTIVE_ORBITALS = (2, 3, 4)
TARGET_MHA = 1.6


def ci_reference(hf, orbitals, electrons):
    """CASCI on canonical RHF orbitals, including nuclear and core terms."""
    ci = mcscf.CASCI(hf, orbitals, (electrons // 2, electrons // 2))
    ci.fcisolver.conv_tol = 1e-12
    energy = ci.kernel()[0]
    if not ci.converged:
        raise RuntimeError("PySCF CI reference failed to converge")
    # make_rdm1 includes the frozen core in the AO density. H lies on +z.
    dipole = hf.dip_moment(dm=ci.make_rdm1(), unit="Debye", verbose=0)[2]
    return float(energy), float(dipole)


def optimize_state(problem):
    wires = range(problem.num_qubits)
    device = qml.device("default.qubit", wires=wires)
    singles, doubles = qml.qchem.excitations(2, len(wires))
    observable = qml.Hermitian(
        problem.hamiltonian.sparse_matrix(wire_order=wires).toarray(), wires=wires
    )

    def circuit(angles):
        uccsd_ansatz(
            angles,
            wires,
            symbols=problem.symbols,
            coordinates=problem.coordinates,
            basis=problem.basis,
            active_electrons=2,
            active_orbitals=problem.active_orbitals,
        )

    @qml.qnode(device, diff_method="adjoint")
    def energy(angles):
        circuit(angles)
        return qml.expval(observable)

    @qml.qnode(device)
    def prepare(angles):
        circuit(angles)
        return qml.state()

    gradient = qml.grad(energy)

    def objective(angles):
        angles = qml.numpy.array(angles, requires_grad=True)
        return float(energy(angles)), np.asarray(gradient(angles))

    start = perf_counter()
    fit = minimize(
        objective,
        np.zeros(len(singles) + len(doubles)),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-7, "maxiter": 100},
    )
    runtime = perf_counter() - start
    state = np.asarray(prepare(fit.x))
    np.testing.assert_allclose(
        np.vdot(state, observable.matrix() @ state), fit.fun, atol=1e-9, rtol=0
    )
    return fit, state, runtime


def scan_geometry(bond):
    xyz = [[0.0, 0.0, 0.0], [0.0, 0.0, bond]]
    mol = gto.M(
        atom=list(zip(["Li", "H"], xyz)), unit="angstrom", basis="sto-3g", verbose=0
    )
    hf = scf.RHF(mol).run(conv_tol=1e-12)
    if not hf.converged:
        raise RuntimeError(f"PySCF RHF failed at {bond} Å")
    full_energy, full_dipole = ci_reference(hf, mol.nao, mol.nelectron)
    records = []
    for orbitals in ACTIVE_ORBITALS:
        problem = resolve_problem(
            molecule="LiH",
            symbols=["Li", "H"],
            coordinates=xyz,
            active_electrons=2,
            active_orbitals=orbitals,
        )
        cas_energy, cas_dipole = ci_reference(hf, orbitals, 2)
        spectrum = reference_spectrum(problem, electrons=2, twice_ms=0)
        exact = spectrum["energies_Ha"][0]
        exact_d = lih_dipole(problem, spectrum["eigenvectors"][:, 0])["total"]
        np.testing.assert_allclose(exact, cas_energy, rtol=0, atol=1e-6)
        np.testing.assert_allclose(exact_d, cas_dipole, rtol=0, atol=1e-5)

        fit, state, runtime = optimize_state(problem)
        diag = state_diagnostics(
            state, problem.num_qubits, mapping=problem.mapping, electrons=2, twice_ms=0
        )
        np.testing.assert_allclose(diag["sector_weight"], 1, atol=1e-9, rtol=0)
        if fit.fun < cas_energy - 1e-6 or cas_energy < full_energy - 1e-9:
            raise RuntimeError("Variational energy ordering failed")
        dipole = lih_dipole(problem, state)
        records.append(
            dict(
                system="LiH",
                method="VQE",
                basis=problem.basis,
                mapping=problem.mapping,
                charge=0,
                multiplicity=1,
                bond_A=bond,
                active_electrons=2,
                active_orbitals=orbitals,
                active_mo_indices=",".join(map(str, range(1, 1 + orbitals))),
                num_qubits=problem.num_qubits,
                hamiltonian_terms=len(problem.hamiltonian.terms()[0]),
                ansatz="UCCSD",
                optimizer="BFGS",
                shots="analytic",
                noise_model="none",
                steps=fit.nit,
                evaluations=fit.nfev,
                converged=bool(fit.success),
                termination=str(fit.message),
                cache_hit=False,
                compute_runtime_s=runtime,
                spin_squared=diag["spin_squared"],
                sector_weight=diag["sector_weight"],
                fci_Ha=full_energy,
                casci_Ha=cas_energy,
                qubit_exact_Ha=exact,
                vqe_Ha=fit.fun,
                solver_mHa=1000 * abs(fit.fun - exact),
                truncation_mHa=1000 * abs(cas_energy - full_energy),
                total_mHa=1000 * abs(fit.fun - full_energy),
                fci_D=full_dipole,
                casci_D=cas_dipole,
                vqe_D=dipole["total"],
                vqe_active_D=dipole["active_electronic"],
                vqe_core_D=dipole["frozen_core"],
                nuclear_D=dipole["nuclear"],
                solver_D=dipole["total"] - cas_dipole,
                truncation_D=cas_dipole - full_dipole,
                total_D=dipole["total"] - full_dipole,
            )
        )
    return records
