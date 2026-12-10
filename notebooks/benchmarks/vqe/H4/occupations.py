"""Singlet pair-excitation VQE and full-CI occupations for the H4 rectangle."""

from time import perf_counter

import numpy as np
import pennylane as qml
from pyscf import fci, gto, scf
from scipy.optimize import minimize

from common import (
    generate_geometry,
    reference_spectrum,
    resolve_problem,
    spin_summed_1rdm,
    state_diagnostics,
)


def occupations(problem, state):
    values = np.linalg.eigvalsh(spin_summed_1rdm(problem, state))[::-1]
    np.testing.assert_allclose(values.sum(), 4, rtol=0, atol=1e-8)
    return values


def compare(ratio):
    symbols, xyz = generate_geometry("H4_RECTANGLE", ratio)
    problem = resolve_problem(molecule="H4_RECTANGLE", symbols=symbols, coordinates=xyz)
    mol = gto.M(
        atom=list(zip(symbols, xyz)), unit="angstrom", basis="sto-3g", verbose=0
    )
    hf = scf.RHF(mol).run()
    solver = fci.FCI(hf, singlet=True)
    exact, ci = solver.kernel()
    if not hf.converged or not solver.converged:
        raise RuntimeError(f"Reference calculation failed at aspect ratio {ratio}")
    exact_occ = np.linalg.eigvalsh(solver.make_rdm1(ci, 4, (2, 2)))[::-1]

    spectrum = reference_spectrum(problem, electrons=4, twice_ms=0)
    np.testing.assert_allclose(spectrum["energies_Ha"][0], exact, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        occupations(problem, spectrum["eigenvectors"][:, 0]),
        exact_occ,
        rtol=0,
        atol=1e-6,
    )

    # All four occupied-to-virtual pair transfers preserve double occupancy
    # and hence total spin zero. Each gate has an independent rotation angle.
    device = qml.device("default.qubit", wires=8)

    def circuit(angles):
        qml.BasisState(np.array([1, 1, 1, 1, 0, 0, 0, 0]), wires=range(8))
        for k, (i, a) in enumerate(((0, 4), (0, 6), (2, 4), (2, 6))):
            qml.DoubleExcitation(angles[k], wires=[i, i + 1, a, a + 1])

    @qml.qnode(device, diff_method="adjoint")
    def energy(angles):
        circuit(angles)
        return qml.expval(problem.hamiltonian)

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
        np.zeros(4),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-7, "maxiter": 100},
    )
    runtime = perf_counter() - start
    state = np.asarray(prepare(fit.x))
    diag = state_diagnostics(state, 8, mapping=problem.mapping, electrons=4, twice_ms=0)
    np.testing.assert_allclose(
        [diag["sector_weight"], diag["spin_squared"]], [1, 0], atol=1e-9
    )
    vqe_occ = occupations(problem, state)
    if fit.fun < exact - 1e-7:
        raise RuntimeError("VQE fell below the independent singlet FCI reference")
    return dict(
        ratio=ratio,
        system="H4_RECTANGLE",
        method="VQE",
        ansatz="occupied-to-virtual pair doubles",
        optimizer="BFGS",
        num_qubits=problem.num_qubits,
        basis=problem.basis,
        mapping=problem.mapping,
        active_electrons=4,
        active_orbitals=4,
        charge=0,
        multiplicity=1,
        shots="analytic",
        noise_model="none",
        cache_hit=False,
        fci_Ha=exact,
        vqe_Ha=fit.fun,
        abs_error_mHa=1000 * abs(fit.fun - exact),
        max_occupation_error=max(abs(vqe_occ - exact_occ)),
        fci_occ=exact_occ,
        vqe_occ=vqe_occ,
        converged=bool(fit.success),
        steps=fit.nit,
        termination=str(fit.message),
        evaluations=fit.nfev,
        compute_runtime_s=runtime,
        hamiltonian_terms=len(problem.hamiltonian.terms()[0]),
    )
