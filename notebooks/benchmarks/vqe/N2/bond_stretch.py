"""Run the STO-3G N2 CAS(6,6) stretch; compare independent, forward and reverse UCCD scans."""

import argparse
import json
from math import isclose

import numpy as np
from pyscf import gto, mcscf, scf, symm
from scipy.sparse.linalg import eigsh

from common import generate_geometry, resolve_problem
from vqe import run_vqe_geometry_scan


def reference(length):
    symbols, xyz = generate_geometry("N2_BOND", length)
    mol = gto.M(
        atom=list(zip(symbols, xyz)),
        basis="sto-3g",
        unit="angstrom",
        symmetry="D2h",
        verbose=0,
    )
    hf = scf.RHF(mol).run()
    labels = list(symm.label_orb_symm(mol, mol.irrep_name, mol.symm_orb, hf.mo_coeff))
    # Four frozen core/2s orbitals, six valence sigma/pi bonding/antibonding orbitals.
    if not hf.converged or sorted(labels[4:]) != sorted(
        ["Ag", "B1u", "B2u", "B3u", "B2g", "B3g"]
    ):
        raise RuntimeError(
            f"Unexpected RHF solution or active orbital symmetries: {labels}"
        )
    cas = mcscf.CASCI(hf, 6, (3, 3))
    cas.fcisolver.spin = 0
    exact = cas.kernel()[0]
    if not cas.converged:
        raise RuntimeError("CASCI reference did not converge")
    problem = resolve_problem(
        molecule="N2",
        symbols=symbols,
        coordinates=xyz,
        active_electrons=6,
        active_orbitals=6,
    )
    # Half of the six active electrons have each spin. Check the qubit
    # Hamiltonian against CASCI before attributing differences to the ansatz.
    determinants = [
        i
        for i in range(1 << 12)
        if (i & 0xAAA).bit_count() == (i & 0x555).bit_count() == 3
    ]
    matrix = problem.hamiltonian.sparse_matrix(wire_order=range(12)).tocsr()
    block = matrix[determinants, :][:, determinants]
    qubit_exact = eigsh(
        block.real,
        k=1,
        which="SA",
        return_eigenvectors=False,
        v0=np.random.default_rng(0).normal(size=len(determinants)),
    )[0]
    if not isclose(qubit_exact, exact, rel_tol=0, abs_tol=1e-6):
        raise RuntimeError(f"Qubit reference {qubit_exact} differs from CASCI {exact}")
    return dict(
        bond_angstrom=length,
        active_orbital_symmetries=labels[4:],
        rhf_Ha=hf.e_tot,
        casci_Ha=exact,
        qubit_sector_Ha=qubit_exact,
    )


def benchmark(steps, seeds, energy_tol, target_mha):
    if not np.isfinite(target_mha) or target_mha < 0:
        raise ValueError("target_mha must be finite and non-negative")
    lengths = (1.09768, 1.4, 1.8)
    references = {length: reference(length) for length in lengths}
    for direction in ("independent", "forward", "reverse"):
        rows = run_vqe_geometry_scan(
            molecule="N2_BOND",
            param_name="bond",
            param_values=lengths,
            active_electrons=6,
            active_orbitals=6,
            ansatz_name="UCCD",
            steps=steps,
            stepsize=0.03,
            seeds=seeds,
            continuation=direction,
            energy_tol=energy_tol,
            return_details=True,
            show=False,
        )
        for row in rows:
            ref = references[row["value"]]
            if row["predecessor"] is None and not isclose(
                row["energies"][0], ref["rhf_Ha"], rel_tol=0, abs_tol=1e-6
            ):
                raise RuntimeError(
                    "Initial determinant differs from the CASCI reference"
                )
            errors = [1000 * abs(e - ref["qubit_sector_Ha"]) for e in row["energies"]]
            yield dict(
                target_mHa=target_mha,
                first_update_at_target=next(
                    (i for i, error in enumerate(errors) if error <= target_mha), None
                ),
                **ref,
                **row,
                absolute_error_mHa=errors[-1],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--energy-tol", type=float, default=None)
    parser.add_argument("--target-mha", type=float, default=25.0)
    args = parser.parse_args()
    for result in benchmark(args.steps, args.seeds, args.energy_tol, args.target_mha):
        print(json.dumps(result), flush=True)
