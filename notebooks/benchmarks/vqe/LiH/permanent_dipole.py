"""Compare exact and saved VQE LiH dipoles with PySCF CASCI at two distances."""

import json

import numpy as np
from pyscf import gto, mcscf, scf

from common import lih_dipole, reference_spectrum, resolve_problem
from vqe import run_vqe
from vqe.io_utils import load_run_record, make_filename_prefix, run_signature


def benchmark(length):
    geometry = [[0.0, 0.0, 0.0], [0.0, 0.0, length]]
    inputs = dict(
        molecule="LiH",
        symbols=["Li", "H"],
        coordinates=geometry,
        basis="sto-3g",
        active_electrons=2,
        active_orbitals=2,
    )
    problem = resolve_problem(**inputs)
    reference = reference_spectrum(problem, electrons=2, twice_ms=0)
    exact = lih_dipole(problem, reference["eigenvectors"][:, 0])

    mol = gto.M(
        atom=list(zip(inputs["symbols"], geometry)),
        basis="sto-3g",
        unit="angstrom",
        verbose=0,
    )
    hf = scf.RHF(mol).run()
    cas = mcscf.CASCI(hf, 2, (1, 1))
    energy = cas.kernel()[0]
    if not hf.converged or not cas.converged:
        raise RuntimeError("LiH reference calculation did not converge")
    # AO density includes the doubly occupied frozen core. PySCF adds the nuclei.
    independent = float(hf.dip_moment(dm=cas.make_rdm1(), unit="Debye", verbose=0)[2])
    np.testing.assert_allclose(energy, reference["energies_Ha"][0], atol=1e-6, rtol=0)
    np.testing.assert_allclose(exact["total"], independent, atol=1e-5, rtol=0)
    run = run_vqe(**inputs, ansatz_name="UCCSD", steps=25, seed=0, plot=False)
    cfg = run["config"]
    prefix = make_filename_prefix(
        cfg, noisy=False, seed=0, hash_str=run_signature(cfg), algo="vqe"
    )
    record = load_run_record(prefix)
    if record is None:
        raise RuntimeError(f"Missing saved LiH run {prefix}")
    run = record["result"]
    state = np.asarray(run["final_state_real"]) + 1j * np.asarray(
        run["final_state_imag"]
    )
    measured = lih_dipole(problem, state)
    return dict(
        exact=exact,
        reference_D=independent,
        vqe=measured,
        vqe_error_D=measured["total"] - independent,
        energy_error_mHa=1000 * (run["energy"] - energy),
    )


if __name__ == "__main__":
    for distance in (1.6, 2.4):
        print(json.dumps(benchmark(distance)), flush=True)
