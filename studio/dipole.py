"""Derive the signed dipole from a compatible saved LiH VQE artifact."""

import numpy as np
import pennylane as qml

from common import lih_dipole, resolve_problem


def saved_lih_dipole(row):
    cfg = row.get("resolved_config", {})
    result = row.get("result", {})
    if not (
        row.get("method") == "vqe"
        and row.get("status") == "completed"
        and cfg.get("symbols") in (["Li", "H"], ["H", "Li"])
        and cfg.get("charge") == 0
        and cfg.get("multiplicity") == 1
        and not cfg.get("noise")
        and result.get("final_state_real") is not None
        and result.get("final_state_imag") is not None
    ):
        return None
    real = np.asarray(result["final_state_real"], dtype=float)
    imag = np.asarray(result["final_state_imag"], dtype=float)
    if real.shape != imag.shape or real.ndim != 1:
        raise ValueError("Incomplete saved LiH statevector")
    terms = cfg["hamiltonian"]["pauli_terms"]
    hamiltonian = qml.pauli.PauliSentence(
        {
            qml.pauli.PauliWord(dict(term["ops"])): complex(
                term["coeff_real"], term["coeff_imag"]
            )
            for term in terms
        }
    ).operation()
    problem = resolve_problem(
        hamiltonian=hamiltonian,
        coordinates=cfg["geometry"],
        **{
            k: cfg[k]
            for k in (
                "num_qubits",
                "symbols",
                "basis",
                "unit",
                "charge",
                "multiplicity",
                "mapping",
                "active_electrons",
                "active_orbitals",
            )
        },
    )
    return lih_dipole(problem, real + 1j * imag)
