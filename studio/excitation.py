"""Analyze a saved four-qubit H₂ preparation at the artifact's precision."""

import numpy as np
import pennylane as qml

from vqe.qse import compare_h2_excitation


def available(row):
    cfg = row.get("resolved_config", {})
    result = row.get("result", {})
    hamiltonian = cfg.get("hamiltonian")
    return (
        row.get("status") == "completed"
        and row.get("method") == "vqe"
        and cfg.get("symbols") == ["H", "H"]
        and cfg.get("charge") == 0
        and cfg.get("num_qubits") == 4
        and not cfg.get("noise")
        and isinstance(hamiltonian, dict)
        and bool(hamiltonian.get("pauli_terms"))
        and result.get("final_state_real") is not None
        and result.get("final_state_imag") is not None
    )


def analyze(row, digest):
    if row.get("artifact_digest") != digest or not available(row):
        raise ValueError("The saved H₂ preparation is unavailable or has changed")
    cfg, result = row["resolved_config"], row["result"]
    real, imag = (
        np.asarray(result[key], dtype=float)
        for key in ("final_state_real", "final_state_imag")
    )
    if real.shape != (16,) or imag.shape != (16,):
        raise ValueError("Incomplete four-qubit source state")
    terms = cfg["hamiltonian"]["pauli_terms"]
    hamiltonian = qml.pauli.PauliSentence(
        {
            qml.pauli.PauliWord(dict(term["ops"])): complex(
                term["coeff_real"], term["coeff_imag"]
            )
            for term in terms
        }
    ).operation()
    comparison = compare_h2_excitation(
        hamiltonian,
        real + 1j * imag,
        mapping=cfg["mapping"],
        include_single_exchanges=True,
    )
    return {
        **comparison,
        "source_id": row["id"],
        "source_digest": digest,
        "steps": result.get("steps"),
        "seed": cfg["seed"],
        "mapping": cfg["mapping"],
    }
