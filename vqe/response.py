"""Serialization of response directions in computational wire order."""

import numpy as np


def response_states(columns, kind):
    """Normalize each direction independently, preserving root order and phase."""
    norms = np.linalg.norm(columns, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms < 1e-12):
        raise ValueError("Cannot normalize a null or nonfinite response direction")
    states = (columns / norms).T
    return dict(
        state_kind=kind,
        states_real=states.real.tolist(),
        states_imag=states.imag.tolist(),
    )
