"""Optional numerical checks for accepted VarQITE updates."""

import numpy as np


def step_diagnostics(metric, rhs, velocity, dtau, reg, solver):
    """Measure the raw metric and both linear systems before advancing."""
    metric = np.asarray(metric, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    residual = metric @ velocity - np.asarray(rhs, dtype=float)
    singular = np.linalg.svd(metric, compute_uv=False)
    size = len(singular)
    rank = (
        int(np.count_nonzero(singular > size * np.finfo(float).eps * singular[0]))
        if size
        else 0
    )
    condition = float(singular[0] / singular[-1]) if size and rank == size else None
    row = {
        "solver": solver,
        "metric_dimension": size,
        "effective_rank": rank,
        "condition_number": condition,
        "update_norm": float(np.linalg.norm(dtau * velocity)),
        "residual_norm": float(np.linalg.norm(residual + reg * velocity)),
        "unregularized_residual_norm": float(np.linalg.norm(residual)),
    }
    if any(
        value is not None and not np.isfinite(value)
        for key, value in row.items()
        if key != "solver"
    ):
        raise FloatingPointError("Non-finite VarQITE diagnostic")
    return row


def summarize(rows, energies, termination, eigen_residual):
    """Separate eigenstate accuracy from small energy changes and solver failure."""
    for row, before, after in zip(rows, energies, energies[1:]):
        row["energy_change"] = after - before
    increases = sum(row["energy_change"] > 1e-10 for row in rows)
    if termination["reason"] == "numerical_failure":
        status = "numerical_failure"
    elif eigen_residual is not None and eigen_residual <= 1e-6:
        status = "eigenstate"
    elif termination["reason"] == "tolerance_satisfied":
        status = "stalled"
    elif increases:
        status = "energy_increase"
    else:
        status = "budget_exhausted"
    return {
        "status": status,
        "eigenstate_residual": eigen_residual,
        "energy_increases": increases,
        "history": rows,
    }
