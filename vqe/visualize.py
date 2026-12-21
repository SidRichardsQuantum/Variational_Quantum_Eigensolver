"""
vqe.visualize
-------------
Plotting utilities for VQE, SSVQE, and VQD.

Notes on multi-state plotting
-----------------------------
For SSVQE/VQD, trajectories are often indexed by *reference state* (SSVQE) or
*deflation step* (VQD). These curves can cross, and “state swapping” can occur
in terms of which curve ends at the lowest final energy.

Therefore:
- This module does NOT attempt to reorder trajectories automatically.
- If you want consistent “E0/E1/…” semantics in plots, pass an explicit
  `state_labels=` (or `order=`) based on your own policy (e.g. final-energy sort).
"""

from __future__ import annotations

from typing import Optional, Sequence

from common.noise import format_noise_summary, format_noise_tag
from common.plotting import build_filename, format_molecule_title, save_plot


def _safe_title(*parts):
    return " — ".join([str(p) for p in parts if p is not None])


def _pyplot():
    import matplotlib.pyplot as plt

    return plt


def _plot_response(exact_evals, result, method, molecule_label, show, save, title):
    """Keep degenerate exact levels visible and label coincident estimates separately."""
    import numpy as np

    plt = _pyplot()
    exact = np.sort(np.asarray(exact_evals, dtype=float).ravel())
    estimates = np.asarray(result["eigenvalues"], dtype=float).ravel()
    nearest = [int(np.argmin(abs(exact - e))) for e in estimates]
    levels = exact[: max(10, max(nearest, default=0) + 6)]
    ref = (
        result.get("diagnostics", {}).get("reference")
        or result.get("config", {}).get("vqe_reference")
        or {}
    )
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    indices = np.arange(len(levels))
    ax.hlines(levels, indices - 0.33, indices + 0.33, lw=3, label="Exact", zorder=3)
    ax.axhline(
        result["reference_energy"], color="#757575", ls="--", label="VQE reference"
    )
    # Give repeated estimates their own horizontal offsets within each level.
    for j, i in enumerate(sorted(set(nearest))):
        group = estimates[np.array(nearest) == i]
        for k, e in enumerate(group):
            x = i + 0.6 * ((k + 0.5) / len(group) - 0.5)
            ax.plot(
                x,
                e,
                "x",
                ms=9,
                mew=2,
                color="#b13825",
                zorder=4,
                label=method if j == k == 0 else None,
            )
            ax.plot([x, x], [levels[i], e], color="#b13825", lw=1)
            ax.annotate(
                f"{abs(e-levels[i]):.1e}",
                (x, e),
                xytext=(0, 9 + 12 * k if e >= levels[i] - 1e-10 else -17 - 12 * k),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.set(
        xticks=indices,
        xlabel="Nearest exact level index  ·  labels show absolute error (Ha)",
        ylabel="Energy (Ha)",
        title=title or f"{format_molecule_title(molecule_label)} spectrum · {method}",
    )
    ax.margins(y=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.grid(axis="y", alpha=0.2)
    if save:
        filename = build_filename(
            topic=method.lower().replace("-", "_") + "_spectrum",
            ansatz=ref.get("ansatz"),
            optimizer=ref.get("optimizer"),
            seed=ref.get("seed"),
            multi_seed=False,
        )
        save_plot(filename, kind="vqe", molecule=molecule_label, show=show)
    elif show:
        plt.show()
    else:
        plt.close(fig)


def plot_error_points(ax, labels, means, deviations):
    """Log-scale mean absolute errors with one seed standard deviation."""
    import numpy as np

    means = np.asarray(means, dtype=float)
    deviations = np.asarray(deviations, dtype=float)
    lower = means - deviations
    positive = np.concatenate([means, lower, means + deviations])
    positive = positive[positive > 0]
    floor = positive.min() / 4 if positive.size else 1e-12
    x = np.arange(len(labels))
    ax.set_yscale("log")
    # Equal errors (including a single zero) need a finite log-scale range.
    bottom = np.maximum(lower, floor).min()
    top = np.maximum(means + deviations, floor).max()
    if top <= 1.01 * bottom:
        ax.set_ylim(bottom / 2, top * 2)
    ax.set_xticks(x, labels)
    centers = np.maximum(means, floor)
    # A (2, N) array avoids scalar coercion of one-point rows on NumPy 1.x.
    errors = np.stack(
        (
            centers - np.maximum(lower, floor),
            np.maximum(means + deviations, floor) - centers,
        )
    )
    ax.errorbar(
        x,
        centers,
        yerr=errors,
        fmt="none",
        capsize=4,
        color="#943b54",
    )
    mask = means > 0
    ax.scatter(x[mask], means[mask], color="#943b54", label="Mean ± 1 SD", zorder=3)
    for condition, marker, label in [
        (~mask, "x", "Zero mean"),
        (mask & (lower <= 0), "v", "Interval reaches zero"),
    ]:
        if condition.any():
            ax.scatter(
                x[condition],
                np.full(condition.sum(), floor),
                marker=marker,
                color="#142c45",
                label=label + " (axis floor)",
                zorder=4,
            )
    ax.set(ylabel="Absolute error (Ha)", title="Error relative to exact ground energy")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)


def plot_energy_traces(ax, traces, exact=None):
    """Stagger markers to distinguish coincident optimization histories."""
    for i, (label, values) in enumerate(traces.items()):
        ax.plot(
            values,
            label=label,
            ls=("-", "--", "-.", ":")[i % 4],
            marker=("o", "s", "^", "D")[i % 4],
            ms=4,
            markevery=(2 * i, 2 * len(traces)),
        )
    if exact is not None:
        ax.axhline(
            exact,
            color="#242424",
            ls=(0, (5, 3)),
            lw=1.3,
            label=f"Exact ground ({exact:.6f} Ha)",
            zorder=1,
        )


def plot_lr_vqe_spectrum(
    exact_evals,
    lr_result: dict,
    *,
    molecule_label: str,
    show: bool = True,
    save: bool = False,
    title: str | None = None,
):
    _plot_response(exact_evals, lr_result, "LR-VQE", molecule_label, show, save, title)


def plot_eom_vqe_spectrum(
    exact_evals,
    eom_result: dict,
    *,
    molecule_label: str,
    show: bool = True,
    save: bool = False,
    title: str | None = None,
):
    _plot_response(
        exact_evals, eom_result, "EOM-VQE", molecule_label, show, save, title
    )


def plot_eom_qse_spectrum(
    exact_evals,
    eom_qse_result: dict,
    *,
    molecule_label: str,
    show: bool = True,
    save: bool = False,
    title: str | None = None,
):
    _plot_response(
        exact_evals, eom_qse_result, "EOM-QSE", molecule_label, show, save, title
    )


def plot_convergence(
    energies_noiseless,
    molecule: str,
    energies_noisy=None,
    optimizer: str = "Adam",
    ansatz: str = "UCCSD",
    dep_prob: float = 0.0,
    amp_prob: float = 0.0,
    phase_prob: float = 0.0,
    bit_flip_prob: float = 0.0,
    phase_flip_prob: float = 0.0,
    seed: int | None = None,
    show: bool = True,
):
    """Plot VQE energy convergence, optionally comparing noisy and noiseless traces."""
    plt = _pyplot()
    molecule_title = format_molecule_title(molecule)
    plt.figure(figsize=(8, 5))
    steps = range(len(energies_noiseless))
    plt.plot(steps, energies_noiseless, label="Noiseless", lw=2)

    noisy = energies_noisy is not None
    noise = {
        "p_dep": float(dep_prob),
        "p_amp": float(amp_prob),
        "p_phase_damp": float(phase_prob),
        "p_bit_flip": float(bit_flip_prob),
        "p_phase_flip": float(phase_flip_prob),
    }
    if noisy:
        plt.plot(
            range(len(energies_noisy)),
            energies_noisy,
            label="Noisy",
            lw=2,
            linestyle="--",
        )

    if noisy:
        noise_summary = format_noise_summary(noise)
        title = _safe_title(
            f"{molecule_title}",
            f"VQE Convergence ({optimizer}, {ansatz})",
            (f"noise({noise_summary})" if noise_summary else None),
        )
    else:
        title = _safe_title(
            f"{molecule_title}", f"VQE Convergence ({optimizer}, {ansatz})"
        )

    plt.title(title)
    plt.xlabel("Iteration")
    plt.ylabel("Energy (Ha)")
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.tight_layout()

    fname = build_filename(
        topic="convergence",
        ansatz=ansatz,
        optimizer=optimizer,
        seed=seed,
        dep=dep_prob if noisy else None,
        amp=amp_prob if noisy else None,
        noise_scan=False,
        tag=(format_noise_tag(noise) or None) if noisy else None,
        multi_seed=False,
    )
    save_plot(fname, kind="vqe", molecule=molecule, show=show)


def plot_optimizer_comparison(
    molecule: str,
    results: dict,
    ansatz: str = "UCCSD",
    seed: int | None = None,
    show: bool = True,
):
    """Plot convergence traces from a VQE optimizer comparison run."""
    plt = _pyplot()
    molecule_title = format_molecule_title(molecule)
    plt.figure(figsize=(8, 5))
    min_len = min(len(v) for v in results.values())

    for opt, energies in results.items():
        plt.plot(range(min_len), energies[:min_len], label=opt)

    plt.title(_safe_title(molecule_title, f"VQE Optimizer Comparison ({ansatz})"))
    plt.xlabel("Iteration")
    plt.ylabel("Energy (Ha)")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()

    fname = build_filename(
        topic="optimizer_conv",
        ansatz=ansatz,
        seed=seed,
        multi_seed=False,
    )
    save_plot(fname, kind="vqe", molecule=molecule, show=show)


def plot_ansatz_comparison(
    molecule: str,
    results: dict,
    optimizer: str = "Adam",
    seed: int | None = None,
    show: bool = True,
):
    """Plot convergence traces from a VQE ansatz comparison run."""
    plt = _pyplot()
    molecule_title = format_molecule_title(molecule)
    plt.figure(figsize=(8, 5))
    from common import get_exact_spectrum

    exact = get_exact_spectrum(molecule, k=1)[0] if molecule == "H2" else None
    plot_energy_traces(plt.gca(), results, exact)

    plt.title(_safe_title(molecule_title, f"VQE Ansatz Comparison ({optimizer})"))
    plt.xlabel("Iteration")
    plt.ylabel("Energy (Ha)")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()

    fname = build_filename(
        topic="ansatz_conv",
        optimizer=optimizer,
        seed=seed,
        multi_seed=False,
    )
    save_plot(fname, kind="vqe", molecule=molecule, show=show)


def plot_noise_statistics(
    molecule: str,
    noise_levels,
    energy_means,
    energy_stds,
    fidelity_means,
    fidelity_stds,
    optimizer_name: str = "Adam",
    ansatz_name: str = "UCCSD",
    noise_type: str = "Depolarizing",
    show: bool = True,
):
    """Plot mean energy error and fidelity against a VQE noise-level sweep."""
    plt = _pyplot()
    molecule_title = format_molecule_title(molecule)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    ax1.errorbar(noise_levels, energy_means, yerr=energy_stds, fmt="o-", capsize=4)
    ax1.set_ylabel("ΔE (Ha)")
    ax1.set_title(
        _safe_title(
            molecule_title,
            f"VQE Noise Impact — {noise_type}",
            f"{optimizer_name}, {ansatz_name}",
        )
    )
    ax1.grid(True, alpha=0.4)

    ax2.errorbar(noise_levels, fidelity_means, yerr=fidelity_stds, fmt="s-", capsize=4)
    ax2.set_xlabel("Noise Probability")
    ax2.set_ylabel("Fidelity")
    ax2.grid(True, alpha=0.4)

    plt.tight_layout()

    nt = str(noise_type).strip().lower()
    if nt.startswith("dep"):
        nt = "depolarizing"
    elif nt.startswith("amp"):
        nt = "amplitude"
    elif nt.startswith("comb"):
        nt = "combined"

    fname = build_filename(
        topic="noise_stats",
        ansatz=ansatz_name,
        optimizer=optimizer_name,
        noise_scan=True,
        noise_type=nt,
        multi_seed=True,
    )
    save_plot(fname, kind="vqe", molecule=molecule, show=show)


def plot_multi_state_convergence(
    energies_per_state=None,
    ssvqe_or_vqd: str = "SSVQE",
    *,
    molecule: str = "molecule",
    ansatz: str = "UCCSD",
    optimizer: str = "Adam",
    optimizer_name=None,
    E0_list=None,
    E1_list=None,
    seed: int | None = None,
    show: bool = True,
    save: bool = True,
    state_labels: Optional[Sequence[str]] = None,
    order: Optional[Sequence[int]] = None,
):
    """Plot per-state convergence traces for SSVQE or VQD runs."""
    plt = _pyplot()
    molecule_title = format_molecule_title(molecule)

    if optimizer_name is not None:
        optimizer = optimizer_name

    if energies_per_state is None:
        if E0_list is None:
            raise TypeError("Provide energies_per_state or (E0_list, E1_list).")
        energies_per_state = [E0_list] if E1_list is None else [E0_list, E1_list]

    if isinstance(energies_per_state, dict):
        trajectories = [
            energies_per_state[k] for k in sorted(energies_per_state.keys())
        ]
    else:
        trajectories = list(energies_per_state)

    if order is not None:
        order = [int(i) for i in order]
        if sorted(order) != list(range(len(trajectories))):
            raise ValueError(
                f"order must be a permutation of 0..{len(trajectories) - 1}, got {order}"
            )
        trajectories = [trajectories[i] for i in order]
        if state_labels is not None:
            state_labels = [state_labels[i] for i in order]

    n_states = len(trajectories)

    if state_labels is not None and len(state_labels) != n_states:
        raise ValueError(
            f"state_labels must have length {n_states}, got {len(state_labels)}"
        )

    plt.figure(figsize=(7, 4.5))
    for i, E_list in enumerate(trajectories):
        lbl = state_labels[i] if state_labels is not None else f"State {i}"
        plt.plot(E_list, label=lbl)

    tag = str(ssvqe_or_vqd).strip().upper()
    if tag == "SSVQE":
        method_name = "SSVQE"
    elif tag == "VQD":
        method_name = "VQD"
    else:
        method_name = tag

    plt.xlabel("Iteration")
    plt.ylabel("Energy (Ha)")
    plt.title(
        _safe_title(
            f"{molecule_title} {method_name} ({n_states} states)",
            f"{ansatz}, {optimizer}",
        )
    )
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if save:
        fname = build_filename(
            topic=f"{method_name.lower()}_conv",
            ansatz=ansatz,
            optimizer=optimizer,
            seed=seed,
            multi_seed=False,
        )
        save_plot(fname, kind="vqe", molecule=molecule, show=show)
    elif show:
        plt.show()
    else:
        plt.close()
