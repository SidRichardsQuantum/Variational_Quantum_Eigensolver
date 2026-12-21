"""Regression checks for small-system benchmark figures."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from vqe import visualize


@pytest.mark.parametrize(
    "plot",
    [
        visualize.plot_lr_vqe_spectrum,
        visualize.plot_eom_vqe_spectrum,
        visualize.plot_eom_qse_spectrum,
    ],
)
def test_exact_ground_mark_and_coincident_estimates(plot, monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    plot(
        [-1.0, 0.0, 0.0],
        {"reference_energy": -1.0, "eigenvalues": [0.0, 0.0]},
        molecule_label="H2",
    )
    ax = plt.gca()
    marks = ax.collections[0].get_segments()
    assert len(marks) == 3
    assert marks[0][0, 0] < marks[0][1, 0]
    np.testing.assert_allclose(marks[0][:, 1], -1)
    assert len(ax.texts) == 2
    assert ax.texts[0].xy != ax.texts[1].xy
    plt.close(ax.figure)


def test_zero_errors_and_intervals_have_explicit_markers():
    fig, ax = plt.subplots()
    visualize.plot_error_points(
        ax, ["zero", "cross", "positive"], [0, 1e-4, 1], [0, 2e-4, 0.1]
    )
    assert ax.get_yscale() == "log"
    labels = ax.get_legend_handles_labels()[1]
    assert any("Zero mean" in item for item in labels)
    assert any("Interval reaches zero" in item for item in labels)
    assert 0 < ax.get_ylim()[0] < 1e-4
    plt.close(fig)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_single_zero_error_has_finite_axis_limits():
    fig, ax = plt.subplots()
    visualize.plot_error_points(ax, ["H2"], [0], [0])
    fig.canvas.draw()
    low, high = ax.get_ylim()
    assert 0 < low < high < np.inf
    plt.close(fig)
