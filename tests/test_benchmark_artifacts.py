from __future__ import annotations

import os
import re
import subprocess
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ROOT / "notebooks" / "benchmarks"
RESULTS = BENCHMARKS / "RESULTS.md"
ARTIFACTS = BENCHMARKS / "_artifacts"
MANIFEST = ARTIFACTS / "benchmark_manifest.json"

EXPECTED_TABLE_COLUMNS = {
    "finite_shot_vqe.csv": {
        "system",
        "method",
        "shots",
        "settings",
        "n_runs",
        "rmse_Ha",
    },
    "h2_excited_state_identification.csv": {
        "method",
        "sector_level",
        "assigned_weight",
        "sector_weight",
        "sector_E1_weight",
    },
    "h2_cross_method_runtime.csv": {"method", "elapsed_s"},
    "h2_noise_reference.csv": {
        "seed",
        "reference_energy",
        "abs_error_to_exact",
        "cache_hit",
    },
    "lih_cross_method_results.csv": {
        "method",
        "energy",
        "exact_ground",
        "abs_error",
        "runtime_s",
        "compute_runtime_s",
        "cache_hit",
        "num_qubits",
    },
    "lih_problem_summary.csv": {"setting", "value"},
    "low_qubit_vqe_summary.csv": {
        "molecule",
        "num_qubits",
        "hamiltonian_terms",
        "exact_ground_energy",
        "energy_mean",
        "abs_error_mean",
        "runtime_mean_s",
    },
    "qpe_h2_best_configurations.csv": {
        "ancillas",
        "t",
        "trotter_steps",
        "shots",
        "seed",
        "energy",
        "abs_error",
        "cache_hit",
    },
    "qpe_h2_ranked_summary.csv": {
        "ancillas",
        "t",
        "trotter_steps",
        "shots_label",
        "mean_abs_error",
        "std_abs_error",
        "max_abs_error",
        "score",
    },
}


def _results_text() -> str:
    return RESULTS.read_text(encoding="utf-8")


def _referenced_images() -> list[Path]:
    return [
        BENCHMARKS / match
        for match in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", _results_text())
        if match.startswith("_artifacts/")
    ]


def _referenced_csvs() -> list[Path]:
    return [
        BENCHMARKS / match
        for match in re.findall(r"CSV artifact: `([^`]+)`", _results_text())
        if match.startswith("_artifacts/")
    ]


def test_results_referenced_artifacts_exist() -> None:
    references = _referenced_images() + _referenced_csvs()
    assert references, "RESULTS.md should reference curated benchmark artifacts"

    missing = [path for path in references if not path.exists()]
    assert not missing


def test_curated_artifacts_are_not_oversized() -> None:
    assert ARTIFACTS.exists()

    max_bytes = 2 * 1024 * 1024
    oversized = [
        path
        for path in ARTIFACTS.rglob("*")
        if path.is_file() and path.stat().st_size > max_bytes
    ]
    assert not oversized


def test_curated_artifact_types_are_expected() -> None:
    allowed_suffixes = {".csv", ".json", ".md", ".png"}
    unexpected = [
        path
        for path in ARTIFACTS.rglob("*")
        if path.is_file() and path.suffix.lower() not in allowed_suffixes
    ]
    assert not unexpected


def test_benchmark_manifest_points_to_existing_artifacts() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1

    referenced: set[Path] = set()
    for figure in manifest["figures"]:
        referenced.add(BENCHMARKS / figure["path"])
        assert figure["title"]
        assert figure["notebook"].endswith(".ipynb")
    for table in manifest["tables"]:
        referenced.add(BENCHMARKS / table["csv"])
        referenced.add(BENCHMARKS / table["md"])
        assert table["title"]
        assert table["notebook"].endswith(".ipynb")

    missing = [path for path in sorted(referenced) if not path.exists()]
    assert not missing

    curated = {
        path
        for path in ARTIFACTS.rglob("*")
        if path.is_file() and path.name != MANIFEST.name
    }
    assert curated == referenced


def test_curated_csv_artifacts_follow_expected_schemas() -> None:
    for filename, expected_columns in EXPECTED_TABLE_COLUMNS.items():
        path = ARTIFACTS / "tables" / filename
        assert path.exists()
        df = pd.read_csv(path)
        missing = expected_columns - set(df.columns)
        assert not missing, f"{filename} missing columns: {sorted(missing)}"
        assert len(df) > 0


def test_published_h2_gaps_require_two_spin_assignments() -> None:
    scan = pd.read_csv(ARTIFACTS / "tables" / "h2_singlet_triplet_gap.csv")
    assert len(scan) == 12
    for _, group in scan.groupby("bond_A"):
        assert set(group.method) == {"SSVQE", "QSE", "QSE + exchanges"}
    accepted = (
        (scan.singlet_weight >= 0.90)
        & (scan.triplet_weight >= 0.90)
        & (scan.singlet_index != scan.triplet_index)
    )
    assert accepted.equals(scan.assigned)
    assert accepted.equals(scan.gap_mHa.notna())
    assert accepted.equals(scan.method == "QSE + exchanges")
    assigned = scan[accepted].sort_values("bond_A")
    assert (assigned.gap_mHa - assigned.exact_gap_mHa).abs().max() < 1e-6
    assert assigned.exact_gap_mHa.is_monotonic_decreasing


def test_h2_bond_fits_account_for_every_scan():
    fits = pd.read_csv(ARTIFACTS / "tables" / "h2_equilibrium_bond.csv")
    assert len(fits) == 4
    for shots, group in fits.groupby("scan_shots"):
        assert set(group.method) == {"QWC groups", "Term by term"}
        assert (group.shots_per_geometry * 7 == shots).all()
    assert (fits.repetitions == 200).all()
    np.testing.assert_allclose(fits.failed_fraction, 1 - fits.valid / fits.repetitions)
    assert fits.mean_bond_A.between(0.64, 0.82).all()
    assert (fits.sd_bond_A > 0).all()


def test_lih_stretch_uses_full_fci_for_register_selection() -> None:
    tables = ARTIFACTS / "tables"
    scan = pd.read_csv(tables / "lih_active_space_stretch.csv")
    summary = pd.read_csv(tables / "lih_active_space_summary.csv").set_index(
        "num_qubits"
    )
    assert set(scan.num_qubits) == set(summary.index) == {4, 6, 8}
    for qubits, group in scan.groupby("num_qubits"):
        assert sorted(group.bond_A) == [1.2, 1.6, 2.0, 2.4, 3.0]
        energy_errors = 1000 * (group.vqe_Ha - group.fci_Ha).abs()
        dipole_errors = (group.vqe_D - group.fci_D).abs()
        np.testing.assert_allclose(
            group.solver_mHa,
            1000 * (group.vqe_Ha - group.qubit_exact_Ha).abs(),
            atol=1e-10,
            rtol=0,
        )
        np.testing.assert_allclose(
            group.truncation_mHa, 1000 * (group.casci_Ha - group.fci_Ha).abs()
        )
        worst_energy = energy_errors.idxmax()
        worst_dipole = dipole_errors.idxmax()
        row = summary.loc[qubits]
        np.testing.assert_allclose(
            [row.worst_energy_mHa, row.worst_abs_dipole_D],
            [energy_errors.max(), dipole_errors.max()],
        )
        assert row.energy_bond_A == group.loc[worst_energy, "bond_A"]
        assert row.dipole_bond_A == group.loc[worst_dipole, "bond_A"]
        assert row.passes == (group.converged.all() and energy_errors.max() <= 1.6)
        np.testing.assert_allclose(
            group.vqe_D, group.vqe_active_D + group.vqe_core_D + group.nuclear_D
        )


def test_lih_fixed_orbital_selections_and_vqe() -> None:
    tables = ARTIFACTS / "tables"
    scan = pd.read_csv(tables / "lih_orbital_selections.csv")
    ranking = pd.read_csv(tables / "lih_orbital_ranking.csv").set_index("selection")
    vqe = pd.read_csv(tables / "lih_selected_vqe.csv").set_index("bond_A")
    assert ranking.num_qubits.value_counts().to_dict() == {4: 4, 6: 6, 8: 4, 10: 1}
    assert set(scan.selection) == set(ranking.index)
    for selection, group in scan.groupby("selection"):
        assert sorted(group.bond_A) == [1.2, 1.6, 2.0, 2.4, 3.0]
        peak = ranking.loc[selection]
        energy = 1000 * (group.casci_Ha - group.fci_Ha).abs()
        dipole = (group.casci_D - group.fci_D).abs()
        np.testing.assert_allclose(peak.worst_energy_mHa, energy.max())
        np.testing.assert_allclose(peak.worst_abs_dipole_D, dipole.max())
        assert peak.passes == (energy.max() <= 1.6)
    assert ranking.loc[ranking.passes, "num_qubits"].min() == 8
    assert vqe.selection.unique().tolist() == ["sigma_low+sigma_high+pi_x"]
    selected = scan[scan.selection == vqe.selection.iloc[0]].set_index("bond_A")
    assert vqe.index.equals(selected.index)
    assert vqe.converged.all()
    np.testing.assert_allclose(vqe.vqe_Ha, selected.casci_Ha, atol=1e-8, rtol=0)
    np.testing.assert_allclose(vqe.vqe_D, selected.casci_D, atol=1e-5, rtol=0)
    assert (1000 * (vqe.vqe_Ha - selected.fci_Ha).abs() <= 1.6).all()


def test_exporter_is_idempotent() -> None:
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")

    def snapshot():
        paths = [RESULTS, *(p for p in ARTIFACTS.rglob("*") if p.is_file())]
        return {p: p.read_bytes() for p in paths}

    before = snapshot()
    subprocess.run(
        [sys.executable, "scripts/export_benchmark_artifacts.py"],
        cwd=ROOT,
        env=env,
        check=True,
    )

    assert snapshot() == before


def test_h2_quench_fixed_duration():
    grid = pd.read_csv(ARTIFACTS / "tables/h2_qrte_convergence.csv")
    assert grid.steps.tolist() == [10, 20, 40, 80, 160]
    np.testing.assert_allclose(grid.steps * grid.dt, 2)
    np.testing.assert_allclose(grid.solver_s + grid.replay_s, grid.total_s)
    assert not grid.cached.any()
    assert grid.min_fidelity.between(0.999995, 1).all()
    assert (grid.max_Z0_error < 5e-6).all()
    assert (grid.max_Z0Z1_error < 1e-10).all()
    assert grid.max_drift_Ha.is_monotonic_decreasing


def test_h2_prepared_qpe_statistics():
    from scipy.stats import binomtest

    grid = pd.read_csv(ARTIFACTS / "tables/h2_qpe_preparation.csv")
    assert set(grid.bits) == {3, 4, 5}
    assert set(grid.trotter) == {1, 2, 4}
    assert len(grid) == grid.seed.nunique() == 27
    assert not grid.cached.any()
    for _, block in grid.groupby(["bits", "trotter"]):
        assert set(block.method) == {"HF", "VQE", "VarQITE"}
        assert block.target.nunique() == 1
    assert grid.overlap.between(0, 1).all()
    assert grid.analytic.between(0, 1).all()
    np.testing.assert_allclose(grid.hits / grid.shots, grid.probability)
    np.testing.assert_allclose(grid.prep_s + grid.qpe_s, grid.total_s, atol=1.1e-6)
    for row in grid.itertuples():
        interval = binomtest(row.hits, row.shots).proportion_ci(method="wilson")
        np.testing.assert_allclose(interval, [row.low95, row.high95], atol=1e-6)


def test_excited_state_panel_distinguishes_energy_from_assignment():
    data = pd.read_csv(ARTIFACTS / "tables/excited_state_spectrum.csv")
    assert set(data.method) == {"VQD", "SSVQE", "QSE", "LR-VQE", "EOM-VQE", "EOM-QSE"}
    assert set(data.molecule) == {"H2", "LiH"}
    assert set(data.seed) == {0, 1, 2}
    assert set(data.steps) == {30, 60}
    assert len(data) == 72
    assert not data.duplicated(["method", "molecule", "seed", "steps"]).any()
    np.testing.assert_allclose(data.gap_Ha, data.excited_Ha - data.ground_Ha)
    np.testing.assert_allclose(
        data.gap_error_mHa, 1000 * abs(data.gap_Ha - data.exact_gap_Ha), atol=1e-10
    )
    prepared = data.method.isin(["VQD", "SSVQE", "QSE"])
    assert (
        data.loc[~prepared, ["E1_weight", "variance_Ha2", "missed_E1"]]
        .isna()
        .all()
        .all()
    )
    assert (data.loc[~prepared, "assignment"] == "unverified").all()
    states = data[prepared]
    np.testing.assert_allclose(states.particle_number, 2)
    np.testing.assert_allclose(states.sector_weight, 1)
    assert (states.missed_E1 == (states.E1_weight < 0.9)).all()
    qse = states[states.method == "QSE"]
    assert (qse.loc[qse.molecule == "H2", "assignment"] == "E3").all()
    assert (qse.loc[qse.molecule == "LiH", "assignment"] == "E1").all()


def test_lih_dipole_measurement_grid_and_error_budget():
    tables = ARTIFACTS / "tables"
    trials = pd.read_csv(tables / "lih_dipole_trials.csv")
    groups = ["bond_A", "shots", "allocation"]
    summary = pd.read_csv(tables / "lih_dipole_by_bond.csv").set_index(groups)
    assert len(trials) == 1350 and len(summary) == 45
    assert set(trials.bond_A) == {1.2, 1.6, 2.0, 2.4, 3.0}
    assert set(trials.shots) == {1000, 10000, 100000}
    assert set(trials.allocation) == {
        "uniform",
        "coefficient_weighted",
        "variance_aware",
    }
    assert not trials.duplicated(groups + ["seed"]).any()
    assert summary.index.is_unique
    assert (trials.estimation_shots + trials.pilot_shots == trials.shots).all()
    expected_pilot = (trials.shots // (10 * trials.pauli_words)) * trials.pauli_words
    np.testing.assert_array_equal(
        trials.pilot_shots,
        expected_pilot.where(trials.allocation == "variance_aware", 0),
    )
    assert (trials.runtime_s > 0).all()
    assert trials.covered.equals(
        trials.prepared_D.between(trials.lower_D, trials.upper_D)
    )
    assert (trials.exact_active_D - trials.casci_D).abs().max() < 1e-5
    scan = (
        pd.read_csv(tables / "lih_active_space_stretch.csv")
        .query("num_qubits == 4")
        .set_index("bond_A")
    )
    for column, original in [
        ("prepared_D", "vqe_D"),
        ("casci_D", "casci_D"),
        ("fci_D", "fci_D"),
    ]:
        np.testing.assert_allclose(
            trials[column], trials.bond_A.map(scan[original]), atol=1e-6, rtol=0
        )
    for error, start, end in [
        ("sampling_D", "estimate_D", "prepared_D"),
        ("preparation_D", "prepared_D", "exact_active_D"),
        ("reference_delta_D", "exact_active_D", "casci_D"),
        ("active_space_D", "casci_D", "fci_D"),
        ("total_D", "estimate_D", "fci_D"),
    ]:
        np.testing.assert_allclose(
            trials[error], trials[start] - trials[end], atol=1e-12
        )
    for key, group in trials.groupby(groups):
        row = summary.loc[key]
        assert row.n_runs == 30 and set(group.seed) == set(range(30))
        np.testing.assert_allclose(
            [
                row.bias_D,
                row.rmse_D,
                row.coverage,
                row.total_rmse_D,
                row.mean_width_D,
                row.mean_runtime_s,
            ],
            [
                group.sampling_D.mean(),
                np.sqrt((group.sampling_D**2).mean()),
                group.covered.mean(),
                np.sqrt((group.total_D**2).mean()),
                (group.upper_D - group.lower_D).mean(),
                group.runtime_s.mean(),
            ],
            atol=1e-12,
            rtol=0,
        )


def test_varqite_stability_panel():
    tables = ARTIFACTS / "tables"
    runs = pd.read_csv(tables / "varqite_stability_trials.csv")
    summary = pd.read_csv(tables / "varqite_stability_summary.csv")
    group = ["system", "bond_A", "dtau"]
    assert len(runs) == 192 and len(summary) == 16
    assert not runs.duplicated(group + ["reg", "solver"]).any()
    assert set(runs.solver) == {"solve", "lstsq", "pinv"}
    assert set(runs.reg) == {1e-8, 1e-6, 1e-4, 1e-2}
    assert set(runs.dtau) == {0.01, 0.05, 0.1, 0.2}
    assert (runs.steps == 20).all() and not runs.failed.any()
    np.testing.assert_allclose(runs.tau, runs.steps * runs.dtau)
    np.testing.assert_allclose(
        runs.abs_error, abs(runs.energy - runs.exact_energy), atol=1e-13
    )
    assert runs.fidelity.between(0, 1 + 1e-12).all()
    assert runs.hit_step.notna().equals(runs.hit_s.notna())
    assert (runs.hit_step.dropna() <= 20).all()
    assert (runs.hit_step.notna() == (runs.abs_error <= 1e-4)).all()
    assert (runs.max_condition >= 1).all() and (runs.min_rank == 3).all()
    assert (runs.max_residual < 1e-12).all()
    groups = runs.groupby(group, sort=False)
    np.testing.assert_array_equal(summary.hits, groups.hit_step.count())
    np.testing.assert_allclose(summary.min_fidelity, groups.fidelity.min())
    np.testing.assert_allclose(
        summary.worst_error_Ha, groups.abs_error.max(), atol=1e-13
    )


def test_qpe_resource_budget():
    tables = ARTIFACTS / "tables"
    runs = pd.read_csv(tables / "h2_qpe_resources.csv")
    reuse = pd.read_csv(tables / "h2_qpe_reuse.csv")
    assert len(runs) == 54 and len(reuse) == 8
    assert not runs.duplicated(
        ["bond_A", "ancillas", "preparation", "trotter_steps"]
    ).any()
    assert (runs.controlled_evolutions == 2**runs.ancillas - 1).all()
    assert (runs.one_qubit + runs.two_qubit == runs.gates).all()
    assert (runs.gates * runs.repetitions == runs.total_gates).all()
    assert (runs.simulation_s <= runs.runtime_s).all()
    miss = 1 - runs.target_probability
    assert (miss**runs.repetitions <= 0.05).all()
    assert (miss ** (runs.repetitions - 1) > 0.05).all()
    eligible = runs.query("target_error_Ha <= 0.05")
    best = eligible.groupby(["bond_A", "preparation"]).total_gates.min()
    for row in reuse.itertuples():
        cost = best.loc[row.bond_A]
        assert row.break_even_setup_gates == row.experiments * (
            cost["HF"] - cost[row.preparation]
        )
