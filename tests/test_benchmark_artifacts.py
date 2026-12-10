from __future__ import annotations

import os
import re
import subprocess
import sys
import json
from pathlib import Path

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
