"""Finite-shot permanent dipoles on small, frozen molecular states."""

import json
from dataclasses import replace

import numpy as np
import pennylane as qml
import pytest

from common import estimate_dipole, lih_dipole, reference_spectrum, resolve_problem
from common.units import convert_coordinates


@pytest.mark.parametrize("mapping", ["jordan_wigner", "parity", "bravyi_kitaev"])
def test_rotated_lih_components_and_covariance(mapping):
    axis = np.array([1, -2, 2]) / 3
    origin = np.array([0.2, -0.3, 0.1])
    unit = "bohr" if mapping == "parity" else "angstrom"
    xyz = convert_coordinates(
        [origin + 1.6 * axis, origin], from_unit="angstrom", to_unit=unit
    )
    problem = resolve_problem(
        molecule="LiH",
        symbols=["H", "Li"],
        coordinates=xyz,
        unit=unit,
        active_electrons=2,
        active_orbitals=2,
        mapping=mapping,
    )
    psi = reference_spectrum(problem, electrons=2, twice_ms=0)["eigenvectors"][:, 0]
    state = np.outer(psi, psi.conj()) if mapping == "parity" else psi
    exact = lih_dipole(problem, state)
    report = estimate_dipole(problem, state, shots=1_000_003, seed=17, origin=xyz[1])
    assert report["origin_unit"] == unit
    for name in ("nuclear", "frozen_core"):
        np.testing.assert_allclose(report[name], exact[name] * axis, atol=1e-7)
    np.testing.assert_allclose(report["total"], -4.81985431 * axis, atol=0.025)
    np.testing.assert_allclose(
        report["active_electronic"], exact["active_electronic"] * axis, atol=0.025
    )
    assert report["shots_used"] == report["shots"] == 1_000_003
    counts = [term["shots"] for term in report["measurements"]]
    assert sum(counts) == report["shots"] and max(counts) - min(counts) == 1
    covariance = np.asarray(report["covariance"])
    assert covariance[0, 1] < 0
    np.testing.assert_allclose(np.diag(covariance), np.square(report["standard_error"]))
    lower, upper = np.asarray(report["confidence_interval_95"]).T
    assert np.all(lower < exact["total"] * axis)
    assert np.all(upper > exact["total"] * axis)


@pytest.mark.parametrize(
    "allocation", ["uniform", "coefficient_weighted", "variance_aware"]
)
def test_h2_mixed_state_seed_and_count_replay(allocation):
    problem = resolve_problem(molecule="H2")
    rho = np.eye(16) / 16

    def run(seed):
        return estimate_dipole(
            problem, rho, shots=1003, seed=seed, allocation=allocation
        )

    result = run(21)
    assert json.loads(json.dumps(result, allow_nan=False)) == run(21)
    other = run(22)
    assert result["measurements"] != other["measurements"]
    assert result["allocation"] == allocation
    assert result["shots_used"] == 1003
    measurements = result["measurements"]
    pilot = 12 if allocation == "variance_aware" else 0
    assert result["pilot_shots_used"] == pilot * len(measurements)
    counts = np.array([m["shots"] for m in measurements])
    assert counts.sum() == result["estimation_shots_used"] == 1003 - pilot * len(counts)
    assert min(counts) >= 2
    assert np.array_equal(counts, [m["shots"] for m in other["measurements"]]) == (
        pilot == 0
    )
    rng = np.random.default_rng(21)
    scores = np.linalg.norm([m["coefficients"] for m in measurements], axis=1)
    if allocation == "uniform":
        scores[:] = 1
        assert result == estimate_dipole(problem, rho, shots=1003, seed=21)
    for i, term in enumerate(measurements):
        assert term["pilot_shots"] == pilot
        if pilot:
            k = rng.binomial(pilot, 0.5)
            assert term["pilot_plus_count"] == k
            prob = (k + 0.5) / (pilot + 1)
            scores[i] *= np.sqrt(prob * (1 - prob))
    quotas = (counts.sum() - 2 * len(counts)) * scores / scores.sum()
    assert np.all(np.abs(counts - 2 - quotas) < 1)
    assert result["total"][:2] == [0, 0]
    assert result["frozen_core"] == [0, 0, 0]
    active = np.array(result["identity_offset"])
    variance = np.zeros(3)
    scale = np.zeros(3)
    for term in measurements:
        n = term["shots"]
        plus = term["plus_count"]
        assert plus == rng.binomial(n, 0.5)
        coeff = np.array(term["coefficients"])
        active += coeff * (plus - (n - plus)) / n
        variance += coeff**2 * 4 * plus * (n - plus) / (n**2 * (n - 1))
        scale += coeff**2 / n
    np.testing.assert_allclose(active, result["active_electronic"])
    np.testing.assert_allclose(active + result["nuclear"], result["total"])
    np.testing.assert_allclose(np.sqrt(variance), result["standard_error"])
    lower, upper = np.asarray(result["confidence_interval_95"]).T
    np.testing.assert_allclose((upper - lower) / 2, np.sqrt(2 * np.log(40) * scale))


def test_dipole_rejects_invalid_inputs():
    p = resolve_problem(molecule="H2")
    psi = np.eye(16)[12]
    for bad in (0, -1, 1.5, True, 1):
        with pytest.raises(ValueError, match="shots"):
            estimate_dipole(p, psi, shots=bad)
    with pytest.raises(ValueError, match="seed"):
        estimate_dipole(p, psi, shots=100, seed=-1)
    with pytest.raises(ValueError, match="origin"):
        estimate_dipole(p, psi, shots=100, origin=[0, 0, np.nan])
    with pytest.raises(ValueError, match="normalized"):
        estimate_dipole(p, psi * 2, shots=100)
    with pytest.raises(ValueError, match="differs"):
        estimate_dipole(replace(p, hamiltonian=qml.Z(0)), psi, shots=100)
    with pytest.raises(ValueError, match="closed-shell"):
        estimate_dipole(replace(p, multiplicity=3), psi, shots=100)


def test_constant_operator_and_charged_origin_shift():
    helium = resolve_problem(molecule="He")
    zero = estimate_dipole(helium, np.eye(4)[3], shots=1)
    assert zero["total"] == [0, 0, 0]
    assert zero["shots_used"] == 0 and zero["measurements"] == []

    # Shift the origin by 1 angstrom perpendicular to the bond. The HF
    # determinant gives deterministic number measurements on this axis.
    ion = resolve_problem(molecule="HeH+")
    result = estimate_dipole(ion, np.eye(16)[12], shots=1000, origin=[1, 0, 0])
    assert result["total"][0] == pytest.approx(-4.80320471, abs=1e-6)
    assert result["standard_error"][0] == 0
    lower, upper = result["confidence_interval_95"][0]
    assert lower < result["total"][0] < upper


def test_variance_aware_pilot_and_minimum_budget():
    p = resolve_problem(molecule="H2")
    state = np.eye(16)[12]
    options = dict(allocation="variance_aware", pilot_shots=32)
    result = estimate_dipole(p, state, shots=2000, seed=15, **options)
    terms = result["measurements"]
    # The HF determinant fixes Z outcomes. X and Y words have unit variance.
    fixed = [m for m in terms if set(m["pauli"]) <= set("IZ")]
    varying = [m for m in terms if m not in fixed]
    assert all(m["pilot_plus_count"] in (0, 32) for m in fixed)
    assert min(m["shots"] for m in varying) > max(m["shots"] for m in fixed)
    minimum = 34 * len(terms)
    tight = estimate_dipole(p, state, shots=minimum, **options)
    assert all(m["shots"] == 2 for m in tight["measurements"])
    assert tight["pilot_shots_used"] == 32 * len(terms)
    with pytest.raises(ValueError, match="shots"):
        estimate_dipole(p, state, shots=minimum - 1, **options)
    with pytest.raises(ValueError, match="allocation"):
        estimate_dipole(p, state, shots=2000, allocation="unknown")
    with pytest.raises(ValueError, match="pilot_shots"):
        estimate_dipole(p, state, shots=2000, pilot_shots=12)
    for invalid in (True, 1, -1, 2.5):
        with pytest.raises(ValueError, match="pilot_shots"):
            estimate_dipole(
                p, state, shots=2000, allocation="variance_aware", pilot_shots=invalid
            )
