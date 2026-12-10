from __future__ import annotations

import numpy as np
import pytest

from common.molecules import MOLECULES, get_molecule_config


def test_molecule_registry_integrity() -> None:
    for name, cfg in MOLECULES.items():
        assert isinstance(name, str)
        assert isinstance(cfg, dict)

        assert isinstance(cfg["symbols"], list)
        assert all(isinstance(s, str) for s in cfg["symbols"])

        coords = cfg["coordinates"]
        assert isinstance(coords, np.ndarray)
        assert coords.ndim == 2
        assert coords.shape[1] == 3

        assert isinstance(cfg["charge"], int)
        if "multiplicity" in cfg:
            assert isinstance(cfg["multiplicity"], int)
            assert cfg["multiplicity"] > 0
        assert isinstance(cfg["basis"], str)
        assert len(cfg["symbols"]) == coords.shape[0]


def test_expected_molecules_exist() -> None:
    for name in [
        "H2",
        "H",
        "H-",
        "He",
        "He+",
        "H2+",
        "H2-",
        "H3",
        "H3+",
        "He2",
        "Li",
        "Li+",
        "B",
        "B+",
        "C",
        "C+",
        "N",
        "N+",
        "O",
        "O+",
        "F",
        "F+",
        "Ne",
        "LiH",
        "H2O",
        "Be",
        "Be+",
        "BeH2",
        "H4",
        "H4+",
        "H5+",
        "H6",
        "HeH+",
    ]:
        assert name in MOLECULES


def test_get_molecule_config_returns_copy_like_dict() -> None:
    cfg = get_molecule_config("H2")
    assert isinstance(cfg, dict)
    assert cfg["symbols"] == ["H", "H"]
    assert cfg["coordinates"].shape[1] == 3


def test_unknown_molecule_raises() -> None:
    with pytest.raises(KeyError):
        get_molecule_config("NotAMolecule")


@pytest.mark.parametrize("unit", ["angstrom", "bohr"])
def test_rectangle_area_ratio_and_square_preset(unit):
    from common.geometry import generate_geometry
    from common.units import convert_coordinates

    for ratio in (0.5, 1.0, 2.0):
        symbols, points = generate_geometry("H4_RECTANGLE", ratio, unit=unit)
        points = convert_coordinates(points, from_unit=unit, to_unit="angstrom")
        width, height = points[2, :2]
        assert symbols == ["H"] * 4
        assert width / height == pytest.approx(ratio)
        assert width * height == pytest.approx(1)
        assert np.allclose(
            points, [[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]]
        )
        if ratio == 1:
            assert np.allclose(points, MOLECULES["H4_RECTANGLE"]["coordinates"])
    assert np.all(MOLECULES["H4"]["coordinates"][:, 1:] == 0)


@pytest.mark.parametrize("ratio", [0, -1, np.inf, np.nan])
def test_rectangle_rejects_invalid_aspect_ratio(ratio):
    from common.geometry import generate_geometry

    with pytest.raises(ValueError, match="aspect ratio"):
        generate_geometry("H4_RECTANGLE", ratio)


@pytest.mark.chemistry
def test_oh_doublet_energy_and_spin(tmp_path, monkeypatch):
    import pennylane as qml

    from common import reference_spectrum, resolve_problem, state_diagnostics

    monkeypatch.chdir(tmp_path)
    problem = resolve_problem(molecule="oh", active_electrons=3, active_orbitals=3)
    assert not list(tmp_path.glob("*.hdf5"))
    assert (problem.charge, problem.multiplicity, problem.num_qubits) == (0, 2, 6)
    assert problem.coordinates[1, 2] == pytest.approx(0.96966)
    reference = reference_spectrum(problem, electrons=3, twice_ms=1)
    # Independent PySCF ROHF / CASCI(3e, 3o), STO-3G at 0.96966 Å.
    assert reference["energies_Ha"][0] == pytest.approx(-74.36228913, abs=1e-6)
    hf = np.zeros(2**problem.num_qubits)
    hf[np.ravel_multi_index(problem.reference_state, (2,) * problem.num_qubits)] = 1
    matrix = qml.matrix(problem.hamiltonian, wire_order=range(problem.num_qubits))
    hf_error = hf @ matrix @ hf - reference["energies_Ha"][0]
    assert hf_error.real == pytest.approx(0.00076259, abs=1e-6)
    diagnostics = state_diagnostics(
        hf, 6, mapping=problem.mapping, electrons=3, twice_ms=1
    )
    assert diagnostics["spin_squared"] == pytest.approx(0.75)
    ground = reference["eigenvectors"][:, 0]
    diagnostics = state_diagnostics(
        ground, 6, mapping=problem.mapping, electrons=3, twice_ms=1
    )
    assert diagnostics["spin_squared"] == pytest.approx(0.75)
    assert diagnostics["sector_weight"] == pytest.approx(1)


def test_n2_preset_and_bond_scan_agree():
    from common.geometry import generate_geometry
    from common.units import convert_length

    cfg = get_molecule_config("N2")
    assert (cfg["charge"], cfg["multiplicity"]) == (0, 1)
    symbols, coordinates = generate_geometry("N2_BOND", 1.09768)
    assert symbols == cfg["symbols"]
    np.testing.assert_allclose(coordinates, cfg["coordinates"])
    length_bohr = convert_length(1.4, from_unit="angstrom", to_unit="bohr")
    assert (
        generate_geometry("N2_BOND", length_bohr, unit="bohr")[1][1, 2] == length_bohr
    )
