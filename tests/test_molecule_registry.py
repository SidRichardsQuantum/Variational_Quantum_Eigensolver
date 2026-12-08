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
