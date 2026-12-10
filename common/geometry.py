"""
common.geometry
===============

Shared geometry generation for bond scans, angle scans, etc.
Used identically by VQE and QPE.
"""

from __future__ import annotations

import numpy as np

from common.units import convert_length, normalize_coordinate_unit


def generate_geometry(name: str, param: float, *, unit: str = "angstrom"):
    """
    Geometry wrapper.
    Supported conventions:
        "H2_BOND"
        "H3+_BOND" (aliases: "H3PLUS_BOND", "H3_PLUS_BOND")
        "N2_BOND"
        "LiH_BOND"
        "H4_RECTANGLE" (width/height at a fixed area of 1 Å²)
        "H2O_ANGLE"
    """
    s = str(name).strip()
    if not s:
        raise KeyError("Unknown geometry type: empty name")

    up = s.upper().replace(" ", "").replace("-", "_")
    unit_norm = normalize_coordinate_unit(unit)

    if up == "H2_BOND":
        p = float(param)
        return ["H", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, p]])

    if up in {"H3+_BOND", "H3PLUS_BOND", "H3_PLUS_BOND"}:
        p = float(param)
        # Example equilateral-ish geometry
        return ["H", "H", "H"], np.array(
            [
                [0.0, 0.0, 0.0],
                [p, 0.0, 0.0],
                [0.5 * p, 0.866 * p, 0.0],
            ],
            dtype=float,
        )

    if up == "N2_BOND":
        length = float(param)
        if not np.isfinite(length) or length <= 0:
            raise ValueError("N2 bond length must be positive and finite")
        return ["N", "N"], np.array([[0, 0, 0], [0, 0, length]])

    if up == "LIH_BOND":
        p = float(param)
        return ["Li", "H"], np.array([[0.0, 0.0, 0.0], [0.0, 0.0, p]])

    if up == "H4_RECTANGLE":
        ratio = float(param)
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("H4_RECTANGLE aspect ratio must be positive and finite")
        side = convert_length(1.0, from_unit="angstrom", to_unit=unit_norm)
        width, height = side * np.sqrt(ratio), side / np.sqrt(ratio)
        return ["H"] * 4, np.array(
            [[0, 0, 0], [width, 0, 0], [width, height, 0], [0, height, 0]]
        )

    if up == "H2O_ANGLE":
        # Angle given in degrees
        theta = np.deg2rad(float(param))
        bond = convert_length(0.958, from_unit="angstrom", to_unit=unit_norm)
        return ["O", "H", "H"], np.array(
            [
                [0.0, 0.0, 0.0],
                [bond, 0.0, 0.0],
                [bond * np.cos(theta), bond * np.sin(theta), 0.0],
            ],
            dtype=float,
        )

    raise KeyError(f"Unknown geometry type: {name}")
