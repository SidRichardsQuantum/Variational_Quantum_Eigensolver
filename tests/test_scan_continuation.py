import json

import pytest

from vqe import run_vqe_geometry_scan


def test_reverse_chains_preserve_each_seeds_parameters(tmp_path):
    options = dict(
        param_values=[0.7, 0.9],
        seeds=[2, 7],
        steps=1,
        ansatz_name="StronglyEntanglingLayers",
        show=False,
    )
    rows = run_vqe_geometry_scan(**options, continuation="reverse", return_details=True)
    assert [(r["value"], r["seed"], r["predecessor"]) for r in rows] == [
        (0.9, 2, None),
        (0.9, 7, None),
        (0.7, 2, 0.9),
        (0.7, 7, 0.9),
    ]

    def record(row):
        (path,) = tmp_path.rglob(f'*{row["signature"]}.json')
        return json.loads(path.read_text())["result"]

    for first, warm in zip(rows[:2], rows[2:]):
        original, transferred = record(first), record(warm)
        assert (
            transferred["config"]["initialization_source"]["signature"]
            == first["signature"]
        )
        assert transferred["params_history"][0] == original["final_params"]
        assert transferred["final_params_shape"] == original["final_params_shape"]
    independent = run_vqe_geometry_scan(**options)
    assert len(independent) == 2 and all(len(point) == 3 for point in independent)
    assert independent[1][1] == pytest.approx(
        (rows[0]["energy"] + rows[1]["energy"]) / 2
    )


def test_incompatible_scan_predecessor():
    from vqe import run_vqe

    with pytest.raises(ValueError, match="incompatible"):
        run_vqe(
            initial_params=[0],
            initialization_source={"kind": "geometry_scan", "layout": {}},
        )
