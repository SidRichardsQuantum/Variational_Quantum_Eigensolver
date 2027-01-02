"""Studio boundary tests, including real H2 cache integration."""

import csv
import inspect
import json
import threading
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest

from studio import adapter, excitation
from studio.history import artifacts, find_artifact
from studio.jobs import Jobs
from studio.server import make_server
from vqe.core import run_vqe


def test_h2_maps_to_public_api(monkeypatch):
    calls = []
    monkeypatch.setattr(
        adapter, "run_vqe", lambda **kwargs: calls.append(kwargs) or {"energy": -1.0}
    )
    raw = {
        "method": "vqe",
        "problem": {"molecule": "H2", "mapping": "parity"},
        "settings": {
            "ansatz": "UCCSD",
            "optimizer": "Adam",
            "steps": 3,
            "stepsize": None,
            "seed": 42,
        },
    }
    assert adapter.execute(raw) == {"energy": -1.0}
    assert calls == [
        dict(
            molecule="H2",
            mapping="parity",
            basis="sto-3g",
            ansatz_name="UCCSD",
            optimizer_name="Adam",
            steps=3,
            stepsize=None,
            energy_tol=None,
            patience=1,
            seed=42,
            plot=False,
        )
    ]


@pytest.mark.parametrize(
    "raw",
    [
        None,
        [],
        {"method": "unknown"},
        {"method": "qpe", "settings": {"n_ancilla": 0}},
        {"force": True},
        {"problem": {"molecule": "invented"}},
        {"problem": {"basis": "6-31g"}},
        {"problem": {"mapping": "bad"}},
        {"settings": {"steps": True}},
        {"settings": {"steps": 1.5}},
        {"settings": {"steps": -1}},
        {"settings": {"steps": 10**400}},
        {"settings": {"stepsize": 0}},
        {"settings": {"stepsize": float("nan")}},
        {"settings": {"seed": 2**32}},
        {"settings": {"seed": "0"}},
        {"settings": {"optimizer": "fake"}},
        {"settings": {"ansatz": "fake"}},
        {"settings": {"extra": 1}},
        {"settings": None},
    ],
)
def test_invalid_configuration(raw):
    with pytest.raises(ValueError):
        adapter.normalize(raw)


def test_defaults_match_python_and_registry():
    from common.molecules import MOLECULES

    kwargs = adapter.to_kwargs({})
    for name, value in kwargs.items():
        if name != "plot":
            assert value == inspect.signature(run_vqe).parameters[name].default
    cat = adapter.catalogue()
    molecule = next(f for f in cat["methods"][0]["fields"] if f["name"] == "molecule")
    assert molecule["values"] == list(MOLECULES)
    assert (
        adapter.normalize({"problem": {"molecule": "LiH"}})["problem"]["basis"]
        == MOLECULES["LiH"]["basis"].lower()
    )


def test_serialization_deterministic_json_safe():
    a = {"energy": np.float64(-1.23), "values": np.array([1, 2]), "seed": np.int64(0)}
    b = {"seed": 0, "values": [1, 2], "energy": -1.23}
    assert adapter.json_bytes(a) == adapter.json_bytes(b)
    assert json.loads(adapter.json_bytes(a)) == b
    with pytest.raises(ValueError):
        adapter.json_bytes({"energy": float("nan")})


def test_real_h2_defaults_cache_and_artifact():
    config = adapter.normalize({"settings": {"steps": 1}})
    fresh = adapter.execute(config)
    cached = adapter.execute(config)
    direct = run_vqe(steps=1, plot=False)
    assert fresh["cache_hit"] is False
    assert cached["cache_hit"] is direct["cache_hit"] is True
    assert fresh["energies"] == cached["energies"] == direct["energies"]
    assert cached["compute_runtime_s"] == fresh["compute_runtime_s"]
    name = find_artifact(config, cached)
    rows = artifacts()
    assert len(rows) == 1
    assert rows[name]["result"]["cache_hit"] is False
    assert adapter.json_bytes(cached)
    source = rows[name]
    assert excitation.available(source)
    with pytest.raises(ValueError, match="changed"):
        excitation.analyze(source, "outdated")
    analysis = excitation.analyze(source, source["artifact_digest"])
    assert analysis["source_id"] == source["id"]
    assert analysis["source_energy"] == pytest.approx(fresh["energy"], abs=1e-8)
    assert analysis["sector"] == {"electrons": 2, "twice_ms": 0}
    # Excited_State_Identification.ipynb prints sector E0 to six decimals.
    assert analysis["levels"][0] == pytest.approx(-1.137270, abs=5e-7, rel=0)
    assert analysis["ground_error_mHa"] == pytest.approx(
        abs(fresh["energy"] - (-1.137270)) * 1000, abs=0.00051, rel=0
    )
    assert analysis["source_sector_weight"] == pytest.approx(1, abs=1e-9, rel=0)


def wait_for(predicate, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for worker")


def use_probe(monkeypatch, tmp_path):
    control = tmp_path / "control"
    control.mkdir()
    monkeypatch.setenv("STUDIO_TEST_CONTROL", str(control))
    monkeypatch.setattr(
        "studio.jobs.WORKER_COMMAND",
        [sys.executable, "-m", "studio.tests.worker_probe"],
    )
    return control


def test_jobs_lifecycle_and_restart():
    jobs = Jobs()
    submitted = jobs.submit({"settings": {"steps": 0}})
    assert submitted["status"] == "submitted"
    jobs.close(cancel=False)
    row = jobs.history()[0]
    assert row["status"] == "completed", row.get("error")
    assert row["invocation"]["cache_hit"] is False
    manifest = json.loads((jobs.directory / f"{row['id']}.json").read_text())
    assert "result" not in manifest
    restarted = Jobs()
    try:
        assert restarted.history()[0]["signature"] == row["signature"]
        second = restarted.submit(row["config"])
    finally:
        restarted.close(cancel=False)
    second_row = next(r for r in restarted.history() if r["id"] == second["id"])
    assert second_row["invocation"]["cache_hit"] is True
    assert second_row["config_id"] == row["config_id"]
    assert restarted.cancel(second["id"])["status"] == "completed"


def test_second_instance_preserves_active_jobs(monkeypatch, tmp_path):
    import subprocess

    control = use_probe(monkeypatch, tmp_path)
    jobs = Jobs()
    try:
        running = jobs.submit({"settings": {"steps": 2}})
        wait_for((control / "observed").exists)
        queued = jobs.submit({"settings": {"steps": 3}})
        manifests = {p: p.read_bytes() for p in jobs.directory.glob("*.json")}
        staging = list(jobs.directory.glob("worker-*"))
        assert staging
        with pytest.raises(RuntimeError, match="Another Studio instance"):
            Jobs()
        check = subprocess.run(
            [sys.executable, "-c", "from studio.jobs import Jobs; Jobs()"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert check.returncode != 0
        assert "Another Studio instance" in check.stderr
        assert {p: p.read_bytes() for p in manifests} == manifests
        assert all(p.is_dir() for p in staging)
        assert jobs.rows[running["id"]]["status"] == "running"
        assert jobs.rows[queued["id"]]["status"] == "submitted"
    finally:
        (control / "release").touch()
        jobs.close(cancel=False)
    assert all(row["status"] == "completed" for row in jobs.history())


def test_startup_failure_releases_directory_ownership(monkeypatch):
    def fail(*args):
        raise OSError("startup failed")

    with monkeypatch.context() as patch:
        patch.setattr(Jobs, "recover", fail)
        with pytest.raises(OSError, match="startup failed"):
            Jobs()
    with monkeypatch.context() as patch:
        patch.setattr("studio.server.ThreadingHTTPServer", fail)
        with pytest.raises(OSError, match="startup failed"):
            make_server()
    jobs = Jobs()
    jobs.close()
    jobs.close()


def test_failed_and_interrupted_jobs(monkeypatch, tmp_path):
    control = use_probe(monkeypatch, tmp_path)
    (control / "fail").touch()
    jobs = Jobs()
    row = jobs.submit({})
    jobs.close(cancel=False)
    assert jobs.history()[0]["error"] == "ValueError: actual solver failure"
    row["status"] = "running"
    jobs.save(row)
    restarted = Jobs()
    try:
        assert restarted.history()[0]["status"] == "failed"
        assert "stopped" in restarted.history()[0]["error"]
        assert restarted.history()[0]["finished_at"]
    finally:
        restarted.close()


def test_missing_and_corrupt_artifacts(tmp_path):
    jobs = Jobs()
    row = jobs.submit({"settings": {"steps": 0}})
    jobs.close(cancel=False)
    artifact = tmp_path / jobs.history()[0]["artifact"]
    artifact.write_text("invalid JSON")
    assert artifacts() == {}
    assert jobs.history()[0]["status"] == "failed"
    assert jobs.history()[0]["id"] == row["id"]


def test_http_catalogue_validation_and_static_files():
    server = make_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def get(path):
        with urlopen(base + path, timeout=10) as response:
            return response.read()

    try:
        catalogue = json.loads(get("/api/catalogue"))
        assert catalogue["methods"][0]["id"] == "vqe"
        assert b"Experiment composer" in get("/")
        assert b"renderComposer" in get("/app.js")
        assert json.loads(get("/api/runs")) == []
        for path in ["/../../pyproject.toml", "/api/runs/unknown"]:
            with pytest.raises(HTTPError) as error:
                get(path)
            assert error.value.code == 404
        request = Request(
            base + "/api/runs", data=b"{}", headers={"Content-Type": "application/json"}
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 403
        request.add_header("X-Studio-Token", catalogue["submission_token"])
        request.data = b'{"settings":{"steps":-1}}'
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 400
        request.data = b'{"settings":{"steps":0}}'
        with urlopen(request) as response:
            assert response.status == 202
            submitted = json.load(response)
        assert submitted["status"] == "submitted"
        cancel_url = base + f"/api/runs/{submitted['id']}/cancel"
        with pytest.raises(HTTPError) as error:
            urlopen(Request(cancel_url, method="POST"))
        assert error.value.code == 403
        headers = {"X-Studio-Token": catalogue["submission_token"]}
        with urlopen(Request(cancel_url, method="POST", headers=headers)) as response:
            cancelled = json.load(response)
        assert cancelled["status"] in {"cancelled", "completed"}
        with urlopen(Request(cancel_url, method="POST", headers=headers)) as response:
            assert json.load(response) == cancelled
        with pytest.raises(HTTPError) as error:
            urlopen(
                Request(
                    base + "/api/runs/unknown/cancel", method="POST", headers=headers
                )
            )
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        server.jobs.close(cancel=False)
        thread.join()


def test_replaced_artifact_is_not_presented_as_original_result(tmp_path):
    jobs = Jobs()
    jobs.submit({"settings": {"steps": 0}})
    jobs.close(cancel=False)
    path = tmp_path / jobs.history()[0]["artifact"]
    record = json.loads(path.read_text())
    record["result"]["energy"] = -99.0
    path.write_text(json.dumps(record))
    row = jobs.history()[0]
    assert row["status"] == "failed"
    assert "changed" in row["error"]
    assert "result" not in row


def test_adapt_catalogue_and_adapter_defaults(monkeypatch):
    from vqe.adapt import run_adapt_vqe

    kwargs = adapter.to_kwargs({"method": "adapt_vqe"})
    assert kwargs["basis"] == "sto-3g"
    assert "ansatz_name" not in kwargs
    for name, value in kwargs.items():
        if name != "plot":
            assert value == inspect.signature(run_adapt_vqe).parameters[name].default
    calls = []

    def callback(event):
        pass

    monkeypatch.setattr(adapter, "run_adapt_vqe", lambda **kw: calls.append(kw) or {})
    adapter.execute({"method": "adapt_vqe"}, progress_callback=callback)
    assert calls == [{**kwargs, "progress_callback": callback}]
    for settings in (
        {"steps": 2},
        {"ansatz": "UCCSD"},
        {"pool": "invalid"},
        {"inner_stepsize": None},
        {"max_ops": -1},
        {"grad_tol": -1},
    ):
        with pytest.raises(ValueError):
            adapter.normalize({"method": "adapt_vqe", "settings": settings})


def test_adapt_jobs_artifacts_and_rerun_cache():
    jobs = Jobs()
    first = jobs.submit(
        {"method": "adapt_vqe", "settings": {"max_ops": 1, "inner_steps": 2}}
    )
    jobs.close(cancel=False)
    row = jobs.history()[0]
    assert row["id"] == first["id"]
    assert row["status"] == "completed", row.get("error")
    assert row["method"] == "adapt_vqe"
    assert row["resolved_config"]["adapt_pool"] == "uccsd"
    assert row["result"]["selected_operators"]
    scores = row["result"]["pool_scores"][0]
    winner = max(scores, key=lambda op: op["magnitude"])
    assert winner["magnitude"] == row["result"]["max_gradients"][0]
    assert {k: winner[k] for k in ("kind", "wires")} == row["result"][
        "selected_operators"
    ][0]
    assert row["invocation"]["cache_hit"] is False
    restarted = Jobs()
    restarted.submit(row["config"])
    restarted.close(cancel=False)
    assert restarted.history()[0]["invocation"]["cache_hit"] is True
    assert all(r["method"] == "adapt_vqe" for r in artifacts().values())


@pytest.mark.parametrize(
    "method, settings",
    [("vqe", {"steps": 2}), ("adapt_vqe", {"max_ops": 1, "inner_steps": 2})],
)
def test_live_observations_are_visible_and_not_persisted(
    monkeypatch, tmp_path, method, settings
):
    control = use_probe(monkeypatch, tmp_path)
    jobs = Jobs()
    try:
        submitted = jobs.submit({"method": method, "settings": settings})
        wait_for((control / "observed").exists)
        row = wait_for(
            lambda: next(
                (
                    r
                    for r in jobs.history()
                    if r.get("progress", {}).get("iteration") == 1
                ),
                None,
            )
        )
        assert row["status"] == "running"
        assert "result" not in row
        assert len(row["progress"]["energies"]) == 2
        assert "progress" not in json.loads(
            (jobs.directory / f"{submitted['id']}.json").read_text()
        )
    finally:
        (control / "release").touch()
        jobs.close(cancel=False)
    row = jobs.history()[0]
    assert row["status"] == "completed", row.get("error")
    assert "progress" not in row


def test_cancel_queue_running_and_restart(monkeypatch, tmp_path):
    control = use_probe(monkeypatch, tmp_path)
    # Existing scientific artifacts must survive cancellation byte-for-byte.
    adapter.execute({"settings": {"steps": 0}})
    existing = {p: p.read_bytes() for p in (tmp_path / "results/vqe").glob("*.json")}
    jobs = Jobs()
    try:
        running = jobs.submit({"settings": {"steps": 2}})
        wait_for((control / "observed").exists)
        process = jobs.processes[running["id"]]
        queued = jobs.submit({"settings": {"steps": 3}})
        next_run = jobs.submit({"settings": {"steps": 0}})
        cancelled = jobs.cancel(queued["id"])
        assert cancelled["status"] == "cancelled"
        assert "started_at" not in cancelled
        assert jobs.cancel(queued["id"]) == cancelled
        assert jobs.cancel(running["id"])["status"] == "cancelled"
        wait_for(lambda: process.poll() is not None)
        jobs.close(cancel=False)
        rows = {r["id"]: r for r in jobs.history()}
        assert rows[next_run["id"]]["status"] == "completed"
        for run in (running, queued):
            row = rows[run["id"]]
            assert row["status"] == "cancelled"
            assert row["cancelled_at"] and row["finished_at"]
            assert "result" not in row and "progress" not in row
        assert {p: p.read_bytes() for p in existing} == existing
        assert len(artifacts()) == 1
        assert not list(jobs.directory.glob("worker-*"))
    finally:
        jobs.close()
    restarted = Jobs()
    try:
        assert sum(r["status"] == "cancelled" for r in restarted.history()) == 2
        with pytest.raises(KeyError):
            restarted.cancel("unknown")
    finally:
        restarted.close()


def test_shutdown_cancels_and_rejects_new_work(monkeypatch, tmp_path):
    control = use_probe(monkeypatch, tmp_path)
    jobs = Jobs()
    jobs.submit({"settings": {"steps": 2}})
    wait_for((control / "observed").exists)
    jobs.submit({"settings": {"steps": 3}})
    started = time.monotonic()
    jobs.close()
    assert time.monotonic() - started < 5
    assert all(r["status"] == "cancelled" for r in jobs.history())
    assert artifacts() == {}
    assert not jobs.processes
    with pytest.raises(ValueError, match="shutting down"):
        jobs.submit({})


def test_cancellation_wins_before_artifact_publication(monkeypatch):
    from studio.history import artifact_digest

    ready, release = threading.Event(), threading.Event()

    def pause_before_commit(record):
        ready.set()
        assert release.wait(30)
        return artifact_digest(record)

    monkeypatch.setattr("studio.jobs.artifact_digest", pause_before_commit)
    jobs = Jobs()
    try:
        row = jobs.submit({"settings": {"steps": 0}})
        assert ready.wait(30)
        assert jobs.cancel(row["id"])["status"] == "cancelled"
    finally:
        release.set()
        jobs.close()
    assert artifacts() == {}
    assert jobs.history()[0]["status"] == "cancelled"


def test_abrupt_parent_exit_stops_worker(monkeypatch, tmp_path):
    import os
    import subprocess

    control = use_probe(monkeypatch, tmp_path)
    script = """
import sys, time
import studio.jobs
studio.jobs.WORKER_COMMAND = [sys.executable, '-m', 'studio.tests.worker_probe']
jobs = studio.jobs.Jobs()
jobs.submit({'settings': {'steps': 2}})
time.sleep(120)
"""
    parent = subprocess.Popen([sys.executable, "-c", script])
    try:
        wait_for((control / "observed").exists)
        worker_pid = int((control / "observed").read_text())
        parent.kill()
        parent.wait(timeout=5)

        def worker_stopped():
            try:
                os.kill(worker_pid, 0)
            except ProcessLookupError:
                return True
            # Linux may retain an orphan zombie until init reaps it.
            stat = Path(f"/proc/{worker_pid}/stat")
            return stat.exists() and stat.read_text().split()[2] == "Z"

        wait_for(worker_stopped, timeout=10)
        restarted = Jobs()
        try:
            assert restarted.history()[0]["status"] == "failed"
            assert artifacts() == {}
            assert not list(restarted.directory.glob("worker-*"))
        finally:
            restarted.close()
    finally:
        if parent.poll() is None:
            parent.kill()
        parent.wait()


def test_studio_refinement_preserves_state_and_provenance():
    from studio.adapter import execute, normalize, refinement_kwargs
    from studio.history import artifacts, find_artifact

    config = normalize({"settings": {"steps": 1}})
    source = execute(config)
    name = find_artifact(config, source)
    row = artifacts()[name]
    request = normalize(
        {
            "method": "varqite",
            "settings": {"steps": 0},
            "refinement": {"artifact": name, "digest": row["artifact_digest"]},
        }
    )
    result = execute(request)
    assert result["energy"] == pytest.approx(source["energy"], abs=1e-10)
    assert (
        result["initialization"]["provenance"].items() >= request["refinement"].items()
    )
    assert artifacts()[find_artifact(request, result)]["method"] == "varqite"
    assert execute(request)["cache_hit"]
    request["problem"]["mapping"] = "parity"
    with pytest.raises(ValueError, match="same resolved"):
        refinement_kwargs(request)


def test_studio_varqite_jobs():
    from studio.jobs import Jobs

    jobs = Jobs()
    submitted = jobs.submit({"method": "varqite", "settings": {"steps": 0}})
    jobs.close(cancel=False)
    row = next(r for r in jobs.history() if r["id"] == submitted["id"])
    assert row["status"] == "completed", row.get("error")
    assert row["result"]["termination"]["reason"] == "budget_exhausted"
    assert row["artifact"].startswith("results/qite/")


def test_lih_preview_and_saved_fingerprint():
    from common.problem import problem_metadata, resolve_problem

    from common.units import convert_length

    # Cross_Method_Comparison.ipynb uses registry LiH at 1.6 Å with CAS(2,2).
    notebook = resolve_problem(molecule="LiH", active_electrons=2, active_orbitals=2)
    config = adapter.normalize(
        {
            "problem": {
                "molecule": "LiH",
                "bond_length": 1.6,
                "active_electrons": 2,
                "active_orbitals": 2,
            },
            "settings": {"steps": 1},
        }
    )
    preview = adapter.preview(config)
    assert preview == problem_metadata(notebook)
    bohr = {
        **config["problem"],
        "unit": "bohr",
        "bond_length": convert_length(1.6, from_unit="angstrom", to_unit="bohr"),
    }
    assert adapter.preview({"problem": bohr})["hamiltonian"] == preview["hamiltonian"]
    run = adapter.execute(config)
    artifact = artifacts()[find_artifact(config, run)]
    assert artifact["resolved_config"]["hamiltonian"] == preview["hamiltonian"]
    assert preview["num_qubits"] == 4


@pytest.mark.parametrize("method", ["vqe", "varqite"])
def test_qpe_source_validation_and_native_cache(method):
    source_config = adapter.normalize({"method": method, "settings": {"steps": 1}})
    source = adapter.execute(source_config)
    name = find_artifact(source_config, source)
    ref = {"artifact": name, "digest": artifacts()[name]["artifact_digest"]}
    cfg = adapter.normalize(
        {
            "method": "qpe",
            "preparation": ref,
            "settings": {"shots": None, "n_ancilla": 2},
        }
    )
    first = adapter.execute(cfg)
    assert first["preparation"]["method"] == method
    assert artifacts()[find_artifact(cfg, first)]["result"]["probs"] == first["probs"]
    assert adapter.execute(cfg)["cache_hit"]
    cfg["problem"]["mapping"] = "parity"
    with pytest.raises(ValueError, match="mapping differs"):
        adapter.execute(cfg)
    cfg["preparation"]["digest"] = "changed"
    with pytest.raises(ValueError, match="missing or changed"):
        adapter.execute(cfg)


@pytest.mark.parametrize(
    ("problem", "electrons", "qubits"),
    [
        ({"molecule": "He"}, 2, 2),
        ({"molecule": "OH"}, 9, 12),
        ({"molecule": "N2"}, 6, 12),
        ({"molecule": "H2O"}, 10, 14),
        ({"molecule": "H4_RECTANGLE", "aspect_ratio": 2.0}, 4, 8),
        ({"molecule": "LiH", "active_electrons": 2, "active_orbitals": 2}, 2, 4),
    ],
)
def test_register_preview(problem, electrons, qubits):
    config = {"problem": problem}
    preview = adapter.register_preview(config)
    assert preview["active_electrons"] == electrons
    assert preview["active_orbitals"] == qubits // 2
    assert preview["num_qubits"] == qubits
    if "aspect_ratio" in problem:
        coords = adapter.to_kwargs(config)["coordinates"]
        assert np.allclose(coords, preview["geometry"])
        assert coords[2, 0] / coords[2, 1] == pytest.approx(problem["aspect_ratio"])


@pytest.mark.parametrize("model", ["TFIM", "Hubbard dimer"])
def test_model_vqe_artifact_and_cache(model):
    config = adapter.normalize({"problem": {"model": model}, "settings": {"steps": 1}})
    assert adapter.register_preview(config) == {"model": model, "num_qubits": 4}
    first = adapter.execute(config)
    name = find_artifact(config, first)
    assert artifacts()[name]["resolved_config"]["molecule"] == model
    assert adapter.execute(config)["cache_hit"]
    with pytest.raises(ValueError):
        adapter.normalize({"problem": {"model": model, "molecule": "H2"}})


def test_varqrte_replay_and_cache():
    from studio.trajectory import saved_trajectory

    request = adapter.normalize(
        {"method": "varqrte", "settings": {"steps": 2, "dt": 0.125}}
    )
    result = adapter.execute(request)
    row = artifacts()[find_artifact(request, result)]
    assert row["method"] == "varqrte"
    replay = saved_trajectory(row)
    states = np.array(replay["states_real"]) + 1j * np.array(replay["states_imag"])
    np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1)
    np.testing.assert_allclose(states[-1].real, result["final_state_real"])
    np.testing.assert_allclose(states[-1].imag, result["final_state_imag"])
    assert replay["times_au"] == [0, 0.125, 0.25]
    np.testing.assert_allclose(replay["variational"]["energy_Ha"], result["energies"])
    np.testing.assert_allclose(
        replay["exact"]["energy_Ha"], result["energies"][0], atol=1e-10
    )
    assert replay["fidelity"][0] == pytest.approx(1)
    assert replay["max_drift_Ha"] == pytest.approx(
        max(abs(e - result["energies"][0]) for e in result["energies"])
    )
    assert adapter.execute(request)["cache_hit"]
    row["result"]["energies"][1] += 0.1
    with pytest.raises(ValueError, match="energies disagree"):
        saved_trajectory(row)
    with pytest.raises(ValueError, match="dt"):
        adapter.normalize({"method": "varqrte", "settings": {"dt": 0}})


def test_spectrum_replay_matches_published_runs():
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "studio/spectrum.json").read_text())
    table = root / "notebooks/benchmarks/_artifacts/tables/excited_state_spectrum.csv"
    with table.open(newline="") as stream:
        published = {
            (r["molecule"], int(r["steps"]), int(r["seed"]), r["method"]): r
            for r in csv.DictReader(stream)
        }
    assert len(published) == 72
    for molecule, system in data.items():
        assert len(system["levels"]) == 4
        assert system["levels"][1]["oscillator_strength"] < 1e-10
        assert system["levels"][2]["oscillator_strength"] > 0.01
        for row in system["rows"]:
            reference = published.pop(
                (molecule, row["steps"], row["seed"], row["method"])
            )
            assert row["gap_Ha"] == pytest.approx(float(reference["gap_Ha"]), abs=1e-8)
            assert sum(row["overlaps"]) == pytest.approx(row["sector_weight"])
            if reference["assignment"] != "unverified":
                assert row["assignment"] == reference["assignment"]
            if row["method"] == "LR-VQE":
                assert row["assignment"] == "E1"
            if row["method"] == "EOM-VQE":
                assert row["assignment"] == "unverified"
    assert not published


def test_gallery_replay_samples():
    import pennylane as qml
    from studio import replays

    data = json.loads(Path(replays.__file__).with_name("replays.json").read_text())
    scan = np.array(data["scan"])
    assert np.all(np.diff(scan[:, 0]) > 0)
    assert np.all(scan[:, 1] <= scan[:, 2])
    assert scan[scan[:, 1].argmin(), 0] == pytest.approx(0.74)
    h = replays.matrix(0.74)
    prep = data["preparation"]
    assert prep["reference"] == pytest.approx(np.linalg.eigvalsh(h)[0])
    for energies in prep["vqe"].values():
        assert len(energies) == len(prep["times"])
        assert energies[0] == pytest.approx(prep["energies"][0])
        assert prep["reference"] <= min(energies) < energies[0]
    assert prep["ground"][0] == pytest.approx(prep["exact_ground"][0])
    assert prep["ground"][-1] > 0.999
    assert np.all(np.diff(prep["exact_ground"]) >= 0)
    assert np.all(np.diff(prep["exact_energies"]) <= 0)
    for path in data["landscape"]["paths"]:
        for a, b, energy in path[::10]:
            state = qml.matrix(qml.SingleExcitation(a, [0, 2]), wire_order=range(4))[
                :, 12
            ]
            state = qml.matrix(qml.DoubleExcitation(b, range(4))) @ state
            assert energy == pytest.approx(np.vdot(state, h @ state).real, abs=1e-7)
    dynamics = data["dynamics"]
    states = np.array(dynamics["states_real"]) + 1j * np.array(dynamics["states_imag"])
    assert states.shape == (len(dynamics["times_au"]), 16)
    probabilities = abs(states) ** 2
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_allclose(
        2 * probabilities[:, :8].sum(axis=1) - 1,
        dynamics["variational"]["Z0"],
        atol=1e-10,
    )
