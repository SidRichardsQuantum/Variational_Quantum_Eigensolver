"""Optional real-browser check: python -m studio.tests.browser_smoke.

Requires Playwright and Chromium in the developer environment only.
"""

import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

from studio.server import make_server


def main():
    with tempfile.TemporaryDirectory(prefix="vqe-studio-browser-") as directory:
        os.environ["VQE_PENNYLANE_DATA_DIR"] = directory
        os.environ.pop("VQE_TEST_MODE", None)
        control = Path(directory) / "control"
        control.mkdir()
        os.environ["STUDIO_TEST_CONTROL"] = str(control)
        observer_patch = patch(
            "studio.jobs.WORKER_COMMAND",
            [sys.executable, "-m", "studio.tests.worker_probe"],
        )
        observer_patch.start()
        server = make_server(port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                page = browser.new_page(viewport={"width": 1440, "height": 1100})
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(f"http://127.0.0.1:{server.server_port}")
                expect(page.locator("#connection")).to_have_text("Python connected")
                page.get_by_role("link", name="Simulation replay").click()
                page.get_by_role("button", name="Lowest sampled energy").click()
                expect(page.locator(".transport output")).to_contain_text("0.74 Å")
                page.get_by_role("button", name="VQE convergence").click()
                expect(page.locator("#scene polyline")).to_have_count(3)
                page.get_by_label("Replay frame", exact=True).press("End")
                expect(page.locator(".sample")).to_contain_text("above ground")
                page.get_by_role("button", name="Imaginary time").click()
                ground = page.get_by_label("VarQITE ground weight")
                assert float(ground.get_attribute("value")) < 0.5
                page.get_by_label("Replay frame", exact=True).press("End")
                assert float(ground.get_attribute("value")) > 0.999
                page.get_by_role("button", name="Real-time dynamics").click()
                expect(page.locator(".time-charts circle")).to_have_count(7)
                page.get_by_role("button", name="Play", exact=True).click()
                expect(page.get_by_label("Replay frame", exact=True)).not_to_have_value(
                    "0"
                )
                page.get_by_role("button", name="Pause").click()
                page.get_by_role("button", name="Circuit growth").click()
                page.get_by_role("button", name="Next").click()
                expect(page.locator(".scores")).to_contain_text("✓")
                page.get_by_label("Replay frame", exact=True).press("End")
                expect(page.locator(".circuit circle")).to_have_count(16)
                page.get_by_role("button", name="3D landscape").click()
                expect(page.locator("canvas")).to_be_visible()
                page.get_by_label("Rotate surface").press("Home")
                page.get_by_label("Replay frame", exact=True).press("End")
                expect(page.locator(".transport output")).to_contain_text("Step 50")
                page.get_by_role("button", name="Quantum state").click()
                expect(page.locator(".basis-grid progress")).to_have_count(16)
                page.get_by_role("link", name="Experiment composer").click()
                page.get_by_role("link", name="Compare spectra").click()
                expect(page.locator("#methods tr")).to_have_count(6)
                expect(page.locator("#detail")).to_contain_text("LR-VQE · E1")
                page.get_by_role("button", name="EOM-VQE").click()
                expect(page.locator("#detail")).to_contain_text("unverified")
                expect(page.locator("#detail")).to_contain_text("differs")
                requests = []
                page.on("request", lambda request: requests.append(request.url))
                page.select_option("#molecule", "LiH")
                page.select_option("#seed", "2")
                page.select_option("#steps", "30")
                page.select_option("#axis", "gap")
                expect(page.locator("#chart")).to_contain_text("E0 · 0.000000")
                expect(page.locator("#methods")).to_contain_text("mixed")
                assert not any("/api/" in url for url in requests)
                with page.expect_download() as download:
                    page.locator("#export").click()
                comparison = json.loads(download.value.path().read_text())
                assert comparison["molecule"] == "LiH"
                assert len(comparison["rows"]) == 6
                assert all(
                    row["steps"] == 30 and row["seed"] == 2
                    for row in comparison["rows"]
                )
                page.get_by_role("link", name="Experiment composer").click()
                page.get_by_role(
                    "link", name="Explore the H₂ excitation replay"
                ).click()
                assignment = page.locator("#assignment")
                expect(assignment).to_contain_text("E3 with 0.0% overlap")
                expect(page.locator("#comparison")).to_contain_text("-0.532479")
                exchanges = page.get_by_label("Include exchange operators")
                exchanges.check()
                expect(assignment).to_contain_text("E1 with 100.0% overlap")
                expect(page.locator("#spectrum .found")).to_contain_text("E1 · target")
                exchanges.uncheck()
                expect(page.locator("#spectrum .found")).to_contain_text("E3")
                page.get_by_role("link", name="Experiment composer").click()
                expect(page.locator("#fields label")).to_have_count(10)
                expect(page.locator('[name="settings.steps"]')).to_have_value("75")
                expect(page.locator('[name="problem.basis"]')).to_have_value("sto-3g")
                molecule = page.locator('[name="problem.molecule"]')
                for name, counts in [
                    ("He", "2 active electrons · 1 spatial orbital · 2 qubits"),
                    ("OH", "9 active electrons · 6 spatial orbitals · 12 qubits"),
                    (
                        "H4_RECTANGLE",
                        "4 active electrons · 4 spatial orbitals · 8 qubits",
                    ),
                ]:
                    molecule.select_option(name)
                    if name == "H4_RECTANGLE":
                        page.get_by_label("Rectangle aspect ratio").fill("2")
                    page.get_by_role("button", name="Preview problem").click()
                    expect(page.locator("#preview-result")).to_contain_text(counts)
                molecule.select_option("H2")
                step_size = page.locator('[name="settings.stepsize"]')
                optimizer = page.locator('[name="settings.optimizer"]')
                expect(step_size).to_have_value("0.15")
                optimizer.select_option("RMSProp")
                expect(step_size).to_have_value("0.01")
                step_size.fill("0.3")
                optimizer.select_option("Adam")
                expect(step_size).to_have_value("0.3")
                step_size.fill("")
                page.locator('[name="settings.steps"]').focus()
                expect(step_size).to_have_value("0.15")
                page.locator('[name="problem.molecule"]').select_option("LiH")
                page.locator("#method").select_option("adapt_vqe")
                expect(page.locator('[name="problem.molecule"]')).to_have_value("LiH")
                expect(page.locator('[name="settings.inner_stepsize"]')).to_have_value(
                    "0.2"
                )
                page.locator("#method").select_option("vqe")
                expect(page.locator('[name="problem.molecule"]')).to_have_value("LiH")
                page.locator('[name="problem.molecule"]').select_option("H2")
                page.locator('[name="settings.steps"]').fill("2")
                page.locator("#run").click()
                expect(page.locator(".card")).to_contain_text(
                    "Live computed observations", timeout=120000
                )
                page.locator(".card").get_by_role(
                    "button", name="View", exact=True
                ).click()
                expect(page.locator("#detail-progress")).to_contain_text(
                    "Current energy"
                )
                expect(page.locator(".card progress")).to_have_attribute("value", "50")
                expect(page.locator("#detail-progress progress")).to_have_attribute(
                    "value", "50"
                )
                expect(page.locator("#detail-progress")).to_contain_text("50%")
                (control / "release").touch()
                expect(page.locator("#detail-content")).to_contain_text(
                    "Completed iterations", timeout=120000
                )
                page.locator("#close").click()
                expect(page.locator(".card .completed")).to_have_count(
                    1, timeout=120000
                )
                expect(page.locator(".card svg")).to_have_count(1)
                page.locator(".card").get_by_role(
                    "button", name="View", exact=True
                ).click()
                expect(page.locator("dialog")).to_be_visible()
                expect(page.locator("#detail-content")).to_contain_text(
                    "Completed iterations"
                )
                page.get_by_role("button", name="Find the first excitation").click()
                diagnostics = page.locator("#source-diagnostics")
                expect(diagnostics.locator("dd")).to_have_count(8)
                expect(diagnostics.locator("dd").nth(0)).to_have_text("N = 2, Mₛ = 0")
                values = diagnostics.locator("dd").all_text_contents()
                reference, prepared, error = [
                    float(value.split()[0]) for value in values[1:4]
                ]
                assert abs(reference - (-1.137270)) < 5e-7
                assert values[3].endswith(" mHa")
                assert abs(error - 1000 * abs(prepared - reference)) < 0.005
                assert [float(x) for x in values[4:7]] == [2, 0, 0]
                assert values[7] == "100.0%"
                expect(page.locator("#assignment")).to_contain_text(
                    "0.0% overlap with E1"
                )
                expect(page.locator("#spectrum .energy-marker")).to_have_count(4)
                alpha = page.get_by_label("X₀X₂ (α spin)")
                beta = page.get_by_label("X₁X₃ (β spin)")
                alpha.check()
                assignment = page.locator("#assignment")
                expect(assignment).to_contain_text("X₀X₂ · State 1")
                expect(assignment).to_contain_text("Retained rank: 3")
                beta.check()
                expect(page.locator("#assignment")).to_contain_text(
                    "100.0% overlap with E1"
                )
                alpha.uncheck()
                expect(assignment).to_contain_text("X₁X₃ · State 1")
                expect(assignment).to_contain_text("Retained rank: 3")
                beta.uncheck()
                expect(assignment).to_contain_text("Original · State 1")
                expect(page.locator("#comparison")).to_contain_text("Retained rank")
                page.get_by_role("link", name="View source VQE run").click()
                expect(page.locator("dialog")).to_be_visible()
                with page.expect_download() as download:
                    page.get_by_role("button", name="Export JSON").click()
                payload = json.loads(Path(download.value.path()).read_text())
                assert payload["result"]["num_qubits"] == 4
                assert len(payload["result"]["energies"]) == 3
                assert payload["invocation"]["cache_hit"] is False
                page.locator("#detail-content").get_by_role(
                    "button", name="Re-run", exact=True
                ).click()
                expect(page.locator('[name="settings.steps"]')).to_have_value("2")
                expect(page.locator('[name="settings.stepsize"]')).to_have_value("0.15")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    2, timeout=120000
                )
                first = page.locator(".card").first
                expect(first.locator("dd").filter(has_text="Yes")).to_have_count(1)
                page.reload()
                expect(page.locator(".card .completed")).to_have_count(2)
                page.locator(".compare-choice input").nth(0).check()
                page.locator(".compare-choice input").nth(1).check()
                page.locator("#compare").click()
                expect(page.locator("#detail-title")).to_have_text(
                    "Experiment comparison"
                )
                expect(page.locator("#detail-content polyline")).to_have_count(2)
                expect(page.locator("#detail-content")).to_contain_text(
                    "Requested and resolved configurations are identical"
                )
                page.locator("#close").click()
                page.locator("#method").select_option("adapt_vqe")
                expect(page.locator("#fields label")).to_have_count(10)
                page.locator('[name="settings.max_ops"]').fill("1")
                page.locator('[name="settings.inner_steps"]').fill("2")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    3, timeout=120000
                )
                adapt = page.locator(".card").filter(
                    has=page.get_by_role("heading", name="H2 / ADAPT-VQE")
                )
                adapt.get_by_role("button", name="View", exact=True).click()
                expect(page.locator("#detail-content")).to_contain_text(
                    "Selected operators"
                )
                page.locator("#detail-content").get_by_role(
                    "button", name="Re-run", exact=True
                ).click()
                expect(page.locator("#method")).to_have_value("adapt_vqe")
                expect(page.locator('[name="settings.max_ops"]')).to_have_value("1")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    4, timeout=120000
                )
                expect(
                    page.locator(".card").first.locator("dd").filter(has_text="Yes")
                ).to_have_count(1)
                page.locator(".card").first.locator(".compare-choice input").check()
                page.locator("#compare").click()
                expect(page.locator("#detail-content")).to_contain_text(
                    "Iteration counts have different meanings"
                )
                expect(page.locator("#detail-content figure")).to_have_count(2)
                page.screenshot(path="/tmp/vqe-studio-comparison.png", full_page=True)
                page.set_viewport_size({"width": 390, "height": 844})
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= window.innerWidth"
                )
                page.locator("#close").click()
                page.set_viewport_size({"width": 1440, "height": 1100})
                # Hold a real calculation, cancel its queued successor, then itself.
                (control / "release").unlink()
                page.locator("#method").select_option("vqe")
                page.locator('[name="settings.steps"]').fill("10")
                page.locator("#run").click()
                active = page.locator(".card").first
                expect(active).to_contain_text(
                    "Live computed observations", timeout=120000
                )
                page.locator('[name="settings.steps"]').fill("11")
                page.locator("#run").click()
                queued = page.locator(".card").first
                expect(queued.locator(".pill")).to_have_text("submitted")
                queued.get_by_role("button", name="Cancel", exact=True).click()
                expect(queued.locator(".pill")).to_have_text("cancelled")
                running = page.locator(".card").filter(
                    has=page.locator(".pill.running")
                )
                running.get_by_role("button", name="View", exact=True).click()
                page.locator("#detail-content").get_by_role(
                    "button", name="Cancel", exact=True
                ).click()
                expect(page.locator("#detail-content > .eyebrow")).to_have_text(
                    "VQE · cancelled"
                )
                page.locator("#close").click()
                page.reload()
                expect(page.locator(".card .cancelled")).to_have_count(2)
                expect(page.locator(".card .completed")).to_have_count(4)
                (control / "release").touch()
                page.locator('[name="settings.steps"]').fill("0")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    5, timeout=120000
                )
                # Refine the completed zero-step VQE, compare its source, and re-run.
                page.locator(".card").first.get_by_role(
                    "button", name="View", exact=True
                ).click()
                page.get_by_role(
                    "button", name="Refine with VarQITE", exact=True
                ).click()
                expect(page.locator("#method")).to_have_value("varqite")
                expect(page.locator("#initialization")).to_contain_text(
                    "Refining VQE source"
                )
                expect(page.locator('[name="problem.mapping"]')).to_be_disabled()
                expect(page.locator('[name="settings.ansatz"]')).to_be_disabled()
                page.locator('[name="settings.steps"]').fill("2")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    6, timeout=120000
                )
                page.locator(".card").first.get_by_role(
                    "button", name="View", exact=True
                ).click()
                expect(page.locator("#detail-content")).to_contain_text(
                    "Combined VQE + VarQITE compute runtime"
                )
                expect(page.locator("#detail-content")).to_contain_text(
                    "imaginary-time update"
                )
                with page.expect_download() as download:
                    page.get_by_role("button", name="Export JSON").click()
                refined = json.loads(Path(download.value.path()).read_text())
                assert refined["result"]["initialization"]["source"] == "supplied"
                assert (
                    abs(
                        refined["result"]["energies"][0]
                        - refined["result"]["initialization"]["provenance"]["energy"]
                    )
                    < 1e-9
                )
                page.get_by_role(
                    "button", name="Compare with source", exact=True
                ).click()
                expect(page.locator("#detail-title")).to_have_text(
                    "Experiment comparison"
                )
                expect(page.locator("#detail-content")).to_contain_text(
                    "Combined VQE + VarQITE"
                )
                expect(page.locator("#detail-content")).not_to_contain_text(
                    "Different or incomplete resolved problems"
                )
                page.screenshot(path="/tmp/vqe-studio-refinement.png", full_page=True)
                page.locator("#close").click()
                page.locator(".card").first.get_by_role(
                    "button", name="View", exact=True
                ).click()
                page.locator("#detail-content").get_by_role(
                    "button", name="Re-run", exact=True
                ).click()
                expect(page.locator("#initialization")).to_contain_text(
                    "Refining VQE source"
                )
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    7, timeout=120000
                )
                expect(
                    page.locator(".card").first.locator("dd").filter(has_text="Yes")
                ).to_have_count(1)
                page.get_by_role(
                    "button", name="Start independently", exact=True
                ).click()
                expect(page.locator('[name="problem.mapping"]')).to_be_enabled()
                page.locator('[name="settings.steps"]').fill("0")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    8, timeout=120000
                )
                page.reload()
                expect(page.locator(".card .completed")).to_have_count(8)
                page.screenshot(path="/tmp/vqe-studio-desktop.png", full_page=True)
                page.set_viewport_size({"width": 390, "height": 844})
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= window.innerWidth"
                )
                page.screenshot(path="/tmp/vqe-studio-mobile.png", full_page=True)
                page.locator("#method").select_option("vqe")
                page.locator('[name="problem.molecule"]').select_option("LiH")
                for name, value in (
                    ("bond_length", "1.6"),
                    ("active_electrons", "2"),
                    ("active_orbitals", "2"),
                ):
                    page.locator(f'[name="problem.{name}"]').fill(value)
                page.get_by_role("button", name="Preview problem").click()
                expect(page.locator("#preview-result")).to_contain_text(
                    "1.600000 angstrom · 2 active electrons · 2 spatial orbitals · 4 qubits",
                    timeout=120000,
                )
                page.locator('[name="settings.steps"]').fill("1")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    9, timeout=120000
                )
                page.reload()
                page.locator(".card").first.get_by_role(
                    "button", name="View", exact=True
                ).click()
                expect(
                    page.get_by_role("heading", name="LiH permanent dipole")
                ).to_be_visible(timeout=120000)
                with page.expect_download() as dipole_download:
                    page.get_by_role("button", name="Export JSON").click()
                dipole = json.loads(Path(dipole_download.value.path()).read_text())[
                    "lih_dipole"
                ]
                assert dipole["axis"] == "Li to H" and dipole["unit"] == "debye"
                assert dipole["total"] < 0 and dipole["active_electronic"] < 0
                assert abs(dipole["frozen_core"] - 0.01029893) < 1e-6
                assert abs(dipole["nuclear"] - 7.68512754) < 1e-6
                assert (dipole["active_electrons"], dipole["active_orbitals"]) == (2, 2)
                assert abs(dipole["bond_length_angstrom"] - 1.6) < 1e-10
                assert (
                    abs(
                        dipole["total"]
                        - sum(
                            dipole[k]
                            for k in ("active_electronic", "frozen_core", "nuclear")
                        )
                    )
                    < 1e-10
                )
                page.locator("#detail-content").get_by_role(
                    "button", name="Re-run", exact=True
                ).click()
                expect(page.locator('[name="problem.bond_length"]')).to_have_value(
                    "1.6"
                )
                expect(page.locator('[name="problem.unit"]')).to_have_value("angstrom")
                expect(page.locator('[name="problem.active_electrons"]')).to_have_value(
                    "2"
                )
                expect(page.locator('[name="problem.active_orbitals"]')).to_have_value(
                    "2"
                )
                first = page.locator(".card").first
                first.get_by_role("button", name="View", exact=True).click()
                page.get_by_role("button", name="Run QPE from this state").click()
                expect(page.locator('[name="problem.mapping"]')).to_be_disabled()
                page.locator('[name="settings.n_ancilla"]').fill("2")
                page.locator('[name="settings.shots"]').fill("")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    10, timeout=120000
                )
                first.get_by_role("button", name="View", exact=True).click()
                expect(page.locator("#detail-content")).to_contain_text(
                    "VQE probability"
                )
                with page.expect_download() as download:
                    page.get_by_role("button", name="Export JSON").click()
                exported = json.loads(Path(download.value.path()).read_text())
                assert len(exported["result"]["preparation"]["state_sha256"]) == 64
                assert len(exported["config"]["preparation"]["digest"]) == 64
                assert abs(sum(exported["result"]["probs"].values()) - 1) < 1e-9

                # Replay an incompatible request with the same verified source.
                invalid = exported["config"]
                invalid["problem"]["mapping"] = "parity"
                token = page.request.get(
                    f"http://127.0.0.1:{server.server_port}/api/catalogue"
                ).json()["submission_token"]
                rejected = page.request.post(
                    f"http://127.0.0.1:{server.server_port}/api/runs",
                    data=invalid,
                    headers={"X-Studio-Token": token},
                )
                assert (
                    rejected.status == 400
                    and "mapping differs" in rejected.json()["error"]
                )
                page.locator("#detail-content").get_by_role(
                    "button", name="Re-run", exact=True
                ).click()
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    11, timeout=120000
                )
                expect(first.locator("dd").filter(has_text="Yes")).to_have_count(1)
                page.get_by_role("button", name="Use Hartree–Fock start").click()
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    12, timeout=120000
                )
                if page.locator("#clear-comparison").is_enabled():
                    page.locator("#clear-comparison").click()
                for card in page.locator(".card").all()[:2]:
                    card.get_by_role("checkbox").check()
                page.locator("#compare").click()
                expect(page.locator("#detail-content")).to_contain_text(
                    "Hartree–Fock probability"
                )
                expect(page.locator("#detail-content")).to_contain_text(
                    "VQE probability"
                )
                page.keyboard.press("Escape")
                page.locator("#method").select_option("vqe")
                page.locator("#system").select_option("model")
                page.locator('[name="problem.sites"]').fill("3")
                page.locator('[name="problem.boundary"]').select_option("periodic")
                page.get_by_role("button", name="Preview problem").click()
                expect(page.locator("#preview-result")).to_have_text("TFIM · 3 qubits")
                page.locator('[name="settings.steps"]').fill("1")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    13, timeout=120000
                )
                page.locator('[name="problem.model"]').select_option("Hubbard dimer")
                expect(page.locator('[name="problem.sites"]')).to_have_count(0)
                page.get_by_role("button", name="Preview problem").click()
                expect(page.locator("#preview-result")).to_have_text(
                    "Hubbard dimer · 4 qubits"
                )
                page.locator("#method").select_option("varqrte")
                page.locator('[name="settings.steps"]').fill("2")
                page.locator('[name="settings.dt"]').fill("0.125")
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    14, timeout=120000
                )
                page.reload()
                first.get_by_role("button", name="View", exact=True).click()
                detail = page.locator("#detail-content")
                expect(detail.locator("figure")).to_have_count(4)
                expect(detail.locator(".basis-grid progress")).to_have_count(16)
                detail.get_by_label("Replay frame", exact=True).press("End")
                expect(detail.locator(".transport output")).to_contain_text("0.25 a.u.")
                expect(detail).to_contain_text("Physical time (a.u.)")
                expect(detail).to_contain_text("⟨Z₀Z₁⟩")
                with page.expect_download() as download:
                    page.get_by_role("button", name="Export JSON").click()
                trajectory = json.loads(Path(download.value.path()).read_text())[
                    "trajectory"
                ]
                assert trajectory["times_au"] == [0, 0.125, 0.25]
                assert abs(trajectory["fidelity"][0] - 1) < 1e-10
                assert len(trajectory["exact"]["Z0"]) == 3
                detail.get_by_role("button", name="Re-run", exact=True).click()
                page.locator("#run").click()
                expect(page.locator(".card .completed")).to_have_count(
                    15, timeout=120000
                )
                expect(first.locator("dd").filter(has_text="Yes")).to_have_count(1)
                assert errors == [], errors
                browser.close()
                print(
                    "Browser smoke passed: VQE/ADAPT/VarQITE/VarQRTE, prepared-state QPE, refinement/source comparison, live progress, queued/running cancellation, comparisons, detail/export, restoration, cache reuse, reload, mobile, no JS errors."
                )
        finally:
            (control / "release").touch()
            server.shutdown()
            server.server_close()
            server.jobs.close()
            thread.join()
            observer_patch.stop()


if __name__ == "__main__":
    main()
