# VQE Experiment Studio

An optional, local web interface for composing, running, inspecting, and reusing
ground-state VQE, ADAPT-VQE, VarQITE, H₂ VarQRTE, and QPE experiments. The scientific Python package remains the
only computational implementation. No generative AI, image generation, frontend
framework, Node runtime, or web dependency is added to `pip install vqe-pennylane`.
The studio runs from a source checkout; it is not installed in the Python wheel.

### Simulation replay

Select **Simulation replay** in the header to open seven recorded examples.
No solver submission is needed. Press **Play**, use **Previous** and **Next**,
or drag the slider. The arrow keys step through frames when the slider has
focus. Speed and loop controls affect playback only.

| View | What to look for |
| --- | --- |
| Bond scan | Compare H₂ Hartree–Fock with a variational double excitation optimised independently at 51 separations. Jump to the lowest sampled energy at 0.74 Å. |
| VQE convergence | Compare Adam and gradient descent against the exact H₂ ground energy. Each trace starts from the same UCCSD parameters. |
| Imaginary time | Watch the ground-state probability grow during VarQITE and compare with exact normalised imaginary-time propagation from the same initial state. |
| Real-time dynamics | Track energy, ⟨Z₀⟩, ⟨Z₀Z₁⟩ and fidelity on one H₂ VarQRTE time grid. The exact reference starts in the same state. |
| Circuit growth | Watch H₄ ADAPT-VQE score the remaining pool, append each chosen excitation and optimise its parameters. The frame axis includes separate scoring frames. |
| 3D landscape | Rotate the H₂ energy surface at 0.74 Å. Two gradient descents on the same circuit approach different stationary points. |
| Quantum state | Inspect the 16 basis probabilities and relative phases of the variational state from the dynamics example. A change of largest component can change the phase reference. |

The VQE and VarQITE examples use H₂ at 0.74 Å with initial UCCSD angles
`[0.8, -0.6, -1.4]`. Adam uses a step size of 0.15 and gradient descent uses
0.35. VarQITE advances by 0.12 atomic units of imaginary time per update.
The exact reference comes from diagonalising the four-qubit Hamiltonian.

**View** on a saved VQE or VarQITE run with multiple samples lets you replay
the energy change relative to its initial value. The exact comparisons are
specific to the recorded examples.

**View** on a completed ADAPT-VQE run replays the saved inner iterations.
New computations include candidate gradient magnitudes in `pool_scores`.
Older caches show the recorded maximum only. Compatible four-qubit H₂
VarQRTE runs show the dynamics and state views together. The exported
`trajectory` includes `states_real` and `states_imag` in wire order 0–3.

Run `python -m studio.replays` to regenerate `studio/replays.json` from a
checkout. This uses temporary solver storage. The bond scan minimises the
expectation of the STO-3G Hamiltonian over a single rotation angle. The
landscape uses the same Hamiltonian at fixed separation and adds a single
excitation before the double excitation. The mesh samples 41 × 41 angle
pairs. Descent evaluates energies directly at each step, so a path can
reach a lower energy than the lowest mesh vertex.

### Compare first excitations

Select **Compare spectra** to inspect recorded H₂ (0.7414 Å) and LiH (1.6 Å)
calculations. Each comparison holds the molecule, Adam updates and seed
fixed across VQD, SSVQE, QSE, LR-VQE, EOM-VQE and EOM-QSE. The exact
reference uses two active electrons in two spatial orbitals at zero spin
projection. The open circle marks the starting energy and the filled circle
marks the reported final energy. Switch to gaps to subtract each method’s
starting energy. **Export comparison** saves all six rows and the exact
reference as JSON.

Each heatmap cell gives the squared overlap with an exact energy level.
A label requires at least 90% of the vector in one level. **Mixed** means
no single level qualifies. **Unverified** means less than 90% sector weight
or a difference above 10⁻⁸ Ha between the reported final energy and the
vector’s energy expectation. Inspect variance to check how closely the
vector approximates an eigenstate. For H₂ at 60 updates, LR-VQE and
EOM-VQE both point to the triplet E1, but the EOM-VQE energy differs from
its vector expectation by about 605 mHa.

Exact oscillator strengths use transitions from E0. Estimated strengths
use the solver's orthogonal initial and final states when available.
Response directions alone do not supply this pair. Values near zero can
reflect numerical roundoff.

The page loads the recorded data once and changes selections locally.
Run `python -m studio.spectrum` from the checkout to regenerate
`studio/spectrum.json` using the solver caches. The original benchmark
tables retain the assignments available when they were published.

### Replay the H₂ operator pools

Open **Explore the H₂ excitation replay** in the Studio header to compare two
recorded QSE runs. Toggle **Include exchange operators** to see which exact
energy level each pool recovers in the two-electron, zero-spin-projection
sector. The comparison reads the published benchmark table and runs locally
without submitting a solver job.

### Find the first excitation from a saved run

In experiment history, open **View** on a completed, noiseless four-qubit H₂
VQE run and select **Find the first excitation**. The preparation summary shows
the reference sector, its exact ground energy in Ha, the saved state’s energy in Ha,
its absolute error in mHa, particle number, spin projection, total spin squared,
and the percentage of the state in that sector. Toggle **X₀X₂ (α spin)** and
**X₁X₃ (β spin)** independently. The table compares all four pools on the same
saved statevector. The chart highlights the selected pool and shows its overlaps. The analysis uses the source artifact’s Pauli Hamiltonian
(coefficients stored to ten decimal places) for QSE and exact diagonalization.
Exchange operators follow the source qubit mapping. The energy plot shows the
second returned QSE energy against the two-electron, zero-spin-projection
spectrum. Overlaps include the full eigenspace at each distinct sector energy.
**View source VQE run** returns to the preparation. The analysis URL includes
its artifact digest so returning to it checks the same preparation.

For a reproducible comparison, choose the registry H₂ geometry, STO-3G,
Jordan–Wigner mapping, UCCSD, Adam, step size 0.15 and seed 0. Leave the
energy-change tolerance empty. Change only the optimizer step count.

| VQE updates | VQE absolute error from sector E0 (mHa) | Original pool rank | Original E1 overlap | Rank with both exchanges | E1 overlap with both exchanges |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.34236 | 2 | 0.0% | 4 | 100.0% |
| 5 | 5.63678 | 2 | 0.0% | 4 | 100.0% |
| 60 | 0.02435 | 2 | 0.0% | 4 | 100.0% |

In all three runs, the original pool's second state was E3 (+0.479836 Ha).
The pool with both exchanges recovered E1 (−0.532479 Ha) even at one VQE update.

Each exchange alone retained rank 3. The two single-exchange calculations
agreed to the precision shown for these preparations.

| VQE updates | X₀X₂ alone, state 1 (Ha) | X₁X₃ alone, state 1 (Ha) | E1 overlap for either | E2 overlap for either |
| ---: | ---: | ---: | ---: | ---: |
| 1 | −0.324099 | −0.324099 | 42.5% | 57.5% |
| 5 | −0.290001 | −0.290001 | 33.1% | 66.9% |
| 60 | −0.311915 | −0.311915 | 39.2% | 60.8% |

The single-exchange result lay between E1 and E2 at every step count.
The 60-step preparation had the smallest ground-state error, yet its
single-exchange E1 overlap was lower than the one-step preparation’s.

## Run in a fresh Codespace

From the repository root, use **Python 3.12** (the package supports 3.10–3.13).
The current default Codespaces `python` may be newer. These commands use the
system Python 3.12 and bootstrap with the existing Codespaces pip, so they also
work when the system `python3.12-venv` / `ensurepip` package is absent:

```bash
/usr/bin/python3.12 -m venv --without-pip .venv-studio
python -m pip --python .venv-studio/bin/python install -e .
export VQE_PENNYLANE_DATA_DIR="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv-studio/bin/python -m studio --host 0.0.0.0 --port 8000
```

Open port **8000** in the Codespaces **Ports** panel and choose **Open in Browser**.
Keep port visibility **Private**. Locally, `python -m studio` defaults to
`http://127.0.0.1:8000`. Only one Studio server may own a data directory at a time.
A second instance is rejected before it can modify jobs or worker files. Stop the
first server or choose another `VQE_PENNYLANE_DATA_DIR` to start a separate instance.
The standard-library server is for a trusted local user, not a public deployment.
Host validation, a per-server submission token, a strict JSON body limit, and
same-origin static assets protect the local submission endpoint. These are not
user authentication or a multi-user job service.

Choose Ground-state VQE, ADAPT-VQE, VarQITE, VarQRTE, or Quantum phase estimation in the method selector. Start with H2 / UCCSD / Adam for VQE. VQE automatically displays the selected optimizer's calibrated step size.
Changing optimizer updates that value while it is automatic; editing it creates
a custom override, and clearing it restores automatic selection. Method changes
load the new solver's defaults while retaining molecule and mapping. Molecule
changes refresh the registry basis and preserve your solver settings. These are
package defaults, not molecule-specific convergence guarantees. The molecule selector is populated directly from
`common.molecules.MOLECULES`. The registry controls basis, geometry, charge,
multiplicity, and active-space defaults; basis is therefore read-only. Other
bases require explicit geometry in the Python API. Some molecule/ansatz
combinations may fail, and larger systems may take substantial time; the actual
solver exception appears on the run card.

For ground-state VQE, choose **System → Model Hamiltonian** for the
[Ising chain](models/ising.md) or the [Hubbard dimer](models/hubbard.md).
Set the couplings in hartree and preview the qubit count. Submitted settings
are available in history, re-run, and JSON export.

**Preview problem** shows active electrons, spatial orbitals, and system qubits
for any registry molecule before a run. QPE lists its ancillas separately.
Select `H4_RECTANGLE` to vary width/height at a fixed area of 1 Å².

For the LiH cross-method benchmark, enter a Li–H distance of 1.6 angstrom,
two active electrons and two active spatial orbitals. **Preview problem**
resolves the geometry and four-qubit register before submission. You can also
enter the distance in bohr. Empty numeric inputs use the registry defaults.

**Re-run** restores the configuration for editing. Press **Run experiment** to
submit it. Matching experiments reuse the core cache. There is no force-recompute
control in this MVP. A browser reload does not stop a job. **Cancel** on a card or in its detail view
cancels queued or running work. Queued cancellations never start a solver; running
cancellations kill the isolated worker, discard its provisional output, and let
the next queued run start after cleanup. Repeated cancellation is harmless. If
completion has already been recorded, cancellation returns that completed status.
Cancellation records `cancelled_at` and `finished_at`; it is an operational action,
not a numerical convergence or termination verdict.
Cancelled runs show their terminal status without an active progress indicator.

Ctrl-C cancels queued and running work and waits for worker cleanup. An abrupt
server exit closes the worker's parent-liveness pipe, causing it to exit; on the
next startup unfinished manifests are marked failed with a finish timestamp and
private staging directories are removed. Work is never automatically replayed.
Programmatic `Jobs.close(cancel=False)` explicitly drains the queue instead.
An OS-backed lock holds directory ownership until worker cleanup completes and
is automatically released if the server process exits. The persistent
`results/studio/.owner.lock` file is not itself evidence of a running server;
leave it in place, including after a crash.

## Refine a VQE run with VarQITE

Open a completed noiseless Studio VQE run and choose **Refine with VarQITE**.
The composer displays the source artifact and retains its molecule, mapping, and
ansatz. Those controls are locked while refinement is selected. Set the
imaginary-time step, update budget, linear solver, regularization, and optional
stopping tolerance, then press **Run experiment**. **Start independently** removes
the source while keeping your VarQITE settings. Changing method also resets the
initialization. **Re-run** on a refinement restores its source and settings.

The backend verifies the source digest, resolved Hamiltonian/geometry/active space,
reference, mapping, parameter shape, and prepared state (up to global phase)
before queueing and again in the worker's private snapshot. Missing, changed,
noisy, or incompatible sources fail explicitly. This transfers parameters; it
does not resume the VQE optimizer or claim orbital compatibility across geometries.
Imported artifacts without a recoverable Studio configuration remain view/export
only. Older VQE artifacts without recorded parameter shape cannot be refined.

Open a finished refinement and choose **Compare with source**, or select it and an
independent VarQITE run through the usual comparison controls. Details show the
source energy change and **Combined VQE + VarQITE compute runtime**, which adds
original source preparation and refinement compute times even on cache hits.
Invocation runtime remains separate. Missing source timings are not estimated.
A lower energy is not an exact-reference error or proof that the extra work was
worthwhile. See the reproducible [H2 refinement case study](../more_docs/qite/varqite.md#refinement-case-study)
for a comparison with independent initialization.

## Replay H₂ real-time evolution

Choose **VarQRTE · H₂ real-time evolution**, set a time step and step count,
then run the experiment. For example, 40 steps at 0.05 atomic units end at
time 2. Open **View** to compare the computed energy, ⟨Z₀⟩ and ⟨Z₀Z₁⟩
with exact evolution. The Pauli operators refer to encoded wires. The final
plot shows squared state fidelity. Check it alongside maximum energy drift
because a nearly constant energy can coexist with an inaccurate state.

The composer starts from a seeded circuit at the registry geometry.
To inspect the VQE-prepared bond quench, run the
[H₂ benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/qite/H2/Exact_QRTE_Benchmark.ipynb)
with the same data directory as Studio. Open any of its five saved VarQRTE
runs in history. Studio reconstructs the parameter history, checks the
recorded time grid and energies, and evolves the initial state under the same
post-quench Hamiltonian by full diagonalization. This comparison supports
four-qubit H₂ in STO-3G. Other runs retain the saved energy trace.
**Export JSON** includes the time grid, both sets of observables, fidelity
and maximum absolute drift in the `trajectory` field. **Re-run** on a Studio
submission restores its settings and can reuse the solver cache.

## Compare QPE preparations

Open **View** on a completed noiseless Studio VQE or VarQITE run and choose
**Run QPE from this state**. Studio keeps the molecular inputs fixed and checks
the source digest, mapping, Hamiltonian, and statevector before queueing and
again during execution. Choose the ancilla count, evolution time, Trotter steps,
shots, and seed. Clear **Shots** for exact simulator probabilities.

Submit the experiment, then choose **Use Hartree–Fock start** in the composer
and submit again with the same settings. Select both completed runs and choose
**Compare selected** to see their probabilities for each ancilla bitstring.
The reported energy is decoded from the most probable outcome using the
Hartree–Fock energy to select the phase branch. **Re-run** restores the original
preparation. **Export JSON** includes the distribution, source artifact and
digest for a prepared run, and the solver’s state and configuration hashes.

## Scientific outputs

Cards and detail views display real energy, energy history, completed iteration
count, qubits, active electrons (when returned), compute runtime, invocation
runtime, and cache-hit status. The last energy change is explicitly derived from
the last two history samples. VQE and VarQITE report `budget_exhausted`, `tolerance_satisfied`, or
`numerical_failure`, together with actual updates and the stopping diagnostic.
Leave the energy-change tolerance empty for fixed-step execution; otherwise
patience sets the required consecutive small changes. Budget exhaustion is a
completed execution, not a convergence claim. Numerical failures are failed runs;
the last finite iterate is retained where available. ADAPT reports its operator
budget, pool exhaustion, or pool-gradient tolerance separately; non-finite ADAPT
calculations raise an error.
Studio does **not** infer a convergence verdict from completion or energy change.

For the iterative solvers, the browser plots the returned
`energies` array, including the initial state at iteration zero. `plot=False`
suppresses interactive Matplotlib output. Existing PNG names do not contain the
full deterministic run signature, so the studio does not associate potentially
overwritable PNG files with a specific run. Its SVG curve always uses that run's
actual energy samples. JSON export contains all results returned by the selected runner, requested and
resolved configuration, available runtime/environment metadata, artifact path, and
IDs. VQE and VarQITE include statevectors and parameter history; ADAPT includes selected
operators, inner energy histories, and scored pool gradients. Legacy ADAPT caches
may lack compute runtime; Studio leaves that measurement absent.

Energy charts label both axes: energy in hartree (Ha) and optimizer iteration, ADAPT outer
iteration, or imaginary-time update (a count). Live ADAPT inner curves identify their outer iteration.
Comparison legends use colors and line styles; iteration zero marks the start
of each plotted sequence.

Select two to four completed runs with **Compare**, then press **Compare selected**
to overlay energy curves and inspect metrics and configuration differences. Curves
are grouped by method because VQE optimizer steps, VarQITE updates, and ADAPT outer iterations have
different meanings. A warning identifies different or incomplete resolved problems;
absolute energies across such problems do not establish algorithm performance.

While a run executes, cards and open detail views show computed energy observations.
Progress bars show the percentage of VQE optimizer steps or VarQITE updates completed, or the current
ADAPT inner optimization's steps. ADAPT percentages restart for each outer iteration
and do not estimate overall completion. Preparation, pool scoring, and cache loading
use an indeterminate bar. Percentages measure iteration budgets, not elapsed time;
finishing optimization may still be followed by result serialization.
VQE and VarQITE report initial energy and computed updates. ADAPT reports inner optimization,
completed outer iterations, selected-operator count, and pool scoring. Observations
are provisional, held in memory, and replaced by the authoritative artifact when
execution completes. Polling may skip intermediate displays on short runs. Cache
hits report reuse rather than replaying optimization.

## Architecture and API

```text
Python registries + solver signatures
                 ↓
         /api/catalogue → browser composer
                               ↓
                 POST /api/runs (experiment JSON)
                               ↓
          strict adapter → isolated Python worker → selected Python runner
                               ↓                     ↓
                  submission manifest      native solver JSON/cache
                               ↓                     ↓
                  GET /api/runs ← artifact-backed history
                               ↓
                    cards → detail → restore composer
```

- `studio/adapter.py`: catalogue, validation, and dispatch to the selected Python solver.
  Defaults come from the solver signatures, options from the ansatz/optimizer/molecule
  registries, and mapping choices follow `common.encoding`. Unknown fields,
  unsupported methods, wrong types, invalid seeds and non-finite numbers fail
  before submission. The UI schema uses `ansatz`/`optimizer`, mapped centrally to
  `ansatz_name`/`optimizer_name`.
- `studio/jobs.py`: `submitted → running → completed/failed`, with cancellation
  from submitted or running. A single dispatcher starts one isolated worker process
  at a time, preserving deterministic seeds and serial execution. At most eight
  runs may be running/queued. UI changes cannot mutate a submitted run.
- `studio/worker.py`: invokes the existing runner in a private working/data
  directory with copies of existing VQE, QITE, and QPE cache files. Progress streams back
  to the server. Only successful, validated scientific artifacts are atomically
  published under the same lock as the completed lifecycle transition. Cancelling
  first prevents publication; completing first leaves the result intact. Existing
  cache files are never writable by the worker. Temporary files and chemistry
  scratch output are removed after cleanup. Copying the cache and starting Python
  add overhead, especially for large histories; history indexing remains planned.
- `studio/history.py`: reads authoritative VQE, VarQITE, VarQRTE, and QPE results. It checks the
  solver filenames and current package signatures to exclude other methods
  sharing that directory and obsolete cache schemas. It links returned results
  back to the existing artifact without duplicating problem resolution or
  constructing another scientific cache key. A content digest detects an artifact
  replaced externally after a submission.
- `studio/server.py`: same-origin static assets and JSON endpoints. The browser
  polls every two seconds; numerical optimization is not exposed to JavaScript.
- `studio/static/model.mjs`: UI configuration, restoration, and presentation of
  result metrics. `comparison.mjs` compares resolved configurations and `charts.mjs` plots actual energy samples. `app.js` renders controls from catalogue fields using safe DOM
  text nodes; `style.css` supplies the responsive dark interface.

Endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /api/catalogue` | Versioned catalogue, defaults, submission token |
| `POST /api/runs` | Validate experiment; return submission with HTTP 202 |
| `POST /api/runs/{id}/cancel` | Cancel a submission; return current manifest with HTTP 200 (404 if unknown) |
| `GET /api/runs` | Status/history with compact results |
| `GET /api/runs/{id}` | Full run detail and JSON export source |

All POST endpoints require the current `X-Studio-Token` and an allowed Host.
Cancellation accepts no configuration and does not change scientific cache identity.

Experiment schema version 1 (VQE):

```json
{
  "method": "vqe",
  "problem": {"molecule": "H2", "basis": "sto-3g", "mapping": "jordan_wigner"},
  "settings": {"ansatz": "UCCSD", "optimizer": "Adam", "steps": 75, "stepsize": null, "seed": 0}
}
```

ADAPT uses `"method": "adapt_vqe"` and settings `pool`, `max_ops`, `grad_tol`,
`optimizer`, `inner_steps`, `inner_stepsize`, and `seed`. Its pool choices are
`uccsd`, `uccs`, and `uccd`. Basis remains registry-controlled; it is descriptive
metadata rather than an argument to the ADAPT API. Zero `max_ops` evaluates the
Hartree–Fock reference. `inner_stepsize` must be positive and cannot be automatic.

For `"method": "varqrte"`, choose H₂ and supply positive `steps` and `dt`,
a `seed`, and an `ansatz` of `StronglyEntanglingLayers` (Studio default) or
`UCCSD`. The time step uses atomic units.

QPE accepts `n_ancilla`, `t`, `trotter_steps`, `shots`, and `seed` in
`settings`. A top-level `preparation` object with `artifact` and `digest`
selects a saved state. Omitting it selects Hartree–Fock.

Omitted fields use Python-derived defaults. `basis` must equal the selected
registry molecule's basis. VQE and VarQITE allow zero steps for an initial-energy run.
Step size must be positive or null; seed is an integer in NumPy's seed range.

## Persistence and reproducibility

The normal `VQE_PENNYLANE_DATA_DIR` / user-data-root rules apply. The commands
above choose repository-local output (ignored by Git):

- Scientific artifacts live under `results/vqe/`, `results/qite/`, and
  `results/qpe/`, using each solver’s native cache format.
- `results/studio/<submission-id>.json`: small operational manifests containing
  the submitted configuration, timestamps/status/errors, artifact reference and
  digest, and invocation runtime/cache-hit metadata. No scientific results are
  duplicated here. Removing manifests loses submission provenance, but existing
  scientific artifacts remain discoverable.

The random submission ID identifies one invocation; `config_id` is the shared
hash helper applied to the requested studio configuration; `signature` is the
package's scientific cache identifier, based on the resolved problem and settings.
These IDs have different meanings. Automatic and explicit step sizes can have
different requested IDs but the same scientific cache signature.

Current-schema Python/CLI artifacts are also visible, with modification time
explicitly labeled rather than a fabricated execution timestamp. They support
view/export; recreation is disabled because an original studio request was not
recorded and the artifact may use inputs outside the MVP. Missing, changed, or
corrupt referenced artifacts are reported instead of serving stale copied results.
The studio does not lock out independent CLI processes; avoid force-overwriting
artifacts while inspecting a studio session.

## Reference and extension points

The architecture was informed by direct inspection of
[OpenHiggsfield](https://github.com/wide-trace/open-higgsfield/tree/b16a0efe4d7e2707b56f8ccb02387fd2a9d2eddf):
`generation/catalog/{types,index,parse-settings}.ts`, `to-platform.ts`, `poll.ts`,
`openhiggsfield/history.ts`, and composer/gallery/viewer integration. The adopted
ideas are declared controls, a separate execution adapter, explicit lifecycle,
and configuration restoration. Its generation providers, branding, browser-only
history storage, and imagery are not used.

To add an algorithm, declare its method catalogue and validator, implement a
small adapter calling its existing Python entrypoint, and add dispatch by method
ID at the adapter boundary. Extend artifact discovery for its actual schema and
project returned metrics explicitly. Keep the generic composer and lifecycle;
add method-specific result views only where needed. Do not label dynamics methods
such as VarQRTE as energy minimizers.

## Release scope and next steps

Introduced in v0.3.28, the Studio is available only from a source checkout;
`pip install vqe-pennylane` installs the scientific package without the Studio.
Queued/running cancellation, isolated worker processes, solver termination
reporting, VQE → VarQITE refinement, H₂ VarQRTE replay, prepared-state QPE, LiH geometry controls,
and sector-aware H₂ state diagnostics are included. The [engineering roadmap](../ROADMAP.md)
tracks completion criteria and the remaining work.
Python/NumPy compatibility is tracked as a separate package milestone.

## Python progress observers

VQE, ADAPT-VQE, and VarQITE accept `progress_callback=observer`. The synchronous observer receives
fresh dictionaries containing a `phase` and computed `energy`. VQE and VarQITE update
events include `iteration` and `total_iterations`; ADAPT inner events also identify
`outer_iteration` and `selected_operators`. ADAPT additionally emits
`outer_completed` and `pool_scored` events. A cache hit emits only `cache_hit`.
Callbacks are excluded from scientific cache identity, and callback exceptions
propagate to the caller. Their execution time is included in runtime measurements.

## Checks

No frontend build step or TypeScript compiler is required. For development:

```bash
python -m pip --python .venv-studio/bin/python install -e '.[dev]'
.venv-studio/bin/python -m pytest -q
.venv-studio/bin/ruff check studio tests/test_studio.py tests/test_progress_callbacks.py
.venv-studio/bin/black --check studio tests/test_studio.py tests/test_progress_callbacks.py
node --check studio/static/app.js
node studio/tests/model.test.mjs
```

Backend tests cover mapping, defaults, invalid requests, JSON determinism, real H2
cache reuse, lifecycle, cancellation/completion races, shutdown, abrupt parent exit,
restart, exclusive directory ownership, startup failures, missing artifacts, and HTTP boundaries. Node's
built-in test runner checks catalogue-derived defaults, restoration, input parsing,
ADAPT metrics, and comparison semantics without adding frontend dependencies. HTTP tests need
permission to bind a loopback port. Slow scientific integration tests remain
available through the repository's existing `pytest -q -o addopts=''` command.

An optional real-browser smoke check covers a real H2 calculation, catalogue
controls, detail/export, re-run restoration, cache reuse, ADAPT execution/restoration, comparisons, live observations, queued/running cancellation, refresh,
and mobile layout. The Studio CI job runs this check alongside the Node tests. Its browser dependencies are development-only:

```bash
python -m pip --python .venv-studio/bin/python install playwright
.venv-studio/bin/python -m playwright install --with-deps chromium
.venv-studio/bin/python -m studio.tests.browser_smoke
```

The check writes screenshots to `/tmp/vqe-studio-desktop.png` and
`/tmp/vqe-studio-mobile.png` and uses a temporary scientific data directory.

## Inspect a saved LiH dipole

Open **View** on a completed noiseless LiH VQE run with a saved statevector.
**LiH permanent dipole** shows the signed total and the active-electron,
frozen-core and nuclear contributions in debye, alongside the bond length and
active space. The positive axis runs from Li to H with Li at the origin.
**Export JSON** includes these values under `lih_dipole`. Studio verifies the
saved Hamiltonian against the reconstructed molecular orbitals before displaying
the result.
