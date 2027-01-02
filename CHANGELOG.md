# Changelog

All notable changes to this project will be documented in this file.

---

## [Unreleased]

## [0.3.45] - January 2, 2027

- Add seven interactive [Simulation replay](docs/studio.md#simulation-replay)
  examples to Studio. Explore a bond scan, VQE convergence, imaginary- and
  real-time evolution, circuit growth, a 3D energy landscape and basis states.
- Replay saved VQE and VarQITE energy histories, ADAPT-VQE circuit growth
  and supported H₂ VarQRTE dynamics. New ADAPT-VQE results retain candidate
  gradient magnitudes in `pool_scores`.

## [0.3.44] - January 2, 2027

- Add an optional PyTorch backend for noiseless ground-state VQE on CPU.
  Install the `torch` extra and pass `interface="torch"` to `run_vqe` to use
  Adam, AdamW, SGD, RAdam, NAdam or LBFGS. The default backend and its
  cache keys remain unchanged.
- Learn warm starts and energy predictions from geometry scans, or train
  directly on quantum energies. The [H₂ example](scripts/torch_h2.py)
  compares initializations at a held-out bond length and measures gradient
  variance and Hessian eigenvalues.

## [0.3.43] - December 27, 2026

- Estimate repetitions and logical gate totals for at least one QPE target
  observation with `run_qpe(target_bin=..., confidence=0.95)` or the CLI
  flags `--target-bin` and `--confidence`. Report depth, ancillas, one- and
  two-qubit counts, controlled evolution costs and simulator time.
- Replay saved VQE and VarQITE preparation gates for resource estimates.
  Verify the noiseless state before applying optional per-gate depolarization.
  The CLI accepts saved JSON preparations and analytic probabilities.
- Compare 54 H₂ settings in the [QPE resource study](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/qpe/H2/Resource_Efficiency.ipynb).
  At 1.5 Å, either optimized preparation reduced the 95% target budget
  from 24,242 to 12,161 logical gates before optimization costs.
  Hartree–Fock remained cheapest at 0.7414 Å.

## [0.3.42] - December 27, 2026

- Enable VarQITE diagnostics with `run_qite(diagnostics=True)` or
  `qite run --diagnostics`. Each accepted update records the metric rank
  and condition number, solver, parameter step, energy change and linear
  residuals before and after regularization.
- Report the final eigenstate residual and flag possible stalls, energy
  increases and numerical failures. Preserve the existing stopping criteria
  and default cache keys. Send CLI progress messages to standard error so
  `qite run` writes parseable JSON to standard output.
- Benchmark three linear solvers, four step sizes and four regularization
  strengths in the [four-qubit VarQITE study](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/qite/VarQITE_Stability.ipynb).
  Of 192 H₂ and LiH runs, 60 reached a ground-state energy error of
  0.1 mHa or less within 20 updates. Neither stretched geometry reached
  the target, although every run exceeded 0.99998 fidelity to exact
  imaginary-time evolution at the same final time.

## [0.3.41] - December 27, 2026

- Estimate signed Cartesian molecular dipoles with `common.estimate_dipole`.
  Report active electronic, frozen-core and nuclear contributions in debye,
  along with shot noise, covariance and componentwise 95% confidence intervals.
- Choose uniform, coefficient-weighted or variance-aware shot allocation.
  The variance-aware strategy counts pilot measurements against the total
  budget and uses fresh samples for the estimate. Inspect both sets of
  counts for each Pauli word.
- Benchmark LiH dipole measurements in 1,350 simulated trials across five
  bond lengths, three shot budgets, three allocation strategies and 30 seeds.
  Publish bias, RMSE, interval coverage and cost. Uniform allocation had the
  lowest pooled sampling RMSE at each budget on this four-qubit grid.

- Compare six first-excitation methods in Studio across 72 recorded H₂ and
  LiH runs. Inspect exact levels, transition gaps, spin, overlap heatmaps
  and available oscillator strengths. Export the selected comparison as JSON.
- Add opt-in response vectors to LR-VQE, EOM-VQE and EOM-QSE. Use
  `common.identify_excitation` to check sector weight, degenerate-level
  overlaps, energy expectation and variance. Flag mixed vectors and
  unverified roots separately.

## [0.3.40] - December 21, 2026

- Compare first-excitation estimates from VQD, SSVQE, QSE, LR-VQE,
  EOM-VQE and EOM-QSE on H₂ and LiH. Report energy errors separately
  from state assignments across three seeds and two optimization budgets.
- Validate the H₂ VQD overlap penalty against Qiskit Aer with the optional
  `python -m vqe.cross_sdk vqd` check and include it in cross-SDK CI.
- Run H₂ VarQRTE in Studio, compare saved trajectories with exact evolution
  on the recorded time grid and export observables and fidelity as JSON.
- Benchmark five VarQRTE time steps for an H₂ bond quench. Compare energy
  drift, observable errors, fidelity and the cost of trajectory reconstruction.
- Compare Hartree–Fock, VQE and VarQITE preparations for H₂ QPE across
  phase resolutions and Trotter budgets. Report ground-subspace overlap,
  finite-shot confidence intervals and simulator costs.
- Improve spectrum plots, convergence traces, seed uncertainty plots and
  QPE heatmap contrast. Export curated figures from saved notebook outputs.
- Clarify cache behavior, optimizer feedback and prebuilt Hamiltonian inputs
  in the architecture diagrams.

## [0.3.39] - December 13, 2026

- Add VarQRTE trajectory replay for observable expectations and fidelity on
  the recorded time grid.
- Benchmark LiH orbital selection against all-electron FCI along a bond stretch.
- Measure H₂ equilibrium bond-length precision at fixed shot budgets.

## [0.3.38] - December 10, 2026

- Add spin-summed one-particle density matrices and benchmark rectangular H₄
  natural occupations against full configuration interaction.
- Add Cartesian transition dipoles and validate bright and dark H₂ excitations
  against PySCF oscillator strengths.
- Track the H₂ singlet–triplet gap along a bond stretch and document the Studio
  excitation replay in the Quickstart.

## [0.3.37] - December 10, 2026

- Add a neutral OH doublet preset and check its three-electron, three-orbital
  ground energy against a PySCF CASCI reference. OpenFermion calculations
  now isolate intermediate files in a temporary directory for each build.
- Add a rectangular H₄ preset with a fixed area of 1 Å². Python and CLI
  geometry scans vary the width-to-height ratio, and Studio exposes the same
  control. A ratio of one gives a square.
- Apply registry active-space defaults in Studio when the caller omits them,
  so the N₂ preset uses the same six-electron, six-orbital space as in Python.

## [0.3.36] - December 8, 2026

- Add the signed LiH permanent dipole along the Li-to-H axis. Studio displays
  and exports the active-electron, frozen-core, and nuclear contributions for
  compatible saved VQE runs. A two-distance benchmark checks the exact-state
  dipole against independent PySCF CASCI calculations.
- Add forward and reverse geometry-scan continuation in Python and the VQE
  CLI. Each seed carries its own parameters between geometries and records
  the predecessor run. Independent starts remain the default.
- Add an N₂ preset and a three-distance STO-3G CAS(6,6) benchmark comparing
  independent and warm UCCD starts against exact sector energies.
- Add transverse-field Ising chain and Hubbard dimer Hamiltonians, benchmarks,
  and Studio controls for ground-state VQE.

## [0.3.35] - December 7, 2026

- Add full-register and sector reference spectra, energy variance, and
  molecular-state diagnostics for pure and mixed states. The saved H₂ Studio
  analysis reports particle number, spin projection, total spin squared, and
  sector weight alongside the energy error.
- Start QPE from a saved noiseless VQE or VarQITE state in Python or Studio.
  Studio verifies the source artifact, compares ancilla probabilities with a
  Hartree–Fock start, reuses the native QPE cache, and exports preparation
  provenance with the result.
- Add LiH bond-length and active-space controls with a resolved-problem preview
  in Studio. Add regression checks for the published H₂ grouped-measurement
  error and expanded-pool QSE excitation overlap.
- Extend the fast test matrix to Python 3.10–3.13 and both NumPy major versions.

## [0.3.34] - December 1, 2026

### Added

- Replay the published H₂ excited-state benchmark in Studio and inspect how
  the QSE operator pool changes the exact sector level reached by state 1.
- Analyze a completed four-qubit H₂ VQE preparation using its saved statevector
  and Hamiltonian. Toggle the two spin exchanges independently to compare four
  pools by retained rank, energy, and squared overlap with each exact sector level.
  The analysis links back to the source run and checks its artifact digest.
- Document the 1-, 5-, and 60-update H₂ comparison. Each single exchange
  produced a mixture of E1 and E2, while both exchanges recovered E1 at all
  three step counts.

## [0.3.33] - December 1, 2026

### Added

- Compare term-by-term and qubit-wise commuting Pauli measurements on frozen
  RY-CZ and H₂ VQE states at 1,000 and 10,000 total shots. The benchmark reports
  expected and observed energy errors with paired uncertainty intervals.
- Add exact diagonalization in a fixed particle-number and spin-projection
  sector and optional statevectors from `run_qse(return_states=True)`. A new
  H₂ notebook uses overlaps to identify the levels reached by VQD, SSVQE, and
  QSE and shows how adding exchange operators changes the QSE excitation.
- Include both studies in the benchmark index and artifact export, with
  figures and downloadable result tables.

## [0.3.32] - November 30, 2026

### Added

- Add an optional `cross-sdk` extra for Python 3.11 and 3.12. Validate the H₂
  Hamiltonian matrix, replay frozen RY-CZ and H₂ UCCSD states, and compare H₂
  QPE ancilla probabilities and decoded energies on PennyLane and Qiskit Aer.
- Add `--profile-repeats` to the replay and QPE checks. JSON reports include
  decomposed circuit depth and gate counts, individual execution times, setup
  and translation times, solver wall time, and solver cache status. A dedicated
  CI job runs the checks and uploads the reports.

### Documentation

- Document the checks in the usage guide and H₂ reproducibility notebook.
  Add roadmap experiments for finite-shot Pauli grouping, VQD overlaps,
  mapping consistency, amplitude damping, and VarQRTE trajectories.

## [0.3.31] - November 30, 2026

### Documentation

- Correct the QPE and VarQITE noise commands and clarify how to run a
  multi-seed noise sweep with `qite eval-noise`.
- Document Studio VQE refinement with VarQITE, progress callbacks, supplied
  initial parameters, and optional energy-change stopping in the usage guide.
- Reorganize the engineering roadmap around future work and outline optional
  cross-simulator checks with `quantum-backend-bench` for H₂ Hamiltonians,
  frozen VQE states, and QPE ancilla distributions, followed by circuit profiling.

## [0.3.30] - September 21, 2026

### Added

- Optional energy-change stopping criteria and patience for VQE and VarQITE,
  with explicit termination reasons, actual and attempted update counts, and
  aligned energy/parameter histories. Fixed budgets remain the default.
- Supplied initial parameters for VQE and VarQITE, with finite-value and shape
  validation, initialization provenance, and cache identity. VarQITE now supports
  synchronous progress observers and returns parameter histories.
- Studio VarQITE execution and VQE → VarQITE refinement from a completed noiseless
  Studio VQE artifact. Refinement checks the artifact digest, resolved problem,
  ansatz, parameter shape, and reconstructed state before submission and again in
  the worker. The composer retains the source, locks compatible problem/circuit
  controls, and offers independent initialization and direct source comparison.
- Refinement details and comparisons report the energy change from the source,
  source compute time, and combined VQE + VarQITE compute time, including on cache
  hits. Missing timings remain absent.
- An `h2-refinement` benchmark suite compares three seeds of 10 VQE + 10 VarQITE
  updates against 20 independent VarQITE updates using the same resolved problem
  and exact full-qubit reference, retaining individual runs and combined costs.

### Changed

- Route ADAPT and existing excited-state solvers through shared problem resolution
  for explicit geometry, multiplicity, and active spaces. Supported excited-state
  ansatzes/pools accept expert Hamiltonians; ADAPT's chemistry UCC pool rejects
  them explicitly. Post-VQE reference and projected problems share resolved inputs.
- Forward supported chemistry inputs through solver CLIs and add QPE multiplicity.
  Prepared-state QPE remains deferred.
- Preserve termination metadata on cache hits and distinguish ADAPT operator
  budget, pool exhaustion, and gradient-tolerance outcomes. VQE/VarQITE numerical
  failures retain the last finite iterate and are marked failed in Studio and
  benchmark records. Stopping tolerance does not certify ground-state accuracy.
- Include resolved problem, stopping, and initialization metadata in affected
  cache signatures. Older artifacts remain on disk; changed signatures recompute
  instead of inventing missing metadata.
- Expand solver, Studio, and browser regression coverage, and document delivered
  workflows separately from deferred geometry scans and scientific diagnostics.


- Gate PyPI publishing on reusable lint, supported-Python tests, slow integration
  tests, package validation, Studio browser checks, and documentation checks.
  Require a tag matching the project version whose commit is reachable from
  `main`, including for manually dispatched releases. Publish the exact wheel
  and sdist that passed package validation instead of rebuilding them.
- Keep Actions event-driven, with no scheduled runs. Run the advisory NumPy 2
  compatibility probe only through a manual tests-workflow dispatch. Add job
  timeouts, read-only permissions for validation, and cancellation of superseded
  validation runs; preserve active publishing runs.
- Run fast tests on Python 3.10/3.11/3.12 and only the additional slow tests in
  the Python 3.12 integration job, avoiding a duplicate fast-suite run. Report
  the slowest tests and limit OpenMP/BLAS threads in scientific test jobs.
- Install lint tooling from the pinned development extra. Document a fail-fast
  local release sequence with an atomic branch/tag push and matching thread
  limits.
- Consolidate five duplicate registry test cases while retaining all 32 registry
  molecules and the same assertions. Reuse real H₂ input setup across QPE smoke
  tests with independent deep copies and per-test result caches. Preserve
  numerical tolerances, iteration counts, and real subprocess coverage.

### Fixed

- Restore Matplotlib's real `close()` before cleaning up the QPE plot-label test,
  including when an assertion fails, so its mocked close function cannot leave
  figures open.

---

## [0.3.29] - September 20, 2026

### Fixed

- Acquire exclusive Studio data-directory ownership before recovering interrupted
  jobs or removing worker staging directories. Reject a second Studio instance
  without modifying active work; release ownership on shutdown, startup failure,
  or process exit so crash recovery remains available.
- Forward explicit reference states in `make_overlap00_fn`, keeping overlaps
  and their gradients consistent with the corresponding prepared states.
- Treat cancelled Studio runs as terminal in detail-view progress rendering,
  removing the misleading “Preparing experiment” indicator.
- Differentiate VQD deflation overlaps with simulator backpropagation for both
  statevectors and noisy density matrices. This avoids complex-gradient casts
  into real UCC parameters from finite-difference state Jacobians. Record the
  state differentiation method in VQD cache identity so previous results are
  recomputed while their artifacts are retained.
- Decompose UCC single- and double-excitation gates for noisy VQD state
  evaluation, avoiding mixed-state simulator backpropagation failures and
  complex-cast warnings without changing the circuit's physical state.
- Treat complex-cast warnings as errors in overlap-gradient, UCC mapping, and
  spin-reference regression tests. Cover noiseless and noisy VQD optimization
  with nonzero deflation penalties and cache reuse.

---

## [0.3.28] - September 19, 2026

### Added

- Optional VQE Experiment Studio for source checkouts, with ground-state VQE
  and ADAPT-VQE composition, queued execution, live energy observations,
  artifact-backed history, JSON export, and configuration restoration for re-runs.
  Compare two to four runs with method-specific energy axes and warnings when
  resolved physical problems differ. The Studio adds no runtime dependencies
  and is excluded from both the wheel and source distribution.
- Queued and running Studio cancellation with persisted lifecycle timestamps,
  isolated worker processes, private artifact staging, deterministic completion
  races, shutdown cancellation, and recovery after abrupt server exit.
- Optional synchronous `progress_callback` observers in `run_vqe()` and
  `run_adapt_vqe()`, reporting computed optimization samples and cache reuse.
  Observers do not change scientific cache identity; observer exceptions
  propagate to the caller.
- Studio adapter, lifecycle, HTTP, frontend, and real H2 browser checks, plus
  dedicated Studio CI and package-content checks preserving the source-checkout
  distribution boundary. Document local and private Codespaces setup.

### Changed

- ADAPT-VQE now reports invocation runtime, original compute runtime, and cache
  reuse. Legacy cache entries remain usable without inventing missing compute
  timings.
- Record the next Studio milestones in the engineering roadmap: cancellation
  and process isolation, solver termination reporting, scientific diagnostics,
  and staged workflow expansion alongside package compatibility work. Cancellation
  and process isolation are now delivered; the remaining milestones stay planned.
- Validate relative Markdown links against source-distribution contents and fix
  notebook links and the notebook license link. Exclude the generated benchmark
  report alongside its omitted figures and link to the hosted report.

---

## [0.3.27] - September 9, 2026

### Fixed

- Build Hartree–Fock occupations from the requested alpha/beta electron counts
  and multiplicity, including active spaces and all three qubit mappings.
  Generate UCC/ADAPT excitation pools from those occupations and forward the
  reference multiplicity through variational dynamics and excited-state circuit
  reconstruction. Triplet H₂ no longer starts or remains in a singlet reference.
  These excitation gates conserve particle number and spin projection, but do
  not generally enforce an exact total-spin eigenstate.
- Canonicalize and combine Pauli terms before QPE Trotter evolution. Equivalent
  Hamiltonians now produce the same product formula and safely share cache
  entries even when callers reorder or split terms.
- Reject incomplete `symbols`/`coordinates` pairs instead of silently computing
  the default registry molecule.
- Validate VarQITE/VarQRTE solver names before cache lookup and numerical work.
  Restrict numerical fallback to linear-algebra failures and save the actual
  solver used at every step in `varqite.solver_history` or
  `varqrte.solver_history`.

- **Differentiable VQD deflation penalties**

  Use Autograd-compatible dot products for statevector and density-matrix
  overlaps, fixing `NotImplementedType` errors during excited-state optimization
  with detached reference states. Regression tests check overlap values and
  gradients against analytic one-qubit results, including depolarizing noise.

- **QPE evolution and energy decoding**

  Preserve identity-term energy offsets as controlled phases, apply all five
  advertised noise channels, and decode measured bits in the circuit's fixed
  most-significant-bit order. Energy unwrapping now searches the nearest branch
  across arbitrary integer periods. Invalid evolution times raise `ValueError`,
  and the inverse QFT respects caller-provided wire labels.

- **Consistent chemistry encodings**

  Hartree–Fock references now match Jordan–Wigner, parity, or Bravyi–Kitaev
  Hamiltonians. UCC and ADAPT circuits encode their occupation-basis excitation
  states consistently, including the shared VQE and variational-dynamics
  plumbing. Backend retries preserve the requested mapping rather than silently
  substituting Jordan–Wigner.

- **Stable expert-mode wire meaning**

  Preserve integer wire labels that already fit the resolved register,
  regardless of Hamiltonian term order, including explicitly sized sparse
  registers. Retain normalization for arbitrary labels outside that register.

- **Energy and state agreement after optimization**

  VQE and ADAPT-VQE evaluate energies after each parameter update, so reported
  final energies and convergence histories agree with the saved parameters and
  states rather than lagging by one iteration.

- **Writable runtime storage for installed packages**

  Store generated results and plots in platform-specific user data directories
  instead of the package installation. Resolve paths at use time so changes to
  `VQE_PENNYLANE_DATA_DIR` after imports are honored by all solver caches.

### Changed

- Set supported Python versions to 3.10–3.12 in package metadata and CI, matching
  the retained NumPy 1.x dependency range. Python 3.13 support is deferred until
  the NumPy 2 migration. The optional NumPy 2 probe installs its intended
  dependencies first, then installs the project without dependency resolution.
- Run the fast supported-Python test matrix on pull requests. Full integration
  tests and the optional compatibility probe run on main pushes and manual
  dispatches. Branch-protection configuration remains a repository-admin setting.
- Add `multiplicity` to the VarQITE and VarQRTE Python APIs and include the
  resolved value in run metadata and cache signatures.

- **Invalidate caches from earlier numerical implementations**

  Version run signatures so pre-0.3.27 results are recomputed automatically.
  Existing files are retained. Repository-local output remains available by
  explicitly setting `VQE_PENNYLANE_DATA_DIR` to the checkout directory.

- **Numerical regression coverage**

  Add exact-phase QPE cases, explicit noise-circuit comparisons, encoding
  equivalence checks, energy/state consistency checks, wire-order regressions,
  and runtime-path/cache isolation tests. Add spin-occupation and excitation-sector
  checks, triplet VQE and dynamics regressions, order-independent QPE cache reuse,
  incomplete-geometry rejection, solver validation/fallback metadata, and
  previous-schema invalidation.

### Documentation

- **Package engineering roadmap**

  Added a prioritized project roadmap covering writable runtime-data paths,
  Python/NumPy/PennyLane support alignment, QITE solver validation, pull-request
  test coverage, and source-distribution documentation completeness. The existing
  notebook benchmark roadmap remains focused on research-validation questions.

- Document the corrected spin references, mappings, QPE decoding and term order,
  input validation, solver fallback, storage, and cache-migration behavior.
  Align installation guidance with supported Python versions and mark completed
  engineering-roadmap work. Include the roadmap and referenced technical Markdown
  files in source distributions.

  Historical notebook outputs and curated benchmark tables are retained and
  require regeneration before serving as validation of the corrected solvers.

---

## [0.3.26] - August 26, 2026

### Changed

- **Faster pytest suite without reduced behavioral coverage**

  Reduced the local default-suite runtime from 26.86 seconds to 8.49 seconds
  (approximately 68%) while retaining dedicated real-solver, artifact, cache,
  subprocess-entrypoint, notebook, and full chemistry integration coverage.

  Benchmark CLI adapter tests now mock the expensive solver boundary while the
  dedicated benchmark integration tests continue to execute VQE, VarQITE, and
  QPE and validate their generated artifacts. The comparison integration test
  now covers both numerical and compute-runtime drift directly.

- **Pruned redundant tests**

  Consolidated overlapping CLI help checks so each module is tested once for
  successful help output and avoidance of eager PennyLane imports. Removed
  duplicate H2 and H2+ representative-Hamiltonian cases and an open-shell
  registry test superseded by the stricter fallback-warning regression test.

  The resulting suite contains 170 default tests plus 36 opt-in slow tests; all
  206 tests pass when the full suite is enabled.

### Fixed

- **Clean NumPy 1.x test output with PennyLane 0.44**

  Narrowly filtered PennyLane 0.44's import-time notice about future NumPy 1.x
  support. NumPy 1.x remains inside the project's declared support range, and
  all other PennyLane deprecation warnings continue to be treated as errors.

### Internal

- **Deferred quantum-stack imports for lightweight commands**

  Deferred PennyLane and chemistry imports in benchmark and persistence helpers
  until quantum-specific functionality is called. This keeps
  `python -m common.benchmarks list` lightweight while preserving the existing
  APIs and Hamiltonian fingerprint behavior.

- **Shared Matplotlib test cache**

  Reused one writable Matplotlib configuration directory across tests and
  subprocesses instead of rebuilding the font cache in every isolated test
  directory.

---

## [0.3.25] - April 21, 2026

### Changed

- **Faster default pytest target**

  Marked slow chemistry and subprocess CLI integration tests separately so `pytest -q` runs the fast development suite by default.
  The full integration suite remains available with `pytest -q -o addopts=''`.

- **Split fast and full test CI**

  Updated the tests workflow so pull requests and pushes run the fast pytest
  matrix, while the full integration suite runs on a scheduled/manual Python
  3.12 job.

- **Lightweight CLI help startup**

  Made package and CLI public-entrypoint imports lazy so `python -m vqe --help`,
  `python -m qpe --help`, and `python -m qite --help` avoid importing the
  PennyLane/OpenFermion stack until a command actually runs.

- **Shared lazy public API exports**

  Added a small shared lazy-export helper and used it across `common`, `vqe`,
  `qpe`, and `qite` so public imports remain stable without duplicating
  package-level `__getattr__` boilerplate.

- **Slimmer fast excited-state smoke coverage**

  Split EOM-VQE and EOM-QSE fast tests into single-run smoke checks while
  keeping the more expensive deterministic rerun checks in the full slow suite.

- **Tightened public API reference**

  Reworked the Sphinx API reference into task-oriented sections for primary
  workflows, VQE comparisons, excited-state methods, problem/Hamiltonian
  helpers, QPE analysis, benchmark utilities, plotting, advanced I/O, and QITE
  engine helpers.

  Added missing docstrings for exported workflow, problem-resolution,
  Hamiltonian-wrapper, plotting, cache, naming, and signature helpers so the
  generated API docs distinguish stable user-facing entrypoints from advanced
  reproducibility utilities more clearly.

---

## [0.3.24] - April 20, 2026

### Added

- **Published Sphinx documentation site**

  Added a Sphinx/Furo documentation shell around the existing `README.md`,
  `USAGE.md`, `THEORY.md`, `notebooks/README_notebooks.md`, and `more_docs/`
  content.

  The docs build supports MyST Markdown, Mermaid diagrams, API autodoc pages,
  strict Sphinx builds, and GitHub Pages deployment.

- **Benchmark summary and results pages**

  Added benchmark documentation pages for:

  - `notebooks/benchmarks/SUMMARY.md`
  - `notebooks/benchmarks/RESULTS.md`
  - `notebooks/benchmarks/MAINTENANCE.md`

  These pages summarize the benchmark notebook inventory, method-selection
  guidance, artifact policy, and result-bearing notebooks.

- **Curated benchmark artifact export flow**

  Added `scripts/export_benchmark_artifacts.py` to promote selected local
  benchmark outputs into tracked, curated artifacts under
  `notebooks/benchmarks/_artifacts/`.

  The exporter currently publishes selected figures and CSV/Markdown tables for:

  - H2 ansatz comparison
  - H2 mapping comparison
  - low-qubit VQE benchmark
  - H2 cross-method runtime
  - LiH cross-method results
  - QPE H2 decision-map summaries
  - H2 noise-robustness reference results

- **Benchmark artifact regression tests**

  Added tests that verify `RESULTS.md` references existing curated artifacts,
  enforce a small set of expected artifact file types, guard against oversized
  artifact files, and confirm the benchmark exporter is idempotent.

### Changed

- **Documentation URLs and Pages workflows**

  Updated the package documentation URL and README badge/link to point at the
  GitHub Pages documentation site.

  Added docs and Pages workflow checks that run the benchmark artifact exporter
  and fail if curated artifacts are stale.

- **Benchmark artifact policy**

  Kept raw `results/` and `images/` ignored while tracking only curated,
  reviewed copies under `notebooks/benchmarks/_artifacts/`.

### Fixed

- **Generated artifact cleanup**

  Removed stale local smoke/cache result files and orphaned generated images from
  the ignored artifact directories, leaving only referenced generated images in
  the local `images/` directory.

## [0.3.23] - April 20, 2026

### Changed

- Published the initial GitHub Pages documentation release.

## [0.3.22] - April 20, 2026

### Added

- **Benchmark notebook validation gate**

  Added a lightweight pytest smoke test for every notebook under `notebooks/benchmarks/`.
  The check validates notebook JSON structure, confirms Python kernel metadata,
  compiles each code cell, and rejects saved error outputs without executing the
  expensive benchmark workloads.

- **Expert-mode regression coverage**

  Added focused tests for expert-mode qubit Hamiltonians covering canonical
  Hamiltonian fingerprints, auto ansatz selection for `XXZ-HVA`,
  `NumberPreservingGivens`, and fallback cases, selection metadata in solver
  results, and cache reuse across VQE, QPE, VarQITE, and VarQRTE.

- **Full package mypy coverage**

  Broadened the scoped mypy gate from selected source files to all `common`,
  `vqe`, `qpe`, and `qite` package modules.

- **Package artifact CI gate**

  Added a release-package workflow that builds the wheel and sdist, runs
  `twine check`, inspects package contents for accidental generated artifacts,
  installs the built wheel, and smoke-tests the console entrypoints.

- **Executable notebook smoke coverage**

  Added a tiny checked-in notebook fixture and pytest executor so notebook code
  cells are exercised in CI without running expensive benchmark notebooks.

- **Stale cache invalidation coverage**

  Added regression tests confirming VQE, QPE, VarQITE, and VarQRTE recompute
  legacy cache records that lack `compute_runtime_s` / `runtime_s` metadata.

### Fixed

- **Typing cleanup for full-package checks**

  Added narrow typing annotations and scalar conversions in expert ansatz
  selection and excited-state helper modules so the full package passes mypy.

- **Excited-state CLI default stepsizes**

  Preserved the SSVQE and VQD default stepsize when `--stepsize` is omitted,
  matching their public Python API defaults while keeping VQE-family commands on
  calibrated optimizer defaults.

- **Package manifest intent**

  Made the sdist test-inclusion policy explicit in `MANIFEST.in` while keeping
  runtime wheels limited to importable package modules.

- **Stale interrupted notebook output**

  Removed a saved `KeyboardInterrupt` error output from
  `notebooks/benchmarks/vqe/H2/Noise_Scan.ipynb` so committed benchmark notebooks
  pass the new validation gate.

## [0.3.21] - April 20, 2026

### Added

- **Atomic ionization benchmark coverage**

  Added `notebooks/benchmarks/comparisons/multi_molecule/Atomic_Ionization_Energy_Benchmark.ipynb` to extend benchmark coverage beyond the H2/LiH molecular panel.

  The notebook compares neutral/cation registry pairs for `He`, `Be`, `B`, `C`, `N`, `O`, and `F` using the shared Hamiltonian pipeline and reports:

  - exact neutral and cation ground-state energies
  - ionization energy in Hartree and eV
  - electron, qubit, and Hamiltonian-term counts for each pair

- **Reusable ionization benchmark helper**

  Added `common.ionization_energy_panel(...)` so notebooks can derive neutral/cation ionization-energy tables from `summarize_registry_coverage(...)` without duplicating row-matching and unit-conversion logic.

- **Non-molecule model-Hamiltonian benchmarks**

  Added expert-mode benchmark notebooks for non-chemistry qubit Hamiltonians:

  - `notebooks/benchmarks/non_molecule/TFIM_Cross_Method_Benchmark.ipynb` — transverse-field Ising chain field sweep
  - `notebooks/benchmarks/non_molecule/Heisenberg_Chain_Benchmark.ipynb` — open XXZ Heisenberg chain anisotropy sweep
  - `notebooks/benchmarks/non_molecule/SSH_Chain_Benchmark.ipynb` — open Su-Schrieffer-Heeger chain dimerization sweep

  These notebooks compare exact diagonalization, VQE, VarQITE, and QPE on prebuilt `qml.Hamiltonian` inputs.

- **Auto ansatz selection for model Hamiltonians**

  Added `ansatz_name="auto"` for expert-mode qubit-Hamiltonian runs.
  The selector inspects Pauli-term structure and chooses a conservative concrete ansatz:

  - `TFIM-HVA` for nearest-neighbor `ZZ` couplings with transverse `X` fields
  - `XXZ-HVA` for nearest-neighbor `XX + YY + ZZ` exchange models
  - `NumberPreservingGivens` for nearest-neighbor `XX + YY` hopping models
  - `StronglyEntanglingLayers` as the fallback for unclassified Hamiltonians

  Results now report the selected ansatz and decision metadata through `ansatz_selection`.

- **Model-specific non-molecule ansatzes**

  Added package-level ansatzes for compact model Hamiltonian benchmarks:

  - `NumberPreservingGivens` / `SSH-Givens`
  - `TFIM-HVA`
  - `XXZ-HVA` / `Heisenberg-HVA`

### Changed

- **Non-molecule notebooks use auto ansatz selection**

  Updated the TFIM, XXZ Heisenberg, and SSH notebooks to set `ANSATZ_NAME = "auto"` while keeping explicit `ANSATZ_KWARGS` depth choices.

### Fixed

- **Expert-mode Hamiltonian caching**

  VQE, VarQITE, VarQRTE, and QPE expert-mode runs with prebuilt `qml.Hamiltonian` inputs now participate in caching.
  Cache signatures include a canonical Pauli-term Hamiltonian fingerprint, qubit count, reference bitstring, resolved ansatz, `ansatz_kwargs`, solver settings, seed, and noise settings.
  `force=True` recomputes these non-molecule runs; matching `force=False` runs reuse cached JSON records.

## [0.3.20] - April 20, 2026

### Changed

- Broadened the scoped `mypy` gate to include the public solver orchestration modules, CLI entrypoints, engine layers, Hamiltonian wrappers, run I/O helpers, VQE ansatz/optimizer support, QPE noise helpers, and shared infrastructure.

### Fixed

- Added narrow typing annotations, an explicit UCC ansatz data cache, CLI active-space argument handling, and local helper renames so the expanded type gate passes without changing runtime behavior.

---

## [0.3.19] - April 20, 2026

### Changed

- Refreshed package metadata for the next `0.3.19` release.
- Broadened the scoped `mypy` gate to cover additional shared chemistry, geometry, and noise helpers.

### Fixed

- Added a typed noise-value conversion helper so built-in noise summary / tag formatting passes the broader type gate cleanly.

## [0.3.18] - April 20, 2026

### Changed

- Bumped the package release metadata to `0.3.18`.

## [0.3.17] - April 20, 2026

### Added

- **QPE calibration decision-map benchmark**

  Added `notebooks/benchmarks/qpe/H2/Calibration_Decision_Map.ipynb` to turn QPE calibration output into decision-ready tables and diagnostics for H2.

  The notebook reports:

  - ranked QPE configuration candidates
  - absolute energy error against an exact H2 reference
  - default-adequacy checks for the package baseline QPE settings
  - branch-selection, dominant-bin, and resolution / alias-risk diagnostics

- **Reusable QPE benchmark helpers**

  Added shared helpers in `common.benchmarks` for:

  - QPE branch-candidate phase / energy interpretation
  - flat per-result QPE calibration diagnostics
  - calibration run-plan generation that runs analytic configurations once and finite-shot configurations across seeds

### Changed

- **Notebook roadmap and index updated**

  Updated `notebooks/BENCHMARK_ROADMAP.md` and `notebooks/README_notebooks.md` to include the QPE calibration decision-map notebook and mark the H2 follow-on as added.

- **Scoped mypy gate added to lint workflow**

  Added a phased `mypy` configuration for selected shared helper modules and enabled a scoped mypy check in `.github/workflows/lint.yml`.

- **Requirements aligned with package metadata**

  Updated `requirements.txt` so runtime dependency bounds mirror `pyproject.toml`, including the NumPy and SciPy upper bounds.

### Fixed

- **Typed canonical noise metadata**

  Added an explicit mixed-value dictionary annotation in `common.persist.canonical_noise(...)` so the new scoped mypy gate passes cleanly.

## [0.3.16] - April 18, 2026

### Added

- **New benchmark notebooks for noise robustness and LiH comparisons**

  Added benchmark notebooks for:

  - `notebooks/benchmarks/vqe/H2/Noise_Robustness_Benchmark.ipynb` — a unified H2 VQE noise benchmark comparing multiple channel types under one shared protocol
  - `notebooks/benchmarks/comparisons/LiH/Cross_Method_Comparison.ipynb` — a decision notebook comparing VQE, VarQITE, and QPE on one shared active-space LiH problem
  - `notebooks/benchmarks/comparisons/LiH/Reproducibility_Benchmark.ipynb` — a LiH reproducibility notebook covering seed spread, noisy-vs-noiseless variation, and forced-vs-cached timing

- **Shared benchmark and metric helpers**

  Added reusable helpers in `common/` so benchmark notebooks and package code can rely on one standard implementation for:

  - fidelity computation
  - timed execution
  - summary statistics
  - exact-ground / problem-summary helpers for resolved chemistry problems

### Changed

- **Notebook benchmark roadmap and index updated**

  Updated `notebooks/BENCHMARK_ROADMAP.md` and `notebooks/README_notebooks.md` to reflect the new benchmark coverage, clarify the remaining QPE calibration follow-on work, and keep notebook additions focused on non-overlapping decision-grade studies.

- **Benchmark notebooks now use shared package helpers**

  Updated benchmark notebooks to consume the new `common` helpers instead of carrying duplicate local implementations for timing, fidelity, and exact-reference summary logic.

- **Notebook cache policy clarified**

  Notebook `force=` usage is now more deliberate:

  - comparison and decision notebooks prefer `force=False` where cache reuse is appropriate
  - fresh-run tutorials and quench-style workflows keep `force=True` where recomputation is part of the notebook's purpose
  - notebook markdown now explains that choice where it is likely to be non-obvious

- **Tooling pins aligned across local dev and CI**

  Updated the lint workflow so CI uses the same `black` and `ruff` versions pinned in `pyproject.toml`.

### Fixed

- **Cached results without runtime metadata are now treated as stale**

  `run_vqe(...)`, `run_qite(...)`, `run_qrte(...)`, and `run_qpe(...)` now reject cache entries that contain neither `compute_runtime_s` nor legacy `runtime_s`, recomputing and refreshing those artifacts automatically when needed.

- **Cross-method notebook runtime handling**

  Fixed the LiH cross-method comparison notebook so missing optional runtime fields are handled safely instead of failing on `float(None)`.

- **Notebook plotting and layout issues**

  Fixed the H2 noise-robustness notebook layout so the shared legend and figure title no longer overlap.

## [0.3.14] - April 13, 2026

### Added

- **Expanded small-system molecule registry**

  Added curated atom and atomic-ion entries for small benchmarkable systems in the
  shared molecule registry:

  - `He`, `He+`
  - `Li`, `Li+`
  - `Be`, `Be+`
  - `B`, `B+`
  - `C`, `C+`
  - `N`, `N+`
  - `O`, `O+`
  - `F`, `F+`
  - `Ne`

  This extends the standard chemistry path for low-qubit studies without requiring
  explicit geometry setup or expert-mode Hamiltonian inputs.

- **Registry coverage notebook**

  Added `notebooks/benchmarks/comparisons/multi_molecule/Registry_Coverage.ipynb`
  to summarize the built-in chemistry registry with resolved qubit counts, term
  counts, charge and multiplicity defaults, and exact-ground reference energies.

- **Shared registry-coverage helper**

  Added `common.summarize_registry_coverage(...)` so notebooks and scripts can
  reuse one standard table-building path for registry molecule coverage.

### Changed

- **Open-shell standard chemistry builds now use OpenFermion directly**

  Open-shell registry and explicit-geometry builds now route straight to the
  OpenFermion backend instead of first failing through the default PennyLane-qchem
  backend, removing repeated fallback warnings in notebooks such as the hydrogen-family benchmark.

- **Input documentation now describes supported molecule names explicitly**

  Added a `Supported Molecule Inputs` section to `USAGE.md` and summarized the same
  guidance in `README.md` so users can see when to use registry names, geometry tags,
  explicit geometry mode, or expert mode.

- **Hydrogen-family benchmark exact references corrected**

  Updated the hydrogen-family benchmark to compare against same-electron-sector
  exact ground energies rather than the unrestricted global minimum of the full
  qubit Hamiltonian.

## [0.3.13] - April 13, 2026

### Added

- **Low-qubit multi-molecule VQE benchmark helper**

  Added `run_vqe_low_qubit_benchmark(...)` to benchmark supported registry
  molecules up to a chosen qubit limit, aggregating runtime and exact-ground
  error statistics across seeds for small-system comparison work.

- **Cached compute-runtime metadata across public runners**

  `run_vqe(...)`, `run_qite(...)`, `run_qrte(...)`, and `run_qpe(...)` now
  return `runtime_s`, `compute_runtime_s`, and `cache_hit` so benchmark code
  can distinguish cache-load latency from original compute cost.

- **Low-qubit VQE benchmark notebook**

  Added `notebooks/benchmarks/comparisons/multi_molecule/Low_Qubit_VQE_Benchmark.ipynb`
  as the notebook-facing companion for the low-qubit benchmark helper.

### Changed

- **VQE CLI now matches calibrated optimizer-default behaviour**

  `vqe --stepsize` is now optional.
  When omitted, the CLI preserves the same calibrated per-optimizer default stepsize behaviour as the Python APIs instead of forcing a legacy fixed `0.2` learning rate.

### Fixed

- Fixed stale VQE CLI argument forwarding that still cast `stepsize` eagerly in
  standard VQE, compare-noise, and post-VQE excited-state workflows, preventing
  the new optimizer-default resolution path from taking effect.
- Fixed optimizer documentation to reflect the canonical
  `NesterovMomentum` registry entry, the alias model, and the current
  calibrated default-stepsize registry layout.
- Fixed notebook and documentation path references so the renumbered
  `getting_started/` notebook names are referenced consistently.

## [0.3.12] - April 13, 2026

### Added

- **Reproducibility and scaling benchmark notebooks**

  Added benchmark notebooks for:

  - H2 reproducibility, including seed spread, cache timing, and noisy-vs-noiseless comparisons
  - multi-molecule scaling across H2, LiH, and BeH2

- **Default-calibration benchmark notebooks**

  Added dedicated notebooks to calibrate package defaults for:

  - VQE
  - VarQITE
  - QPE

  These notebooks are intended to be kept as benchmark artifacts so future default changes can be justified from recorded sweeps rather than one-off intuition.

### Changed

- **Solver defaults are now benchmark-backed**

  Updated default settings to match the current calibration work:

  - `run_vqe(...)`: `ansatz_name="UCCSD"`, `optimizer_name="Adam"`, `stepsize=0.2`, `steps=75`
  - `run_qite(...)`: `ansatz_name="UCCSD"`, `dtau=0.2`, `steps=75`
  - `run_qpe(...)`: `n_ancilla=4`, `t=1.0`, `trotter_steps=2`, `shots=1000`

  QPE defaults are documented as H2-calibrated baseline defaults: good small-molecule starting values, not globally optimized settings for every chemistry problem.

- **Notebook organization and guidance refined**

  Updated notebook indexes, roadmap notes, and comparison notebooks to reflect:

  - the new benchmark / default-calibration coverage
  - pruning of redundant notebooks
  - clearer distinctions between introductory, benchmark, and specialized workflows

- **Canonical ansatz registry exposed**

  `vqe.ansatz.ANSATZES` now exposes only canonical UCC names (`UCCS`, `UCCD`, `UCCSD`) instead of duplicate alias entries.

### Fixed

- Fixed invalid ansatz handling so unsupported ansatz names fail immediately instead of silently falling back in VarQITE-related workflows.
- Fixed package-side Matplotlib environment setup to reduce writable-config warnings and avoid eager Matplotlib imports on ordinary package import paths.
- Fixed the H2 ansatz-comparison notebook to use the canonical ansatz registry cleanly and improved its plotting readability.

---

## [0.3.11] - April 13, 2026

### Added

- **Non-molecule / expert-mode qubit Hamiltonian support**

  Added direct Hamiltonian workflows across the public Python APIs so algorithm benchmarking no longer has to go through the chemistry pipeline:

  - `run_vqe(..., hamiltonian=H, num_qubits=..., reference_state=...)`
  - `run_qite(..., hamiltonian=H, num_qubits=..., reference_state=...)`
  - `run_qrte(..., hamiltonian=H, num_qubits=..., reference_state=...)`
  - `run_qpe(..., hamiltonian=H, hf_state=..., system_qubits=...)`

- **Shared problem-resolution layer**

  Added `common.problem.resolve_problem(...)` as the central input-normalization path for molecule, explicit-geometry, and expert-mode runs.

- **Result-path override support**

  Added `VQE_PENNYLANE_DATA_DIR` support so tests and scripted runs can redirect generated `results/` and `images/` artifacts to a separate writable root.

### Changed

- **Documentation updated for expert mode**

  `README.md`, `USAGE.md`, and architecture notes now describe the non-molecule workflows and the shared problem-resolution model explicitly.

- **Solver internals simplified around shared inputs**

  VQE, QPE, VarQITE, and VarQRTE now rely more consistently on the common resolution / metadata path instead of maintaining parallel per-solver input handling.

### Fixed

- Fixed wire-normalization and reference-state handling for direct Hamiltonian workflows so non-consecutive / non-integer operator wires are accepted consistently.
- Fixed cache-signature and output-metadata handling to include the resolved shared problem fields consistently across supported workflows.
- Expanded regression coverage for expert-mode execution, run signatures, cache behavior, and public API expectations.

---

## [0.3.10] – April 12, 2026

### Added

- **Benchmark roadmap for notebooks**

  Added a notebook-facing benchmark roadmap to clarify the highest-value next additions for:

  - reproducibility studies
  - scaling comparisons
  - QPE calibration sweeps
  - cross-method comparisons
  - noise robustness studies

- **New benchmark notebooks**

  - `notebooks/benchmarks/qpe/H2/Calibration_Sweep.ipynb` — calibrates QPE energy quality against ancilla count, evolution time, Trotter steps, and shots, with explicit phase / aliasing diagnostics
  - `notebooks/benchmarks/comparisons/H2/Cross_Method_Comparison.ipynb` — compares VQE, QPE, and VarQITE on a shared H2 Hamiltonian using public package APIs

- **Improved analysis notebooks**

  - `notebooks/vqe/H2O/Bond_Angle.ipynb` now performs a coarse-to-refined angle scan, shows the scan tables directly, and estimates the optimum angle from a local quadratic fit instead of only choosing the lowest sampled point

### Fixed

- Fixed `run_qpe(..., shots=None)` so analytic QPE mode now returns probabilities instead of failing on sample-based measurement requests.
- Fixed `python -m qpe` to return a nonzero exit code on failure so CI and shell workflows can detect errors reliably.
- Fixed `python -m qpe` explicit-geometry CLI support to match the documented Python API / changelog contract.
- Fixed the QPE CLI qubit summary to report the stored system-qubit field correctly.
- Fixed duplicated solver-side input resolution by routing VQE, QPE, VarQITE, and VarQRTE through a shared `common.problem.resolve_problem(...)` layer.
- Fixed QPE expert mode to reject partial expert inputs instead of silently falling back when only `hamiltonian` or only `hf_state` is provided.

### Internal

- Expanded QPE regression coverage for:

  - analytic `shots=None` execution
  - explicit-geometry CLI invocation
  - nonzero CLI failure status
- Added direct tests for shared problem resolution, including expert-mode wire normalization and explicit-geometry metadata handling.

---

## [0.3.8] – April 11, 2026

### Added

- **Variational Quantum Real-Time Evolution (VarQRTE)** as a first-class projected-dynamics workflow in the `qite` package:

  - `run_qrte(...)` Python API
  - `qite run-qrte` CLI entrypoint
  - real-time McLachlan update support alongside VarQITE
  - parameter-history output for observable reconstruction and benchmarking

- **Prepared-state VarQRTE support**

  `run_qrte(...)` now accepts `initial_params`, enabling real-time evolution from states prepared by prior VQE / QITE workflows instead of only from default ansatz initialization.

- **New VarQRTE notebooks**

  - `notebooks/getting_started/11_getting_started_qrte_h2.ipynb` — prepared-state VarQRTE usage demo
  - `notebooks/qite/H2/Real_Time.ipynb` — package-client VarQRTE workflow
  - `notebooks/benchmarks/qite/H2/Exact_QRTE_Benchmark.ipynb` — exact-vs-VarQRTE H2 quench benchmark

- **Dedicated notebook benchmark layout**

  benchmark / comparison notebooks now live under:

  - `notebooks/benchmarks/vqe/`
  - `notebooks/benchmarks/qpe/`
  - `notebooks/benchmarks/qite/`

### Changed

- **Excited-state geometry handling unified**

  `SSVQE` and `VQD` now route explicit-geometry workflows through the shared Hamiltonian builder rather than ad hoc Hamiltonian construction paths.

- **Projected-dynamics framing updated**

  Documentation now treats `qite/` as the projected-dynamics package for:

  - VarQITE
  - VarQRTE

  rather than describing it only as imaginary-time evolution.

- **Notebook organization clarified**

  tutorial / getting-started notebooks remain under `notebooks/getting_started/`, while reproducible comparison and validation workflows have been separated into `notebooks/benchmarks/`.

### Fixed

- Fixed broken explicit-geometry support in QPE where `run_qpe(...)` forwarded geometry kwargs that `qpe.hamiltonian.build_hamiltonian(...)` did not accept.
- Fixed missing fermion-to-qubit `mapping` propagation in:

  - SSVQE execution
  - SSVQE cache metadata
  - VQD CLI forwarding

- Fixed charge propagation through chemistry-inspired UCC ansatz plumbing so charged systems no longer silently use neutral excitation bookkeeping.
- Fixed the remaining QITE chemistry-ansatz delegation issue by routing through the shared VQE ansatz builder while preserving a true VarQITE implementation.
- Fixed a QITE UCCSD stagnation bug caused by double reference-state preparation in delegated chemistry ansatzes.
- Fixed malformed QRTE notebook labels and stale notebook path references after the benchmark reorganization.

### Internal

- Expanded regression coverage for:

  - QPE explicit geometry
  - excited-state mapping forwarding
  - charged UCC ansatz construction
  - QITE charge-aware ansatz delegation
  - VarQITE UCCSD descent on H2
  - VarQRTE prepared-state initialization

- Added `.codex` and `.codex/` to `.gitignore`.

---

## [0.3.7] – April 9, 2026

### Added

- **Explicit geometry support across VQE, QPE, and QITE workflows**

  All major ground-state and imaginary-time solvers can now operate either:

  - from a molecule registry entry (e.g. `"H2"`)
  - from fully user-specified molecular geometry

  Explicit geometry inputs include:

  - `symbols`
  - `coordinates`
  - `basis`
  - `charge`
  - `unit`
  - `mapping`

  enabling workflows such as:

  - custom bond lengths
  - non-registry molecules
  - geometry overrides in tutorial notebooks
  - consistent benchmarking across VQE, QPE, and QITE

- **Unified Hamiltonian metadata interface**

  All algorithm-facing Hamiltonian builders now return:

  ```
  (H, n_qubits, hf_state, symbols, coordinates, basis, charge, mapping_out, unit_out)
  ```

  ensuring a single consistent contract between:

  - `vqe.hamiltonian`
  - `qpe.hamiltonian`
  - `qite.hamiltonian`
  - `common.hamiltonian`

- **New geometry override tutorial**

  ```
  notebooks/getting_started/08_geometry_override_h2.ipynb
  ```

  demonstrates:

  - registry vs explicit geometry workflows
  - direct control of molecular structure
  - consistent solver behaviour across representations

- **Improved QPE visualisation**

  - bitstring probability plots now render correctly for multi-bit ancilla registers
  - axis label overlap resolved using rotated tick labels and tight layout
  - consistent plotting behaviour aligned with `common.plotting`

- **CLI support for explicit geometry**

  `python -m vqe`, `python -m qpe`, and `python -m qite` now accept:

  ```
  --symbols
  --coordinates
  --basis
  --charge
  --unit
  ```

  allowing command-line execution of custom molecular systems without modifying source code.

---

### Changed

- **run_vqe(), run_qpe(), and run_qite() APIs standardized**

  Solver entrypoints now share a consistent geometry interface:

  ```python
  symbols=None
  coordinates=None
  basis="sto-3g"
  charge=0
  unit="angstrom"
  mapping="jordan_wigner"
  ```

  allowing uniform usage patterns across algorithms.

- **common.hamiltonian promoted as single source of truth**

  All solver-specific Hamiltonian wrappers now delegate to:

  ```
  common.hamiltonian.build_hamiltonian(...)
  ```

  eliminating duplicated logic and preventing drift between algorithm implementations.

- **Configuration hashing extended**

  geometry metadata (`symbols`, `coordinates`, `basis`, `charge`, `unit`) now contributes to:

  - run configuration dictionaries
  - cache keys
  - JSON metadata records

  ensuring reproducibility across geometry overrides.

- **Notebooks updated to use public APIs only**

  tutorial notebooks now rely exclusively on:

  ```
  run_vqe
  run_qpe
  run_qite
  build_hamiltonian
  ```

  avoiding internal imports and improving long-term maintainability.

---

### Fixed

- Fixed unpacking errors caused by inconsistent Hamiltonian return signatures.
- Fixed missing `charge` propagation through VQE configuration dictionaries.
- Fixed QPE CLI import error where `build_hamiltonian` was not defined in `qpe.core`.
- Fixed incompatibilities between registry-based and explicit-geometry workflows.
- Fixed QPE plotting readability issues due to overlapping ancilla bitstring labels.
- Fixed inconsistent metadata propagation between QPE, QITE, and VQE pipelines.

---

### Internal

- Harmonized solver interfaces across:

  - VQE
  - QPE
  - QITE

  enabling future algorithms to integrate with minimal infrastructure changes.

- Reduced implicit coupling between solver packages by routing all molecular construction through `common`.

- Improved forward compatibility for:

  - geometry scans
  - basis comparisons
  - molecular dataset benchmarking
  - future chemistry-oriented tutorials

---

## [0.3.5] – March 12, 2026

### Changed

- **Comprehensive documentation refresh** across the project:

  - `README.md` reorganized for clearer separation between project overview, solver capabilities, and package structure.
  - `USAGE.md` expanded and clarified to document all CLI workflows (VQE, ADAPT-VQE, LR-VQE, EOM-VQE, QSE, EOM-QSE, SSVQE, VQD, QPE, QITE) with consistent CLI/API examples.
  - `THEORY.md` substantially expanded and reorganized:

    - clearer background section connecting quantum chemistry to VQE/QPE/QITE,
    - structured explanation of excited-state methods,
    - improved comparison of post-VQE vs variational excited-state approaches,
    - additional discussion of mappings, ansatz design, and imaginary-time evolution.

- **Documentation structure made consistent across the repository**:

  - Theory, usage, and architecture content now separated cleanly between
    `README.md`, `USAGE.md`, and `THEORY.md`.
  - Table-of-contents anchors and section hierarchy aligned across documents.

### Fixed

- Corrected outdated or inconsistent documentation references after the introduction of
  LR-VQE, EOM-VQE, QSE, and EOM-QSE.
- Fixed stale table-of-contents anchors and section names in `THEORY.md`.

### Internal

- **Repository hygiene improvements**:

  - `.gitignore` simplified and standardized for Python packaging, notebooks, and generated artifacts.
  - Ensured generated outputs (`results/`, `images/`, build artifacts) remain excluded from version control.

- Minor consistency improvements across documentation and project metadata in preparation for the **0.3.5 release**.

---

## [0.3.4] – February 26, 2026

### Added

- **Equation-of-Motion VQE (EOM-VQE)** as a first-class post-VQE excited-state method in the `vqe` package:

  - Implements **tangent-space full-response EOM-VQE** (positive-root spectrum) as a sister method to LR-VQE.
  - Builds tangent vectors using finite-difference parameter derivatives evaluated at a **converged VQE reference**.
  - Solves a stabilized full-response eigenproblem using overlap-spectrum filtering + whitening,
    returning excitation energies $\omega_i$ and excited-state energies $E_i = E_0 + \omega_i$.
  - Designed explicitly as **noiseless-only** (statevector reference), consistent with tangent-space response theory.

- **Equation-of-Motion QSE (EOM-QSE)** as a first-class post-VQE excited-state method in the `vqe` package:

  - Implements commutator-based EOM in an operator manifold via the generalized eigenvalue problem
    $A c = \omega S c$ with $A_{ij}=\langle\psi|O_i^\dagger[H,O_j]|\psi\rangle$ and $S_{ij}=\langle\psi|O_i^\dagger O_j|\psi\rangle$.
  - Handles the generally **non-Hermitian** reduced problem by selecting **positive, real-dominant** roots
    using `imag_tol` and `omega_eps` filtering.
  - Uses a Hamiltonian-driven Pauli pool (plus identity) with overlap filtering for numerical stability.
  - Designed explicitly as **noiseless-only** (statevector reference), consistent with the current post-VQE workflow.

- **EOM spectrum plotting utilities**:

  - `vqe.visualize.plot_eom_vqe_spectrum(...)`
  - `vqe.visualize.plot_eom_qse_spectrum(...)`
  - Mirrors the LR-VQE plotting conventions: exact spectrum vs post-VQE roots matched by nearest exact level index,
    with per-root $|\Delta E|$ annotations and molecule pretty titles (subscripts) while keeping filenames ASCII-safe.

- **New EOM example notebooks** (pure package clients):

  - `notebooks/vqe/H2/EOM_VQE.ipynb` — exact-spectrum benchmark + EOM-VQE excited energies vs nearest exact eigenvalues.
  - `notebooks/vqe/H2/EOM_QSE.ipynb` — exact-spectrum benchmark + EOM-QSE roots (real-dominant selection) vs nearest exact eigenvalues.

- **EOM CLI support** via `python -m vqe --eom-vqe` and `python -m vqe --eom-qse`:

  - Runs EOM-VQE / EOM-QSE using the same molecule/ansatz/optimizer configuration flags as VQE.
  - Optional plotting / saving of spectrum figures using the standard `--plot` / `--save` semantics.

- **New minimal EOM tests**:

  - End-to-end pytest coverage for EOM-VQE and EOM-QSE on H₂, including deterministic behavior given seed + forced recomputation,
    sorted/finite roots, and presence/structure of diagnostics + configuration metadata.

### Changed

- **EOM caching prefixes made solver-specific (no legacy behavior):**

  - EOM-VQE results now use the prefix token **`eom_vqe`** (previously ambiguous `eom`).
  - EOM-QSE results now use the prefix token **`eom_qse`** (previously ambiguous `eom`).

  This guarantees EOM-VQE and EOM-QSE caches cannot collide and ensures strict reproducibility.

- **Documentation updates across the project**:

  - `README.md` — EOM-VQE and EOM-QSE added to solver overview and project capabilities.
  - `USAGE.md` — EOM-VQE and EOM-QSE documented alongside other post-VQE excited-state workflows (CLI + API).
  - `THEORY.md` — excited-state discussion extended to include full-response tangent-space EOM-VQE and commutator EOM-QSE.
  - `notebooks/README_notebooks.md` — EOM notebooks added alongside LR-VQE and QSE in the H₂ section.

### Internal

- EOM methods implemented **without introducing new infrastructure layers**:

  - reuse the existing VQE engine for devices/ansatz/state QNodes,
  - reuse `common` plotting/I/O conventions via existing utilities,
  - maintain deterministic hashing and JSON-first run records consistent with the broader suite.

---

## [0.3.3] – February 14, 2026

### Added

- **Linear-Response VQE (LR-VQE)** as a first-class post-VQE excited-state method in the `vqe` package:

  - Implements **tangent-space TDA LR-VQE** via the generalized eigenvalue problem
    $A c = \omega S c$, solved by **overlap-spectrum filtering + whitening** for numerical stability.
  - Builds tangent vectors using finite-difference parameter derivatives evaluated at a **converged VQE reference**.
  - Returns excitation energies $\omega_i$ and excited-state energies $E_i = E_0 + \omega_i$, plus diagnostics
    (overlap spectrum, kept rank, conditioning, and thresholds).
  - Designed explicitly as **noiseless-only** (statevector reference), consistent with tangent-space LR theory.

- **LR-VQE spectrum plotting utility**:

  - `vqe.visualize.plot_lr_vqe_spectrum(...)`
  - Plots the exact spectrum and LR-VQE roots **matched to nearest exact level index** (no horizontal jitter),
    with per-root $|\Delta E|$ annotations.
  - Uses molecule **pretty titles** (subscripts) while keeping filenames **ASCII-safe** via shared plotting utilities.

- **New LR-VQE example notebook**:

  - `notebooks/vqe/H2/LR_VQE.ipynb`
  - Demonstrates end-to-end LR-VQE workflow on H₂:

    - exact-spectrum benchmark,
    - deterministic VQE reference $E_0$ and parameters $\theta^\*$ (used to build the tangent space),
    - tangent-space generalized EVP (TDA),
    - comparison against nearest exact eigenvalues with $|\Delta E|$ reporting.
  - Written as a **pure package client**, using only public APIs.

- **LR-VQE CLI support** via `python -m vqe --lr-vqe`:

  - Runs LR-VQE using the same molecule/ansatz/optimizer configuration flags as VQE.
  - Optional plotting / saving of the LR spectrum figure using the standard `--plot` / `--save` semantics.

- **New LR-VQE deterministic test**:

  - Minimal end-to-end pytest covering:

    - successful execution on H₂,
    - deterministic results given seed and forced recomputation,
    - sorted, finite excitation energies and eigenvalues,
    - presence and structure of diagnostics and configuration metadata.

### Changed

- **`run_vqe()` result schema extended** to support post-VQE methods cleanly:

  - Adds `final_params` (optimized parameter vector) and `params_history` (parameter trajectory).
  - Enables true post-VQE methods (e.g., LR-VQE) without rebuilding optimization logic externally.

- **Documentation updates across the project**:

  - `README.md` — LR-VQE added to solver overview and project capabilities.
  - `USAGE.md` — LR-VQE documented alongside other post-VQE excited-state workflows (CLI + API).
  - `THEORY.md` — excited-state discussion extended to include tangent-space linear response (TDA).
  - `notebooks/README_notebooks.md` — LR-VQE notebook added in the H₂ section.

### Fixed

- Standardized access to VQE optimized parameters for post-processing workflows by introducing `final_params`
  (eliminates brittle reliance on implicit/legacy parameter keys).

### Internal

- LR-VQE implemented **without introducing new infrastructure layers**:

  - reuses the existing VQE engine for devices/ansatz/state QNodes,
  - reuses `common` plotting/I/O conventions via existing utilities.

## [0.3.2] – February 8, 2026

### Added

- **Quantum Subspace Expansion (QSE)** as a first-class post-VQE excited-state method in the `vqe` package:

  - Implements standard QSE via subspace projection around a converged VQE reference state.
  - Operator pools constructed from top-|coeff| Pauli terms of the molecular Hamiltonian (plus identity).
  - Generalized eigenvalue problem $Hc = ESc$ solved with overlap-matrix eigenvalue filtering for numerical stability.
  - Returns lowest-*k- approximate eigenvalues with detailed diagnostics (subspace rank, conditioning, kept modes).
  - Designed explicitly as **noiseless-only**, consistent with statevector-based QSE theory.

- **New QSE example notebook**:

  - `notebooks/vqe/H2/QSE.ipynb`
  - Demonstrates end-to-end QSE workflow on H₂:

    - cached VQE reference,
    - subspace construction,
    - comparison against the exact qubit Hamiltonian spectrum,
    - visualization of QSE vs exact energies.
  - Written as a **pure package client**, using only public APIs and shared plotting utilities.

- **New QSE smoke + sanity tests**:

  - Minimal end-to-end pytest covering:

    - successful execution on H₂,
    - correct handling of reduced-rank subspaces,
    - sorted, finite eigenvalues,
    - presence and structure of diagnostics and configuration metadata.
  - Integrated into the existing test suite without increasing runtime instability.

### Changed

- **Documentation updates across the project**:

  - `README.md` — QSE added to the solver overview and project capabilities.
  - `USAGE.md` — clarified solver scope and excited-state landscape.
  - `THEORY.md` — extended excited-state discussion to include subspace-based (post-VQE) methods.
  - `notebooks/README_notebooks.md` — QSE notebook added, positioned alongside SSVQE and VQD.

- **Internal linear-algebra handling hardened**:

  - Explicit use of complex-valued Hamiltonian matrices where required to avoid silent imaginary-part truncation.
  - Improves numerical correctness without altering existing solver semantics.

### Fixed

- Prevented silent truncation of requested QSE eigenvalues when subspace rank is reduced by overlap filtering.
- Eliminated ambiguous casting of complex Hamiltonians to real arrays in internal linear-algebra paths.

### Internal

- QSE implemented **without introducing new infrastructure layers**:

  - reuses `common.hamiltonian`, `common.persist`, `common.plotting`, and existing VQE caching semantics.
- Version bumped from **0.3.1 → 0.3.2**.

---

## [0.3.1] – February 7, 2026

### Added

- **Full ADAPT-VQE implementation** as a first-class solver in the `vqe` package:

  - Chemistry-oriented ADAPT-VQE with Hartree–Fock reference state.
  - Operator pools based on **UCC singles / doubles / singles+doubles** (`uccs`, `uccd`, `uccsd`).
  - Deterministic operator selection via maximum energy gradient
    $|\partial E / \partial \theta|$ evaluated at zero initialization.
  - Explicit inner/outer loop structure with configurable:

    - inner optimizer steps and step size,
    - maximum operator budget,
    - gradient stopping tolerance.
  - Fully compatible with existing VQE infrastructure:

    - device selection,
    - noise handling,
    - caching,
    - plotting,
    - run hashing.

- **ADAPT-VQE CLI support** via `python -m vqe --adapt`:

  - Unified with existing VQE / SSVQE / VQD CLI dispatcher.
  - Supports operator pool selection, stopping criteria, noise flags, plotting, and cache control.
  - Results cached under the same deterministic hashing and filesystem conventions as standard VQE.

- **ADAPT-VQE result schema** standardized and persisted:

  - Outer-loop energies.
  - Inner-loop convergence trajectories per ADAPT iteration.
  - Maximum gradient history used for stopping.
  - Ordered list of selected operators with wire indices.
  - Final optimized parameter vector.
  - Full run configuration embedded in JSON records.

- **New ADAPT-VQE smoke test**:

  - Ensures end-to-end execution, caching, and deterministic behavior.
  - Integrated into the existing pytest suite alongside VQE / QPE / QITE tests.

### Changed

- **`vqe` CLI generalized** to act as a unified driver for:

  - ground-state VQE,
  - excited-state solvers (SSVQE, VQD),
  - adaptive ansatz construction (ADAPT-VQE).

- Documentation updates across:

  - `README.md` — ADAPT-VQE promoted to a first-class solver with conceptual and CLI overview.
  - `USAGE.md` — explicit ADAPT-VQE CLI usage and Python API examples.

- Plotting for ADAPT-VQE integrated with `common.plotting`:

  - unified filename construction,
  - consistent molecule labeling,
  - reproducible image paths.

### Fixed

- Ensured ADAPT-VQE noise flags are canonicalized consistently with standard VQE
  (non-effective noise parameters no longer pollute cache keys or filenames).
- Prevented silent operator/parameter mismatches by enforcing strict length checks
  between selected operator lists and parameter vectors.

### Internal

- ADAPT-VQE implemented without introducing any new infrastructure layers:

  - reuses `common.hamiltonian`, `common.plotting`, `common.persist`, and existing VQE engine utilities.
- Test suite expanded to cover adaptive workflows without increasing runtime instability.

---

## [0.3.0] – January 25, 2026

### Added

- **Unified infrastructure layer (`common/`)** as the single source of truth for:

  - Hamiltonian construction (`common.hamiltonian`)
  - Filesystem layout (`common.paths`)
  - Naming and ASCII-safe identifiers (`common.naming`)
  - Plot routing and filenames (`common.plotting`)
  - Atomic JSON persistence and stable hashing (`common.persist`)

- Full **VarQITE (McLachlan) workflow** promoted to a first-class package:

  - Noiseless imaginary-time evolution with cached parameter trajectories.
  - Post-hoc noisy evaluation on `default.mixed` using density-matrix expectation values.
  - Depolarizing sweeps with multi-seed averaging and statistics.
  - Deterministic, seed-safe caching keyed on physical *and- numerical parameters.

- New **QITE CLI** with explicit command separation:

  - `qite run` for true VarQITE (pure-state, noiseless).
  - `qite eval-noise` for noisy evaluation and noise sweeps.

- **Round-trip caching tests** and **public API smoke tests** covering VQE, QPE, and QITE.
- ASCII-safe path guarantees for all result and image outputs (titles vs filenames formally separated).

### Changed

- **Major internal refactor of VQE, QPE, and QITE** to fully delegate:

  - Hamiltonians to `common.hamiltonian`
  - Paths to `common.paths`
  - Plot naming and routing to `common.plotting`
  - Hashing and persistence to `common.persist`

- Removed legacy `vqe_qpe_common` and replaced it with explicit, testable modules.
- Hardened all CLIs (VQE / QPE / QITE):

  - Deterministic run signatures
  - Identical caching semantics
  - Strict separation of computation, I/O, and plotting

- Standardized metadata returned by all Hamiltonian builders to ensure cross-algorithm compatibility.
- Notebooks updated to use **pure package APIs only** (no internal imports).

### Fixed

- Cache degeneracy and seed-collision bugs across QITE and QPE.
- Inconsistent molecule naming between paths and plot titles.
- Silent mismatches between Hamiltonian wire orderings in mixed stacks.
- Import-order and packaging errors revealed by full test isolation.

### Internal

- Repository architecture flattened and made fully explicit.
- All algorithms now share the same:

  - filesystem layout
  - naming rules
  - hashing logic
  - persistence model

- Test suite expanded to enforce architectural invariants, not just numerical correctness.

---

## [0.2.5] – January 12, 2026

### Added
- **Variational Quantum Deflation (VQD)** implementation for excited-state calculations:
  - Sequential k-state VQD workflow with deflation against previously converged states.
  - Noise-aware overlap penalties using density-matrix inner products.
  - Configurable deflation strength with support for ramped beta schedules.
  - Dedicated convergence plotting for multi-state VQD runs.
- Fully refactored **Subspace-Search VQE (SSVQE)** workflow:
  - Unified API consistent with the core VQE engine.
  - Explicit handling of k-state objectives with reproducible ordering of energies.
  - Improved noise support and plotting via shared visualization utilities.
- New VQE excited-state example notebooks:
  - `SSVQE.ipynb` and `SSVQE_Comparisons.ipynb`
  - `VQD.ipynb` and `VQD_Comparisons.ipynb`
- Public API exposure of excited-state solvers:
  - `run_ssvqe` and `run_vqd` available directly via `vqe` package imports.

### Changed
- Updated CLI (`python -m vqe`) to support:
  - Explicit SSVQE execution mode.
  - Clear separation between ground-state, SSVQE, and VQD workflows.
- Documentation updates across `README.md`, `USAGE.md`, and `THEORY.md`:
  - Excited-state methods promoted to first-class features.
  - Formal theoretical treatment of both SSVQE and VQD, including noise-aware formulations.
- Version bumped from **0.2.4 → 0.2.5**.

### Internal
- Refactored excited-state logic to reuse the shared VQE engine (devices, ansatz, noise, caching).
- Ensured deterministic ordering of excited-state energies independent of weight choices.

---

## [0.2.3] – December 22, 2025

### Added
- QPE CLI stability improvements
- Shared VQE/QPE common layer refinements

### Changed
- Notebook structure finalized (educational vs package-client split)
- Linting and CI workflows added (Black, Ruff, pytest)

### Fixed
- QPE CLI argument handling
- Import ordering and unused variables

---

## [0.2.2] – December 12, 2025

### Fixed
- Resolved GitHub Actions CI failures caused by invalid `pyproject.toml` license configuration.
- Corrected `project.license` to a valid SPDX string to satisfy PEP 621 validation.
- Removed deprecated and conflicting license classifiers that broke editable installs on CI.
- Fixed CI failures on Python 3.9 by aligning supported Python versions with PennyLane requirements.
- Ensured `pip install -e .` works reliably in clean CI environments.

### Changed
- Restricted supported Python versions to **>=3.10**, matching PennyLane ≥0.42 compatibility.
- Updated dependency constraints to prevent incompatible PennyLane versions being selected on older Python runtimes.
- Improved CI robustness by testing only supported Python versions.
- Bumped package version to **0.2.2**.

### Internal
- Verified full test suite passes locally and on GitHub Actions.
- Stabilised packaging and metadata to support future releases without CI regressions.

---

## [0.2.1] – November 30, 2025

### Fixed
- Resolved QPE sampling bug where 0-D arrays caused CLI crashes.
- Corrected `run_qpe()` handling to accept only keyword arguments.
- Updated `run_vqe()` test usage to match refactored API (removed deprecated arguments).
- Improved error handling in QPE CLI.
- Ensured QPE bitstring extraction works consistently across deterministic/nondeterministic outputs.

### Added
- Complete test suite overhaul for both VQE and QPE.
- GitHub Actions CI workflow (`tests.yml`) with Python 3.12 support.
- New minimal tests for VQE and QPE using unified Hamiltonian builder.
- Updated `USAGE.md` with accurate commands, outputs, and unified directory structure.

### Changed
- Bumped package version to **0.2.1**.
- Improved installation documentation.
- Unified plot and JSON output directories across VQE and QPE.
- Cleaned internal APIs for `run_vqe()` and `run_qpe()` to match the refactored package design.

---

## [0.2.0] – November 29, 2025

### Added
- First PyPI release of `vqe-pennylane`.
- Modularized `vqe/` and `qpe/` packages with shared logic under `vqe_qpe_common/`.
- Command-line interfaces for both VQE & QPE.
- Caching, plotting, and reproducible run hashing.
- Full molecule support (H₂, LiH, H₃⁺, H₂O).
- Noisy QPE via `default.mixed`.
- Initial example notebooks.
- Full repository refactor: new modules, documentation, directory structure.

---
