# Package Engineering Roadmap

Potential additions to the package, ordered by priority. Research questions and
proposed benchmark notebooks are tracked in the [notebook roadmap](notebooks/BENCHMARK_ROADMAP.md).

## Priority 0: Installation And Supported Environments

- Expand Python support by testing newer interpreters with a compatible PennyLane
  and NumPy dependency range. Promote the advisory NumPy compatibility check to
  required CI coverage once the package supports that range.

## Priority 1: CI And Merge Protection

- Consider activating the prepared main-branch ruleset to require fast tests,
  lint, package validation, and Studio checks before merge. Activation requires
  repository administrator access. See the [release guide](docs/releasing.md).

## Priority 1: Scientific References And State Diagnostics

- Extend small-system exact references to accept an electron-number and
  spin-projection sector for the solver's resolved geometry, basis, active space,
  and mapping. Keep the full qubit spectrum as the default and label the reference
  scope in benchmark outputs and Studio.
- Measure particle number, spin projection, total spin squared, energy variance,
  and selected-sector weight for statevectors and density matrices. Respect the
  qubit encoding when constructing observables and projectors.
- Validate the diagnostics across supported mappings with a case where the
  sector and full-space spectra differ, a state with known sector leakage, and
  an eigenstate and superposition with known energy variances.

## Priority 2: Complete Existing Solver Workflows

- **Prepared-state QPE.** Accept a reproducible preparation circuit or a
  simulator statevector from VQE or VarQITE. Validate dimensions, normalization,
  wire order, and mapping. Record preparation parameters and provenance in the
  cache identity, document preparation noise, and keep the phase-unwrapping
  reference selectable independently. Check analytic ancilla probabilities on
  known eigenstates and superpositions, then check finite-shot sampling.
- **Geometry-scan continuation.** Allow each scan point to start from its
  predecessor's parameters, with an independent chain for each seed. Keep
  independent seeded starts as the default. Check ansatz and parameter
  ordering, reference, mapping, and active space before transfer. Record scan
  direction and predecessor in the output so a warm start can be reproduced.
  Document how changing molecular orbitals affects interpretation of the transfer.
- **Observable trajectories.** Extract the exact QRTE notebook's analysis into
  helpers for reconstructing states from parameter histories, evaluating Pauli
  observables, and comparing trajectories with a reference. Preserve time grids,
  wire order, parameter shape, and state representation. Check the helpers
  against the notebook's existing fidelity and observable results and document
  storage and reconstruction costs.

## Priority 2: Incremental Studio Workflow Expansion

- Add explicit geometry and active-space controls through the shared problem
  resolver. Enable recreation of Python and CLI runs when their inputs can be
  recovered and verified.
- Expose prepared-state QPE once its Python API is available. Add VQD, SSVQE,
  and QSE-family spectrum views, and display VarQRTE observables against physical
  time. Exercise each workflow through the browser, including cache reuse and
  export.
- Paginate large run histories and add reproducibility bundles containing
  immutable artifacts, resolved inputs, preparation provenance, and environment
  metadata. Identify missing inputs and incompatible environments on import.

## Priority 2: Plot And Diagram Clarity

- Show low-qubit VQE absolute errors as points with seed-to-seed uncertainty on
  a logarithmic scale. Handle zero errors and intervals reaching zero explicitly.
  Update the plotting helper and notebook together.
- Improve label contrast in the QPE calibration heatmap. Add a matching exact
  ground-energy reference to the H₂ ansatz and mapping plots and use line styles
  that keep overlapping traces legible.
- Use horizontal level marks in LR-VQE, EOM-VQE, and EOM-QSE spectrum plots so
  the lowest exact level remains visible alongside estimates and error labels.
- Update the architecture diagrams to show cache-hit returns, cache-miss
  computation and storage, optimizer feedback to the ansatz, and the path for
  prebuilt Hamiltonians. Check the rendered diagrams and refresh affected
  notebook figures with the benchmark artifact exporter.

## Priority 3: Optional Cross-SDK Validation And Benchmarking

Use [quantum-backend-bench](https://github.com/SidRichardsQuantum/Quantum_Backend_Bench)
as an optional tool for validating small workloads produced by this package.
Reuse its translation and local simulator adapters. Keep chemistry inputs,
solver execution, and interpretation of energies here.

1. **Check the H₂ Hamiltonian.** Export the resolved weighted Pauli terms,
   including the identity coefficient, with explicit mapping and wire order.
   Translate for a second SDK and compare the dense matrices in the same basis
   within a declared numerical tolerance. Make this a standalone check that
   can run before circuit export is available.
2. **Replay a frozen VQE state.** Exercise circuit export first with a small
   explicit Hamiltonian and RY-CZ, then with H₂ and decomposed UCCSD. Export
   reference preparation, gate order, and final parameter bindings from one
   noiseless run. Compare its energy in Hartree on PennyLane and a second local
   simulator. Use individual Pauli expectations to diagnose disagreement and
   report the variational error against exact diagonalization separately.
3. **Compare QPE ancilla distributions.** Start with a basis-state input. Fix
   the resolved Hamiltonian, evolution time, Trotter step count and term order,
   and ancilla count. After aligning output bit order, compare the full analytic
   distributions using total variation distance and check the derived energies.
   For sampled runs, report shot uncertainty.
4. **Profile validated circuits.** Record depth, gate counts, and repeated
   execution timings under matching shot and measurement settings. Report setup
   and translation time separately from circuit execution and end-to-end solver
   time. Identify cache hits.

Keep the integration optional and test its dependency set independently of base
installation. Save the workload, bound parameters, environment, execution
settings, and native simulator results alongside benchmark outputs so each
comparison can be reproduced. Report unsupported circuit operations explicitly.
Measurement-cost studies belong in the [notebook benchmark roadmap](notebooks/BENCHMARK_ROADMAP.md#cross-sdk-validation-and-measurement-cost).
