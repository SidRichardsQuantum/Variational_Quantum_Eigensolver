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

## Priority 3: Finite-Shot VQE Measurement Benchmark

How much does qubit-wise commuting Pauli grouping change energy precision at a
fixed shot budget?

- Reuse the validated two-qubit RY-CZ and H₂ UCCSD states with their parameters
  frozen. For each state, compare measuring each non-identity Pauli term in its
  own setting with measuring compatible terms together using the optional
  `quantum-backend-bench` grouping helper. Add the identity contribution exactly
  in both estimates.
- Give each strategy 1,000 and 10,000 total shots per run. Split each budget as
  evenly as possible across its settings, assign leftover shots in a fixed order,
  and repeat each comparison with the same 30 seeds.
- For each state, strategy, and budget, report the number of settings, shots per
  setting, and the mean signed and root-mean-square energy errors in Hartree
  across seeds. Use the analytic expectation of the same frozen state as the
  reference so the comparison isolates measurement error.

## Priority 3: Cross-SDK Solver Validation

Extend the optional `quantum-backend-bench` checks on PennyLane and Qiskit Aer,
starting with the VQD overlap penalty and then mapping consistency.

- **VQD overlap penalty.** Freeze pairs of noiseless H₂ state preparations.
  Apply the first preparation followed by the inverse of the second on Aer.
  Compare the all-zero probability with the squared state overlap used by VQD.
  Cover identical, orthogonal, and partially overlapping states so the check
  distinguishes overlap magnitude from squared overlap.
- **Mapping consistency.** Prepare the same physical H₂ state under Jordan–Wigner,
  parity, and Bravyi–Kitaev. Export each Hamiltonian together with its encoded
  reference and preparation circuit. Compare energies across mappings and SDKs,
  then decode each output to occupation-number order and compare probabilities.
- **Noise-channel agreement.** Extend circuit export to preserve the wire and
  placement of an amplitude-damping channel through gate decomposition. First
  check that an occupied qubit has excited-state probability `1 − γ` after
  damping. Then apply the channel at the same point in a frozen H₂ circuit and
  compare energy and individual Pauli expectations at matched damping strengths.
- **VarQRTE observable trajectories.** Once the trajectory reconstruction helpers
  are available, replay frozen states at initial, intermediate, and final times.
  Measure a time-varying Pauli observable on both SDKs. Report the difference
  between SDKs and each trajectory’s error against exact evolution on the same
  time grid.
