# Package Engineering Roadmap

Potential additions to the package, ordered by priority. Research questions and
proposed benchmark notebooks are tracked in the [notebook roadmap](notebooks/BENCHMARK_ROADMAP.md).

## Priority 0: Installation And Supported Environments

The fast CI matrix now covers Python 3.10–3.13 and both NumPy major versions.

## Priority 1: CI And Merge Protection

- Consider activating the prepared main-branch ruleset to require fast tests,
  lint, package validation, and Studio checks before merge. Activation requires
  repository administrator access. See the [release guide](docs/releasing.md).

## Priority 1: Scientific References And State Diagnostics

- The public `reference_spectrum` API accepts a resolved problem and an optional
  electron-number and spin-projection sector. `energy_variance` supports pure
  and mixed states in encoded wire order.
- `state_diagnostics` measures particle number, spin projection, total spin
  squared, and sector weight for pure and mixed states. Regression tests cover
  singlets, triplets, and known leakage under all three supported mappings.
- The saved H₂ analysis in Studio reports the sector, its ground energy in
  hartree, the preparation's absolute energy error in millihartree, and its
  sector weight. Use this case when extending the reference API to other systems.

## Priority 1: Replay Published Benchmark Results

- Fast CI checks the published H₂ grouped-measurement RMSE with five groups
  of 200 shots on the frozen UCCSD state. The expanded-pool QSE regression
  checks the squared overlap with the first sector excitation across mappings.
  Use the full notebook runs to refresh the published tables and figures.

## Priority 2: Molecular Properties

- **Package observable.** Compute the signed LiH permanent dipole in debye,
  with the positive axis pointing from Li to H. Return the active-electron,
  frozen-core, and nuclear contributions alongside their sum.
- **Two-bond-length benchmark.** At each of two LiH bond lengths, evaluate the
  package observable on the exact ground state and compare it with an independent
  full configuration interaction dipole in the same orbital space. Then evaluate
  the saved VQE state at that geometry and report its dipole error against the
  same reference.
- As the rectangular H₄ and H₂ absorption studies need them, expose the
  spin-summed one-particle density matrix and transition dipoles. Document
  orbital order, encoding, and units, and check natural occupations and
  oscillator strengths against full configuration interaction.

## Priority 2: Complete Existing Solver Workflows

- **Prepared-state QPE.** The Python runner now accepts saved VQE and VarQITE
  simulator states. Extend this to reproducible gate-level preparation circuits
  to model preparation noise and report hardware gate costs.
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

- **Saved LiH dipoles.** Once the two-bond-length benchmark validates the
  observable, show the signed dipole and its three contributions in the run
  detail and JSON export for compatible saved LiH VQE runs. Include the bond
  length, active space, axis convention, and units in both places.
- Extend the LiH bond-length and active-space controls to other molecular
  geometries. Enable recreation of Python and CLI runs when their inputs and
  Hamiltonian fingerprints can be verified.
- Add VQD, SSVQE,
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

The [completed finite-shot benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Finite_Shot_VQE.ipynb)
compares PennyLane qubit-wise commuting groups with individual measurements on
frozen RY-CZ and H₂ UCCSD states at 1,000 and 10,000 shots across 30 seeds.
It reports bias, observed RMSE, and the exact RMSE for each allocation.

- Remaining optional comparison: apply the `quantum-backend-bench` grouping
  helper to the same Pauli terms. Keep states, budgets, and allocation rules
  fixed and compare setting counts and analytic RMSE for the resulting groups.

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
