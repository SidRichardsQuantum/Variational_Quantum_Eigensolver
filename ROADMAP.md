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
- The [README Quickstart](README.md#replay-the-h₂-excitation-in-studio) walks
  through toggling the QSE exchange operators in the recorded H₂ Studio replay.

## Priority 2: Molecular Properties

- `common.lih_dipole` reports the signed Li-to-H permanent dipole and its
  active-electron, frozen-core, and nuclear contributions in debye. The
  [two-distance benchmark](more_docs/common/molecule_registry.md#lih-permanent-dipole)
  compares exact and saved VQE states with independent PySCF CASCI references.
  The [active-space stretch study](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/LiH/Active_Space_Stretch.ipynb) compares energy and dipole errors
  with all-electron FCI over five distances. Selecting both axial virtuals and
  one transverse virtual gives an eight-qubit VQE energy within 0.990 mHa
  of FCI across the grid.
- `common.spin_summed_1rdm` exposes the active spatial-orbital density matrix.
  The [rectangular H₄ benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H4/Natural_Occupations.ipynb)
  checks its natural occupations against independent PySCF full CI.
- `common.transition_dipole` returns Cartesian transition moments in atomic
  units. The H₂ absorption benchmark compares expanded-QSE oscillator strengths
  with independent PySCF full-CI transition densities.

## Priority 2: Complete Existing Solver Workflows

- **Prepared-state QPE.** The Python runner now accepts saved VQE and VarQITE
  simulator states. Extend this to reproducible gate-level preparation circuits
  to model preparation noise and report hardware gate costs.
- Geometry scans support independent starts and per-seed forward or reverse
  continuation. The [N₂ stretch study](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/N2/bond_stretch.py)
  compares sector-energy errors and optimizer updates on a common grid.
- `qite.reconstruct_trajectory` replays parameter histories on the recorded time
  grid. The exact H₂ quench notebook uses `StateTrajectory` for observable
  expectations and squared fidelity. Studio and cross-SDK replay can use the
  same helpers.

## Priority 2: Incremental Studio Workflow Expansion

- Compatible saved LiH VQE runs now include the signed dipole, contributions,
  bond length, active space, axis, and units in Studio run detail and JSON export.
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
- **VarQRTE observable trajectories.** Use the trajectory reconstruction helpers
  to replay frozen states at initial, intermediate, and final times.
  Measure a time-varying Pauli observable on both SDKs. Report the difference
  between SDKs and each trajectory’s error against exact evolution on the same
  time grid.
