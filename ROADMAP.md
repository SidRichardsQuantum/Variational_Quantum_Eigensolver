# Package and Studio roadmap

The [benchmark roadmap](notebooks/BENCHMARK_ROADMAP.md) lists the experiments
that will test these features on small molecules and low-qubit models.

## Studio

- Build a spectrum viewer for VQD, SSVQE, QSE, LR-VQE, EOM-VQE and EOM-QSE.
  Overlay exact and estimated levels for a chosen sector. Show transitions,
  spin assignments, oscillator strengths and overlap heatmaps when the
  required states are available. Label unverified assignments explicitly.
  Support comparisons, cache reuse and export in browser tests.
- Extend geometry and active-space controls to more molecular presets.
  Allow recreation of Python and CLI runs when Studio can verify resolved
  inputs and Hamiltonian fingerprints.
- Paginate large experiment histories while preserving comparison selections.
- Add reproducibility bundles with immutable scientific records, resolved
  inputs, preparation provenance, environment metadata and integrity checks.
  Report missing inputs and incompatible environments on import.

## Molecular properties and excited states

- Estimate signed molecular dipoles from finite-shot Pauli measurements.
  Expose shot allocation, uncertainty and separate electronic, frozen-core
  and nuclear contributions.
- Recommend candidate active spaces under a qubit budget. Compare natural
  occupations with orbital-selection heuristics, report classical preprocessing
  cost and flag ambiguous or unstable choices.
- Track excited states across geometries using spin, symmetry and subspace
  overlaps in aligned orbital bases. Flag crossings and uncertain assignments.
- Expose response vectors where physically meaningful so users can check
  the state identity of LR and EOM roots independently of energy proximity.

## Solver diagnostics and resource costs

- Add VarQITE diagnostics for metric conditioning, effective rank, update
  norms, solver residuals and sensitivity to regularization. Distinguish
  convergence from stalled or unstable updates.
- Support reproducible gate-level VQE and VarQITE preparations for QPE.
  Account for preparation noise and report decomposed gate counts, depth,
  controlled evolution cost and ancilla requirements.
- Estimate QPE repetitions for a requested probability of observing the target
  bin. Report the assumptions and separate simulator timings from circuit costs.

## Independent simulator checks

- Replay the same physical H₂ state on PennyLane and Qiskit Aer under
  Jordan–Wigner, parity and Bravyi–Kitaev encodings. Compare energies and
  decoded occupation probabilities.
- Preserve channel placement during circuit decomposition and compare
  amplitude damping on an occupied qubit and a frozen H₂ circuit.
- Replay initial, intermediate and final VarQRTE states on both simulators.
  Compare time-varying observables against each other and exact evolution.
- Compare optional `quantum-backend-bench` measurement grouping with the
  package grouping at fixed Pauli terms, states, shot budgets and allocations.
