# Package and Studio roadmap

The [benchmark roadmap](notebooks/BENCHMARK_ROADMAP.md) lists the experiments
that will test these features on small molecules and low-qubit models.

## Studio

- Extend the recorded spectrum comparison to live solver jobs, additional
  sectors and multiple roots per method. Preserve preparation provenance
  when comparing saved runs.
- Extend geometry and active-space controls to more molecular presets.
  Allow recreation of Python and CLI runs when Studio can verify resolved
  inputs and Hamiltonian fingerprints.
- Paginate large experiment histories while preserving comparison selections.
- Add reproducibility bundles with immutable scientific records, resolved
  inputs, preparation provenance, environment metadata and integrity checks.
  Report missing inputs and incompatible environments on import.

## Molecular properties and excited states

- Recommend candidate active spaces under a qubit budget. Compare natural
  occupations with orbital-selection heuristics, report classical preprocessing
  cost and flag ambiguous or unstable choices.
- Track excited states across geometries using spin, symmetry and subspace
  overlaps in aligned orbital bases. Flag crossings and uncertain assignments.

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
