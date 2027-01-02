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

### Simulation replay

- **Quantum phase estimation** — Animate phase accumulation under controlled
  evolution and show how the inverse quantum Fourier transform turns phases
  into ancilla probabilities. Compare exact probabilities with shot counts.
- **Excited-state spectra** — Animate the existing H₂ QSE pool comparison.
  Highlight which exact levels gain overlap when exchange operators enter
  the pool. Keep the energy axis fixed across pool choices.
- **LiH dipole** — Animate the signed dipole along a bond scan with a fixed
  axis and origin. Show the electronic, frozen-core and nuclear contributions.
- **Noise and decoherence** — Step through a channel-strength scan on a fixed
  circuit and display state purity, fidelity and energy error against the
  noiseless reference.
- **Circuit execution** — Step through the gates of a small preparation
  circuit and synchronise the active gate with basis probabilities and
  reduced-qubit Bloch vectors.

## Molecular properties and excited states

- Recommend candidate active spaces under a qubit budget. Compare natural
  occupations with orbital-selection heuristics, report classical preprocessing
  cost and flag ambiguous or unstable choices.
- Track excited states across geometries using spin, symmetry and subspace
  overlaps in aligned orbital bases. Flag crossings and uncertain assignments.

## Solver diagnostics and resource costs

- Use the VarQITE diagnostics to compare fixed and adaptive regularization
  on ansatzes with redundant parameters.
- Extend QPE target-bin estimates to account for uncertainty in finite-shot
  probabilities, especially when the target is rarely observed.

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

## Machine learning research

- **Error mitigation** — Train energy corrections on paired noisy and noiseless
  runs. Compare with linear regression and zero-noise extrapolation on held-out
  circuits and noise levels. Report violations of the variational bound.
- **Neural quantum states** — Benchmark variational Monte Carlo with neural
  wavefunctions against exact diagonalization, VQE and VarQITE on TFIM and XXZ
  chains. Track sampling uncertainty and computational cost.
- **Learned ansatz selection** — Rank compatible circuits under a gate budget.
  Compare with the existing automatic selection rules on unseen systems.
- **Learned VarQITE dynamics** — Predict parameter updates and measure energy,
  fidelity and accumulated trajectory error against projected evolution.
- **Reinforcement learning for ADAPT-VQE** — Learn operator selection policies.
  Compare with gradient ranking at matched energy accuracy, including pool
  measurement costs and training overhead.
