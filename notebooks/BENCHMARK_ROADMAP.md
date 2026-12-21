# Benchmark roadmap

Extend existing studies where possible. Follow [the research guidelines](../RESEARCH.md)
and [benchmark schema](benchmarks/SCHEMA.md). Related implementation work is
listed in the [package and Studio roadmap](../ROADMAP.md).

## Accuracy and measurement budgets

- **Finite-shot LiH dipoles.** Compare uniform, coefficient-weighted and
  variance-aware allocation at 1,000, 10,000 and 100,000 shots across 30 seeds
  and five distances from 1.2 to 3.0 Å. Measure bias, RMSE, interval coverage
  and cost. Use exact state expectations and CASCI to separate sampling,
  preparation and active-space errors.
- **QPE resource efficiency.** Vary ancillas, Trotter steps and preparation.
  Compare target-bin probability, depth, single- and two-qubit gate counts,
  controlled evolution cost and total gates for a 95% chance of at least one
  target observation. Test when reusing a preparation changes the decision.
- **Active-space selection.** Compare automated recommendations against fixed
  orbital subsets and all-electron FCI at matched geometries. Measure energy
  and dipole errors, classical preprocessing cost and stability along a stretch.

## State identity and dynamics

- **Excited-state tracking.** Follow several nearby roots through a crossing
  or near-degeneracy. Compare energy ordering against spin and aligned
  subspace overlaps. Count swaps, ambiguous matches and missed states.
- **Model Hamiltonians.** Extend a low-qubit model benchmark to supported
  excited-state methods with matched sectors and documented pool restrictions.
- **VarQITE stability.** Sweep time step, regularization and linear solver.
  Compare conditioning, update size, energy error and fidelity against exact
  imaginary-time evolution. Record failures and time to a fixed tolerance.
- **VarQRTE ansatz sensitivity.** Test whether changing the circuit family
  reduces the H₂ quench fidelity error at matched initial states and duration.
- **Stopping criteria.** Compare fixed budgets with early stopping across seeds.
  Report evaluation counts, time, variance and failures at a common error target.

## Molecular solver comparisons

- **ADAPT-VQE versus fixed UCCSD.** Compare compact, intermediate and stretched
  linear H₄ under a common energy target and compute budget. Count screening
  evaluations, optimization work, parameters, two-qubit gates and failures.
- **Size consistency.** Increase the separation of two fixed H₂ fragments.
  Compare the VQE and FCI values of E(H₄) − 2E(H₂) to distinguish finite-distance
  interactions from residual solver error.
