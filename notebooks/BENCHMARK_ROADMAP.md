# Notebook Benchmark Roadmap

This roadmap is intentionally narrow: add notebooks that answer method-selection or research-validation questions, not just more usage demos.

Clarity improvements to existing benchmark figures are tracked in the
[package engineering roadmap](../ROADMAP.md#priority-2-plot-and-diagram-clarity).

## Validation Of Existing Solver Workflows

These studies validate the planned
[scientific reference helpers](../ROADMAP.md#priority-1-scientific-references-and-state-diagnostics)
and [completion of existing solver workflows](../ROADMAP.md#priority-2-complete-existing-solver-workflows).
Implement API contracts and small regression checks in the package first. Extend
existing benchmarks where practical; these questions do not require six new
notebooks or any new solver family.

### Physical sectors and comparable method inputs

Question: do method rankings or excited-state assignments change when references
and trial states are compared within the intended physical sector?

- The [H₂ identification benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Excited_State_Identification.ipynb)
  compares full-space and sector spectra and reports spin, particle number,
  sector weight, and energy variance. Use its H₂ case to validate the shared
  reference API and Studio display, and its expanded QSE pool for the
  [benchmark replay checks](../ROADMAP.md#priority-1-replay-published-benchmark-results).
- Exercise shared active-space and explicit-geometry inputs across the methods
  that support them, and extend an existing model benchmark to supported
  excited-state workflows. Identify ansatz/pool restrictions and match reference
  sectors before interpreting energy errors or state ordering.

### Prepared-state QPE

Question: does VQE or VarQITE preparation increase the probability of obtaining
the target spectral peak enough to justify its preparation cost?

- Extend an existing QPE calibration or cross-method benchmark with HF, VQE,
  and VarQITE preparations of the same small problem. Hold evolution time,
  ancillas, Trotter settings, and decoding policy fixed for the comparison.
- Report target-state or degenerate-subspace overlap, target-bin/window success
  probability, decoded energy error, preparation cost, and QPE execution cost.
  Separate preparation error, Trotter error, finite phase resolution, aliasing,
  and shot uncertainty; include a case where better preparation does not improve
  the decoded energy because another error source dominates.

### Convergence and warm-start efficiency

Question: can stopping criteria or transferred parameters reduce work at a
declared accuracy without hiding failures or scan-direction dependence?

- Extend existing optimizer/reproducibility benchmarks with fixed budgets and
  optional stopping criteria. Report termination reasons, actual updates,
  evaluation counts where available, runtime, reference error, and variance.
  Count failed and unconverged runs in aggregate outcomes.
- Extend the existing bond-scan example with independent starts and forward and
  reverse continuation, using matched geometries, ansatzes, and accuracy targets.
  Compare seed spread, total scan cost, and direction dependence. Validate
  orbital/parameter conventions before interpreting transferred parameters.
- Compare a small VQE → VarQITE refinement with independent VarQITE initialization,
  including the VQE preparation in the total cost.

### Observable trajectories

Question: do the shared analysis helpers preserve the existing QRTE evidence,
and which diagnostics reveal trajectory error when energy drift is small?

- Refactor the existing exact QRTE benchmark to use the shared helpers and
  verify its current observable and fidelity results.
- Extend that benchmark, only as needed, with a time-step or ansatz comparison
  against exact evolution from the same initial state. Report observable error,
  fidelity, energy drift, and reconstruction/runtime costs separately; energy
  conservation alone does not establish trajectory accuracy.

Follow `RESEARCH.md` and the benchmark row/artifact contract for all studies,
including resolved problem and sector labels, seeds, failures, environment
versions, and separate cache-hit and compute timings. Export refreshed evidence
through the existing curated-artifact workflow.

## Molecular Properties And Solver Accuracy

Use the [planned package observables](../ROADMAP.md#priority-2-molecular-properties)
for the LiH dipole, H₄ natural occupations, and H₂ absorption studies.

### LiH active-space error along a bond stretch

How small an active space reproduces the LiH energy curve within a declared
tolerance? At each bond length, keep two active electrons and compare two,
three, and four active spatial orbitals in the same basis. Record the orbital
selection and include the frozen-core and nuclear energy contributions consistently.
Plot VQE error against the exact ground energy of each active space, then plot
the active-space reference error against full-orbital full configuration interaction
in the same physical sector. Report the smallest register meeting the total
error target over the entire scan.

### H₂ equilibrium bond length at a fixed measurement budget

How precisely can sampled VQE energies locate the bond minimum? Extend the
[finite-shot benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Finite_Shot_VQE.ipynb) by freezing
one optimized state per geometry near equilibrium. Compare grouped and
individual measurements with the same total shots across the scan. Fit the
same local quadratic to the exact, analytic VQE, and sampled energy curves.
Check grid sensitivity against a finer exact scan. Report the fitted bond
length in ångströms, its spread across seeds, and the fraction of fits with
no minimum inside the sampled interval.

### ADAPT-VQE versus fixed UCCSD on stretched H₄

When does growing the circuit pay for the work of choosing its operators?
Compare both methods on a linear H₄ chain at compact, intermediate, and
stretched spacings. Match the Hamiltonian and exact sector reference at each
geometry. Predeclare an energy-error target and compute budget. Report
successes and failures, final parameter count, decomposed two-qubit gate
count, and fresh runtime. Count ADAPT operator-screening evaluations alongside
optimization work.

### H₂ singlet–triplet gap along a bond stretch

Can the solvers follow the lowest singlet and triplet as their gap narrows?
Extend the [excited-state identification benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Excited_State_Identification.ipynb)
with a bond-length scan. Compare SSVQE and QSE with its original and expanded
operator pools. At each geometry, assign states using total spin and overlap
with the exact spin-resolved eigenspaces at two electrons and zero spin
projection. Plot the triplet-minus-singlet energy gap and flag geometries
where either state fails a predeclared assignment threshold.

### LiH dipole moment along a bond stretch

Does the smallest active space that meets the LiH energy target also reproduce
the molecular dipole? Reuse the bond geometries and optimized states from the
LiH active-space study. Define the positive axis from Li to H and include
electronic, frozen-core, and nuclear contributions consistently. Compare signed
dipoles with full configuration interaction (FCI) in each active space and in
the full orbital space. Plot dipole error in debye alongside energy error.

### Size consistency of two separated H₂ molecules

Does the VQE energy of two distant H₂ molecules approach twice the isolated
molecule's energy? Hold both bond lengths and their relative orientation fixed
while increasing the separation. Calculate `E(H₄) − 2E(H₂)` for VQE and FCI
using the same basis and fragment conventions. Plot both curves and their
difference so the residual interaction at finite separation is visible alongside
the solver's error in the separated-fragment limit.

### Natural orbital occupations in rectangular H₄

Does VQE capture the change in electron correlation as a rectangle passes
through a square? Vary the aspect ratio at fixed area on both sides of the
square. In the same orbital space and singlet sector, compare VQE and FCI
natural orbital occupations obtained by diagonalizing the spin-summed
one-particle density matrix. Plot the sorted occupations and energy error
against aspect ratio to identify geometries where energy agreement masks
an inaccurate occupation pattern.

### Bright and dark excitations in H₂

Which assigned excited states carry electric-dipole absorption intensity?
Extend the [excited-state identification benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Excited_State_Identification.ipynb)
with a transition-dipole observable. Compute ground-to-excited-state transition
dipoles and compare oscillator strengths with FCI transition-density results
in the same basis. Plot a stick spectrum with excitation energy on the
horizontal axis and oscillator strength on the vertical axis. List dark states
in the accompanying table so zero-intensity transitions remain identifiable.

## Future QPE Calibration Scope

Keep future QPE calibration additions focused on new molecules or materially
different failure modes rather than duplicating the decision-map workflow.

## Cross-SDK Validation And Measurement Cost

The [finite-shot VQE notebook](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Finite_Shot_VQE.ipynb) supplies
the PennyLane baseline and the analytic RMSE for the replay check. Reuse that
notebook for the [optional grouping-helper comparison](../ROADMAP.md#priority-3-finite-shot-vqe-measurement-benchmark).

## Scope Guardrail

New notebooks should close a decision gap, not create another near-duplicate example.

When a new notebook overlaps strongly with an existing one, prefer replacing,
merging, or repurposing the older notebook instead of expanding the inventory.
