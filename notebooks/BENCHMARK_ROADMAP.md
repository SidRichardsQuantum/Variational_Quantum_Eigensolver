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

- The [H₂ calibration sweep](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/qpe/H2/Calibration_Sweep.ipynb)
  compares HF, saved VQE, and saved VarQITE states with fixed QPE settings.
  It records target-bin probability, energy error, and preparation and QPE times.
- Extend the comparison to finite-shot confidence intervals, ground-subspace
  overlap, and the dependence on Trotter steps and phase resolution.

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

The [LiH stretch benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/LiH/Active_Space_Stretch.ipynb) compares two active electrons in two,
three and four consecutive canonical spatial orbitals against all-electron STO-3G FCI.
None met the 1.6 mHa target across the five sampled distances from 1.2 to 3.0 Å.
At 3.0 Å even eight qubits missed by 71.110 mHa. The exact active-space
energies locate the discrepancy in orbital truncation. With all five non-core
orbitals retained, freezing the core costs at most 0.339 mHa. Testing all 14
smaller virtual-orbital subsets identifies an eight-qubit space with both
axial virtuals and one transverse virtual that meets the target across the grid.

### H₂ equilibrium bond length at a fixed measurement budget

The [finite-shot benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Finite_Shot_VQE.ipynb)
fits seven frozen-state energies per scan. At 70,000 total shots, grouped
measurements gave a 0.0200 Å standard deviation among successful fits, with
5% missing an interior minimum. Individual measurements gave 0.0221 Å and
7.5%, respectively (200 repetitions per strategy). Refining the exact grid
shifted the fitted minimum by 0.0012 Å.

### ADAPT-VQE versus fixed UCCSD on stretched H₄

When does growing the circuit pay for the work of choosing its operators?
Compare both methods on a linear H₄ chain at compact, intermediate, and
stretched spacings. Match the Hamiltonian and exact sector reference at each
geometry. Predeclare an energy-error target and compute budget. Report
successes and failures, final parameter count, decomposed two-qubit gate
count, and fresh runtime. Count ADAPT operator-screening evaluations alongside
optimization work.

### H₂ singlet–triplet gap along a bond stretch

The [excited-state identification benchmark](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Excited_State_Identification.ipynb)
now follows the gap from 0.7414 to 2.5 Å. Only QSE with both exchanges passed
the 90% squared-overlap threshold for both spin states at every geometry.

### LiH dipole moment along a bond stretch

The [same LiH stretch study](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/LiH/Active_Space_Stretch.ipynb) evaluates the signed dipole on each
optimized state. For consecutive canonical orbitals, increasing from four to eight qubits reduced the dipole error
through 2.4 Å. At 3.0 Å the absolute error grew from 1.058 to 1.190 D even
as the energy improved. Selecting both axial virtuals and one transverse
virtual for the eight-qubit register reduced the worst VQE dipole error to
0.0270 D, at 2.4 Å.

### Size consistency of two separated H₂ molecules

Does the VQE energy of two distant H₂ molecules approach twice the isolated
molecule's energy? Hold both bond lengths and their relative orientation fixed
while increasing the separation. Calculate `E(H₄) − 2E(H₂)` for VQE and FCI
using the same basis and fragment conventions. Plot both curves and their
difference so the residual interaction at finite separation is visible alongside
the solver's error in the separated-fragment limit.

### Natural orbital occupations in rectangular H₄

The [completed H₄ study](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H4/Natural_Occupations.ipynb) compares
singlet pair-excitation VQE with independent STO-3G FCI at five aspect ratios.
The energy error peaks at the square, while the largest occupation error occurs
at the neighboring reciprocal rectangles (0.8 and 1.25).

### Bright and dark excitations in H₂

The [H₂ absorption study](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Excited_State_Identification.ipynb)
compares all three ground-state transitions in STO-3G at 0.7414 Å with
independent PySCF FCI transition densities. The E2 singlet carries the
absorption intensity. The table includes the dark E1 triplet and E3 singlet.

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
