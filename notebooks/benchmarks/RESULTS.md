# Benchmark Results

This page is a curated index for result-bearing benchmark notebooks. It points
to the notebooks that currently contain decision-ready tables, figures, or
diagnostics. Raw files under `results/` and `images/` are ignored generated
artifacts and should not be treated as published benchmark data.

## Published Result Surfaces

| Question | Notebook | Primary outputs |
| --- | --- | --- |
| When does optimized preparation save QPE gates? | `qpe/H2/Resource_Efficiency.ipynb` | Per-shot costs, 95% target budgets and break-even setup costs. |
| Which VarQITE settings reach 0.1 mHa in 20 updates? | `qite/VarQITE_Stability.ipynb` | Ground energy error, exact evolution fidelity, conditioning and time to target. |
| Which solver finds the first sector excitation? | `comparisons/multi_molecule/Excited_State_Spectrum.ipynb` | H₂ and LiH gap errors, assignments, state diagnostics and timings across six solvers. |
| Which method should I use on H2? | `comparisons/H2/Cross_Method_Comparison.ipynb` | Cross-method energy, error, runtime, and cache diagnostics. |
| How reproducible are H2 runs? | `comparisons/H2/Reproducibility_Benchmark.ipynb` | Seed spread, noisy/noiseless variation, and cache timing. |
| Which shot allocation gives the most precise LiH dipole? | `vqe/LiH/Active_Space_Stretch.ipynb` | Bias, sampling RMSE, interval coverage and cost. The pooled table links to a CSV of all 1,350 trials. |
| How many qubits does a LiH bond stretch need? | `vqe/LiH/Active_Space_Stretch.ipynb` | Frozen-core limit, all fixed virtual-orbital selections, and VQE energy and signed dipole for the smallest passing register. |
| Which method should I use on LiH? | `comparisons/LiH/Cross_Method_Comparison.ipynb` | Active-space LiH VQE, VarQITE, and QPE comparison. |
| How reproducible are LiH runs? | `comparisons/LiH/Reproducibility_Benchmark.ipynb` | Per-seed spread, noisy/noiseless variation, and cache timing. |
| Are QPE defaults adequate for H2? | `qpe/H2/Calibration_Decision_Map.ipynb` | Ranked QPE configurations, branch diagnostics, and default-adequacy checks. |
| How should QPE be calibrated? | `qpe/H2/Calibration_Sweep.ipynb` | Phase calibration and prepared-state costs, overlap and 95% Wilson intervals across 27 settings. |
| What are reasonable package defaults? | `defaults/VQE_Default_Calibration.ipynb` | VQE default calibration table. |
| What are reasonable VarQITE defaults? | `defaults/VarQITE_Default_Calibration.ipynb` | VarQITE default calibration table. |
| What are reasonable QPE defaults? | `defaults/QPE_Default_Calibration.ipynb` | QPE default calibration table. |
| Which low-qubit molecules are ready? | `comparisons/multi_molecule/Low_Qubit_VQE_Benchmark.ipynb` | Low-qubit VQE comparison plot and table. |
| How does the registry scale? | `comparisons/multi_molecule/Scaling_Benchmark.ipynb` | Runtime, qubit-count, error, and proxy-size tables. |
| Which atom/cation pairs support ionization studies? | `comparisons/multi_molecule/Atomic_Ionization_Energy_Benchmark.ipynb` | Ionization energy panel in Hartree and eV. |
| How do model Hamiltonians behave? | `non_molecule/TFIM_Cross_Method_Benchmark.ipynb` | TFIM exact/VQE/VarQITE/QPE comparison. |
| How do XXZ chains behave? | `non_molecule/Heisenberg_Chain_Benchmark.ipynb` | Heisenberg-chain anisotropy sweep. |
| How do SSH chains behave? | `non_molecule/SSH_Chain_Benchmark.ipynb` | SSH dimerization sweep. |
| How does VarQRTE compare with exact evolution? | `qite/H2/Exact_QRTE_Benchmark.ipynb` | Fixed-duration quench at five step sizes, with exact observables, fidelity, drift and cost. |
| How precisely can finite-shot VQE locate the H₂ bond minimum? | `vqe/H2/Finite_Shot_VQE.ipynb` | Fitted equilibrium distance, seed-to-seed spread, and fraction of scans missing an interior minimum. |
| Which VQE ansatz works for H2? | `vqe/H2/Ansatz_Comparison.ipynb` | Ansatz convergence comparison. |
| Which mapping works for H2? | `vqe/H2/Mapping_Comparison.ipynb` | Mapping comparison plot and table. |
| How robust is VQE under noise? | `vqe/H2/Noise_Robustness_Benchmark.ipynb` | Cross-channel noise sensitivity ranking. |
| How do excited-state solvers compare? | `vqe/H2/SSVQE_Comparisons.ipynb` and `vqe/H2/VQD_Comparisons.ipynb` | Excited-state variational solver comparisons. |
| How do H3+ ansatzes compare? | `vqe/H3plus/Ansatz_Comparison_Noiseless.ipynb` and `vqe/H3plus/Ansatz_Comparison_Noisy.ipynb` | Noiseless/noisy H3+ ansatz comparison. |

## Choosing a QPE preparation for H₂

The study compares 54 analytic runs with two to four ancillas and one, two
or four Trotter steps. At each geometry, retain only target bins within
50 mHa of the exact sector ground energy. The logical resource table shows
the cheapest qualifying circuit per preparation. Its CSV contains all runs.

At 0.7414 Å, Hartree–Fock needed 11,322 gates for a 95% chance of at least
one target hit. Both optimized preparations needed 11,402. At 1.5 Å,
the best HF circuit needed two shots at 12,121 gates each. VQE and VarQITE
each needed one shot at 12,161 gates. The saving covers up to 12,081
setup gates for one experiment or 120,810 across ten experiments sharing
parameters. For example, a hypothetical 20,000-gate optimization would
pay off on the second experiment at 1.5 Å.

These budgets exclude optimization and hardware routing. Estimates use
PennyLane 0.44.1 and a fixed evolution time of 2 Ha⁻¹. The 50 mHa cutoff
tests the decoded target bin, without guaranteeing the accuracy of an
arbitrary measured outcome.

## Choosing VarQITE settings

At 20 updates, 60 of 192 runs reached a ground energy error of 0.1 mHa.
Every solver and regularization combination reached it at step sizes 0.1
and 0.2 for H₂ at 0.7414 Å and LiH at 1.6 Å. LiH also passed at 0.05.
Neither stretched geometry passed, even though all final fidelities to
exact imaginary-time evolution exceeded 0.99998. Accurate evolution over
a short time can leave substantial excited-state weight.

For these four-qubit UCCSD cases, start with the defaults
`dtau=0.2`, `reg=1e-6` and `solver="solve"`. Extend the evolution for
stretched bonds and recheck the sector energy. At matched settings the
three solvers agreed within 1e-13 Ha. All metrics had rank three and
condition numbers below 1.074. This panel cannot rank solvers on singular
problems. No numerical failures, solver fallbacks or energy increases
above 1e-10 Ha occurred.

The CSV for the solver diagnostics table contains every run. Hit times
include only successful hits. Timings are single observations on a shared
CPU with other tests running, so use the update counts for comparisons.

## Reading the LiH dipole results

Uniform allocation had the lowest pooled sampling RMSE at each budget.
At 10,000 shots, variance-aware allocation led at four distances, while
the larger error at 3.0 Å reversed the pooled ranking. These are observed
results for 30 seeds per setting. The conservative 95% intervals covered
the exact prepared-state dipole in every trial. Neither coverage nor sampling
RMSE measures the active-space error, which reached 1.058 D at 3.0 Å.

The [trial CSV](_artifacts/tables/lih_dipole_trials.csv) separates sampling,
preparation, reference and active-space errors. The
[per-distance CSV](_artifacts/tables/lih_dipole_by_bond.csv) aggregates
30 seeds per row. Shot budgets include pilots. Times are in seconds and
dipoles in debye.

## Refreshing the published figures and tables

Run the relevant notebooks and save their outputs, then run
`python scripts/export_benchmark_artifacts.py`. The exporter reads the
embedded figures and tables, updates `_artifacts/` and rebuilds the section
below. For the first-excitation comparison, the Markdown table summarizes
three seeds per setting and the CSV preserves each solver call.

<!-- benchmark-artifacts:start -->

## Curated Figures

### H2 QPE Gate Budgets

Source notebook: `qpe/H2/Resource_Efficiency.ipynb`

![H2 QPE Gate Budgets](_artifacts/figures/h2_qpe_resources.png)

### VarQITE Energy Error and Trajectory Fidelity

Source notebook: `qite/VarQITE_Stability.ipynb`

![VarQITE Energy Error and Trajectory Fidelity](_artifacts/figures/varqite_stability.png)

### LiH Dipole Precision at Equal Shot Budgets

Source notebook: `vqe/LiH/Active_Space_Stretch.ipynb`

![LiH Dipole Precision at Equal Shot Budgets](_artifacts/figures/lih_dipole_precision.png)

### H2 QPE Calibration Map

Source notebook: `qpe/H2/Calibration_Decision_Map.ipynb`

![H2 QPE Calibration Map](_artifacts/figures/h2_qpe_calibration.png)

### First Excitation in H2 and LiH

Source notebook: `comparisons/multi_molecule/Excited_State_Spectrum.ipynb`

![First Excitation in H2 and LiH](_artifacts/figures/excited_state_spectrum.png)

### H2 VarQRTE Convergence

Source notebook: `qite/H2/Exact_QRTE_Benchmark.ipynb`

![H2 VarQRTE Convergence](_artifacts/figures/h2_qrte_convergence.png)

### H2 Prepared-State QPE

Source notebook: `qpe/H2/Calibration_Sweep.ipynb`

![H2 Prepared-State QPE](_artifacts/figures/h2_qpe_preparation.png)

### LiH Energy and Dipole Errors Along a Bond Stretch

Source notebook: `vqe/LiH/Active_Space_Stretch.ipynb`

![LiH Energy and Dipole Errors Along a Bond Stretch](_artifacts/figures/lih_active_space_stretch.png)

### Bright and Dark Excitations in H2

Source notebook: `vqe/H2/Excited_State_Identification.ipynb`

![Bright and Dark Excitations in H2](_artifacts/figures/h2_absorption.png)

### H2 Singlet–Triplet Gap Along a Bond Stretch

Source notebook: `vqe/H2/Excited_State_Identification.ipynb`

![H2 Singlet–Triplet Gap Along a Bond Stretch](_artifacts/figures/h2_singlet_triplet_gap.png)

### Rectangular H4 Natural Occupations

Source notebook: `vqe/H4/Natural_Occupations.ipynb`

![Rectangular H4 Natural Occupations](_artifacts/figures/h4_natural_occupations.png)

### H2 Excited-State Overlaps

Source notebook: `vqe/H2/Excited_State_Identification.ipynb`

![H2 Excited-State Overlaps](_artifacts/figures/h2_excited_state_overlaps.png)

### Finite-Shot VQE Energy Precision

Source notebook: `vqe/H2/Finite_Shot_VQE.ipynb`

![Finite-Shot VQE Energy Precision](_artifacts/figures/finite_shot_vqe.png)

### H2 Ansatz Comparison

Source notebook: `vqe/H2/Ansatz_Comparison.ipynb`

![H2 Ansatz Comparison](_artifacts/figures/h2_ansatz_comparison.png)

### H2 Mapping Comparison

Source notebook: `vqe/H2/Mapping_Comparison.ipynb`

![H2 Mapping Comparison](_artifacts/figures/h2_mapping_comparison_uccsd.png)

### Low-Qubit VQE Benchmark

Source notebook: `comparisons/multi_molecule/Low_Qubit_VQE_Benchmark.ipynb`

![Low-Qubit VQE Benchmark](_artifacts/figures/low_qubit_vqe.png)

## Curated Tables

### H2 QPE Logical Resources

Source notebook: `qpe/H2/Resource_Efficiency.ipynb`

CSV artifact: `_artifacts/tables/h2_qpe_resources.csv`

| bond_A | preparation | ancillas | trotter_steps | target_probability | repetitions | depth | total_gates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.7414 | HF | 3 | 1 | 0.892972 | 2 | 3742 | 11322 |
| 0.7414 | VQE | 3 | 1 | 0.878499 | 2 | 3764 | 11402 |
| 0.7414 | VarQITE | 3 | 1 | 0.881849 | 2 | 3764 | 11402 |
| 1.5 | HF | 4 | 1 | 0.848409 | 2 | 8024 | 24242 |
| 1.5 | VQE | 4 | 1 | 0.961518 | 1 | 8046 | 12161 |
| 1.5 | VarQITE | 4 | 1 | 0.961636 | 1 | 8046 | 12161 |

### H2 QPE Preparation Reuse

Source notebook: `qpe/H2/Resource_Efficiency.ipynb`

CSV artifact: `_artifacts/tables/h2_qpe_reuse.csv`

| bond_A | preparation | experiments | break_even_setup_gates |
| --- | --- | --- | --- |
| 0.7414 | VQE | 1 | -80 |
| 0.7414 | VQE | 10 | -800 |
| 0.7414 | VarQITE | 1 | -80 |
| 0.7414 | VarQITE | 10 | -800 |
| 1.5 | VQE | 1 | 12081 |
| 1.5 | VQE | 10 | 120810 |
| 1.5 | VarQITE | 1 | 12081 |
| 1.5 | VarQITE | 10 | 120810 |

### VarQITE Relaxation at Fixed Update Budget

Source notebook: `qite/VarQITE_Stability.ipynb`

CSV artifact: `_artifacts/tables/varqite_stability_summary.csv`

| system | bond_A | dtau | trials | failure_rate | hits | median_hit_s | median_runtime_s | worst_error_Ha | min_fidelity | max_condition |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H2 | 0.7414 | 0.01 | 12 | 0 | 0 | — | 1.030648 | 0.01106504 | 0.9999993 | 1 |
| H2 | 0.7414 | 0.05 | 12 | 0 | 0 | — | 1.322271 | 0.0008192176 | 0.9999978 | 1 |
| H2 | 0.7414 | 0.1 | 12 | 0 | 12 | 0.8267648 | 1.039395 | 2.422967e-05 | 0.9999987 | 1 |
| H2 | 0.7414 | 0.2 | 12 | 0 | 12 | 0.3537152 | 0.9964312 | 7.096005e-09 | 1 | 1 |
| H2 | 1.5 | 0.01 | 12 | 0 | 0 | — | 1.083684 | 0.06889776 | 0.9999978 | 1 |
| H2 | 1.5 | 0.05 | 12 | 0 | 0 | — | 1.127732 | 0.02501029 | 0.9999901 | 1 |
| H2 | 1.5 | 0.1 | 12 | 0 | 0 | — | 1.577462 | 0.006384794 | 0.9999824 | 1 |
| H2 | 1.5 | 0.2 | 12 | 0 | 0 | — | 2.342929 | 0.0003401473 | 0.9999812 | 1 |
| LiH | 1.6 | 0.01 | 12 | 0 | 0 | — | 4.171346 | 0.0002061709 | 1 | 1.000034 |
| LiH | 1.6 | 0.05 | 12 | 0 | 12 | 3.140112 | 3.816541 | 7.943754e-05 | 1 | 1.0007 |
| LiH | 1.6 | 0.1 | 12 | 0 | 12 | 1.48294 | 3.727211 | 2.831873e-05 | 0.9999999 | 1.002243 |
| LiH | 1.6 | 0.2 | 12 | 0 | 12 | 0.8465721 | 3.88712 | 8.012193e-06 | 0.9999999 | 1.005963 |
| LiH | 3 | 0.01 | 12 | 0 | 0 | — | 4.125727 | 0.01426148 | 0.9999998 | 1.000299 |
| LiH | 3 | 0.05 | 12 | 0 | 0 | — | 2.167209 | 0.01041899 | 0.9999982 | 1.006694 |
| LiH | 3 | 0.1 | 12 | 0 | 0 | — | 1.946247 | 0.007688452 | 0.9999969 | 1.023494 |
| LiH | 3 | 0.2 | 12 | 0 | 0 | — | 1.927827 | 0.005011721 | 0.999994 | 1.073868 |

### VarQITE Solver Diagnostics by Regularization

Source notebook: `qite/VarQITE_Stability.ipynb`

CSV artifact: `_artifacts/tables/varqite_stability_trials.csv`

| solver | reg | trials | min_rank | max_update | max_residual | max_raw_residual | fallbacks | increases | median_runtime_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lstsq | 1e-08 | 16 | 3 | 0.09181437 | 2.926896e-17 | 4.590719e-09 | 0 | 0 | 2.109316 |
| lstsq | 1e-06 | 16 | 3 | 0.09181401 | 3.020521e-17 | 4.590701e-07 | 0 | 0 | 1.860865 |
| lstsq | 0.0001 | 16 | 3 | 0.09177767 | 3.057163e-17 | 4.588883e-05 | 0 | 0 | 1.938708 |
| lstsq | 0.01 | 16 | 3 | 0.08828306 | 3.925653e-17 | 0.004414153 | 0 | 0 | 2.141633 |
| pinv | 1e-08 | 16 | 3 | 0.09181437 | 3.32127e-17 | 4.590719e-09 | 0 | 0 | 1.868835 |
| pinv | 1e-06 | 16 | 3 | 0.09181401 | 3.049702e-17 | 4.590701e-07 | 0 | 0 | 1.912117 |
| pinv | 0.0001 | 16 | 3 | 0.09177767 | 2.952929e-17 | 4.588883e-05 | 0 | 0 | 1.822252 |
| pinv | 0.01 | 16 | 3 | 0.08828306 | 3.189712e-17 | 0.004414153 | 0 | 0 | 1.941457 |
| solve | 1e-08 | 16 | 3 | 0.09181437 | 1.416128e-17 | 4.590719e-09 | 0 | 0 | 1.942758 |
| solve | 1e-06 | 16 | 3 | 0.09181401 | 2.243954e-17 | 4.590701e-07 | 0 | 0 | 1.757764 |
| solve | 0.0001 | 16 | 3 | 0.09177767 | 1.603942e-17 | 4.588883e-05 | 0 | 0 | 1.799749 |
| solve | 0.01 | 16 | 3 | 0.08828306 | 2.081668e-17 | 0.004414153 | 0 | 0 | 2.06311 |

### LiH Dipole Sampling Across Five Distances

Source notebook: `vqe/LiH/Active_Space_Stretch.ipynb`

CSV artifact: `_artifacts/tables/lih_dipole_trials.csv`

| shots | allocation | n_runs | bias_D | rmse_D | coverage | total_rmse_D | pilot_shots | estimation_shots | mean_runtime_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | uniform | 150 | 0.0080483 | 0.2426 | 1 | 0.66636 | 0 | 1000 | 0.026175 |
| 1000 | coefficient_weighted | 150 | 0.021649 | 0.28624 | 1 | 0.69526 | 0 | 1000 | 0.026821 |
| 1000 | variance_aware | 150 | -0.048406 | 0.25635 | 1 | 0.62882 | 96 | 904 | 0.027062 |
| 10000 | uniform | 150 | 0.01169 | 0.086265 | 1 | 0.61579 | 0 | 10000 | 0.027892 |
| 10000 | coefficient_weighted | 150 | 0.0053289 | 0.090557 | 1 | 0.61545 | 0 | 10000 | 0.031751 |
| 10000 | variance_aware | 150 | -0.0038164 | 0.090939 | 1 | 0.59039 | 1000 | 9000 | 0.030957 |
| 100000 | uniform | 150 | 0.0024617 | 0.026607 | 1 | 0.60269 | 0 | 100000 | 0.027138 |
| 100000 | coefficient_weighted | 150 | 0.0035071 | 0.030022 | 1 | 0.60377 | 0 | 100000 | 0.027231 |
| 100000 | variance_aware | 150 | 0.0019372 | 0.031334 | 1 | 0.6027 | 10000 | 90000 | 0.028716 |

### LiH Dipole Sampling by Distance

Source notebook: `vqe/LiH/Active_Space_Stretch.ipynb`

CSV artifact: `_artifacts/tables/lih_dipole_by_bond.csv`

| bond_A | shots | allocation | n_runs | bias_D | rmse_D | coverage | mean_width_D | total_rmse_D | pilot_shots | estimation_shots | mean_runtime_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.2 | 1000 | uniform | 30 | -0.0024869 | 0.04919 | 1 | 2.3515 | 0.1313 | 0 | 1000 | 0.026282 |
| 1.2 | 1000 | coefficient_weighted | 30 | 0.026794 | 0.1206 | 1 | 1.8423 | 0.14959 | 0 | 1000 | 0.026599 |
| 1.2 | 1000 | variance_aware | 30 | 0.0022689 | 0.095434 | 1 | 2.0245 | 0.15097 | 96 | 904 | 0.029172 |
| 1.2 | 10000 | uniform | 30 | 0.0033719 | 0.017079 | 1 | 0.74359 | 0.1171 | 0 | 10000 | 0.026822 |
| 1.2 | 10000 | coefficient_weighted | 30 | -0.0013383 | 0.035393 | 1 | 0.58244 | 0.12569 | 0 | 10000 | 0.030708 |
| 1.2 | 10000 | variance_aware | 30 | 0.0029684 | 0.016511 | 1 | 0.77148 | 0.11743 | 1000 | 9000 | 0.025589 |
| 1.2 | 100000 | uniform | 30 | 0.0011588 | 0.0046309 | 1 | 0.23515 | 0.1182 | 0 | 100000 | 0.025291 |
| 1.2 | 100000 | coefficient_weighted | 30 | 0.0017099 | 0.011903 | 1 | 0.18418 | 0.11815 | 0 | 100000 | 0.02678 |
| 1.2 | 100000 | variance_aware | 30 | 0.0015377 | 0.005722 | 1 | 0.33627 | 0.11786 | 10000 | 90000 | 0.029212 |
| 1.6 | 1000 | uniform | 30 | -0.0045743 | 0.088109 | 1 | 2.6391 | 0.2231 | 0 | 1000 | 0.026607 |
| 1.6 | 1000 | coefficient_weighted | 30 | 0.032422 | 0.18358 | 1 | 2.169 | 0.24674 | 0 | 1000 | 0.026168 |
| 1.6 | 1000 | variance_aware | 30 | 0.0079009 | 0.11142 | 1 | 2.4282 | 0.22231 | 96 | 904 | 0.025557 |
| 1.6 | 10000 | uniform | 30 | 0.0037354 | 0.030063 | 1 | 0.83457 | 0.19895 | 0 | 10000 | 0.030847 |
| 1.6 | 10000 | coefficient_weighted | 30 | 0.0034943 | 0.057668 | 1 | 0.68584 | 0.20518 | 0 | 10000 | 0.037883 |
| 1.6 | 10000 | variance_aware | 30 | 0.0034638 | 0.026581 | 1 | 0.98001 | 0.19873 | 1000 | 9000 | 0.027736 |
| 1.6 | 100000 | uniform | 30 | 0.0023504 | 0.0090871 | 1 | 0.26391 | 0.19828 | 0 | 100000 | 0.025254 |
| 1.6 | 100000 | coefficient_weighted | 30 | 0.0038008 | 0.01519 | 1 | 0.21688 | 0.19719 | 0 | 100000 | 0.026541 |
| 1.6 | 100000 | variance_aware | 30 | 0.0027599 | 0.010372 | 1 | 0.43405 | 0.19793 | 10000 | 90000 | 0.027249 |
| 2 | 1000 | uniform | 30 | -0.019269 | 0.13991 | 1 | 2.9605 | 0.43092 | 0 | 1000 | 0.025669 |
| 2 | 1000 | coefficient_weighted | 30 | 0.052565 | 0.24597 | 1 | 2.5104 | 0.41324 | 0 | 1000 | 0.028833 |
| 2 | 1000 | variance_aware | 30 | -0.068955 | 0.19881 | 1 | 2.847 | 0.49424 | 96 | 904 | 0.024976 |
| 2 | 10000 | uniform | 30 | 0.0068393 | 0.048619 | 1 | 0.93619 | 0.38494 | 0 | 10000 | 0.028326 |
| 2 | 10000 | coefficient_weighted | 30 | 0.0047031 | 0.078777 | 1 | 0.79382 | 0.39202 | 0 | 10000 | 0.029692 |
| 2 | 10000 | variance_aware | 30 | 0.0085222 | 0.037827 | 1 | 1.1835 | 0.38202 | 1000 | 9000 | 0.029873 |
| 2 | 100000 | uniform | 30 | 0.0035576 | 0.013848 | 1 | 0.29605 | 0.38543 | 0 | 100000 | 0.027709 |
| 2 | 100000 | coefficient_weighted | 30 | 0.001875 | 0.022098 | 1 | 0.25103 | 0.38751 | 0 | 100000 | 0.026337 |
| 2 | 100000 | variance_aware | 30 | 0.0042619 | 0.015839 | 1 | 0.47505 | 0.3848 | 10000 | 90000 | 0.026422 |
| 2.4 | 1000 | uniform | 30 | 0.013753 | 0.21151 | 1 | 3.3312 | 0.71852 | 0 | 1000 | 0.025135 |
| 2.4 | 1000 | coefficient_weighted | 30 | -0.073622 | 0.29872 | 1 | 2.8895 | 0.82656 | 0 | 1000 | 0.026629 |
| 2.4 | 1000 | variance_aware | 30 | -0.048437 | 0.24543 | 1 | 3.3082 | 0.78671 | 96 | 904 | 0.027761 |
| 2.4 | 10000 | uniform | 30 | 0.01245 | 0.077321 | 1 | 1.0534 | 0.69234 | 0 | 10000 | 0.02742 |
| 2.4 | 10000 | coefficient_weighted | 30 | 7.6215e-05 | 0.092426 | 1 | 0.91369 | 0.70657 | 0 | 10000 | 0.031804 |
| 2.4 | 10000 | variance_aware | 30 | 0.0096195 | 0.060726 | 1 | 1.2973 | 0.69355 | 1000 | 9000 | 0.038985 |
| 2.4 | 100000 | uniform | 30 | 0.0029938 | 0.023535 | 1 | 0.33312 | 0.69797 | 0 | 100000 | 0.031999 |
| 2.4 | 100000 | coefficient_weighted | 30 | 0.0045382 | 0.03171 | 1 | 0.28893 | 0.69674 | 0 | 100000 | 0.029162 |
| 2.4 | 100000 | variance_aware | 30 | 0.00064844 | 0.025532 | 1 | 0.42868 | 0.70039 | 10000 | 90000 | 0.034181 |
| 3 | 1000 | uniform | 30 | 0.052819 | 0.4688 | 1 | 4.0471 | 1.2047 | 0 | 1000 | 0.027179 |
| 3 | 1000 | coefficient_weighted | 30 | 0.070084 | 0.46008 | 1 | 3.4972 | 1.2164 | 0 | 1000 | 0.025879 |
| 3 | 1000 | variance_aware | 30 | -0.13481 | 0.4553 | 1 | 3.8665 | 1.0206 | 96 | 904 | 0.027844 |
| 3 | 10000 | uniform | 30 | 0.032054 | 0.16635 | 1 | 1.2798 | 1.1024 | 0 | 10000 | 0.026047 |
| 3 | 10000 | coefficient_weighted | 30 | 0.019709 | 0.14723 | 1 | 1.1058 | 1.0877 | 0 | 10000 | 0.028665 |
| 3 | 10000 | variance_aware | 30 | -0.043656 | 0.18775 | 1 | 1.2077 | 1.0308 | 1000 | 9000 | 0.032602 |
| 3 | 100000 | uniform | 30 | 0.0022477 | 0.051865 | 1 | 0.40471 | 1.0617 | 0 | 100000 | 0.025436 |
| 3 | 100000 | coefficient_weighted | 30 | 0.0056119 | 0.051384 | 1 | 0.34969 | 1.065 | 0 | 100000 | 0.027333 |
| 3 | 100000 | variance_aware | 30 | 0.00047833 | 0.062178 | 1 | 0.38182 | 1.0605 | 10000 | 90000 | 0.026515 |

### First Excitation in H2 and LiH

Source notebook: `comparisons/multi_molecule/Excited_State_Spectrum.ipynb`

CSV artifact: `_artifacts/tables/excited_state_spectrum.csv`

| molecule | method | steps | gap_Ha | error_mHa | seed_SD_mHa | seconds | E1_weight | spin2 | variance_Ha2 | assignment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H2 | VQD | 30 | 1.5474 | 942.62 | 0 | 2.2141 | 1.5449e-32 | 0 | 0.10723 | E3 |
| H2 | SSVQE | 30 | 0.78566 | 180.87 | 0 | 2.0255 | 0.5 | 1 | 0.032866 | mixed |
| H2 | QSE | 30 | 1.6171 | 1012.3 | 0 | 1.063 | 3.0042e-33 | 0 | 7.7808e-32 | E3 |
| H2 | LR-VQE | 30 | 0.60437 | 0.42056 | 0 | 0.97695 | — | — | — | unverified |
| H2 | EOM-VQE | 30 | 1.2087 | 603.95 | 0 | 1.1172 | — | — | — | unverified |
| H2 | EOM-QSE | 30 | 1.6163 | 1011.5 | 0 | 1.0285 | — | — | — | unverified |
| H2 | VQD | 60 | 1.6159 | 1011.2 | 0 | 7.9459 | 4.0748e-33 | 0 | 0.0018329 | E3 |
| H2 | SSVQE | 60 | 0.78606 | 181.26 | 0 | 6.7551 | 0.5 | 1 | 0.032866 | mixed |
| H2 | QSE | 60 | 1.6171 | 1012.3 | 0 | 3.7812 | 3.0042e-33 | 0 | 8.3971e-32 | E3 |
| H2 | LR-VQE | 60 | 0.60477 | 0.02435 | 0 | 3.4321 | — | — | — | unverified |
| H2 | EOM-VQE | 60 | 1.2095 | 604.74 | 0 | 3.9892 | — | — | — | unverified |
| H2 | EOM-QSE | 60 | 1.6171 | 1012.3 | 0 | 5.0123 | — | — | — | unverified |
| LiH | VQD | 30 | 0.49288 | 352.74 | 0 | 4.7372 | 4.8299e-17 | 9.66e-17 | 0.074878 | mixed |
| LiH | SSVQE | 30 | 0.14779 | 7.6521 | 0 | 4.8427 | 0.49901 | 0.99802 | 0.0006255 | mixed |
| LiH | QSE | 30 | 0.14014 | 1.0658e-11 | 0 | 2.3056 | 1 | 2 | 7.076e-29 | E1 |
| LiH | LR-VQE | 30 | 0.14014 | 0.0040852 | 0 | 2.2518 | — | — | — | unverified |
| LiH | EOM-VQE | 30 | 0.28027 | 140.13 | 0 | 2.306 | — | — | — | unverified |
| LiH | EOM-QSE | 30 | 0.14025 | 0.11175 | 0 | 2.563 | — | — | — | unverified |
| LiH | VQD | 60 | 0.39813 | 257.99 | 0 | 10.425 | 5.2528e-16 | 1.0506e-15 | 0.072855 | mixed |
| LiH | SSVQE | 60 | 0.14746 | 7.3186 | 0 | 9.3216 | 0.49806 | 0.99612 | 0.00045059 | mixed |
| LiH | QSE | 60 | 0.14014 | 2.6645e-12 | 0 | 3.3083 | 1 | 2 | 8.8618e-29 | E1 |
| LiH | LR-VQE | 60 | 0.14014 | 8.8789e-05 | 0 | 2.5365 | — | — | — | unverified |
| LiH | EOM-VQE | 60 | 0.28028 | 140.14 | 0 | 2.5723 | — | — | — | unverified |
| LiH | EOM-QSE | 60 | 0.14015 | 0.011893 | 0 | 4.2212 | — | — | — | unverified |

### H2 VarQRTE Convergence

Source notebook: `qite/H2/Exact_QRTE_Benchmark.ipynb`

CSV artifact: `_artifacts/tables/h2_qrte_convergence.csv`

| dt | steps | min_fidelity | max_Z0_error | max_Z0Z1_error | max_drift_Ha | solver_s | replay_s | cached | total_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2000 | 10 | 0.9999959810 | 0.0000048530 | 6.6613381478e-16 | 0.0000000167 | 2.307765403 | 0.037806236 | False | 2.345571639 |
| 0.1000 | 20 | 0.9999959803 | 0.0000047887 | 6.6613381478e-16 | 0.0000000083 | 4.465568133 | 0.148285685 | False | 4.613853818 |
| 0.0500 | 40 | 0.9999959799 | 0.0000047567 | 5.5511151231e-16 | 0.0000000041 | 9.211715987 | 0.174282778 | False | 9.385998765 |
| 0.0250 | 80 | 0.9999959797 | 0.0000047407 | 9.9920072216e-16 | 0.0000000021 | 19.936806402 | 1.014731879 | False | 20.951538281 |
| 0.0125 | 160 | 0.9999959796 | 0.0000047327 | 8.8817841970e-16 | 0.0000000010 | 23.535650801 | 0.348882053 | False | 23.884532854 |

### H2 Prepared-State QPE

Source notebook: `qpe/H2/Calibration_Sweep.ipynb`

CSV artifact: `_artifacts/tables/h2_qpe_preparation.csv`

| method | bits | trotter | target | overlap | analytic | seed | shots | hits | probability | low95 | high95 | miss | error_mHa | prep_s | qpe_s | total_s | cached |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HF | 3 | 1 | \|001⟩ | 0.987270 | 0.498577 | 100 | 2000 | 981 | 0.4905 | 0.468630 | 0.512406 | False | 351.872011 | 0.000000 | 0.264764 | 0.264764 | False |
| VQE | 3 | 1 | \|001⟩ | 0.997619 | 0.501987 | 101 | 2000 | 1042 | 0.5210 | 0.499087 | 0.542833 | False | 351.872011 | 0.666659 | 0.313243 | 0.979901 | False |
| VarQITE | 3 | 1 | \|001⟩ | 0.999995 | 0.502101 | 102 | 2000 | 997 | 0.4985 | 0.476611 | 0.520395 | False | 351.872011 | 0.844886 | 0.285379 | 1.130266 | False |
| HF | 3 | 2 | \|001⟩ | 0.987270 | 0.492647 | 103 | 2000 | 994 | 0.4970 | 0.475114 | 0.518897 | False | 351.872011 | 0.000000 | 0.422137 | 0.422137 | False |
| VQE | 3 | 2 | \|001⟩ | 0.997619 | 0.497065 | 104 | 2000 | 986 | 0.4930 | 0.471123 | 0.514903 | False | 351.872011 | 0.666659 | 0.501892 | 1.168551 | False |
| VarQITE | 3 | 2 | \|001⟩ | 0.999995 | 0.497920 | 105 | 2000 | 1005 | 0.5025 | 0.480603 | 0.524387 | False | 351.872011 | 0.844886 | 0.432780 | 1.277666 | False |
| HF | 3 | 4 | \|001⟩ | 0.987270 | 0.491207 | 106 | 2000 | 978 | 0.4890 | 0.467134 | 0.510908 | False | 351.872011 | 0.000000 | 0.571273 | 0.571273 | False |
| VQE | 3 | 4 | \|001⟩ | 0.997619 | 0.495860 | 107 | 2000 | 1023 | 0.5115 | 0.489592 | 0.533364 | False | 351.872011 | 0.666659 | 0.556737 | 1.223396 | False |
| VarQITE | 3 | 4 | \|001⟩ | 0.999995 | 0.496889 | 108 | 2000 | 996 | 0.4980 | 0.476112 | 0.519896 | False | 351.872011 | 0.844886 | 0.586757 | 1.431644 | False |
| HF | 4 | 1 | \|0011⟩ | 0.987270 | 0.942064 | 109 | 2000 | 1882 | 0.9410 | 0.929803 | 0.950506 | False | 40.827070 | 0.000000 | 0.386573 | 0.386573 | False |
| VQE | 4 | 1 | \|0011⟩ | 0.997619 | 0.949052 | 110 | 2000 | 1907 | 0.9535 | 0.943370 | 0.961891 | False | 40.827070 | 0.666659 | 0.546136 | 1.212795 | False |
| VarQITE | 4 | 1 | \|0011⟩ | 0.999995 | 0.949286 | 111 | 2000 | 1897 | 0.9485 | 0.937925 | 0.957355 | False | 40.827070 | 0.844886 | 0.427939 | 1.272826 | False |
| HF | 4 | 2 | \|0011⟩ | 0.987270 | 0.950340 | 112 | 2000 | 1898 | 0.9490 | 0.938469 | 0.957810 | False | 40.827070 | 0.000000 | 0.900603 | 0.900603 | False |
| VQE | 4 | 2 | \|0011⟩ | 0.997619 | 0.959579 | 113 | 2000 | 1919 | 0.9595 | 0.949943 | 0.967295 | False | 40.827070 | 0.666659 | 0.707815 | 1.374474 | False |
| VarQITE | 4 | 2 | \|0011⟩ | 0.999995 | 0.961369 | 114 | 2000 | 1925 | 0.9625 | 0.953248 | 0.969979 | False | 40.827070 | 0.844886 | 0.585424 | 1.430311 | False |
| HF | 4 | 4 | \|0011⟩ | 0.987270 | 0.952218 | 115 | 2000 | 1911 | 0.9555 | 0.945556 | 0.963697 | False | 40.827070 | 0.000000 | 1.084787 | 1.084787 | False |
| VQE | 4 | 4 | \|0011⟩ | 0.997619 | 0.961997 | 116 | 2000 | 1920 | 0.9600 | 0.950493 | 0.967743 | False | 40.827070 | 0.666659 | 1.007672 | 1.674331 | False |
| VarQITE | 4 | 4 | \|0011⟩ | 0.999995 | 0.964160 | 117 | 2000 | 1931 | 0.9655 | 0.956567 | 0.972648 | False | 40.827070 | 0.844886 | 1.042609 | 1.887496 | False |
| HF | 5 | 1 | \|00110⟩ | 0.987270 | 0.823958 | 118 | 2000 | 1652 | 0.8260 | 0.808764 | 0.841986 | False | 40.827070 | 0.000000 | 0.628829 | 0.628829 | False |
| VQE | 5 | 1 | \|00110⟩ | 0.997619 | 0.830075 | 119 | 2000 | 1669 | 0.8345 | 0.817575 | 0.850143 | False | 40.827070 | 0.666659 | 0.707953 | 1.374612 | False |
| VarQITE | 5 | 1 | \|00110⟩ | 0.999995 | 0.830280 | 120 | 2000 | 1674 | 0.8370 | 0.820169 | 0.852539 | False | 40.827070 | 0.844886 | 0.640591 | 1.485477 | False |
| HF | 5 | 2 | \|00110⟩ | 0.987270 | 0.847532 | 121 | 2000 | 1723 | 0.8615 | 0.845667 | 0.875947 | False | 40.827070 | 0.000000 | 1.097095 | 1.097095 | False |
| VQE | 5 | 2 | \|00110⟩ | 0.997619 | 0.855780 | 122 | 2000 | 1736 | 0.8680 | 0.852457 | 0.882132 | False | 40.827070 | 0.666659 | 1.578075 | 2.244734 | False |
| VarQITE | 5 | 2 | \|00110⟩ | 0.999995 | 0.857377 | 123 | 2000 | 1720 | 0.8600 | 0.844102 | 0.874518 | False | 40.827070 | 0.844886 | 1.260244 | 2.105130 | False |
| HF | 5 | 4 | \|00110⟩ | 0.987270 | 0.852963 | 124 | 2000 | 1676 | 0.8380 | 0.821207 | 0.853497 | False | 40.827070 | 0.000000 | 2.244528 | 2.244528 | False |
| VQE | 5 | 4 | \|00110⟩ | 0.997619 | 0.861732 | 125 | 2000 | 1737 | 0.8685 | 0.852980 | 0.882607 | False | 40.827070 | 0.666659 | 2.047515 | 2.714173 | False |
| VarQITE | 5 | 4 | \|00110⟩ | 0.999995 | 0.863671 | 126 | 2000 | 1732 | 0.8660 | 0.850367 | 0.880230 | False | 40.827070 | 0.844886 | 2.581172 | 3.426059 | False |

### H2 Equilibrium Bond Length at a Fixed Scan Budget

Source notebook: `vqe/H2/Finite_Shot_VQE.ipynb`

CSV artifact: `_artifacts/tables/h2_equilibrium_bond.csv`

| method | scan_shots | valid | failed_fraction | mean_bond_A | sd_bond_A |
| --- | --- | --- | --- | --- | --- |
| QWC groups | 7000 | 126 | 0.370 | 0.7343 | 0.0288 |
| QWC groups | 70000 | 190 | 0.050 | 0.7410 | 0.0200 |
| Term by term | 7000 | 120 | 0.400 | 0.7354 | 0.0308 |
| Term by term | 70000 | 185 | 0.075 | 0.7412 | 0.0221 |

### LiH Frozen-Core Limit and Per-Geometry Orbital Selections

Source notebook: `vqe/LiH/Active_Space_Stretch.ipynb`

CSV artifact: `_artifacts/tables/lih_orbital_selections.csv`

| bond_A | fci_Ha | casci_Ha | error_mHa | fci_D | casci_D | error_D |
| --- | --- | --- | --- | --- | --- | --- |
| 1.2 | -7.85243 | -7.85216 | 0.269593 | -4.67673 | -4.67866 | -0.00192394 |
| 1.6 | -7.88232 | -7.8821 | 0.227779 | -4.61942 | -4.62102 | -0.0016076 |
| 2 | -7.86109 | -7.86083 | 0.259514 | -4.4776 | -4.4812 | -0.00359704 |
| 2.4 | -7.83063 | -7.83034 | 0.288672 | -3.90349 | -3.91208 | -0.00859152 |
| 3 | -7.79884 | -7.7985 | 0.338937 | -1.97155 | -1.98649 | -0.0149358 |

### LiH Fixed Orbital Selections Across the Stretch

Source notebook: `vqe/LiH/Active_Space_Stretch.ipynb`

CSV artifact: `_artifacts/tables/lih_orbital_ranking.csv`

| selection | num_qubits | worst_energy_mHa | energy_bond_A | worst_abs_dipole_D | dipole_bond_A | passes |
| --- | --- | --- | --- | --- | --- | --- |
| sigma_high | 4 | 53.261 | 3 | 2.13372 | 3 | False |
| sigma_low | 4 | 72.415 | 3 | 1.05816 | 3 | False |
| pi_x | 4 | 87.1453 | 3 | 3.11523 | 3 | False |
| pi_y | 4 | 87.1453 | 3 | 3.11523 | 3 | False |
| sigma_low+sigma_high | 6 | 1.73248 | 1.2 | 0.0499785 | 2 | False |
| sigma_high+pi_x | 6 | 52.722 | 3 | 2.11015 | 3 | False |
| sigma_high+pi_y | 6 | 52.722 | 3 | 2.11015 | 3 | False |
| sigma_low+pi_x | 6 | 71.7502 | 3 | 1.12577 | 3 | False |
| sigma_low+pi_y | 6 | 71.7502 | 3 | 1.12577 | 3 | False |
| pi_x+pi_y | 6 | 86.3314 | 3 | 3.08828 | 3 | False |
| sigma_low+sigma_high+pi_x | 8 | 0.989285 | 1.2 | 0.027016 | 2.4 | True |
| sigma_low+sigma_high+pi_y | 8 | 0.989285 | 1.2 | 0.027016 | 2.4 | True |
| sigma_high+pi_x+pi_y | 8 | 52.2112 | 3 | 2.08867 | 3 | False |
| sigma_low+pi_x+pi_y | 8 | 71.11 | 3 | 1.18997 | 3 | False |
| sigma_low+sigma_high+pi_x+pi_y | 10 | 0.338937 | 3 | 0.0149358 | 3 | True |

### LiH VQE With the Selected Virtual Orbitals

Source notebook: `vqe/LiH/Active_Space_Stretch.ipynb`

CSV artifact: `_artifacts/tables/lih_selected_vqe.csv`

| bond_A | num_qubits | solver_mHa | total_mHa | fci_D | vqe_D | total_D | converged |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.2 | 8 | 2.75335e-11 | 0.989285 | -4.67673 | -4.6984 | -0.0216697 | True |
| 1.6 | 8 | 3.01981e-11 | 0.732341 | -4.61942 | -4.64358 | -0.0241629 | True |
| 2 | 8 | 2.13163e-11 | 0.592225 | -4.4776 | -4.50403 | -0.0264212 | True |
| 2.4 | 8 | 1.33227e-11 | 0.488883 | -3.90349 | -3.93051 | -0.0270156 | True |
| 3 | 8 | 2.4869e-11 | 0.408424 | -1.97155 | -1.99312 | -0.02157 | True |

### LiH Worst Errors by Register Size

Source notebook: `vqe/LiH/Active_Space_Stretch.ipynb`

CSV artifact: `_artifacts/tables/lih_active_space_summary.csv`

| num_qubits | worst_energy_mHa | energy_bond_A | worst_abs_dipole_D | dipole_bond_A | converged_fits | passes |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 72.415 | 3 | 1.05815 | 3 | 5 | False |
| 6 | 71.7501 | 3 | 1.12578 | 3 | 5 | False |
| 8 | 71.11 | 3 | 1.18996 | 3 | 5 | False |

### LiH Energy and Signed Dipole by Geometry

Source notebook: `vqe/LiH/Active_Space_Stretch.ipynb`

CSV artifact: `_artifacts/tables/lih_active_space_stretch.csv`

| bond_A | num_qubits | solver_mHa | truncation_mHa | total_mHa | fci_D | casci_D | vqe_D | total_D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.2 | 4 | 8.88178e-13 | 16.664 | 16.664 | -4.67673 | -4.79601 | -4.79601 | -0.119274 |
| 1.2 | 6 | 5.32907e-12 | 15.6944 | 15.6944 | -4.67673 | -4.77219 | -4.77219 | -0.0954552 |
| 1.2 | 8 | 2.22045e-11 | 14.7597 | 14.7597 | -4.67673 | -4.7493 | -4.7493 | -0.0725705 |
| 1.6 | 4 | 5.32907e-12 | 20.1955 | 20.1955 | -4.61942 | -4.81985 | -4.81985 | -0.200439 |
| 1.6 | 6 | 1.77636e-12 | 19.405 | 19.405 | -4.61942 | -4.79001 | -4.79001 | -0.170591 |
| 1.6 | 8 | 1.5099e-11 | 18.6428 | 18.6427 | -4.61942 | -4.76137 | -4.76137 | -0.141953 |
| 2 | 4 | 8.88178e-13 | 29.5541 | 29.5541 | -4.4776 | -4.86636 | -4.86636 | -0.388758 |
| 2 | 6 | 2.66454e-12 | 28.8658 | 28.8658 | -4.4776 | -4.82468 | -4.82468 | -0.347071 |
| 2 | 8 | 6.21725e-12 | 28.2018 | 28.2017 | -4.4776 | -4.78464 | -4.78464 | -0.307037 |
| 2.4 | 4 | 1.77636e-12 | 45.318 | 45.318 | -3.90349 | -4.60406 | -4.60406 | -0.700575 |
| 2.4 | 6 | 8.88178e-13 | 44.6587 | 44.6587 | -3.90349 | -4.53958 | -4.53958 | -0.636086 |
| 2.4 | 8 | 1.33227e-11 | 44.0224 | 44.0224 | -3.90349 | -4.47775 | -4.47776 | -0.574266 |
| 3 | 4 | 8.88178e-13 | 72.415 | 72.415 | -1.97155 | -0.913394 | -0.913397 | 1.05815 |
| 3 | 6 | 2.30926e-11 | 71.7502 | 71.7501 | -1.97155 | -0.845777 | -0.845775 | 1.12578 |
| 3 | 8 | 8.88178e-13 | 71.11 | 71.11 | -1.97155 | -0.781585 | -0.781589 | 1.18996 |

### Bright and Dark Excitations in H2

Source notebook: `vqe/H2/Excited_State_Identification.ipynb`

CSV artifact: `_artifacts/tables/h2_absorption.csv`

| level | spin | excitation_Ha | abs_mu_z_au | f | fci_f | line |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | triplet | 0.604791 | 0.000000 | 0.000000 | 0.000000 | dark |
| E2 | singlet | 0.967369 | 1.160073 | 0.867904 | 0.867904 | bright |
| E3 | singlet | 1.617106 | 0.000000 | 0.000000 | 0.000000 | dark |

### H2 Singlet–Triplet Gap Along a Bond Stretch

Source notebook: `vqe/H2/Excited_State_Identification.ipynb`

CSV artifact: `_artifacts/tables/h2_singlet_triplet_gap.csv`

| bond_A | method | singlet_weight | triplet_weight | exact_gap_mHa | gap_mHa |
| --- | --- | --- | --- | --- | --- |
| 0.7414 | SSVQE | 0.99998 | 0.5 | 604.79116 | unassigned |
| 0.7414 | QSE | 1.00000 | 0.0 | 604.79116 | unassigned |
| 0.7414 | QSE + exchanges | 1.00000 | 1.0 | 604.79116 | 604.79116 |
| 1.2000 | SSVQE | 0.99997 | 0.5 | 228.29740 | unassigned |
| 1.2000 | QSE | 1.00000 | 0.0 | 228.29740 | unassigned |
| 1.2000 | QSE + exchanges | 1.00000 | 1.0 | 228.29740 | 228.2974 |
| 1.8000 | SSVQE | 1.00000 | 0.5 | 45.24205 | unassigned |
| 1.8000 | QSE | 1.00000 | 0.0 | 45.24205 | unassigned |
| 1.8000 | QSE + exchanges | 1.00000 | 1.0 | 45.24205 | 45.24205 |
| 2.5000 | SSVQE | 0.99979 | 0.5 | 4.41583 | unassigned |
| 2.5000 | QSE | 1.00000 | 0.0 | 4.41583 | unassigned |
| 2.5000 | QSE + exchanges | 1.00000 | 1.0 | 4.41583 | 4.41583 |

### Rectangular H4 Natural Occupations

Source notebook: `vqe/H4/Natural_Occupations.ipynb`

CSV artifact: `_artifacts/tables/h4_natural_occupations.csv`

| ratio | fci_Ha | vqe_Ha | abs_error_mHa | max_occupation_error | converged |
| --- | --- | --- | --- | --- | --- |
| 0.500000 | -2.188775 | -2.163048 | 25.726844 | 0.019514 | True |
| 0.800000 | -2.010886 | -1.966429 | 44.457195 | 0.074453 | True |
| 1.000000 | -1.915107 | -1.841795 | 73.311824 | 0.049808 | True |
| 1.250000 | -2.010886 | -1.966429 | 44.457195 | 0.074453 | True |
| 2.000000 | -2.188775 | -2.163048 | 25.726844 | 0.019514 | True |

### Paired Finite-Shot RMSE Differences

Source notebook: `vqe/H2/Finite_Shot_VQE.ipynb`

CSV artifact: `_artifacts/tables/finite_shot_vqe_differences.csv`

| System | Total shots | Observed grouped − individual (mHa) | 95% paired interval (mHa) | Expected grouped − individual (mHa) |
| --- | --- | --- | --- | --- |
| RY-CZ toy | 1000 | 0.04 | -6.30 to 6.05 | -1.86 |
| RY-CZ toy | 10000 | -1.53 | -3.46 to 0.42 | -0.59 |
| H2 | 1000 | 2.56 | -0.71 to 5.89 | -1.67 |
| H2 | 10000 | -0.39 | -1.63 to 0.91 | -0.52 |

### Finite-Shot VQE Energy Precision

Source notebook: `vqe/H2/Finite_Shot_VQE.ipynb`

CSV artifact: `_artifacts/tables/finite_shot_vqe.csv`

| System | Strategy | Total shots | Settings | Expected RMSE (mHa) | Observed RMSE (mHa) | 95% interval (mHa) |
| --- | --- | --- | --- | --- | --- | --- |
| RY-CZ toy | Term by term | 1000 | 3 | 21.46 | 21.22 | 15.45 to 26.38 |
| RY-CZ toy | Term by term | 10000 | 3 | 6.79 | 7.44 | 5.86 to 8.86 |
| RY-CZ toy | QWC groups | 1000 | 2 | 19.59 | 21.26 | 16.59 to 25.73 |
| RY-CZ toy | QWC groups | 10000 | 2 | 6.20 | 5.91 | 4.55 to 7.25 |
| H2 | Term by term | 1000 | 14 | 13.57 | 9.79 | 7.64 to 11.72 |
| H2 | Term by term | 10000 | 14 | 4.29 | 3.91 | 2.89 to 4.83 |
| H2 | QWC groups | 1000 | 5 | 11.90 | 12.35 | 9.86 to 14.67 |
| H2 | QWC groups | 10000 | 5 | 3.76 | 3.51 | 2.75 to 4.22 |

### H2 Excited-State Identification

Source notebook: `vqe/H2/Excited_State_Identification.ipynb`

CSV artifact: `_artifacts/tables/h2_excited_state_identification.csv`

| Method | State index | Energy (Ha) | Most likely sector level(s) | In target sector | First excitation (full space) | First excitation (target sector) |
| --- | --- | --- | --- | --- | --- | --- |
| VQD | 0 | -1.137246 | 0 | 100.0% | 0.0% | 0.0% |
| VQD | 1 | 0.478702 | 3 | 100.0% | 0.0% | 0.0% |
| SSVQE | 0 | -1.137246 | 0 | 100.0% | 0.0% | 0.0% |
| SSVQE | 1 | -0.351190 | 1, 2 | 100.0% | 0.0% | 50.0% |
| QSE | 0 | -1.137270 | 0 | 100.0% | 0.0% | 0.0% |
| QSE | 1 | 0.479836 | 3 | 100.0% | 0.0% | 0.0% |
| QSE + exchanges | 0 | -1.137270 | 0 | 100.0% | 0.0% | 0.0% |
| QSE + exchanges | 1 | -0.532479 | 1 | 100.0% | 0.0% | 100.0% |

### H2 Cross-Method Runtime

Source notebook: `comparisons/H2/Cross_Method_Comparison.ipynb`

CSV artifact: `_artifacts/tables/h2_cross_method_runtime.csv`

| method | elapsed_s |
| --- | --- |
| QPE | 0.035338 |
| VarQITE | 0.035894 |
| VQE | 0.069197 |

### LiH Problem Summary

Source notebook: `comparisons/LiH/Cross_Method_Comparison.ipynb`

CSV artifact: `_artifacts/tables/lih_problem_summary.csv`

| setting | value |
| --- | --- |
| molecule | LiH |
| mapping | jordan_wigner |
| active_electrons | 2 |
| active_orbitals | 2 |
| num_qubits | 4 |
| hamiltonian_terms | 27 |
| exact_ground_energy | -7.862129 |

### LiH Cross-Method Results

Source notebook: `comparisons/LiH/Cross_Method_Comparison.ipynb`

CSV artifact: `_artifacts/tables/lih_cross_method_results.csv`

| method | energy | exact_ground | abs_error | runtime_s | compute_runtime_s | cache_hit | num_qubits |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VarQITE | -7.862129 | -7.862129 | 2.200000e-07 | 1.162672 |  | True | 4 |
| VQE | -7.862128 | -7.862129 | 6.200000e-07 | 1.195395 | 5.518632 | True | 4 |
| QPE | -6.675884 | -7.862129 | 1.186244e+00 | 1.234748 |  | True | 4 |

### QPE H2 Best Configurations

Source notebook: `qpe/H2/Calibration_Decision_Map.ipynb`

CSV artifact: `_artifacts/tables/qpe_h2_best_configurations.csv`

| ancillas | t | trotter_steps | shots | seed | energy | abs_error | best_bitstring | best_probability | oracle_any_abs_error | branch_selection_failure | dominant_bin_failure | resolution_or_alias_failure | cache_hit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 4.0 | 1 |  | 0 | -1.178097 | 0.040827 | 11 | 0.513338 | 0.040827 | False | False | False | True |
| 2 | 4.0 | 1 | 500.0 | 1 | -1.178097 | 0.040827 | 11 | 0.542000 | 0.040827 | False | False | False | True |
| 2 | 4.0 | 1 | 500.0 | 0 | -1.178097 | 0.040827 | 11 | 0.498000 | 0.040827 | False | False | False | True |
| 2 | 4.0 | 1 | 500.0 | 2 | -1.178097 | 0.040827 | 11 | 0.494000 | 0.040827 | False | False | False | True |
| 2 | 4.0 | 1 | 1000.0 | 0 | -1.178097 | 0.040827 | 11 | 0.520000 | 0.040827 | False | False | False | True |
| 2 | 4.0 | 1 | 1000.0 | 2 | -1.178097 | 0.040827 | 11 | 0.516000 | 0.040827 | False | False | False | True |
| 2 | 4.0 | 1 | 2000.0 | 0 | -1.178097 | 0.040827 | 11 | 0.521500 | 0.040827 | False | False | False | True |
| 2 | 4.0 | 1 | 1000.0 | 1 | -1.178097 | 0.040827 | 11 | 0.518000 | 0.040827 | False | False | False | True |
| 2 | 4.0 | 1 | 2000.0 | 2 | -1.178097 | 0.040827 | 11 | 0.505000 | 0.040827 | False | False | False | True |
| 2 | 4.0 | 1 | 2000.0 | 1 | -1.178097 | 0.040827 | 11 | 0.512000 | 0.040827 | False | False | False | True |

### QPE H2 Ranked Summary

Source notebook: `qpe/H2/Calibration_Decision_Map.ipynb`

CSV artifact: `_artifacts/tables/qpe_h2_ranked_summary.csv`

| ancillas | t | trotter_steps | shots_label | mean_abs_error | std_abs_error | max_abs_error | mean_oracle_abs_error | mean_bin_width_energy_ha | branch_failure_rate | dominant_bin_failure_rate | resolution_or_alias_failure_rate | mean_compute_runtime_s | score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 4.0 | 1 | analytic | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.392699 | 0.0 | 0.0 | 0.0 | 0.076394 | 0.040865 |
| 2 | 4.0 | 1 | 500 | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.392699 | 0.0 | 0.0 | 0.0 | 0.084816 | 0.040869 |
| 2 | 4.0 | 1 | 1000 | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.392699 | 0.0 | 0.0 | 0.0 | 0.092987 | 0.040874 |
| 2 | 4.0 | 1 | 2000 | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.392699 | 0.0 | 0.0 | 0.0 | 0.101829 | 0.040878 |
| 2 | 4.0 | 2 | analytic | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.392699 | 0.0 | 0.0 | 0.0 | 0.106913 | 0.040881 |
| 2 | 4.0 | 2 | 500 | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.392699 | 0.0 | 0.0 | 0.0 | 0.110669 | 0.040882 |
| 3 | 4.0 | 1 | analytic | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.196350 | 0.0 | 0.0 | 0.0 | 0.112833 | 0.040883 |
| 3 | 4.0 | 1 | 500 | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.196350 | 0.0 | 0.0 | 0.0 | 0.120086 | 0.040887 |
| 2 | 4.0 | 2 | 1000 | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.392699 | 0.0 | 0.0 | 0.0 | 0.126221 | 0.040890 |
| 2 | 4.0 | 2 | 2000 | 0.040827 | 0.0 | 0.040827 | 0.040827 | 0.392699 | 0.0 | 0.0 | 0.0 | 0.126231 | 0.040890 |

### Low-Qubit VQE Summary

Source notebook: `comparisons/multi_molecule/Low_Qubit_VQE_Benchmark.ipynb`

CSV artifact: `_artifacts/tables/low_qubit_vqe_summary.csv`

| molecule | num_qubits | hamiltonian_terms | exact_ground_energy | energy_mean | energy_std | abs_error_mean | abs_error_std | runtime_mean_s | runtime_std_s | parameter_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H2 | 4 | 15 | -1.137270 | -1.137268 | 0.0 | 0.000002 | 0.0 | 2.941093 | 0.470165 | 3 |
| H3+ | 6 | 62 | -1.296055 | -1.261729 | 0.0 | 0.034327 | 0.0 | 31.919543 | 3.227556 | 8 |
| H4 | 8 | 185 | -2.166387 | -2.166291 | 0.0 | 0.000096 | 0.0 | 256.256229 | 51.861543 | 26 |

### H2 Noise Robustness Reference

Source notebook: `vqe/H2/Noise_Robustness_Benchmark.ipynb`

CSV artifact: `_artifacts/tables/h2_noise_reference.csv`

| seed | reference_energy | abs_error_to_exact | cache_hit |
| --- | --- | --- | --- |
| 0 | -1.137268 | 0.000002 | True |
| 1 | -1.137268 | 0.000002 | True |
| 2 | -1.137268 | 0.000002 | True |
| 3 | -1.137268 | 0.000002 | True |
| 4 | -1.137268 | 0.000002 | True |

<!-- benchmark-artifacts:end -->
