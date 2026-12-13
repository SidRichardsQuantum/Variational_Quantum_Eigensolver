# Benchmark Results

This page is a curated index for result-bearing benchmark notebooks. It points
to the notebooks that currently contain decision-ready tables, figures, or
diagnostics. Raw files under `results/` and `images/` are ignored generated
artifacts and should not be treated as published benchmark data.

## Published Result Surfaces

| Question | Notebook | Primary outputs |
| --- | --- | --- |
| Which method should I use on H2? | `comparisons/H2/Cross_Method_Comparison.ipynb` | Cross-method energy, error, runtime, and cache diagnostics. |
| How reproducible are H2 runs? | `comparisons/H2/Reproducibility_Benchmark.ipynb` | Seed spread, noisy/noiseless variation, and cache timing. |
| How many qubits does a LiH bond stretch need? | `vqe/LiH/Active_Space_Stretch.ipynb` | Frozen-core limit, all fixed virtual-orbital selections, and VQE energy and signed dipole for the smallest passing register. |
| Which method should I use on LiH? | `comparisons/LiH/Cross_Method_Comparison.ipynb` | Active-space LiH VQE, VarQITE, and QPE comparison. |
| How reproducible are LiH runs? | `comparisons/LiH/Reproducibility_Benchmark.ipynb` | Per-seed spread, noisy/noiseless variation, and cache timing. |
| Are QPE defaults adequate for H2? | `qpe/H2/Calibration_Decision_Map.ipynb` | Ranked QPE configurations, branch diagnostics, and default-adequacy checks. |
| How should QPE be calibrated? | `qpe/H2/Calibration_Sweep.ipynb` | Ancilla/evolution-time/shot sweep outputs. |
| What are reasonable package defaults? | `defaults/VQE_Default_Calibration.ipynb` | VQE default calibration table. |
| What are reasonable VarQITE defaults? | `defaults/VarQITE_Default_Calibration.ipynb` | VarQITE default calibration table. |
| What are reasonable QPE defaults? | `defaults/QPE_Default_Calibration.ipynb` | QPE default calibration table. |
| Which low-qubit molecules are ready? | `comparisons/multi_molecule/Low_Qubit_VQE_Benchmark.ipynb` | Low-qubit VQE comparison plot and table. |
| How does the registry scale? | `comparisons/multi_molecule/Scaling_Benchmark.ipynb` | Runtime, qubit-count, error, and proxy-size tables. |
| Which atom/cation pairs support ionization studies? | `comparisons/multi_molecule/Atomic_Ionization_Energy_Benchmark.ipynb` | Ionization energy panel in Hartree and eV. |
| How do model Hamiltonians behave? | `non_molecule/TFIM_Cross_Method_Benchmark.ipynb` | TFIM exact/VQE/VarQITE/QPE comparison. |
| How do XXZ chains behave? | `non_molecule/Heisenberg_Chain_Benchmark.ipynb` | Heisenberg-chain anisotropy sweep. |
| How do SSH chains behave? | `non_molecule/SSH_Chain_Benchmark.ipynb` | SSH dimerization sweep. |
| How does VarQRTE compare with exact evolution? | `qite/H2/Exact_QRTE_Benchmark.ipynb` | Real-time evolution comparison against exact dynamics. |
| How precisely can finite-shot VQE locate the H₂ bond minimum? | `vqe/H2/Finite_Shot_VQE.ipynb` | Fitted equilibrium distance, seed-to-seed spread, and fraction of scans missing an interior minimum. |
| Which VQE ansatz works for H2? | `vqe/H2/Ansatz_Comparison.ipynb` | Ansatz convergence comparison. |
| Which mapping works for H2? | `vqe/H2/Mapping_Comparison.ipynb` | Mapping comparison plot and table. |
| How robust is VQE under noise? | `vqe/H2/Noise_Robustness_Benchmark.ipynb` | Cross-channel noise sensitivity ranking. |
| How do excited-state solvers compare? | `vqe/H2/SSVQE_Comparisons.ipynb` and `vqe/H2/VQD_Comparisons.ipynb` | Excited-state variational solver comparisons. |
| How do H3+ ansatzes compare? | `vqe/H3plus/Ansatz_Comparison_Noiseless.ipynb` and `vqe/H3plus/Ansatz_Comparison_Noisy.ipynb` | Noiseless/noisy H3+ ansatz comparison. |

## Local Generated Figures

The current cleaned local image set contains only figures referenced by notebook
output text:

| Figure | Produced by |
| --- | --- |
| `images/vqe/H2/ansatz_conv_Adam_s0.png` | `vqe/H2/Ansatz_Comparison.ipynb` |
| `images/vqe/H2/mapping_comparison_UCCSD_Adam.png` | `vqe/H2/Mapping_Comparison.ipynb` |
| `images/vqe/multi_molecule/low_qubit_benchmark_UCCSD_Adam_jordan_wigner_max10q.png` | `comparisons/multi_molecule/Low_Qubit_VQE_Benchmark.ipynb` |

These files are ignored by git. If a result figure should appear in the
published Sphinx site, promote a curated copy into a tracked docs asset path
rather than relying on `images/`.

## Recommended Next Step

Run the exporter after rerunning the important benchmark notebooks:

```bash
python scripts/export_benchmark_artifacts.py
```

The exporter copies selected generated figures and extracts selected saved
notebook tables into `notebooks/benchmarks/_artifacts/`, then rewrites the
generated section below.

<!-- benchmark-artifacts:start -->

## Curated Figures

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
