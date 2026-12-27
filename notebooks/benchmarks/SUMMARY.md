# Benchmark Summary

This page summarizes the benchmark coverage currently present under
`notebooks/benchmarks/` and the curated results derived from saved outputs.

The benchmark notebooks are the source of truth. The ignored `results/` and
`images/` directories are local/generated artifacts and are not packaged or
committed.

## Coverage At A Glance

| Area | Notebooks | Main question answered |
| --- | ---: | --- |
| Cross-method chemistry comparisons | 4 | How do VQE, VarQITE, and QPE compare on H2 and LiH? |
| Multi-molecule chemistry panels | 6 | Which registry systems are ready for broader benchmarks, scaling, and ionization studies? |
| Default calibration | 3 | Are the package defaults justified by calibration sweeps? |
| Non-molecule model Hamiltonians | 3 | Does expert-mode Hamiltonian input work beyond chemistry? |
| QPE calibration, noise and resources | 4 | How sensitive is QPE to ancilla count, evolution time, shots, and noise? |
| VQE H2 benchmark studies | 12 | How do ansatzes, mappings, noisy channels, and excited-state solvers behave on H2? |
| [VQE H₄ natural occupations](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H4/Natural_Occupations.ipynb) | 1 | How closely does a singlet pair-excitation circuit reproduce FCI occupations near the square? |
| [VQE LiH active-space stretch](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/LiH/Active_Space_Stretch.ipynb) | 1 | How do energy and dipole errors change with register size, and which shot allocation gives the most precise dipole? |
| VQE H3+ benchmark studies | 2 | How do ansatzes behave on a larger hydrogen ion panel? |
| VarQITE stability | 1 | How do step size, regularization and solver affect H₂ and LiH relaxation? |
| QITE / QRTE dynamics | 1 | How does projected real-time evolution compare with exact evolution on H2? |

Total benchmark notebooks: **38**.

## Method Selection Notes

| Need | Start with | Why |
| --- | --- | --- |
| Fast ground-state baseline | VQE | Lowest overhead and broadest notebook coverage. |
| Adaptive ansatz construction | ADAPT-VQE | Useful when fixed ansatz choice is the main uncertainty. |
| Excited-state estimates after a reference VQE | QSE, EOM-QSE, LR-VQE, EOM-VQE | Reuses a converged VQE reference and exposes post-VQE excited-state diagnostics. |
| Direct variational excited states | SSVQE or VQD | Useful when excited states are the optimization target rather than a post-processing step. |
| Phase / spectral information | QPE | Best represented by the H2 calibration and decision-map notebooks. |
| Imaginary-time relaxation | VarQITE | Useful as an alternative state-preparation or relaxation path. |
| Real-time dynamics | VarQRTE | Covered by the exact QRTE benchmark on H2. |
| Non-chemistry qubit models | Expert-mode Hamiltonian inputs | Covered by TFIM, XXZ Heisenberg, and SSH benchmark notebooks. |

## Current Benchmark Notebook Inventory

### Cross-Method Comparisons

- `comparisons/H2/Cross_Method_Comparison.ipynb`
- `comparisons/H2/Reproducibility_Benchmark.ipynb`
- `comparisons/LiH/Cross_Method_Comparison.ipynb`
- `comparisons/LiH/Reproducibility_Benchmark.ipynb`

### Multi-Molecule Comparisons

- [First excitation in H₂ and LiH](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/comparisons/multi_molecule/Excited_State_Spectrum.ipynb) compares six methods at two optimization budgets across three seeds.
- `comparisons/multi_molecule/Atomic_Ionization_Energy_Benchmark.ipynb`
- `comparisons/multi_molecule/Hydrogen_Family_VQE_Benchmark.ipynb`
- `comparisons/multi_molecule/Low_Qubit_VQE_Benchmark.ipynb`
- `comparisons/multi_molecule/Registry_Coverage.ipynb`
- `comparisons/multi_molecule/Scaling_Benchmark.ipynb`

### Default Calibration

- `defaults/QPE_Default_Calibration.ipynb`
- `defaults/VQE_Default_Calibration.ipynb`
- `defaults/VarQITE_Default_Calibration.ipynb`

### Non-Molecule Model Hamiltonians

- `non_molecule/Heisenberg_Chain_Benchmark.ipynb`
- `non_molecule/SSH_Chain_Benchmark.ipynb`
- `non_molecule/TFIM_Cross_Method_Benchmark.ipynb`

### QITE / QRTE

- [`qite/VarQITE_Stability.ipynb`](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/qite/VarQITE_Stability.ipynb)
- `qite/H2/Exact_QRTE_Benchmark.ipynb`

### QPE

- [`qpe/H2/Resource_Efficiency.ipynb`](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/qpe/H2/Resource_Efficiency.ipynb)
- `qpe/H2/Calibration_Decision_Map.ipynb`
- `qpe/H2/Calibration_Sweep.ipynb`
- `qpe/H2/Noisy.ipynb`

### VQE

- `vqe/LiH/Active_Space_Stretch.ipynb` compares active spaces and measures signed dipoles across three shot budgets, three allocation strategies and 30 seeds at each of five distances.
- `vqe/H2/Ansatz_Comparison.ipynb`
- [Finite-shot VQE measurement precision](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Finite_Shot_VQE.ipynb)
- [Excited-state identification by sector and overlap](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Excited_State_Identification.ipynb)
- `vqe/H2/Mapping_Comparison.ipynb`
- `vqe/H2/Noise_Robustness_Benchmark.ipynb`
- `vqe/H2/Noise_Scan.ipynb`
- `vqe/H2/Noisy_Ansatz_Comparison.ipynb`
- `vqe/H2/Noisy_Ansatz_Convergence.ipynb`
- `vqe/H2/Noisy_Optimizer_Comparison.ipynb`
- `vqe/H2/Noisy_Optimizer_Convergence.ipynb`
- `vqe/H2/SSVQE_Comparisons.ipynb`
- `vqe/H2/VQD_Comparisons.ipynb`
- `vqe/H3plus/Ansatz_Comparison_Noiseless.ipynb`
- `vqe/H3plus/Ansatz_Comparison_Noisy.ipynb`

## Published artifacts

See [benchmark results](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/RESULTS.md) for the curated figures and tables.
The [artifact manifest](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/_artifacts/benchmark_manifest.json) links them to
their source notebooks. Save the relevant notebook outputs before running
`python scripts/export_benchmark_artifacts.py` from the repository root.
Keep raw solver caches and local plot directories out of version control.
