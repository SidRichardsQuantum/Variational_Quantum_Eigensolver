# XXZ Heisenberg chain

The open chain has one spin per qubit and couples adjacent sites through
$H=J\sum_i(X_iX_{i+1}+Y_iY_{i+1}+\Delta Z_iZ_{i+1})$.
The $XX+YY$ terms exchange opposite spins, preserving total magnetization along $z$.
$\Delta$ sets the relative strength of the longitudinal interaction. At
$\Delta=1$ all three axes couple equally. These are Pauli operators, so a
Hamiltonian written with spin operators $S=\sigma/2$ has coupling $4J$
for the same physical interaction.

## Typical uses

The XXZ chain models exchange interactions in one-dimensional quantum magnets.
Changing $\Delta$ tunes the competition between spins pointing oppositely
along $z$ and quantum exchange in the $xy$ plane. A ground-state calculation
can compare longitudinal and transverse neighbor correlations. In a dynamics
study, a single flipped spin gives a simple way to follow magnetization as it
moves along the chain. [Atomic spin-chain realization](https://www.nature.com/articles/nphys3722)

## Try it

The Python benchmark starts four sites in the alternating state $|1010\rangle$,
uses open boundaries, and sweeps $\Delta$ at $J=1$. For two isotropically coupled
sites, the singlet energy is $-3J$ and each triplet
energy is $+J$.

```python
import numpy as np
import pennylane as qml

H = sum(p(0) @ p(1) for p in (qml.X, qml.Y, qml.Z))
print(np.linalg.eigvalsh(qml.matrix(H)))  # [-3, 1, 1, 1]
```

[Four-site Hamiltonian and solver comparison](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/non_molecule/Heisenberg_Chain_Benchmark.ipynb)
