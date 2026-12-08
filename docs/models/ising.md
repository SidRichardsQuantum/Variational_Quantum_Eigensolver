# Transverse-field Ising chain

In a chain of spin-½ particles, neighboring spins interact along $z$ while a
transverse field tends to polarize them along $x$. One qubit represents each
spin. The Hamiltonian is
$H=-J\sum_{(i,j)}Z_iZ_j-g\sum_i X_i$. Positive $J$ favors aligned neighbors.
Open boundaries omit the end bond. Periodic boundaries include it once; a
two-site chain has one distinct bond under either choice.

## Typical uses

Varying $g/J$ models the loss of ferromagnetic order. For positive couplings,
the infinite chain has a quantum critical point at $g=J$. On a short chain,
track the lowest excitation gap or the correlation between distant spins as
the field changes. The project benchmark sweeps the field and compares VQE,
imaginary-time evolution, and phase estimation with exact diagonalization.
[Ising model and critical point](https://qm.qft.org/many-body/transverse-field-ising-model/)

## Try it

In Studio, choose **Ground-state VQE → Model Hamiltonian → TFIM**. Set the chain
length, $J$, $g$, and boundary conditions. Studio takes both energies in hartree
and uses four layers of the nearest-neighbor TFIM variational circuit. Closing
the Hamiltonian's boundary still uses the open-chain trial circuit.

For the four-site open benchmark at $J=g=1$, exact diagonalization gives
$E_0=-4.75877048$. At $g=0$, the two aligned configurations each have energy
$-3J$ for positive $J$.

```python
import numpy as np
import pennylane as qml
from common.models import transverse_field_ising

H = transverse_field_ising(4, j=1, g=1)
print(np.linalg.eigvalsh(qml.matrix(H, wire_order=range(4)))[0])
```

[Cross-method notebook with field sweep](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/non_molecule/TFIM_Cross_Method_Benchmark.ipynb)
