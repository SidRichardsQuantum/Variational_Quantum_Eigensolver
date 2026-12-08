# Su–Schrieffer–Heeger chain

The SSH chain describes spinless fermions hopping on alternating strong and
weak bonds. One qubit records the occupation of each site. For the open chain
in the notebook, $t_i=t[1+(-1)^i\delta]$ and
$H=\tfrac12\sum_i t_i(X_iX_{i+1}+Y_iY_{i+1})$, with site indices starting at
zero. For $t>0$ and $|\delta|<1$, positive $\delta$ strengthens the first bond. Negative $\delta$ weakens
both end bonds of an even chain.

## Typical uses

The SSH chain is a minimal model of one-dimensional band topology. When a
long open chain terminates in weak bonds, two near-zero-energy single-particle
states have their weight concentrated at the ends. To see the effect, compare
opposite signs of $\delta$ at the same magnitude and inspect both the energies
and the wavefunctions. In short chains the end states can overlap and split in
energy. [Topological bands and edge states](https://doi.org/10.1103/RevModPhys.91.015005)

## Try it

The four-site Python benchmark starts at half filling in $|1010\rangle$ and
sweeps $\delta$ between −0.9 and 0.9. At $\delta=0$ the chain is uniform.
For $t=1$, its half-filled ground energy is $-\sqrt{5}$, the sum of the two
lowest single-particle energies.

```python
import numpy as np

h = np.diag(np.ones(3), 1) + np.diag(np.ones(3), -1)
print(np.linalg.eigvalsh(h)[:2].sum())  # -2.23606798
```

[Dimerization sweep and qubit Hamiltonian](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/non_molecule/SSH_Chain_Benchmark.ipynb)
