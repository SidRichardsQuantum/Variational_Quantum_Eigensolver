# Fermi–Hubbard dimer

Two sites share two electrons at half filling. Hopping $t$ moves an electron
between sites while conserving its spin. The on-site interaction $U$
sets the energy cost of putting two electrons on the same site. The Hamiltonian uses the unshifted convention
$H=-t\sum_\sigma(c^\dagger_{L\sigma}c_{R\sigma}+c^\dagger_{R\sigma}c_{L\sigma})+
U\sum_{i=L,R} n_{i\uparrow}n_{i\downarrow}$.
The four Jordan–Wigner wires are left up, left down, right up, right down.

## Typical uses

The dimer isolates the competition between electron motion and repulsion.
With $t>0$ and $U=0$, the electrons share a bonding orbital and occupy the
same site half the time. As $U/t$ increases, configurations with one electron
per site become more likely. Because the dimer has an exact solution, it
tests whether a variational circuit captures this correlation as well as the
energy.

## Try it

In Studio, select **Ground-state VQE → Model Hamiltonian → Hubbard dimer**.
The calculation starts in $|1001\rangle$ with one electron on each site and
uses four layers of number-preserving rotations. The Python builder
`common.models.hubbard_dimer(t=1, u=4)` returns the Hamiltonian on the
full register. Use the two-particle sector for the benchmark.

The exact ground energy is $E_0=(U-\sqrt{U^2+16t^2})/2$. The probability of
either site being doubly occupied is $D=(1-U/\sqrt{U^2+16t^2})/2$ for
$t>0$. Thus $t=1$, $U=4$ gives $E_0=-0.82842712$ and $D=0.14644661$.
On a half-filled state, measure $D$ by adding the probabilities of $|1100\rangle$
and $|0011\rangle$. This checks whether VQE captures the suppression of double
occupation as repulsion increases. [Exact dimer energy](https://www.nature.com/articles/s41534-020-0253-9)

With seed 0 and 75 Adam updates at $t=1$, $U=4$, the four-layer VQE trial state
gave $E=-0.49993$ and $D=0.12377$. The energy error of 0.32850 in hopping
units illustrates the limitation of the chosen trial circuit.

From a checkout, run `python notebooks/benchmarks/non_molecule/hubbard_dimer.py`
to compare VQE with both exact quantities at four interaction strengths.
[Benchmark source](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/non_molecule/hubbard_dimer.py)
