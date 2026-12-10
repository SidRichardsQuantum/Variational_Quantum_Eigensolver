# Molecule Registry

The molecule registry is the shared source of built-in chemistry problems used
by VQE, QPE, VarQITE, VarQRTE, notebooks, and benchmark helpers.

It lives in `common.molecules.MOLECULES`. Each entry stores:

- atomic symbols
- Cartesian coordinates
- charge
- spin multiplicity
- basis
- coordinate unit

Registry entries are intentionally small, mostly STO-3G systems. They are meant
for algorithm development, examples, smoke tests, and reproducible benchmark
panels, not high-accuracy production chemistry.

## Supported Entries

Current registry names:

| Family | Entries |
| ------ | ------- |
| Hydrogen atoms and ions | `H`, `H-` |
| Hydrogen molecules and chains | `H2`, `H2+`, `H2-`, `H3`, `H3+`, `H4`, `H4_RECTANGLE`, `H4+`, `H5+`, `H6` |
| Noble gas atoms and ions | `He`, `He+`, `Ne` |
| Small atoms and cations | `Li`, `Li+`, `Be`, `Be+`, `B`, `B+`, `C`, `C+`, `N`, `N+`, `O`, `O+`, `F`, `F+` |
| Small molecules | `He2`, `HeH+`, `LiH`, `BeH2`, `H2O`, `OH`, `N2` |

The registry stores coordinates in angstrom by default. Public APIs accept a
`unit` argument so callers can request geometry handling in `angstrom` or
`bohr`; energies are reported in Hartree.

## Registry Mode

Registry mode is selected by passing `molecule=...` without explicit symbols
and coordinates:

```python
from vqe import run_vqe

result = run_vqe(molecule="H2", steps=75, plot=False)
```

The same pattern works across the solver packages:

```python
from qpe import run_qpe
from qite import run_qite, run_qrte

qpe_result = run_qpe(molecule="H2", ancillas=4, shots=1000)
qite_result = run_qite(molecule="H2", steps=75, dtau=0.2, plot=False)
qrte_result = run_qrte(molecule="H2", steps=50, dt=0.05, plot=False)
```

In registry mode, the stored charge, multiplicity, basis, and coordinates define
the problem. This keeps benchmark inputs stable and makes cache keys
reproducible.

## Charge And Multiplicity

Charged and open-shell systems should normally be selected by their registry
name, for example `H2+`, `Li+`, or `O+`. The registry entry carries the
charge and multiplicity together.

For built-in registry molecules, avoid overriding chemistry metadata such as
`charge` or `basis` through the Hamiltonian builder. Use explicit geometry mode
when you need custom chemistry settings.

The shared problem-resolution layer preserves registry multiplicities. If a
caller asks for `molecule="H2+"`, downstream solvers see the cation charge and
doublet multiplicity from the registry.

## Explicit Geometry Mode

Use explicit geometry mode when the geometry, basis, charge, or multiplicity is
part of the experiment:

```python
from vqe import run_vqe

result = run_vqe(
    symbols=["H", "H"],
    coordinates=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]],
    basis="sto-3g",
    charge=0,
    multiplicity=1,
    unit="angstrom",
    steps=75,
    plot=False,
)
```

Explicit geometry mode requires both `symbols` and `coordinates`. Coordinates
must be an `N x 3` array-like object matching the number of symbols.

## Active Spaces

Larger registry molecules can be restricted with `active_electrons` and
`active_orbitals`:

```python
from vqe import run_vqe

result = run_vqe(
    molecule="LiH",
    active_electrons=2,
    active_orbitals=2,
    steps=75,
    plot=False,
)
```

Active spaces are resolved by the shared Hamiltonian pipeline and are included
in run signatures. Changing active-space settings creates a distinct cache
record.

Use active spaces when:

- the full STO-3G problem is too large for a quick benchmark
- you need a fair cross-method comparison on a fixed qubit count
- you want a compact problem for noisy or multi-seed runs

The `N2` preset uses CAS(6,6) in STO-3G, giving a 12-qubit register. Neutral
singlet N₂ uses PySCF restricted Hartree–Fock orbitals. For a bond-length
scan, pass the same active space in explicit-geometry runs:

```bash
vqe --scan-geometry N2_BOND --range 1.1 1.8 3 --active-electrons 6 --active-orbitals 6
```

The three-point benchmark uses UCCD in STO-3G CAS(6,6), seed 0, and three
Adam updates of size 0.03 at each geometry. Independent runs and the first
point of each warm scan start from the Hartree–Fock determinant (zero UCCD
amplitudes). Every later warm point reuses the preceding amplitudes and starts
a fresh optimizer. The symmetry-labeled PySCF CASCI and qubit-sector ground
energies agree within 0.000001 Ha at all three points.

| N–N distance (Å) | Sector ground energy (Ha) | Independent error (mHa) | Forward error (mHa) | Reverse error (mHa) |
| ---: | ---: | ---: | ---: | ---: |
| 1.09768 | −107.621838 | 23.57 | 23.57 | 36.18 |
| 1.40000 | −107.591182 | 74.19 | 55.01 | 41.06 |
| 1.80000 | −107.459506 | 198.63 | 102.45 | 198.63 |

All nine points used all three updates. At 1.4 Å, starting from the longer
bond produced the lowest final error. At 1.8 Å, starting from the shorter
bond nearly halved the error. Only the independent and forward runs at
1.09768 Å reached the benchmark’s 25 mHa target, both on update 3.
The final energy depends on scan direction at equal cost. Identifying the
eigenstates would require a state-overlap comparison.

Run `python notebooks/benchmarks/vqe/N2/bond_stretch.py` from an installed
checkout. Each JSON row includes the energy history, absolute error, update
count, termination reason and first update at the target (`null` if missed).
Use `--steps`, `--energy-tol`, `--seeds` and `--target-mha` to change the
comparison. The table used PennyLane 0.44.1, PySCF 2.15.1 and one BLAS/OpenMP
thread. Orbital phases and rotations within degenerate subspaces can vary
with the numerical environment. Warm starts reuse orbital indices across
geometries without aligning the molecular orbitals.

## Cache Behavior

Registry and explicit-geometry chemistry runs are cacheable. The cache key
includes the resolved molecule or geometry, charge, basis, mapping, unit,
active-space settings, ansatz, optimizer or evolution settings, seed, and solver
specific numerical controls.

Use `force=True` or `--force` when you want to recompute instead of loading a
matching JSON run record.

## Benchmark Coverage

The registry is used directly by benchmark notebooks such as:

- `notebooks/benchmarks/comparisons/multi_molecule/Registry_Coverage.ipynb`
- `notebooks/benchmarks/comparisons/multi_molecule/Low_Qubit_VQE_Benchmark.ipynb`
- `notebooks/benchmarks/comparisons/multi_molecule/Hydrogen_Family_VQE_Benchmark.ipynb`
- `notebooks/benchmarks/comparisons/multi_molecule/Atomic_Ionization_Energy_Benchmark.ipynb`

These notebooks are the best way to check which entries are cheap enough for
heavier solver benchmarks and which ones should remain exact-reference or
metadata coverage cases.

## When To Add A Registry Entry

Add a registry entry when the geometry and quantum numbers are useful as a
stable, named benchmark input. Prefer explicit geometry mode when the point is a
one-off scan, a tutorial-specific structure, or a user-provided molecule.

Good registry candidates:

- small systems used in multiple notebooks or tests
- charged or open-shell systems where charge and multiplicity should stay paired
- benchmark panel entries that need stable labels

Avoid adding entries that are too expensive for routine CI or examples unless
they are clearly marked as benchmark-only usage.


## Spin-reference interpretation

Hartree–Fock occupations reflect the registry multiplicity in the highest-weight
spin projection, including triplets and quartets. The UCC/ADAPT excitation pools
preserve that projection. This does not generally enforce an exact total-spin
eigenstate; see [spin references](problem_resolution.md#spin-references).

## LiH permanent dipole

`common.lih_dipole(problem, state)` projects the permanent dipole onto the axis
from Li to H, with the origin at Li. A negative value points toward Li.
Supply a normalized statevector or density matrix in the resolved molecular
Hamiltonian’s wire order and mapping. The result gives the active-electron,
frozen-core and nuclear contributions and their sum in debye.

The benchmark uses neutral LiH in STO-3G with two active electrons in two
spatial orbitals. The independent PySCF CASCI reference uses its ground-state
density including the frozen core. The VQE column uses the saved state after
25 UCCSD/Adam updates with seed 0.

| Bond length (Å) | Exact (D) | PySCF CASCI (D) | Saved VQE (D) | VQE − CASCI (D) |
| ---: | ---: | ---: | ---: | ---: |
| 1.6 | −4.819855 | −4.819854 | −4.838930 | −0.019075 |
| 2.4 | −4.604065 | −4.604064 | −4.503163 | +0.100900 |

To reproduce the table from a source checkout with the package and PySCF
installed, run `python notebooks/benchmarks/vqe/LiH/permanent_dipole.py`.
