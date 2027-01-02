# Usage Guide

Workflows and APIs for:

- **VQE** — ground state, ADAPT-VQE, excited states
- **QPE** — quantum phase estimation
- **QITE / VarQITE / VarQRTE** — projected variational dynamics
- **common** — Hamiltonians, geometry, plotting, persistence

---

## Table of Contents

- [Documentation Map](#documentation-map)
- [Core Execution Model](#core-execution-model)
- [Supported Molecule Inputs](#supported-molecule-inputs)
- [Installation](#installation)
- [Experiment Studio and Progress Observers](#experiment-studio-and-progress-observers)
- [General Conventions](#general-conventions)
- [Method Support Summary](#method-support-summary)
- [Quickstart](#quickstart)

- [VQE Workflows](#vqe-workflows)
  - [Basic VQE](#basic-vqe)
  - [Non-molecule expert mode](#non-molecule-expert-mode)
  - [Ansatz selection](#ansatz-selection)
  - [Optimizer selection](#optimizer-selection)
  - [Geometry scans](#geometry-scans)
  - [Noise studies](#noise-studies)
  - [Low-qubit benchmark](#low-qubit-benchmark)

- [Excited-State Methods](#excited-state-methods)
  - [Post-VQE methods](#post-vqe-methods)
  - [Variational excited states](#variational-excited-states)

- [QPE](#qpe)
  - [Basic QPE](#basic-qpe)
  - [Noise](#noise)
  - [Time evolution controls](#time-evolution-controls)

- [QITE / Projected Dynamics](#qite--projected-dynamics)
  - [Execution modes](#execution-modes)
  - [Run](#run)
  - [Real-time run](#real-time-run)
  - [Noisy evaluation](#noisy-evaluation)
  - [Noise sweep](#noise-sweep)
  - [Cache semantics](#cache-semantics)

- [Reproducibility](#reproducibility)
  - [Cross-SDK validation](#cross-sdk-validation)
- [Testing](#testing)
- [Citation](#citation)
- [Author](#author)
- [License](#license)

---

## Documentation Map

| File                        | Purpose                        |
| --------------------------- | ------------------------------ |
| `README.md`                 | overview and quickstart        |
| `USAGE.md`                  | workflows and APIs (this file) |
| `THEORY.md`                 | algorithms and derivations     |
| `more_docs/architecture.md` | system design                  |
| `more_docs/vqe/`            | VQE internals                  |
| `more_docs/qpe/`            | QPE details                    |
| `more_docs/qite/`           | QITE details                   |

---

## Core Execution Model

All stacks share the same pipeline:

```
problem spec → resolved problem → algorithm → results + cache
```

Lower-level chemistry contract:

```python
H, n_qubits, hf_state = build_hamiltonian(...)
```

Registry-inventory helper:

```python
rows = summarize_registry_coverage(...)
```

High-level shared resolver:

```python
problem = resolve_problem(...)
```

from:

```python
from common.problem import resolve_problem
from common import summarize_registry_coverage
```

Implications:

- identical physics across all methods
- one normalization path for molecule, explicit-geometry, and expert-mode inputs
- reproducible cross-algorithm comparisons
- unified caching and output structure

There is also an expert-mode path for prebuilt qubit Hamiltonians when you do not want molecule or geometry inputs.

## Supported Molecule Inputs

The shared chemistry pipeline accepts three input styles.

### 1. Registry molecule names

Use `molecule="..."` with the built-in molecule registry when a named system is already supported.

Current registry molecules:

| Category | Molecules |
| --- | --- |
| Hydrogen atoms and ions | `H`, `H-` |
| Helium systems | `He`, `He+`, `He2`, `HeH+` |
| First-row atoms and ions | `Li`, `Li+`, `Be`, `Be+`, `B`, `B+`, `C`, `C+`, `N`, `N+`, `O`, `O+`, `F`, `F+`, `Ne` |
| Hydrogen clusters | `H2`, `H2+`, `H2-`, `H3`, `H3+`, `H4`, `H4+`, `H5+`, `H6` |
| Small molecules | `LiH`, `H2O`, `BeH2` |

Several common aliases are normalized automatically, for example:

- `h2` -> `H2`
- `H3PLUS` -> `H3+`
- `H2_PLUS` -> `H2+`

### 2. Parametric geometry tags

Use `molecule="..."` with a geometry tag when you want a generated structure rather than a fixed registry entry.

Supported geometry tags:

- `H2_BOND`
- `H3+_BOND`
- `LiH_BOND`
- `H2O_ANGLE`

These are intended for scans and geometry studies.

### 3. Explicit geometry mode

Use explicit molecular data when the target system is not in the registry:

```python
from common.hamiltonian import build_hamiltonian

H, n_qubits, hf_state = build_hamiltonian(
    symbols=["H", "H"],
    coordinates=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.7414]],
    charge=0,
    multiplicity=1,
    basis="sto-3g",
)
```

This same explicit-geometry input style is supported by the high-level runners such as `run_vqe(...)`, `run_qpe(...)`, `run_qite(...)`, and `run_qrte(...)`.

If `molecule="..."` is not a supported registry key or geometry tag, the builder raises a `KeyError`.
In that case, use explicit geometry mode instead of expert mode whenever possible.

To inspect the currently supported built-in registry programmatically:

```python
from common import summarize_registry_coverage

rows = summarize_registry_coverage()
```

---

## Installation

Supported Python versions are **3.10–3.13**, with `numpy>=1.23,<3` and
`pennylane>=0.42,<0.45`. The fast CI matrix exercises both NumPy major versions.

### PyPI

```bash
pip install vqe-pennylane
```

### From source

```bash
git clone https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver.git
cd Variational_Quantum_Eigensolver
pip install -e .
```

Verify:

```bash
python -c "import vqe, qpe, qite, common; print('All stacks OK')"
```

---

## Experiment Studio and Progress Observers

Experiment Studio provides a browser interface for VQE, ADAPT-VQE, VarQITE, and QPE.
From a source checkout with the package installed, run `python -m studio` and
open `http://127.0.0.1:8000`. Studio is excluded from the wheel and source
distribution. See the [Studio guide](docs/studio.md) for Codespaces setup,
comparisons, JSON exports, cancellation, and persistence behavior. Queued and
running experiments can be cancelled from their cards or detail views; Ctrl-C
cancels unfinished work and cleans up isolated workers.

Choose **Explore the H₂ excitation replay** for the recorded benchmark. To
analyze your own saved four-qubit H₂ preparation, open **View** on a completed
noiseless VQE run and choose **Find the first excitation**. Toggle the α and β
exchanges independently to compare retained rank, energy, and exact sector
overlaps across all four QSE pools.

To continue from a completed noiseless Studio VQE run, open it and choose
**Refine with VarQITE**. Studio reuses the source parameters, problem, and ansatz.
When the refinement finishes, choose **Compare with source** to see the energy
change and, when recorded, the combined compute time.

For phase estimation, open a completed noiseless Studio VQE or VarQITE run
and choose **Run QPE from this state**. Clear **Shots** for exact ancilla
probabilities. Choose **Use Hartree–Fock start** and submit again to compare
the two preparations with the same QPE settings.

Python callers can observe energy samples during a run:

```python
from vqe import run_vqe

result = run_vqe(steps=10, plot=False, progress_callback=print)
```

`run_adapt_vqe()` and `run_qite()` accept the same optional callback. Observers receive fresh
status dictionaries synchronously; a cache hit emits a single `cache_hit` event.
Callbacks are excluded from cache identity, and their exceptions propagate.
VQE and VarQITE use a fixed update budget by default. To stop early, pass
`energy_tol` in Hartree and set `patience` to the number of consecutive updates
whose absolute energy changes must be at or below that tolerance. Inspect
`result["termination"]["reason"]` to see why the run ended. A small energy
change alone does not establish ground-state accuracy.

Both runners accept `initial_params` for a warm start. Supply finite values
with the shape expected by the selected ansatz. The starting parameters and
stopping settings are part of the cache key.

---

## General Conventions

Output structure, relative to the runtime data root:

```
results/{vqe,qpe,qite}/
images/{vqe,qpe,qite}/
```

The default root is `~/.local/share/vqe-pennylane` on Linux (or
`$XDG_DATA_HOME/vqe-pennylane`), `~/Library/Application Support/vqe-pennylane` on
macOS, and `%LOCALAPPDATA%/vqe-pennylane` on Windows. Generated artifacts are
stored outside the installed package.

Set `VQE_PENNYLANE_DATA_DIR` to override the root. To retain the old checkout-local
layout, run `export VQE_PENNYLANE_DATA_DIR="$PWD"` from the repository. Python
code can also set this environment variable after importing the solvers.

Version 0.3.27 versions cache signatures to invalidate results from earlier
numerical implementations, including spin-reference and QPE term-order fixes.
Old files remain available for inspection; matching runs are recomputed once.

Execution behaviour:

- deterministic hashing defines run identity
- cached runs automatically reused
- VQE, QPE, VarQITE, and VarQRTE refresh cached records missing required runtime
  metadata; ADAPT retains legacy results and omits unavailable compute timings
- `--force` bypasses cache
- identical Hamiltonians shared across algorithms

---

## Method Support Summary

| Method    | Family              | VQE reference required | Noise support |
| --------- | ------------------- | ---------------------: | ------------- |
| VQE       | variational         |                     no | yes           |
| ADAPT-VQE | variational         |                     no | yes           |
| LR-VQE    | post-VQE            |                    yes | no            |
| EOM-VQE   | post-VQE            |                    yes | no            |
| QSE       | post-VQE            |                    yes | no            |
| EOM-QSE   | post-VQE            |                    yes | no            |
| SSVQE     | variational excited |                     no | yes           |
| VQD       | variational excited |                     no | yes           |
| QPE       | phase estimation    |                     no | yes           |
| QITE      | imaginary time      |                     no | eval-only     |
| QRTE      | real-time dynamics  |                     no | no            |

---

## Quickstart

```bash
vqe --molecule H2

vqe -m H2 --lr-vqe --lr-k 4

qpe --molecule H2 --ancillas 4 --shots 1000 --trotter-steps 2

qite run --molecule H2 --steps 75 --dtau 0.2

qite run-qrte --molecule H2 --steps 20 --dt 0.05
```

Python expert-mode example:

```python
import pennylane as qml

from qite.core import run_qite
from vqe.core import run_vqe

H_model = qml.Hamiltonian(
    [1.0, 0.4],
    [qml.PauliZ(0), qml.PauliX(0)],
)

vqe_res = run_vqe(
    hamiltonian=H_model,
    num_qubits=1,
    reference_state=[1],
    ansatz_name="RY-CZ",
    optimizer_name="Adam",
    steps=10,
    plot=False,
)

qite_res = run_qite(
    hamiltonian=H_model,
    num_qubits=1,
    reference_state=[1],
    ansatz_name="RY-CZ",
    steps=10,
    dtau=0.1,
    plot=False,
    show=False,
)
```

---

# VQE Workflows

Supports:

- ground-state optimisation
- ADAPT-VQE ansatz growth
- geometry scans
- noise studies
- excited-state solvers

Canonical entrypoint:

```python
from vqe.core import run_vqe
```

---

## Basic VQE

```bash
vqe --molecule H2
```

Defaults:

- ansatz → `UCCSD`
- optimizer → `Adam`
- steps → `75`

Equivalent Python:

```python
from vqe.core import run_vqe

res = run_vqe(molecule="H2")

print(res["energy"])
```

### Non-molecule expert mode

Use this when you already have a qubit Hamiltonian and want to benchmark VQE directly.

```python
import pennylane as qml

from vqe.core import run_vqe

H_model = qml.Hamiltonian(
    [1.0, -0.7],
    [qml.PauliZ(0), qml.PauliX(0)],
)

res = run_vqe(
    hamiltonian=H_model,
    num_qubits=1,
    reference_state=[1],
    ansatz_name="auto",
    optimizer_name="Adam",
    steps=20,
    plot=False,
)
```

Notes:

- expert-mode VQE is Python-only
- prebuilt-Hamiltonian runs use cache keys based on a canonical Pauli-term fingerprint, `num_qubits`, `reference_state`, resolved ansatz, solver settings, and seed
- `reference_state` should be a computational-basis bitstring of length `num_qubits`
- `ansatz_name="auto"` can select TFIM, XXZ/Heisenberg, SSH-like hopping, or generic fallback ansatzes from Hamiltonian structure
- generic model Hamiltonians should use non-chemistry ansatzes unless you also provide chemistry metadata

---

## Ansatz selection

```bash
vqe -m H2 -a UCCSD
vqe -m H2 -a RY-CZ
vqe -m H2 -a StronglyEntanglingLayers
```

Guidance:

| Ansatz                   | Typical use                |
| ------------------------ | -------------------------- |
| UCCSD                    | chemistry baseline         |
| RY-CZ                    | lightweight reference      |
| StronglyEntanglingLayers | expressive hardware ansatz |

See:

```
more_docs/vqe/ansatzes.md
```

---

## Optimizer selection

```bash
vqe -m H2 -o Adam
vqe -m H2 -o GradientDescent
vqe -m H2 -o NesterovMomentum
```

Guidance:

| Optimizer        | Behaviour                               |
| ---------------- | --------------------------------------- |
| Adam             | robust default                          |
| GradientDescent  | baseline                                |
| NesterovMomentum | faster convergence on smooth landscapes |

If `stepsize` / `--stepsize` is omitted for VQE workflows, the calibrated default for the selected optimizer is used.

For noiseless ground-state VQE on CPU, run `python -m pip install "vqe-pennylane[torch]"`
and select a PyTorch optimizer through the Python API.

```python
from vqe.core import run_vqe

result = run_vqe(molecule="H2", interface="torch", optimizer_name="LBFGS", plot=False)
```

See [Optional PyTorch experiments](README.md#optional-pytorch-experiments)
for learned warm starts and gradient diagnostics.

See:

```
more_docs/vqe/optimizers.md
```

---

## Geometry scans

```bash
vqe \
  --scan-geometry H2_BOND \
  --range 0.5 1.5 7
```

Each geometry starts independently by default. Pass `--continuation forward`
to start from the preceding geometry’s final parameters. Pass
`--continuation reverse` to traverse the same supplied range from end to start.
Each point gets a fresh optimizer. Use `--energy-tol` and `--patience` to stop
on small energy changes, or use `--steps` alone for a fixed update budget.

In Python, `run_vqe_geometry_scan(..., seeds=[0, 1], continuation="forward",
return_details=True)` returns each seed’s energy history, update count,
termination reason, direction, predecessor and run signature. Each seed follows
its own chain. Without `return_details` the return value is the usual list of
(parameter, mean energy, standard deviation) tuples. Cached warm runs record
the source signature and transferred parameters.

Parameters follow the ansatz’s wire and excitation indices. Molecular orbitals
are recomputed at each geometry and may change sign, reorder or rotate within
a degenerate subspace. Transferring these amplitudes supplies an initial guess
in the new orbital basis. Compare both directions against a sector reference
before drawing conclusions about convergence.

---

## Noise studies

```bash
vqe \
  -m H2 \
  --multi-seed-noise \
  --noise-type depolarizing
```

Noise options:

- depolarizing
- amplitude damping
- combined channels

---

## Low-qubit benchmark

Use this when you want one decision-grade VQE summary across the supported small molecules instead of a single-molecule sweep.

Python:

```python
from vqe import run_vqe_low_qubit_benchmark

bench = run_vqe_low_qubit_benchmark(
    max_qubits=10,
    ansatz_name="UCCSD",
    optimizer_name="Adam",
    seeds=[0, 1, 2],
    show=False,
)

for row in bench["rows"]:
    print(
        row["molecule"],
        row["num_qubits"],
        row["abs_error_mean"],
        row["runtime_mean_s"],
    )
```

Reported per molecule:

- resolved qubit count
- Hamiltonian term count
- exact ground-state reference energy
- mean / standard deviation of final VQE energy across seeds
- mean / standard deviation of absolute error against exact diagonalization
- mean / standard deviation of original compute runtime

By default, molecules that cannot be run with the selected ansatz are skipped and reported under `bench["skipped"]`.
Set `skip_failures=False` if you want the first incompatible case to raise immediately.

When cached artifacts already exist, the benchmark prefers each run's stored `compute_runtime_s` value over the current cache-hit wall time, so runtime tables still reflect the original compute cost.

---

# Excited-State Methods

Two categories are supported.

---

## Post-VQE methods

Require a converged noiseless VQE reference.

- LR-VQE
- EOM-VQE
- QSE
- EOM-QSE

Pass `return_states=True` to `run_qse`, `run_lr_vqe`, `run_eom_vqe` or
`run_eom_qse` to cache and return vectors alongside the energies.
Reconstruct state `i` in eigenvalue order from the returned rows:

```python
state = np.asarray(result["states_real"][i]) + 1j * np.asarray(result["states_imag"][i])
```

QSE includes the lowest projected state. For the response methods, row zero
is the first returned response root. The normalized directions use the
tangent basis for LR-VQE, both tangent and conjugate tangent blocks for
EOM-VQE and the right operator-space eigenvector for EOM-QSE. A response
energy can differ from its direction’s energy expectation.

```python
import numpy as np
from common import identify_excitation, resolve_problem
from vqe import run_lr_vqe

problem = resolve_problem(molecule="H2")
result = run_lr_vqe(molecule="H2", ansatz_name="UCCSD", k=1, return_states=True)
state = np.array(result["states_real"][0]) + 1j * np.array(result["states_imag"][0])
report = identify_excitation(
    problem, state, electrons=2, twice_ms=0, energy_Ha=result["eigenvalues"][0]
)
print(report["assignment"], report["overlaps"], report["variance_Ha2"])
```

Use the same geometry, active space and mapping for both calculations.
The dense reference groups degenerate levels within 10⁻⁸ Ha. A dominant
level requires 90% weight. An energy mismatch above 10⁻⁸ Ha or sector
weight below 90% leaves the root unverified.

The [H₂ excited-state notebook](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/vqe/H2/Excited_State_Identification.ipynb)
uses these vectors to calculate overlaps with exact sector eigenstates.

Example:

```bash
vqe -m H2 --lr-vqe --lr-k 4
```

Typical workflow:

```
VQE → response problem → excitation energies
```

---

## Variational excited states

Optimised directly.

- SSVQE
- VQD

Example:

```bash
vqe -m H2 --vqd --k 3
```

---

# QPE

Quantum Phase Estimation using shared Hamiltonians.

Canonical entrypoint:

```python
from qpe.core import run_qpe
```

---

## Basic QPE

```bash
qpe --molecule H2 --ancillas 4
```

Baseline defaults:

- `n_ancilla=4`
- `t=1.0`
- `trotter_steps=2`
- `shots=1000`

These defaults are calibrated against `H2` and should be treated as baseline small-molecule settings, not universally optimized values for every chemistry problem.

Equivalent Python:

```python
from common.hamiltonian import build_hamiltonian
from qpe.core import run_qpe

H, _, hf_state = build_hamiltonian("H2")

res = run_qpe(
    hamiltonian=H,
    hf_state=hf_state,
    n_ancilla=4,
)

print(res["energy"])
```

Expert-mode QPE also supports direct qubit-Hamiltonian input:

```python
import pennylane as qml

from qpe.core import run_qpe

H_model = qml.Hamiltonian(
    [1.0, 0.5],
    [qml.PauliZ(0), qml.PauliX(0)],
)

res = run_qpe(
    hamiltonian=H_model,
    hf_state=[1],
    system_qubits=1,
    n_ancilla=4,
    shots=2000,
    plot=False,
)
```

Notes:

- QPE expert mode requires both `hamiltonian` and `hf_state`
- `system_qubits` defaults to the `hf_state` length when omitted, but cannot be smaller than the Hamiltonian wire count
- prebuilt-Hamiltonian QPE runs use cache keys based on a canonical Pauli-term fingerprint, `hf_state`, system-qubit count, phase-estimation settings, seed, shots, and noise settings
- for finite-shot QPE, `seed` is still meaningful because sampling is stochastic; in analytic mode (`shots=None`) it is effectively irrelevant

---

## Noise

```bash
qpe \
  --molecule H2 \
  --noisy \
  --depolarizing-prob 0.05
```

---

## QPE resource estimates

Choose a target bitstring before running QPE. Keep leading zeros and use
one bit per ancilla, most significant first.

```bash
qpe --molecule H2 --ancillas 3 --t 2 --trotter-steps 1 --analytic --target-bin 011 --confidence 0.95
```

Add `--preparation path/to/run.json` to load a saved noiseless VQE or
VarQITE result or cache record. Use the same problem and mapping as the
source. To model preparation errors, add `--preparation-depolarizing-prob 0.001`.

```python
from qpe import run_qpe
from vqe import run_vqe

source = run_vqe("H2", steps=30, plot=False)
result = run_qpe("H2", preparation=source, n_ancilla=3, t=2.0,
                 trotter_steps=1, target_bin="011", confidence=0.95,
                 shots=None, plot=False)
budget = result["resources"]
print(budget["target_probability"], budget["repetitions"], budget["total_gates"])
print(budget["per_shot"]["stages"], result["simulation_s"])
```

When using finite shots, the estimate uses the measured frequency. A missing
target yields `None` for repetitions and total costs. Increase the sample
size or use analytic mode to investigate rare bins. See the
[assumptions and gate basis](more_docs/qpe/phase_estimation.md#logical-resource-estimates).

## Time evolution controls

```bash
qpe \
  --molecule H2 \
  --t 2.0 \
  --trotter-steps 4
```

Controls:

- simulation time
- Trotter depth
- precision vs cost tradeoff

---

# QITE / Projected Dynamics

Imaginary-time and real-time projected evolution via McLachlan updates.

Canonical entrypoint:

```python
from qite.core import run_qite, run_qrte
```

---

## Execution modes

| Mode         | Purpose                       |
| ------------ | ----------------------------- |
| `run`        | noiseless parameter evolution |
| `eval-noise` | noisy measurement or multi-seed noise sweep |
| `run-qrte`   | real-time parameter evolution |

---

## Run

```bash
qite run \
  --molecule H2 \
  --steps 75 \
  --dtau 0.2
```

Equivalent Python:

```python
from qite.core import run_qite

res = run_qite(
    molecule="H2",
    steps=75,
    dtau=0.2,
)

print(res["energy"])
```

### Check a VarQITE run

Use `qite run --molecule H2 --diagnostics --no-plot` or enable the same
checks in Python.

```python
from qite import run_qite

result = run_qite("H2", plot=False, diagnostics=True, energy_tol=1e-9, patience=3)
checks = result["varqite"]["diagnostics"]
print(checks["status"], checks["eigenstate_residual"], checks["energy_increases"])
for step in checks["history"][-3:]:
    print(step["effective_rank"], step["condition_number"], step["update_norm"])
```

A small energy change can also occur with a tiny time step or a restricted
ansatz. Check the eigenstate residual and compare with a ground energy
reference in the intended sector. See the [VarQITE diagnostics guide](more_docs/qite/varqite.md#stability-diagnostics).

### Non-molecule expert mode

`run_qite(...)` and `run_qrte(...)` also accept a prebuilt qubit Hamiltonian:

```python
import pennylane as qml

from qite.core import run_qite, run_qrte

H_model = qml.Hamiltonian(
    [1.0, 0.25],
    [qml.PauliZ(0), qml.PauliX(0)],
)

qite_res = run_qite(
    hamiltonian=H_model,
    num_qubits=1,
    reference_state=[1],
    ansatz_name="RY-CZ",
    steps=10,
    dtau=0.1,
    plot=False,
    show=False,
)

qrte_res = run_qrte(
    hamiltonian=H_model,
    num_qubits=1,
    reference_state=[1],
    ansatz_name="RY-CZ",
    steps=10,
    dt=0.05,
    plot=False,
    show=False,
)
```

## Real-time run

```bash
qite run-qrte \
  --molecule H2 \
  --steps 50 \
  --dt 0.05
```

Equivalent Python:

```python
from qite.core import run_qrte

res = run_qrte(
    molecule="H2",
    steps=50,
    dt=0.05,
)

print(res["energy"])
print(res["times"])
```

Use `run_qrte()` after a relevant state has already been identified or prepared.
In practice that usually means:

- prepare a ground state with `run_vqe()` or `run_qite()`
- prepare an excited or approximate spectral reference with the excited-state tools
- evolve that prepared state in time and analyze observables rather than energy minimization

---

## Noisy evaluation

```bash
qite eval-noise \
  --molecule H2 \
  --depolarizing-prob 0.02
```

---

## Noise sweep

```bash
qite eval-noise \
  --molecule H2 \
  --sweep-levels 0,0.02,0.04 \
  --seeds 0,1,2
```

---

## Cache semantics

VarQITE / VarQRTE cache keys include:

- molecule, geometry
- canonical Pauli-term Hamiltonian fingerprints for prebuilt-Hamiltonian expert-mode runs
- ansatz
- `ansatz_kwargs`
- `steps`, `dtau` or `dt`
- solver parameters
- seed
- reference bitstrings for expert-mode Hamiltonian runs
- initialization metadata for prepared-state VarQRTE runs

Ensures:

- reproducible optimisation trajectories
- noise evaluation does not invalidate optimisation cache
- runtime-based benchmarks require recorded compute timings; legacy ADAPT cache hits may omit them

---

# Reproducibility

All stacks provide:

- deterministic hashing
- JSON-first outputs
- seed-aware execution
- identical Hamiltonians across algorithms

Force recomputation:

```bash
vqe --force

qpe --force

qite run --force

qite run-qrte --force
```

---

## Cross-SDK validation

On Python 3.11 or 3.12, install the optional dependencies and run the local
PennyLane and Qiskit Aer checks. Each command writes its results to JSON and
exits with a nonzero status on disagreement.

```bash
python -m pip install 'vqe-pennylane[cross-sdk]'
python -m vqe.cross_sdk hamiltonian --output results/cross_sdk/h2_hamiltonian.json
python -m vqe.cross_sdk vqd --output results/cross_sdk/h2_vqd.json
python -m vqe.cross_sdk replay --case toy --output results/cross_sdk/toy.json
python -m vqe.cross_sdk replay --case h2 --profile-repeats 7 --output results/cross_sdk/h2_vqe.json
python -m vqe.cross_sdk qpe --profile-repeats 7 --output results/cross_sdk/h2_qpe.json
```

The `vqd` check freezes H₂ UCCSD circuits and compares the noiseless VQD
squared overlap against the all-zero probability after applying the first
preparation and the inverse of the second on Aer. The JSON report includes
the optimized parameters and four pairs covering identical, orthogonal,
equal-superposition and optimized ground/deflated states. Each control must
also match its known probability within the absolute tolerance of 1e-9.

The other checks compare the H₂ Hamiltonian matrix, frozen VQE energies and states,
and the H₂ QPE ancilla distribution and decoded energy. On `replay` and `qpe`,
`--profile-repeats N` adds one warm-up and N timed analytic executions per
simulator (N ≥ 2). Reports include individual timings, gate counts, and the
separate costs of setup, translation, and the solver run.

## Testing

The default pytest target runs the fast development suite.
Slow chemistry checks and selected subprocess CLI integration tests are available behind pytest markers.

```bash
pytest -q
```

Run every test, including slow integration coverage:

```bash
pytest -q -o addopts=''
```

---

## Citation

Sid Richards (2026)

Unified Variational and Phase-Estimation Quantum Simulation Suite

## Author

Sid Richards

- LinkedIn: [sid-richards-21374b30b](https://www.linkedin.com/in/sid-richards-21374b30b/)
- GitHub: [SidRichardsQuantum](https://github.com/SidRichardsQuantum)

## License

MIT. See [LICENSE](LICENSE).

### Exact sector references and saved preparations for QPE

`reference_spectrum(problem)` returns the full small-register spectrum in Ha,
the labeled scope and its eigenvectors as columns in encoded wire order.
Pass both `electrons` and `twice_ms` to diagonalize an invariant sector.
`energy_variance(problem, state)` accepts a normalized statevector or a
positive unit-trace density matrix and returns Ha². Both routines use dense
matrices and are intended for small simulations.

```python
from common import resolve_problem, reference_spectrum, energy_variance, state_diagnostics
from vqe import run_vqe
from qpe import run_qpe
import numpy as np

problem = resolve_problem(molecule="H2")
sector = reference_spectrum(problem, electrons=2, twice_ms=0)
prepared = run_vqe(molecule="H2", steps=10, seed=0, plot=False)
psi = np.array(prepared["final_state_real"]) + 1j * np.array(prepared["final_state_imag"])
variance_Ha2 = energy_variance(problem, psi)
diagnostics = state_diagnostics(
    psi, problem.num_qubits, mapping=problem.mapping, electrons=2, twice_ms=0
)
result = run_qpe(molecule="H2", preparation=prepared, shots=None, plot=False)
```

`state_diagnostics` returns `particle_number`, `spin_projection`, `spin_squared`
(in units with ℏ = 1), and `sector_weight` (a probability). The expectations
cover the entire state. Only the sector weight depends on the selected electron
number and spin projection. Supply a normalized statevector or density matrix
in encoded wire order with alternating alpha and beta orbitals before encoding.

For molecular states, `spin_summed_1rdm(problem, state)` returns the Hermitian
spatial-orbital matrix with entries `gamma[p, q] = sum_s <a†(p,s) a(q,s)>`.
Rows and columns follow active spatial-orbital order. Wires `2*p` and `2*p+1`
represent alpha and beta before the Jordan–Wigner, parity, or Bravyi–Kitaev
encoding. The trace is the expected active-electron count. Each eigenvalue
is an occupation between zero and two electrons.

```python
from common import spin_summed_1rdm

gamma = spin_summed_1rdm(problem, psi)
natural_occupations = np.linalg.eigvalsh(gamma)[::-1]
```

### Finite-shot permanent dipoles

Use `estimate_dipole` with a normalized statevector or density matrix in
the resolved molecule’s wire order. This simulator uses closed-shell
PennyLane molecular orbitals and checks that they reproduce the supplied
Hamiltonian. Components are signed and follow the input x, y, z axes.

```python
from common import estimate_dipole, reference_spectrum, resolve_problem

lih = resolve_problem(molecule="LiH", active_electrons=2, active_orbitals=2)
ground = reference_spectrum(lih, electrons=2, twice_ms=0)["eigenvectors"][:, 0]
result = estimate_dipole(lih, ground, shots=10_000, seed=0)
print(result["total"])                   # x, y, z in debye
print(result["standard_error"])          # one standard error per axis
print(result["confidence_interval_95"])  # three [lower, upper] pairs
```

The registry LiH bond points along +z, with Li at the coordinate origin.
For a different geometry, supply `origin=[x, y, z]` in the problem's length
unit. The origin matters for charged molecules. Each total component adds
`active_electronic`, `frozen_core` and `nuclear`. Only the active electronic
term requires shots. Its identity offset is included exactly.

#### Allocating the shot budget

Choose how to divide one total budget across distinct nonidentity Pauli
words. A word shared across axes uses the same outcomes for all three.

| `allocation` | How the estimator assigns shots |
| --- | --- |
| `"uniform"` (default) | Split evenly across words. |
| `"coefficient_weighted"` | Weight each word by the Euclidean norm of its three dipole coefficients. |
| `"variance_aware"` | Multiply the coefficient norm by the word's estimated standard deviation from a pilot sample. |

```python
adaptive = estimate_dipole(
    lih, ground, shots=10_000, seed=0,
    allocation="variance_aware", pilot_shots=100,
)
print(adaptive["pilot_shots_used"], adaptive["estimation_shots_used"])
```

In variance-aware mode, `pilot_shots` is the number of pilot measurements
**per word**, included in `shots`. The default is 10% of the budget divided
evenly across words, rounded down with a minimum of two per word. For a
pilot with `k` positive outcomes in `m` shots, use `p = (k + 0.5)/(m + 1)`
and standard deviation `2*sqrt(p*(1-p))`. This gives positive weight even
when every pilot outcome agrees. The allocation targets the sum of the
three component variances. Pilot cost and sampling noise can outweigh
the benefit for some states.

All strategies reserve two fresh estimation shots per word and distribute
the remaining budget proportionally, rounding by largest remainder. Only
these fresh samples enter the dipole, covariance and confidence intervals.
This keeps the estimate unbiased conditional on the pilot. A budget too
small to meet both minimums raises `ValueError`.

Each entry in `measurements` records the word in wire order and its three
coefficients in debye. Pilot counts (`pilot_shots`, `pilot_plus_count`)
are separate from estimation counts (`shots`, `plus_count`). With `n`
estimation shots and `k` positive estimation outcomes, multiply the
coefficients by `2*k/n - 1` and sum over words, then add `identity_offset`
to recover the active electronic estimate. The top-level `shots_used`
includes both stages. A constant operator uses zero shots.

The sample covariance matrix (debye²) includes correlations between axes.
The conservative 95% Hoeffding intervals apply to each component separately
and remain valid when every observed outcome is identical. They cover shot
noise for the supplied state only. State preparation, active-space and basis
errors require separate checks.

### Transition dipoles

For electric-dipole absorption, pass orthogonal, normalized pure states in the
same closed-shell PennyLane molecular orbital basis used to build the resolved
Hamiltonian. Either state can be an excited singlet or triplet. The initial and
final vectors use the problem's qubit mapping, with adjacent alpha and beta
spin orbitals for each active spatial orbital before encoding. Components of
`<final|μ|initial>` follow the input geometry's x, y, z axes and use atomic
units (elementary charge times bohr). Their signs and complex phases depend on
the eigenvector phases. For a positive energy gap in hartree, multiply their squared
norm by two-thirds of the gap to obtain the dimensionless oscillator strength.

```python
from common import transition_dipole

energies, vectors = sector["energies_Ha"], sector["eigenvectors"]
mu = transition_dipole(problem, vectors[:, 0], vectors[:, 2])
oscillator_strength = (2 / 3) * (energies[2] - energies[0]) * np.vdot(mu, mu).real
```

Pass a noiseless VQE or VarQITE result, including the `result` object of a saved
JSON record. QPE validates the Hamiltonian fingerprint, mapping, register size
and state normalization before loading the state on system wires in ascending
order. The cache distinguishes the source configuration, parameters and state.
Loading the simulator statevector is ideal. Configured QPE noise acts during
evolution. The Hartree–Fock energy anchors phase unwrapping by default. Supply
`unwrap_reference_Ha` to choose a different energy branch independently.
