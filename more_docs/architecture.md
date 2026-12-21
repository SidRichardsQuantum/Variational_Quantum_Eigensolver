# Architecture Overview

## Scope

Defines the system architecture across:

- module boundaries and responsibilities
- data flow across algorithm stacks
- shared infrastructure (Hamiltonians, devices, caching)
- design invariants

---

## High-Level Structure

The repository is organized into four primary packages:

```

common/   → shared physics + infrastructure
vqe/      → variational algorithms + excited states
qpe/      → phase estimation
qite/     → imaginary-time and real-time evolution

```

---

### System Map

```mermaid
flowchart LR

    subgraph COMMON["common/ (physics layer)"]
        M[molecules]
        G[geometry]
        H[hamiltonian]
        R[problem]
        U[utils: plotting + persist]
    end

    subgraph VQE["vqe/"]
        VE[engine]
        VA[algorithms]
    end

    subgraph QPE["qpe/"]
        QP[phase estimation]
    end

    subgraph QITE["qite/"]
        QT[VarQITE and VarQRTE]
    end

    COMMON --> VQE
    COMMON --> QPE
    COMMON --> QITE

    VE --> VA
```

---

## Core Invariant

> **Compare algorithms on the same resolved Hamiltonian and state the reference used by each method.**

Implications:

- compare like sectors and check state preparation before ranking energies
- no duplicated system construction logic
- reproducible results across stacks

---

## System Flow

### End-to-End

```mermaid
flowchart TD

    M[Registry molecule] --> G[Resolve geometry and active space]
    X[Explicit geometry] --> G
    G --> H[Build molecular Hamiltonian]
    H --> R[Resolved problem]
    P[Prebuilt Hamiltonian] --> V[Validate wires and reference bits]
    V --> R
    R --> S[Select solver and resolve configuration]
    S --> C{Reusable cached run?}
    C -->|Yes| L[Load result]
    C -->|No| D[Run solver]
    D -->|Cache enabled| W[Save run record]
    D -->|Cache disabled| O[Return results]
    L --> O
    W --> O
```

---

### Interface Contracts

Lower-level chemistry construction:

```python
H, n_qubits, hf_state = build_hamiltonian(...)
```

Shared solver-facing resolution:

```python
problem = resolve_problem(...)
```

This is the entrypoint that normalizes:

- molecule-registry inputs
- explicit molecular geometries
- expert-mode prebuilt qubit Hamiltonians

---

## The `common` Layer

### Role

Single source of truth for:

- molecular definitions
- geometry generation
- Hamiltonian construction
- shared utilities

---

### Internal Structure

```mermaid
flowchart TD

    M[molecules.py]
    G[geometry.py]
    H[hamiltonian.py]
    R[problem.py]
    P[persist.py]
    PL[plotting.py]

    M --> H
    G --> H
    H --> R
    R --> OUT[(resolved problem)]
    P --> CACHE[(cache)]
    PL --> IMG[(plots)]
```

---

## Execution Model (VQE Engine)

### Role

Central execution layer for all variational methods.

```
vqe/engine.py
```

---

### Execution Pipeline

```mermaid
flowchart LR

    A[Ansatz]
    B[Device]
    C[Noise Model]
    D[QNode]
    E[Measurement]
    F[Optimizer]

    A --> D
    B --> D
    C --> D
    D --> E --> F
    F -->|Updated parameters| A
    F -->|Stopping rule or budget| R[Final state and energy]
```

---

## Algorithm Layers

### VQE Stack

```
vqe/
├── core.py
├── adapt.py
├── lr_vqe.py
├── eom_vqe.py
├── qse.py
├── eom_qse.py
├── ssvqe.py
├── vqd.py
```

Properties:

- thin wrappers over engine + common
- define objective / eigenproblem only
- return structured outputs

---

### QPE Stack

```mermaid
flowchart LR

    A[HF or saved simulator state]
    B[Controlled Evolution]
    C[Inverse QFT]
    D[Phase → Energy]

    A --> B --> C --> D
```

Characteristics:

- Trotterized evolution
- no variational loop
- shares Hamiltonian interface

---

### QITE Stack

```mermaid
flowchart LR

    A[Initial Params]
    B[Imaginary or real time update]
    C[Parameter Trajectory]
    D[Optional Noisy Eval]

    A --> B --> C --> D
```

Design:

1. noiseless parameter evolution
2. post-hoc noisy evaluation

---

## Devices and Differentiation

### Device selection

| Mode      | Device          |
| --------- | --------------- |
| Noiseless | `default.qubit` |
| Noisy     | `default.mixed` |

---

### Differentiation

| Mode      | Method          |
| --------- | --------------- |
| Noiseless | parameter-shift |
| Noisy     | finite-diff     |

Handled automatically in the execution layer.

---

## Noise Model

Applied at the circuit level:

```
ansatz → noise → measurement
```

- pluggable `noise_model(wires)`
- consistent across VQE-family methods

---

## Caching and Reproducibility

### Model

```mermaid
flowchart LR

    A[Resolved configuration] --> B[Compute signature]
    B --> C{Cache lookup}
    C -->|Hit| L[Read saved result]
    C -->|Miss or forced run| D[Compute]
    D --> E[Store JSON]
    L --> R[Return result]
    E --> R
```

---

### Guarantees

- identical inputs → identical cache keys
- stable parameter rounding
- reproducible outputs

---

## Interfaces

### CLI

```
vqe  --molecule H2
qpe  --molecule H2
qite run --molecule H2
```

### Python

```python
from vqe.core import run_vqe
res = run_vqe(...)
```

Both map to the same execution paths.

---

## Design Patterns

### 1. Single source of truth

- all physics in `common`
- zero duplication

---

### 2. Thin algorithm layers

- algorithms define *what*
- engine defines *how*

---

### 3. Layer separation

| Layer       | Responsibility |
| ----------- | -------------- |
| Physics     | `common`       |
| Execution   | `vqe.engine`   |
| Algorithms  | `vqe/*.py`     |
| Persistence | `common`       |

---

### 4. Deterministic system

- stable hashing
- reproducible outputs

---

### 5. Backward compatibility

- legacy interfaces preserved
- backend fallbacks

---

## Extensibility

### Add ansatz

- implement in `vqe/ansatz.py`
- conform to engine interface

---

### Add optimizer

- register in `vqe/optimizer.py`

---

### Add algorithm

- new module in `vqe/`
- reuse:

  - `build_hamiltonian`
  - engine QNodes

---

## Summary

The system is built around:

- a **shared physical layer** (`common`)
- a **central execution model** (engine)
- multiple **algorithm stacks** (VQE, QPE, QITE)

---

## Key Takeaway

> The architecture separates **physics**, **execution**, and **algorithms**, enabling independent evolution while preserving cross-method consistency.
