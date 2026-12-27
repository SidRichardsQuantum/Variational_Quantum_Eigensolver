# Quantum Phase Estimation (QPE)

## Scope

This document describes the QPE implementation in this repository, including:

- the phase–energy relationship
- circuit structure and workflow
- Trotterized time evolution
- precision and resource trade-offs
- noise support and practical considerations

QPE operates on the same Hamiltonian pipeline as VQE and VarQITE.

---

## Overview

Quantum Phase Estimation extracts eigenvalues of a unitary operator.

For quantum chemistry, the unitary is:

$$
U = e^{-iHt}
$$

If:

$$
H|\psi\rangle = E|\psi\rangle
$$

then:

$$
U|\psi\rangle = e^{-iEt}|\psi\rangle = e^{2\pi i \theta}|\psi\rangle
$$

where:

$$
\theta = -\frac{Et}{2\pi}
$$

Thus:

$$
E = -\frac{2\pi \theta}{t}
$$

---

## QPE Circuit Structure

QPE uses two registers:

- **ancilla register** (phase estimation)
- **system register** (state preparation)

### Workflow

```

Ancilla:  |0⟩...|0⟩ ──H───●────●──── IQFT ── measure
│    │
System:   |ψ⟩ ──────────U────U²──────────────

```

Steps:

1. prepare ancillas in superposition
2. prepare system state (e.g. Hartree–Fock)
3. apply controlled powers of $U$
4. apply inverse QFT
5. measure ancillas → phase estimate

---

## Input State

QPE requires an approximate eigenstate:

$$
|\psi\rangle = \sum_k c_k |E_k\rangle
$$

Measurement yields eigenvalue $E_k$ with probability:

$$
|c_k|^2
$$

---

### In this repository

- default input: **Hartree–Fock state**
- optionally:
  - VQE-prepared states (via API workflows)

Implication:

> Accuracy depends strongly on overlap with the true eigenstate.

---

## Time Evolution

### Unitary

$$
U = e^{-iHt}
$$

### Implementation

Exact exponentiation is not available, so this repository uses:

> **Trotterized time evolution**

---

## Trotter Decomposition

If:

$$
H = \sum_j H_j
$$

then:

$$
e^{-iHt} \approx \left(\prod_j e^{-iH_j t / r}\right)^r
$$

where:

- $r$ = number of Trotter steps

---

### Error scaling

- Trotter error decreases with increasing $r$
- circuit depth increases linearly with $r$

---

### Practical trade-off

| Parameter         | Effect                          |
|------------------|----------------------------------|
| `trotter_steps`  | ↓ error, ↑ circuit depth         |
| `t`              | affects phase resolution         |

---

## Precision and Resources

### Number of ancillas

Let:

```bash
--ancillas n
```

Then:

- phase precision: ( \sim 1 / 2^n )
- energy precision:

[
\Delta E \sim \frac{2\pi}{t \cdot 2^n}
]

---

### Trade-offs

| Parameter  | Effect                                   |
| ---------- | ---------------------------------------- |
| ancillas ↑ | higher precision, more qubits            |
| t ↑        | finer resolution, risk of phase wrapping |
| trotter ↑  | better accuracy, deeper circuits         |

---

## Phase Wrapping

Because phase is modulo 1:

[
\theta \in [0,1)
]

Without a reference, the decoder selects the principal energy branch:

[
E \in \left[-\frac{\pi}{t}, \frac{\pi}{t}\right]
]

`run_qpe` instead chooses the branch nearest the Hartree–Fock reference energy,
using any integer multiple of `2π/t`. That reference selects the branch; it cannot
remove physical aliasing when multiple eigenvalues share the measured phase.
Bitstrings are decoded in fixed most-significant-bit order, not selected between
two bit orders by proximity to the reference. Evolution time must be finite and
positive.

---

### Implication

- large (t) → higher precision
- but:

  - risk of ambiguity (wrapping)
  - requires careful parameter choice

---

## Noise Support

QPE supports noisy simulation:

```bash
qpe --noisy --p-dep 0.05 --p-amp 0.02
```

---

### Noise effects

- decoherence reduces phase sharpness
- measurement distributions broaden
- peak identification becomes harder

---

### Device

| Mode      | Device          |
| --------- | --------------- |
| Noiseless | `default.qubit` |
| Noisy     | `default.mixed` |

---

## Measurement and Output

Measurement returns:

- bitstring from ancilla register
- interpreted as phase estimate

Converted to:

[
E = -\frac{2\pi \theta}{t}
]

---

## Implementation Details (This Repository)

### Shared Hamiltonian pipeline

QPE uses:

```python
H, n_qubits, hf_state = build_hamiltonian(...)
```

Same as VQE and QITE.

---

### Controlled evolution

- constructed via Trotterized exponentials
- applied as:

  - (U^{2^k}) for each ancilla

---

### CLI interface

Example:

```bash
qpe --molecule H2 --ancillas 4 --t 2.0 --trotter-steps 4
```

---

### Python API

```python
from qpe.core import run_qpe

res = run_qpe(
    hamiltonian=H,
    hf_state=hf_state,
    n_ancilla=4,
)
```

---

## Logical resource estimates

Pass `target_bin` to `run_qpe` to obtain `result["resources"]`. Supply a
binary string in the same order as the keys of `result["probs"]`. Select
the target independently of the observed mode. The target does not affect
phase decoding or the choice of energy branch.

- `target_probability` comes from the analytic distribution when `shots=None`
  and from sample frequency otherwise. `probability_source` records which.
- `repetitions` is the minimum number of independent, identically prepared
  shots needed for at least one hit under that probability. The default
  `confidence` is 0.95. A measured frequency gives a point estimate with
  sampling uncertainty. Zero probability returns JSON `null` for repetitions
  and totals. Zero observed hits can also reflect a small sample.
- `per_shot` counts RX, RY, RZ, Hadamard, PauliX, PhaseShift and CNOT gates.
  The depth schedules each gate as soon as its wires are free. The stages
  include preparation, ancilla Hadamards, each controlled power and the
  inverse QFT. The relative phase of the Hamiltonian identity term counts.
  Global phases, measurements, noise channels, routing and error correction
  are excluded. Counts depend on the PennyLane decomposition version
  recorded in `resource_config`.
- `total_gates` and `total_two_qubit` charge a fresh preparation each time.
  The one-time cost of optimizing parameters is separate. `simulation_s`
  measures the original circuit call and outcome aggregation in seconds.
  `compute_runtime_s` also covers setup, verification and resource counting.
  Neither predicts hardware execution time.

A target request or nonzero `preparation_depolarizing_prob` enables circuit
replay. For HF the circuit flips occupied bits. For a saved VQE or VarQITE
run, QPE reconstructs the ansatz with its saved inputs and final parameters.
It rejects a mismatch with the saved state up to global phase. After each
decomposed preparation gate the optional channel acts independently on
each participating wire. Evolution noise remains a separate setting.
Without either option, saved states use the original ideal state loader.

The [H₂ resource study](https://github.com/SidRichardsQuantum/Variational_Quantum_Eigensolver/blob/main/notebooks/benchmarks/qpe/H2/Resource_Efficiency.ipynb) compares gate budgets at matched target
accuracy. Hitting a bin alone cannot resolve aliasing or establish that a
particular eigenstate was prepared.

## Practical Guidance

### Choosing parameters

- start with:

  - `ancillas = 4–6`
  - `t = 1–2`
  - `trotter_steps = 2–6`

---

### Improving accuracy

- increase ancillas → better precision
- increase trotter_steps → lower Trotter error
- improve input state (e.g. VQE-prepared)

---

### Debugging

If results look incorrect:

- check phase wrapping (t too large)
- check input state overlap
- increase trotter steps
- reduce noise

---

## Comparison with VQE

| Feature        | QPE                       | VQE                      |
| -------------- | ------------------------- | ------------------------ |
| Type           | Phase estimation          | Variational optimization |
| Accuracy       | High (in principle exact) | Ansatz-limited           |
| Resources      | High (ancillas, depth)    | Lower                    |
| Noise          | Sensitive                 | More robust              |
| Input required | Good eigenstate           | None                     |

---

## Limitations

- requires good initial state
- deep circuits due to controlled evolution
- Trotter approximation error
- sensitive to noise
- scaling limited for large systems

---

## Summary

| Feature            | Status       |
| ------------------ | ------------ |
| Phase estimation   | Implemented  |
| Trotter evolution  | Implemented  |
| Noise support      | Yes          |
| Shared Hamiltonian | Yes          |
| Precision control  | Via ancillas |

---

## Key Takeaway

> QPE provides a **direct, non-variational route to eigenvalues**, trading increased circuit depth and resource requirements for high-precision energy estimation.

In this repository, it is implemented using:

- a shared Hamiltonian pipeline
- Trotterized time evolution
- flexible precision and noise controls
