"""
vqe.engine
----------
Core plumbing layer for VQE / SSVQE / VQD routines.

Responsibilities
----------------
- Device creation and noise insertion
- Ansatz construction and parameter initialisation
- Optimizer creation
- QNode builders for:
    * energy expectation values
    * final states (statevector or density matrix)
    * overlap/fidelity-style quantities

Noise design (updated)
----------------------
This module supports two noise interfaces:

1) Legacy convenience parameters (backwards compatible):
      noisy=True/False
      depolarizing_prob=...
      amplitude_damping_prob=...

2) General / extensible noise model:
      noise_model: Optional[Callable[[list[int]], None]]

   where `noise_model(wires)` applies PennyLane channels to those wires.

If `noise_model` is provided, it is applied in addition to (or instead of)
legacy dep/amp settings. This enables "any noise type" without modifying
algorithms like VQD.
"""

from __future__ import annotations

import inspect
from functools import wraps
from typing import Callable, Iterable, Optional

import pennylane as qml
from pennylane import numpy as np

from common.encoding import apply_encoding, occupation_bits
from common.noise import apply_builtin_noise

from .ansatz import get_ansatz, init_params
from .optimizer import get_optimizer


# ======================================================================
# DEVICE & NOISE HANDLING
# ======================================================================
def make_device(num_wires: int, noisy: bool = False):
    """
    Construct a PennyLane device.

    Parameters
    ----------
    num_wires
        Number of qubits.
    noisy
        If True, use a mixed-state simulator (`default.mixed`);
        otherwise use a statevector simulator (`default.qubit`).
    """
    dev_name = "default.mixed" if noisy else "default.qubit"
    return qml.device(dev_name, wires=num_wires)


def _apply_legacy_noise_channels(
    depolarizing_prob: float,
    amplitude_damping_prob: float,
    phase_damping_prob: float,
    bit_flip_prob: float,
    phase_flip_prob: float,
    wires: list[int],
):
    """
    Apply the legacy built-in noise channels, if probabilities are > 0.
    """
    apply_builtin_noise(
        wires,
        depolarizing_prob=float(depolarizing_prob),
        amplitude_damping_prob=float(amplitude_damping_prob),
        phase_damping_prob=float(phase_damping_prob),
        bit_flip_prob=float(bit_flip_prob),
        phase_flip_prob=float(phase_flip_prob),
    )


def apply_optional_noise(
    noisy: bool,
    depolarizing_prob: float,
    amplitude_damping_prob: float,
    phase_damping_prob: float,
    bit_flip_prob: float,
    phase_flip_prob: float,
    num_wires: int,
    *,
    noise_model: Optional[Callable[[list[int]], None]] = None,
):
    """
    Apply optional noise channels after the ansatz.

    Intended to be called from inside a QNode *after* the variational circuit.

    Parameters
    ----------
    noisy
        Whether noise is enabled.
    depolarizing_prob
        Legacy depolarizing probability (applied if > 0).
    amplitude_damping_prob
        Legacy amplitude damping probability (applied if > 0).
    num_wires
        Number of qubits.
    noise_model
        Optional callable noise model: noise_model(wires) -> None.
        If provided, it will be applied when `noisy=True`.

    Notes
    -----
    - If `noisy=False`, this function is a no-op, even if noise_model is provided.
    - If `noisy=True`, this applies both:
        (a) legacy dep/amp (if nonzero), and
        (b) noise_model (if provided).
      This keeps backwards compatibility while enabling extensibility.
    """
    if not noisy:
        return

    wires = list(range(int(num_wires)))

    # Built-in per-wire channels
    _apply_legacy_noise_channels(
        depolarizing_prob,
        amplitude_damping_prob,
        phase_damping_prob,
        bit_flip_prob,
        phase_flip_prob,
        wires,
    )
    # Extensible user-provided noise model
    if noise_model is not None:
        noise_model(wires)


# ======================================================================
# ANSATZ CONSTRUCTION
# ======================================================================

_ANSATZ_KWARG_CACHE: dict[Callable, set[str]] = {}


def _supported_ansatz_kwargs(ansatz_fn: Callable) -> set[str]:
    """Return the set of supported keyword argument names for an ansatz."""
    if ansatz_fn in _ANSATZ_KWARG_CACHE:
        return _ANSATZ_KWARG_CACHE[ansatz_fn]

    sig = inspect.signature(ansatz_fn).parameters
    supported = {
        name
        for name, p in sig.items()
        if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    }
    _ANSATZ_KWARG_CACHE[ansatz_fn] = supported
    return supported


def _call_ansatz(
    ansatz_fn: Callable,
    params,
    wires: Iterable[int],
    symbols=None,
    coordinates=None,
    charge: int = 0,
    multiplicity: int = 1,
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    reference_state=None,
    prepare_reference: Optional[bool] = None,
    basis: Optional[str] = None,
    ansatz_kwargs: Optional[dict] = None,
):
    """
    Call an ansatz function, forwarding only the keyword arguments it supports.

    This unifies toy ansatzes (expecting (params, wires)) and chemistry
    ansatzes (which additionally accept symbols / coordinates / basis).

    Extra kwargs supported by chemistry ansatzes:
      - symbols, coordinates, basis
      - reference_state, prepare_reference
    """
    wires = list(wires)
    supported = _supported_ansatz_kwargs(ansatz_fn)

    if reference_state is not None and "reference_state" not in supported:
        ref = np.array(reference_state, dtype=int)
        if len(ref) != len(wires):
            raise ValueError(
                f"reference_state length ({len(ref)}) does not match number of wires "
                f"({len(wires)})."
            )
        qml.BasisState(qml.math.toarray(ref), wires=wires)

    kwargs = {}
    if "symbols" in supported:
        kwargs["symbols"] = symbols
    if "coordinates" in supported:
        kwargs["coordinates"] = coordinates
    if "charge" in supported:
        kwargs["charge"] = int(charge)
    if "multiplicity" in supported:
        kwargs["multiplicity"] = int(multiplicity)
    if "active_electrons" in supported:
        kwargs["active_electrons"] = active_electrons
    if "active_orbitals" in supported:
        kwargs["active_orbitals"] = active_orbitals
    if "basis" in supported and basis is not None:
        kwargs["basis"] = basis
    if "reference_state" in supported:
        kwargs["reference_state"] = reference_state
    if "prepare_reference" in supported and prepare_reference is not None:
        kwargs["prepare_reference"] = prepare_reference

    extra_kwargs = dict(ansatz_kwargs or {})
    reserved = {"params", "wires"}
    unsupported = sorted(
        key for key in extra_kwargs if key not in supported or key in reserved
    )
    if unsupported:
        joined = ", ".join(unsupported)
        raise ValueError(
            f"Ansatz '{getattr(ansatz_fn, '__name__', ansatz_fn)}' does not support "
            f"ansatz_kwargs: {joined}."
        )
    kwargs.update(extra_kwargs)

    return ansatz_fn(params, wires=wires, **kwargs)


def build_ansatz(
    ansatz_name: str,
    num_wires: int,
    *,
    seed: int = 0,
    symbols=None,
    coordinates=None,
    charge: int = 0,
    multiplicity: int = 1,
    reference_state=None,
    basis: str = "sto-3g",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    requires_grad: bool = True,
    scale: float = 0.01,
    ansatz_kwargs: Optional[dict] = None,
    mapping: str = "jordan_wigner",
):
    """
    Construct an ansatz function and matching initial parameter vector.

    Returns
    -------
    (ansatz_fn, params)
        ansatz_fn: Callable(params, wires=...) -> circuit
        params:    numpy array of initial parameters
    """
    ansatz_fn = get_ansatz(ansatz_name)
    params = init_params(
        ansatz_name=ansatz_name,
        num_wires=num_wires,
        scale=scale,
        requires_grad=requires_grad,
        symbols=symbols,
        coordinates=coordinates,
        charge=int(charge),
        multiplicity=int(multiplicity),
        basis=basis,
        active_electrons=active_electrons,
        active_orbitals=active_orbitals,
        ansatz_kwargs=ansatz_kwargs,
        seed=seed,
    )
    if mapping != "jordan_wigner" and "prepare_reference" in _supported_ansatz_kwargs(
        ansatz_fn
    ):
        occupation_ansatz = ansatz_fn

        @wraps(occupation_ansatz)
        def encoded_ansatz(params, wires, **kwargs):
            ref = kwargs.get("reference_state")
            if ref is not None:
                kwargs["reference_state"] = occupation_bits(ref, mapping)
            occupation_ansatz(params, wires=wires, **kwargs)
            apply_encoding(wires, mapping)

        ansatz_fn = encoded_ansatz
    return ansatz_fn, params


# ======================================================================
# OPTIMIZER BUILDER
# ======================================================================
def build_optimizer(optimizer_name: str, stepsize: float):
    """
    Return a PennyLane optimizer instance by name.
    """
    return get_optimizer(optimizer_name, stepsize=stepsize)


# ======================================================================
# QNODE CONSTRUCTION
# ======================================================================
def _choose_diff_method(noisy: bool, diff_method: Optional[str]) -> str:
    """
    Decide which differentiation method to use for a QNode.

    Default:
        - parameter-shift  when noiseless
        - finite-diff      when noisy
    """
    if diff_method is not None:
        return diff_method
    return "finite-diff" if noisy else "parameter-shift"


def make_energy_qnode(
    H,
    dev,
    ansatz_fn: Callable,
    num_wires: int,
    *,
    noisy: bool = False,
    depolarizing_prob: float = 0.0,
    amplitude_damping_prob: float = 0.0,
    phase_damping_prob: float = 0.0,
    bit_flip_prob: float = 0.0,
    phase_flip_prob: float = 0.0,
    noise_model: Optional[Callable[[list[int]], None]] = None,
    symbols=None,
    coordinates=None,
    charge: int = 0,
    multiplicity: int = 1,
    reference_state=None,
    basis: str = "sto-3g",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    ansatz_kwargs: Optional[dict] = None,
    diff_method: Optional[str] = None,
):
    """
    Build a QNode that returns the energy expectation value ⟨H⟩.

    Returns
    -------
    energy(params) -> float
    """
    diff_method = _choose_diff_method(noisy, diff_method)
    split_terms = noisy and isinstance(H, (qml.Hamiltonian, qml.ops.Sum))
    if split_terms:
        coefficients, observables = H.terms()
        coefficients = np.stack(coefficients)
        observables = [
            qml.Identity(0) if isinstance(op, qml.Identity) and not op.wires else op
            for op in observables
        ]

    @qml.qnode(dev, diff_method=diff_method)
    def energy(params):
        _call_ansatz(
            ansatz_fn,
            params,
            wires=range(num_wires),
            symbols=symbols,
            coordinates=coordinates,
            charge=int(charge),
            multiplicity=int(multiplicity),
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            reference_state=reference_state,
            basis=basis,
            ansatz_kwargs=ansatz_kwargs,
        )
        apply_optional_noise(
            noisy,
            depolarizing_prob,
            amplitude_damping_prob,
            phase_damping_prob,
            bit_flip_prob,
            phase_flip_prob,
            num_wires,
            noise_model=noise_model,
        )
        if split_terms:
            return tuple(qml.expval(observable) for observable in observables)
        return qml.expval(H)

    if split_terms:
        # PennyLane 0.42's mixed-state Hamiltonian measurement calls
        # np.sum(generator). Measure terms on one tape and combine them with
        # an Autograd-compatible dot product instead.
        @wraps(energy)
        def noisy_energy(params):
            return np.dot(coefficients, np.stack(energy(params)))

        return noisy_energy
    return energy


def make_state_qnode(
    dev,
    ansatz_fn: Callable,
    num_wires: int,
    *,
    noisy: bool = False,
    depolarizing_prob: float = 0.0,
    amplitude_damping_prob: float = 0.0,
    phase_damping_prob: float = 0.0,
    bit_flip_prob: float = 0.0,
    phase_flip_prob: float = 0.0,
    noise_model: Optional[Callable[[list[int]], None]] = None,
    symbols=None,
    coordinates=None,
    charge: int = 0,
    multiplicity: int = 1,
    reference_state=None,
    basis: str = "sto-3g",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    ansatz_kwargs: Optional[dict] = None,
    diff_method: Optional[str] = None,
):
    """
    Build a QNode that returns the final state for given parameters.

    For noiseless devices (default.qubit) this returns a statevector.
    For mixed-state devices (default.mixed) this returns a density matrix.

    Returns
    -------
    state(params) -> np.ndarray
    """
    diff_method = _choose_diff_method(noisy, diff_method)

    @qml.qnode(dev, diff_method=diff_method)
    def state(params):
        _call_ansatz(
            ansatz_fn,
            params,
            wires=range(num_wires),
            symbols=symbols,
            coordinates=coordinates,
            charge=int(charge),
            multiplicity=int(multiplicity),
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            reference_state=reference_state,
            basis=basis,
            ansatz_kwargs=ansatz_kwargs,
        )
        apply_optional_noise(
            noisy,
            depolarizing_prob,
            amplitude_damping_prob,
            phase_damping_prob,
            bit_flip_prob,
            phase_flip_prob,
            num_wires,
            noise_model=noise_model,
        )
        return qml.state()

    return state


def make_overlap00_fn(
    dev,
    ansatz_fn: Callable,
    num_wires: int,
    *,
    noisy: bool = False,
    depolarizing_prob: float = 0.0,
    amplitude_damping_prob: float = 0.0,
    phase_damping_prob: float = 0.0,
    bit_flip_prob: float = 0.0,
    phase_flip_prob: float = 0.0,
    noise_model: Optional[Callable[[list[int]], None]] = None,
    symbols=None,
    coordinates=None,
    charge: int = 0,
    reference_state=None,
    basis: str = "sto-3g",
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    ansatz_kwargs: Optional[dict] = None,
    diff_method: Optional[str] = None,
):
    """
    Construct a function overlap00(p_i, p_j) ≈ |⟨ψ_i|ψ_j⟩|².

    Uses the "adjoint trick":
        1) Prepare |ψ_i⟩ with ansatz(params=p_i)
        2) Apply adjoint(ansatz)(params=p_j)
        3) Measure probabilities; |⟨ψ_i|ψ_j⟩|² = Prob(|00...0⟩)

    Returns
    -------
    overlap00(p_i, p_j) -> float
    """
    diff_method = _choose_diff_method(noisy, diff_method)

    def _apply(params):
        _call_ansatz(
            ansatz_fn,
            params,
            wires=range(num_wires),
            symbols=symbols,
            coordinates=coordinates,
            charge=int(charge),
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            reference_state=reference_state,
            basis=basis,
            ansatz_kwargs=ansatz_kwargs,
        )
        apply_optional_noise(
            noisy,
            depolarizing_prob,
            amplitude_damping_prob,
            phase_damping_prob,
            bit_flip_prob,
            phase_flip_prob,
            num_wires,
            noise_model=noise_model,
        )

    @qml.qnode(dev, diff_method=diff_method)
    def _overlap(p_i, p_j):
        _apply(p_i)
        qml.adjoint(_apply)(p_j)
        return qml.probs(wires=range(num_wires))

    def overlap00(p_i, p_j):
        probs = _overlap(p_i, p_j)
        return probs[0]

    return overlap00
