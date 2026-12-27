"""
qite.engine
===========
Circuit/QNode plumbing for VarQITE (McLachlan) workflows.

Public surface
--------------
- make_device(...)
- build_ansatz(...)
- make_energy_qnode(...)
- make_state_qnode(...)
- qite_step(...)
- qrte_step(...)

Notes
-----
- VarQITE updates require a pure statevector |ψ(θ)⟩ (default.qubit).
- Noise support here is only for post-evaluation (default.mixed) QNodes.
- State derivatives are computed via central finite differences for simplicity.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional, Tuple

import pennylane as qml
from numpy.linalg import LinAlgError
from pennylane import numpy as np

from common.noise import apply_builtin_noise
from common.spin import reference_multiplicity
from qite.diagnostics import step_diagnostics


def validate_solver(solver: str) -> str:
    """Normalize a solver name before numerical fallback or cache lookup."""
    name = str(solver).strip().lower()
    if name not in {"solve", "lstsq", "pinv"}:
        raise ValueError("solver must be one of: 'solve', 'lstsq', 'pinv'.")
    return name


def _solve_update(A, b, *, solver: str, pinv_rcond: float, cache: dict | None):
    candidates = list(dict.fromkeys([solver, "lstsq", "pinv"]))
    for i, candidate in enumerate(candidates):
        try:
            if candidate == "solve":
                v = np.linalg.solve(A, b)
            elif candidate == "lstsq":
                v, *_ = np.linalg.lstsq(A, b, rcond=None)
            else:
                v = np.linalg.pinv(A, rcond=float(pinv_rcond)) @ b
        except LinAlgError:
            if i == len(candidates) - 1:
                raise
            continue
        if cache is not None:
            cache.setdefault("solver_history", []).append(candidate)
        return v


# =============================================================================
# DEVICE
# =============================================================================
def make_device(
    num_wires: int,
    *,
    noisy: bool = False,
    shots: Optional[int] = None,
):
    """
    Create a PennyLane device.

    noiseless -> default.qubit (statevector)
    noisy     -> default.mixed (density matrix)

    shots=None keeps analytic mode.
    """
    dev_name = "default.mixed" if bool(noisy) else "default.qubit"
    return qml.device(dev_name, wires=int(num_wires), shots=shots)


# =============================================================================
# NOISE LAYER (post-evaluation only)
# =============================================================================
def _apply_noise_layer(
    *,
    num_wires: int,
    depolarizing_prob: float = 0.0,
    amplitude_damping_prob: float = 0.0,
    phase_damping_prob: float = 0.0,
    bit_flip_prob: float = 0.0,
    phase_flip_prob: float = 0.0,
    noise_model: Optional[Callable[..., Any]] = None,
) -> None:
    """
    Apply noise after an ansatz.

    Priority:
      1) noise_model(...) if provided
      2) built-in single-qubit channels

    This is intended for post-evaluation QNodes (default.mixed), not VarQITE updates.
    """
    p_dep = float(depolarizing_prob)
    p_amp = float(amplitude_damping_prob)
    p_phase = float(phase_damping_prob)
    p_bit = float(bit_flip_prob)
    p_phase_flip = float(phase_flip_prob)

    if (
        (p_dep <= 0.0)
        and (p_amp <= 0.0)
        and (p_phase <= 0.0)
        and (p_bit <= 0.0)
        and (p_phase_flip <= 0.0)
        and (noise_model is None)
    ):
        return

    if noise_model is not None:
        noise_model(list(range(int(num_wires))))
        return

    apply_builtin_noise(
        range(int(num_wires)),
        depolarizing_prob=p_dep,
        amplitude_damping_prob=p_amp,
        phase_damping_prob=p_phase,
        bit_flip_prob=p_bit,
        phase_flip_prob=p_phase_flip,
    )


# =============================================================================
# ANSATZ BUILDING
# =============================================================================
def _fallback_hardware_efficient_ansatz(
    params: np.ndarray,
    *,
    num_wires: int,
    layers: int,
) -> None:
    """
    Minimal hardware-efficient ansatz:
      - per-layer: RY then RZ on each wire
      - entangling: CNOT chain
    params shape: (layers, num_wires, 2)
    """
    for layer in range(int(layers)):
        for w in range(int(num_wires)):
            qml.RY(params[layer, w, 0], wires=w)
            qml.RZ(params[layer, w, 1], wires=w)

        for w in range(int(num_wires) - 1):
            qml.CNOT(wires=[w, w + 1])


def build_ansatz(
    ansatz_name: str,
    num_wires: int,
    *,
    seed: int = 0,
    symbols=None,
    coordinates=None,
    charge: int = 0,
    multiplicity: int | None = None,
    basis: Optional[str] = None,
    active_electrons: int | None = None,
    active_orbitals: int | None = None,
    requires_grad: bool = True,
    hf_state: Optional[np.ndarray] = None,
    ansatz_kwargs: Optional[dict[str, Any]] = None,
    mapping: str = "jordan_wigner",
) -> Tuple[Callable[[np.ndarray], None], np.ndarray]:
    """
    Build an ansatz callable and an initial parameter array.

    If vqe.ansatz.build_ansatz is available, we delegate to it (to keep ansatz
    definitions centralized). Otherwise we fall back to a small HEA.

    The returned ansatz_fn(params) is responsible for preparing |ψ(θ)⟩, including
    optional HF initialization via qml.BasisState(hf_state, ...).
    """
    name = str(ansatz_name).strip()
    n = int(num_wires)
    np.random.seed(int(seed))

    hf = None if hf_state is None else np.array(hf_state, dtype=int)
    if multiplicity is None:
        multiplicity = 1 if hf is None else reference_multiplicity(hf, mapping)
    extra_ansatz_kwargs = dict(ansatz_kwargs or {})

    # Preferred: reuse the VQE ansatz plumbing so chemistry ansatzes
    # share the same charge-aware parameterization and circuit kwargs.
    try:
        import vqe.engine as _vqe_engine_mod  # type: ignore

        inner_builder = getattr(_vqe_engine_mod, "build_ansatz", None)
        inner_call = getattr(_vqe_engine_mod, "_call_ansatz", None)
        if callable(inner_builder) and callable(inner_call):
            builder_kwargs = {
                "seed": int(seed),
                "symbols": symbols,
                "coordinates": coordinates,
                "charge": int(charge),
                "basis": basis if basis is not None else "sto-3g",
                "requires_grad": bool(requires_grad),
            }
            builder_supported = set(inspect.signature(inner_builder).parameters)
            if "multiplicity" in builder_supported:
                builder_kwargs["multiplicity"] = int(multiplicity)
            if "mapping" in builder_supported:
                builder_kwargs["mapping"] = mapping
            elif mapping != "jordan_wigner":
                raise ValueError(
                    "The ansatz builder does not support the requested mapping."
                )
            if "active_electrons" in builder_supported:
                builder_kwargs["active_electrons"] = active_electrons
            if "active_orbitals" in builder_supported:
                builder_kwargs["active_orbitals"] = active_orbitals
            if "ansatz_kwargs" in builder_supported:
                builder_kwargs["ansatz_kwargs"] = extra_ansatz_kwargs

            inner_fn, init = inner_builder(name, n, **builder_kwargs)
            init_params = np.array(init, requires_grad=bool(requires_grad))
            chemistry_style = False
            try:
                supported = getattr(_vqe_engine_mod, "_supported_ansatz_kwargs")(
                    inner_fn
                )
                chemistry_style = (
                    "prepare_reference" in supported or "reference_state" in supported
                )
            except Exception:
                chemistry_style = False

            def delegated_ansatz_fn(params: np.ndarray) -> None:
                if hf is not None and not chemistry_style:
                    qml.BasisState(hf, wires=list(range(n)))
                inner_call(
                    inner_fn,
                    params,
                    wires=range(n),
                    symbols=symbols,
                    coordinates=coordinates,
                    charge=int(charge),
                    multiplicity=int(multiplicity),
                    active_electrons=active_electrons,
                    active_orbitals=active_orbitals,
                    reference_state=(hf if chemistry_style else None),
                    prepare_reference=(True if chemistry_style else None),
                    basis=basis,
                    ansatz_kwargs=extra_ansatz_kwargs,
                )

            return delegated_ansatz_fn, init_params
    except ValueError:
        raise
    except Exception:
        # Fall back below.
        pass

    # Fallback HEA
    unsupported = sorted(key for key in extra_ansatz_kwargs if key != "layers")
    if unsupported:
        joined = ", ".join(unsupported)
        raise ValueError(f"Fallback ansatz does not support ansatz_kwargs: {joined}.")
    layers = int(extra_ansatz_kwargs.get("layers", 2))
    if layers < 1:
        raise ValueError("ansatz_kwargs['layers'] must be >= 1.")
    init = 0.01 * np.random.randn(int(layers), n, 2)
    init_params = np.array(init, requires_grad=bool(requires_grad))

    def fallback_ansatz_fn(params: np.ndarray) -> None:
        if hf is not None:
            qml.BasisState(hf, wires=list(range(n)))
        _fallback_hardware_efficient_ansatz(params, num_wires=n, layers=int(layers))

    return fallback_ansatz_fn, init_params


# =============================================================================
# QNODES
# =============================================================================
def make_energy_qnode(
    H,
    dev,
    ansatz_fn,
    num_wires,
    *,
    noisy=False,
    depolarizing_prob=0.0,
    amplitude_damping_prob=0.0,
    phase_damping_prob=0.0,
    bit_flip_prob=0.0,
    phase_flip_prob=0.0,
    noise_model=None,
    **_ignored,
):
    """
    Energy QNode:
      - noiseless:  ⟨ψ(θ)|H|ψ(θ)⟩
      - noisy:      Tr[ρ(θ) H]  (noise applied after ansatz)
    """
    n = int(num_wires)

    @qml.qnode(dev)
    def energy_qnode(params: np.ndarray):
        ansatz_fn(params)
        if bool(noisy):
            _apply_noise_layer(
                num_wires=n,
                depolarizing_prob=float(depolarizing_prob),
                amplitude_damping_prob=float(amplitude_damping_prob),
                phase_damping_prob=float(phase_damping_prob),
                bit_flip_prob=float(bit_flip_prob),
                phase_flip_prob=float(phase_flip_prob),
                noise_model=noise_model,
            )
        return qml.expval(H)

    return energy_qnode


def make_state_qnode(
    dev,
    ansatz_fn,
    num_wires,
    *,
    noisy=False,
    depolarizing_prob=0.0,
    amplitude_damping_prob=0.0,
    phase_damping_prob=0.0,
    bit_flip_prob=0.0,
    phase_flip_prob=0.0,
    noise_model=None,
    **_ignored,
):
    """
    State QNode:
      - noiseless: returns qml.state() (statevector)
      - noisy: returns qml.density_matrix(...)
    """
    n = int(num_wires)

    if bool(noisy):

        @qml.qnode(dev)
        def noisy_state_qnode(params: np.ndarray):
            ansatz_fn(params)
            _apply_noise_layer(
                num_wires=n,
                depolarizing_prob=float(depolarizing_prob),
                amplitude_damping_prob=float(amplitude_damping_prob),
                phase_damping_prob=float(phase_damping_prob),
                bit_flip_prob=float(bit_flip_prob),
                phase_flip_prob=float(phase_flip_prob),
                noise_model=noise_model,
            )
            return qml.density_matrix(wires=list(range(n)))

        return noisy_state_qnode

    @qml.qnode(dev)
    def noiseless_state_qnode(params: np.ndarray):
        ansatz_fn(params)
        return qml.state()

    return noiseless_state_qnode


# =============================================================================
# VARQITE (McLachlan) STEP
# =============================================================================
def _flatten_params(params: np.ndarray) -> Tuple[np.ndarray, Tuple[int, ...]]:
    arr = np.array(params)
    shape = tuple(arr.shape)
    flat = np.reshape(arr, (-1,))
    return flat, shape


def _unflatten_params(
    flat: np.ndarray,
    shape: Tuple[int, ...],
    *,
    requires_grad: bool,
) -> np.ndarray:
    out = np.reshape(np.array(flat), shape)
    return np.array(out, requires_grad=bool(requires_grad))


def _ensure_statevector(state) -> np.ndarray:
    s = np.array(state)
    if s.ndim != 1:
        raise ValueError(
            "VarQITE requires a pure statevector |ψ(θ)⟩ (default.qubit). "
            "Got a non-1D object (likely a density matrix)."
        )
    nrm = np.linalg.norm(s)
    if float(nrm) == 0.0:
        raise ValueError("Statevector has zero norm.")
    return s / nrm


def _project_tangent(psi: np.ndarray, dpsi: np.ndarray) -> np.ndarray:
    overlap = np.vdot(psi, dpsi)  # <psi|dpsi>
    return dpsi - overlap * psi


def _hamiltonian_action(
    H: qml.Hamiltonian,
    psi: np.ndarray,
    *,
    num_wires: int,
    cache: Optional[dict] = None,
) -> np.ndarray:
    """
    Compute H|ψ⟩ by materializing the Hamiltonian matrix once (cached) and multiplying.
    """
    cache = {} if cache is None else cache
    key = "H_matrix"

    Hmat = cache.get(key)
    if Hmat is None:
        Hmat = qml.matrix(H, wire_order=list(range(int(num_wires))))
        Hmat = np.asarray(Hmat, dtype=complex)
        cache[key] = Hmat

    return np.asarray(Hmat @ np.asarray(psi), dtype=complex)


def _finite_difference_state_derivatives(
    state_qnode: Callable[[np.ndarray], Any],
    params: np.ndarray,
    *,
    eps: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Central finite differences for |∂_i ψ(θ)⟩.

    Returns
    -------
    psi0 : (D,) complex
    dpsi : (P, D) complex
    """
    flat, shape = _flatten_params(params)
    P = int(flat.shape[0])

    psi0 = _ensure_statevector(state_qnode(params))

    if P == 0:
        return np.array(psi0), np.zeros((0, psi0.size), dtype=complex)

    dpsis = []
    eps_f = float(eps)

    for i in range(P):
        fp = np.array(flat, dtype=float)
        fm = np.array(flat, dtype=float)
        fp[i] = fp[i] + eps_f
        fm[i] = fm[i] - eps_f

        params_p = _unflatten_params(fp, shape, requires_grad=False)
        params_m = _unflatten_params(fm, shape, requires_grad=False)

        psi_p = _ensure_statevector(state_qnode(params_p))
        psi_m = _ensure_statevector(state_qnode(params_m))

        dpsi = (psi_p - psi_m) / (2.0 * eps_f)
        dpsis.append(np.array(dpsi, dtype=complex))

    dpsi_mat = np.stack(dpsis, axis=0)
    return np.array(psi0, dtype=complex), np.array(dpsi_mat, dtype=complex)


def qite_step(
    *,
    params: np.ndarray,
    energy_qnode: Callable[[np.ndarray], Any],
    state_qnode: Callable[[np.ndarray], Any],
    dtau: float,
    num_wires: int,
    hamiltonian: qml.Hamiltonian,
    fd_eps: float = 1e-3,
    reg: float = 1e-6,
    solver: str = "solve",
    pinv_rcond: float = 1e-10,
    cache: Optional[dict] = None,
) -> np.ndarray:
    """
    One McLachlan VarQITE update step:

        A(θ) v = -C(θ)
        θ <- θ + dtau * v

    where A_ij = Re(<∂i ψ|∂j ψ>) and C_i = Re(<∂i ψ|(H-E)|ψ>),
    with tangent-space projection applied to the derivatives.
    """
    solver = validate_solver(solver)
    if hamiltonian is None:
        raise ValueError("qite_step requires `hamiltonian`.")

    psi, dpsi = _finite_difference_state_derivatives(
        state_qnode, params, eps=float(fd_eps)
    )
    P = int(dpsi.shape[0])
    history = cache.get("diagnostics") if cache is not None else None
    if P == 0:
        if history is not None:
            history.append(
                step_diagnostics(np.empty((0, 0)), [], [], dtau, reg, "none")
            )
        if cache is not None:
            cache.setdefault("solver_history", []).append("none")
        return np.array(params, requires_grad=True)

    # Tangent-space projection
    dpsi_t = np.stack([_project_tangent(psi, dpsi[i]) for i in range(P)], axis=0)

    E = float(energy_qnode(params))
    Hpsi = _hamiltonian_action(hamiltonian, psi, num_wires=int(num_wires), cache=cache)

    A = np.zeros((P, P), dtype=float)
    C = np.zeros((P,), dtype=float)

    for i in range(P):
        dpi = dpsi_t[i]
        # C_i = Re(<∂iψ|H|ψ> - E <∂iψ|ψ>)
        C[i] = float(np.real(np.vdot(dpi, Hpsi) - E * np.vdot(dpi, psi)))

        for j in range(i, P):
            val = float(np.real(np.vdot(dpi, dpsi_t[j])))
            A[i, j] = val
            A[j, i] = val

    metric = A
    # Tikhonov regularization
    A = A + float(reg) * np.eye(P, dtype=float)
    b = -C

    v = _solve_update(A, b, solver=solver, pinv_rcond=pinv_rcond, cache=cache)

    if history is not None and cache is not None:
        history.append(
            step_diagnostics(metric, b, v, dtau, reg, cache["solver_history"][-1])
        )

    flat, shape = _flatten_params(params)
    new_flat = np.array(flat, dtype=float) + float(dtau) * np.array(v, dtype=float)
    return _unflatten_params(new_flat, shape, requires_grad=True)


def qrte_step(
    *,
    params: np.ndarray,
    energy_qnode: Callable[[np.ndarray], Any],
    state_qnode: Callable[[np.ndarray], Any],
    dt: float,
    num_wires: int,
    hamiltonian: qml.Hamiltonian,
    fd_eps: float = 1e-3,
    reg: float = 1e-6,
    solver: str = "solve",
    pinv_rcond: float = 1e-10,
    cache: Optional[dict] = None,
) -> np.ndarray:
    """
    One McLachlan VarQRTE update step:

        A(θ) v = C(θ)
        θ <- θ + dt * v

    where A_ij = Re(<∂i ψ|∂j ψ>) and
          C_i  = Im(<∂i ψ|(H-E)|ψ>),
    with tangent-space projection applied to the derivatives.
    """
    solver = validate_solver(solver)
    if hamiltonian is None:
        raise ValueError("qrte_step requires `hamiltonian`.")

    psi, dpsi = _finite_difference_state_derivatives(
        state_qnode, params, eps=float(fd_eps)
    )
    P = int(dpsi.shape[0])
    if P == 0:
        if cache is not None:
            cache.setdefault("solver_history", []).append("none")
        return np.array(params, requires_grad=True)

    dpsi_t = np.stack([_project_tangent(psi, dpsi[i]) for i in range(P)], axis=0)

    E = float(energy_qnode(params))
    Hpsi = _hamiltonian_action(hamiltonian, psi, num_wires=int(num_wires), cache=cache)

    A = np.zeros((P, P), dtype=float)
    C = np.zeros((P,), dtype=float)

    for i in range(P):
        dpi = dpsi_t[i]
        C[i] = float(np.imag(np.vdot(dpi, Hpsi) - E * np.vdot(dpi, psi)))

        for j in range(i, P):
            val = float(np.real(np.vdot(dpi, dpsi_t[j])))
            A[i, j] = val
            A[j, i] = val

    A = A + float(reg) * np.eye(P, dtype=float)
    b = C

    v = _solve_update(A, b, solver=solver, pinv_rcond=pinv_rcond, cache=cache)

    flat, shape = _flatten_params(params)
    new_flat = np.array(flat, dtype=float) + float(dt) * np.array(v, dtype=float)
    return _unflatten_params(new_flat, shape, requires_grad=True)
