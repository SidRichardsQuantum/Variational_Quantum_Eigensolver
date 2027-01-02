"""Optional CPU Torch interface for noiseless ground-state simulation."""

from typing import Any

import numpy as np

try:
    import torch
except ImportError as exc:
    raise ImportError(
        "Install the optional extra with pip install 'vqe-pennylane[torch]'"
    ) from exc

from common.problem import problem_metadata, resolve_problem

from .auto_ansatz import resolve_auto_ansatz
from .core import _scan_layout
from .engine import build_ansatz, make_device, make_energy_qnode
from .io_utils import _json_safe_mapping

_OPTIMIZERS = {
    "adam": (torch.optim.Adam, 0.15),
    "adamw": (torch.optim.AdamW, 0.01),
    "sgd": (torch.optim.SGD, 0.1),
    "radam": (torch.optim.RAdam, 0.1),
    "nadam": (torch.optim.NAdam, 0.1),
    "lbfgs": (torch.optim.LBFGS, 1.0),
}


def optimizer_config(name, stepsize):
    if name.lower() not in _OPTIMIZERS:
        raise ValueError(
            f"Unknown Torch optimizer {name}. Choose from {list(_OPTIMIZERS)}"
        )
    cls, default = _OPTIMIZERS[name.lower()]
    rate = default if stepsize is None else float(stepsize)
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Torch stepsize must be positive and finite")
    return (
        dict(
            interface="torch",
            version=str(torch.__version__),
            device="cpu",
            dtype="float64",
            diff_method="backprop",
            optimizer=cls.__name__,
        ),
        rate,
    )


def optimizer_loop(energy, initial, name, rate):
    """Keep optimizer state in Torch and pass independent snapshots to optimize."""
    param = torch.nn.Parameter(torch.tensor(np.asarray(initial), dtype=torch.float64))
    cls, _ = _OPTIMIZERS[name.lower()]
    options = {"max_iter": 1} if cls is torch.optim.LBFGS else {}
    optimizer = cls([param], lr=rate, **options)

    def objective(values):
        with torch.no_grad():
            return energy(torch.as_tensor(values, dtype=torch.float64)).item()

    def closure():
        optimizer.zero_grad()
        loss = energy(param)
        loss.backward()
        if not torch.isfinite(loss) or not torch.isfinite(param.grad).all():
            raise FloatingPointError("Non-finite Torch loss or gradient")
        return loss

    def update(current):
        optimizer.step(closure)
        return param.detach().numpy().copy()

    return param.detach().numpy().copy(), objective, update


def torch_energy(*, ansatz_name="UCCSD", ansatz_kwargs=None, seed=0, **inputs):
    """Return a differentiable energy QNode and initial tensor for resolve_problem inputs."""
    problem = resolve_problem(**inputs)
    n = problem.num_qubits
    name, kwargs, _ = resolve_auto_ansatz(
        ansatz_name, problem.hamiltonian, n, ansatz_kwargs=ansatz_kwargs
    )
    context: dict[str, Any] = dict(
        symbols=problem.symbols,
        coordinates=problem.coordinates,
        basis=problem.basis,
        charge=problem.charge,
        multiplicity=problem.multiplicity,
        reference_state=problem.reference_state,
        active_electrons=problem.active_electrons,
        active_orbitals=problem.active_orbitals,
        ansatz_kwargs=kwargs,
    )
    circuit, initial = build_ansatz(
        name, n, seed=seed, mapping=problem.mapping, **context
    )
    energy = make_energy_qnode(
        problem.hamiltonian,
        make_device(n),
        circuit,
        n,
        diff_method="backprop",
        **context,
    )
    energy.vqe_layout = _scan_layout(
        dict(
            problem_metadata(problem),
            ansatz=name,
            ansatz_kwargs=_json_safe_mapping(kwargs),
        )
    )
    return energy, torch.tensor(
        np.asarray(initial), dtype=torch.float64, requires_grad=True
    )
