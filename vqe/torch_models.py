"""Geometry-dependent VQE parameters, energy surfaces and trainability studies."""

import hashlib
import math

from .core import _scan_layout
from .torch_backend import torch


def _features(values):
    x = torch.as_tensor(values, dtype=torch.float64)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError("Expected finite geometry features (samples, features)")
    return x


class GeometryModel(torch.nn.Module):
    """A normalized MLP with one output tensor per geometry."""

    def __init__(self, x, shape, seed, targets=None):
        super().__init__()
        self.shape = tuple(shape)
        self.layout = None
        self.losses: list[float] = []
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", x.std(0, unbiased=False).clamp_min(1e-12))
        y = targets if targets is not None else torch.zeros((1, *shape), dtype=x.dtype)
        self.register_buffer("offset", y.mean(0))
        spread = y.std(0, unbiased=False)
        self.register_buffer("spread", torch.where(spread > 1e-12, spread, 1.0))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.network = torch.nn.Sequential(
                torch.nn.Linear(x.shape[1], 32),
                torch.nn.Tanh(),
                torch.nn.Linear(32, math.prod(shape)),
            ).double()

    def forward(self, features):
        x = _features(features)
        if x.shape[1] != self.center.numel():
            raise ValueError("Geometry feature count changed")
        out = self.network((x - self.center) / self.scale)
        return self.offset + self.spread * out.reshape(len(x), *self.shape)

    def initialization(self, geometry):
        """Return keyword arguments for run_vqe with a weight fingerprint."""
        if not self.shape:
            raise ValueError("Energy surfaces cannot initialize circuit parameters")
        x = torch.as_tensor(geometry, dtype=torch.float64).reshape(1, -1)
        fingerprint = hashlib.sha256()
        for value in self.state_dict().values():
            fingerprint.update(value.numpy().tobytes())
        source = dict(
            kind="torch_initializer",
            model_sha256=fingerprint.hexdigest(),
            features=x[0].tolist(),
            torch_version=str(torch.__version__),
        )
        if self.layout is not None:
            source["layout"] = self.layout
        return dict(
            initial_params=self(x)[0].detach().tolist(), initialization_source=source
        )


def _fit(model, x, objective, epochs, lr):
    if epochs < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("Use positive epochs and learning rate")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = objective(model(x))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        model.losses.append(loss.item())
    return model.eval()


def fit_geometry(features, runs, *, target="params", epochs=300, lr=0.02, seed=0):
    """Fit a parameter initializer or potential energy surface from run_vqe results."""
    x = _features(features).detach()
    if target not in ("params", "energy"):
        raise ValueError("target must be params or energy")
    if len(x) != len(runs) or len(x) < 2:
        raise ValueError("Supply at least two geometries with one run each")
    layout = _scan_layout(runs[0]["config"])
    shape = tuple(runs[0]["final_params_shape"]) if target == "params" else ()
    for run in runs:
        if run["termination"]["reason"] == "numerical_failure":
            raise ValueError("Cannot train on failed runs")
        if _scan_layout(run["config"]) != layout or (
            shape and tuple(run["final_params_shape"]) != shape
        ):
            raise ValueError("Training runs require a consistent ansatz and register")
    key = "final_params" if shape else "energy"
    y = torch.tensor([run[key] for run in runs], dtype=x.dtype).reshape(len(x), *shape)
    if not y.numel() or not torch.isfinite(y).all():
        raise ValueError("Training targets must be finite and nonempty")
    model = GeometryModel(x, shape, seed, y)
    model.layout = layout
    return _fit(
        model,
        x,
        lambda prediction: ((prediction - y) / model.spread).square().mean(),
        epochs,
        lr,
    )


def fit_amortized(features, problems, *, epochs=100, lr=0.02, seed=0):
    """Minimize mean quantum energy over aligned (energy, initial_tensor) pairs."""
    x = _features(features).detach()
    if len(x) != len(problems):
        raise ValueError("Supply one torch_energy pair per geometry")
    shape = problems[0][1].shape
    if not shape or any(initial.shape != shape for _, initial in problems):
        raise ValueError("Circuit parameter shapes must match")
    layout = problems[0][0].vqe_layout
    if any(energy.vqe_layout != layout for energy, _ in problems):
        raise ValueError("Training circuits require a consistent ansatz and register")
    model = GeometryModel(x, shape, seed)
    model.layout = layout

    def mean_energy(parameters):
        return torch.stack(
            [energy(p) for (energy, _), p in zip(problems, parameters)]
        ).mean()

    return _fit(model, x, mean_energy, epochs, lr)


def trainability(energy, samples, *, hessian=False):
    """Estimate per-parameter sample variances across independent initializations."""
    if len(samples) < 2:
        raise ValueError("Supply at least two parameter samples")
    gradients = []
    spectra = []
    for sample in samples:
        p = torch.as_tensor(sample, dtype=torch.float64).detach().requires_grad_()
        (grad,) = torch.autograd.grad(energy(p), p)
        gradients.append(grad.flatten())
        if hessian:
            matrix = torch.autograd.functional.hessian(energy, p).reshape(
                p.numel(), p.numel()
            )
            spectra.append(torch.linalg.eigvalsh(matrix).tolist())
    g = torch.stack(gradients)
    variance = g.var(dim=0)
    return dict(
        samples=len(samples),
        gradient_norms=g.norm(dim=1).tolist(),
        gradient_variance=variance.tolist(),
        mean_gradient_variance=variance.mean().item(),
        hessian_eigenvalues=spectra,
    )


def trainability_sweep(circuits, *, samples=32, seed=0, hessian=False):
    """Compare labeled torch_energy pairs with independent uniform angles in [-pi, pi]."""
    if samples < 2:
        raise ValueError("Supply at least two parameter samples")
    generator = torch.Generator().manual_seed(seed)
    reports = {}
    for label, (energy, template) in circuits.items():
        angles = torch.empty((samples, *template.shape), dtype=template.dtype)
        angles.uniform_(-math.pi, math.pi, generator=generator)
        reports[label] = dict(
            seed=seed,
            parameter_shape=list(template.shape),
            layout=energy.vqe_layout,
            **trainability(energy, angles, hessian=hessian),
        )
    return reports
