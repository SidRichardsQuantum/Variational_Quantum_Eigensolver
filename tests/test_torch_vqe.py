import math

import pennylane as qml
import pytest

from vqe.core import run_vqe

torch = pytest.importorskip("torch")
from vqe.torch_backend import torch_energy  # noqa: E402
from vqe.torch_models import fit_amortized, fit_geometry, trainability  # noqa: E402


def problem(field=1.0):
    return dict(
        hamiltonian=qml.Hamiltonian([field], [qml.Z(0)]),
        num_qubits=2,
        ansatz_name="Minimal",
    )


@pytest.mark.parametrize("name", ["Adam", "AdamW", "LBFGS", "SGD", "RAdam", "NAdam"])
def test_optimizer(name):
    args = dict(
        **problem(),
        initial_params=[1.0],
        steps=3,
        plot=False,
        optimizer_name=name,
        interface="torch",
    )
    result = run_vqe(**args)
    assert result["energy"] < math.cos(1)
    assert result["config"]["backend"]["optimizer"] == name
    assert result["energies"] == pytest.approx(
        [math.cos(p[0]) for p in result["params_history"]]
    )
    assert run_vqe(**args)["cache_hit"]
    if name == "Adam":
        args.pop("interface")
        assert not run_vqe(**args)["cache_hit"]


def test_stopping():
    seen = []
    result = run_vqe(
        **problem(),
        interface="torch",
        plot=False,
        steps=4,
        energy_tol=10,
        patience=2,
        progress_callback=seen.append,
    )
    assert len(seen) == 3
    assert result["termination"]["reason"] == "tolerance_satisfied"
    with pytest.raises(ValueError, match="noiseless"):
        run_vqe(interface="torch", noisy=True)


def test_gradients_and_curvature():
    energy, initial = torch_energy(**problem())
    assert torch.autograd.gradcheck(energy, (initial,))
    report = trainability(energy, [[0.0], [math.pi / 2]], hessian=True)
    assert report["gradient_variance"] == pytest.approx([0.5])
    assert report["hessian_eigenvalues"][0] == pytest.approx([-1.0])
    assert report["gradient_norms"] == pytest.approx([0.0, 1.0])


def test_layered():
    energy, initial = torch_energy(
        **{
            **problem(),
            "ansatz_name": "TFIM-HVA",
            "hamiltonian": qml.Hamiltonian([1.0], [qml.X(0)]),
        }
    )
    assert torch.autograd.gradcheck(energy, (initial,))


def test_hybrid():
    pairs = [torch_energy(**problem(f)) for f in (1.0, 2.0)]
    model = fit_amortized([1.0, 2.0], pairs, epochs=20)
    assert model.losses[-1] < model.losses[0]
    assert model([1.5]).shape == (1, 1)


def test_geometry():
    features = [0.5, 1.0, 1.5]
    runs = [
        run_vqe(**problem(f), plot=False, initial_params=[f], steps=0) for f in features
    ]
    model = fit_geometry(features, runs)
    args = model.initialization(1.25)
    assert args["initial_params"] == pytest.approx([1.25], abs=0.06)
    result = run_vqe(**problem(1.25), plot=False, steps=0, **args)
    assert result["initialization"]["provenance"]["model_sha256"]
    surface = fit_geometry(features, runs, target="energy")
    assert surface(features).tolist() == pytest.approx(
        [r["energy"] for r in runs], abs=0.01
    )
    with pytest.raises(ValueError, match="incompatible"):
        run_vqe(**{**problem(), "ansatz_name": "RY-CZ"}, plot=False, steps=0, **args)
    with pytest.raises(ValueError, match="one run"):
        fit_geometry(features, runs[:-1])


@pytest.mark.chemistry
@pytest.mark.filterwarnings("error:Contains tensors")
def test_h2():
    result = run_vqe(molecule="H2", interface="torch", steps=2, plot=False)
    assert result["energy"] < result["energies"][0]
    energy, initial = torch_energy(molecule="H2")
    assert energy(initial).item() == pytest.approx(result["energies"][0])
    assert torch.autograd.gradcheck(energy, (initial,))


def test_sweep_and_layout():
    from vqe.torch_models import trainability_sweep

    circuits = {n: torch_energy(**{**problem(), "num_qubits": n}) for n in [2, 3]}
    report = trainability_sweep(circuits, samples=5)
    assert trainability_sweep(circuits, samples=5) == report
    assert report[2]["mean_gradient_variance"] > 0
    assert report[3]["layout"]["num_qubits"] == 3
    with pytest.raises(ValueError, match="register"):
        fit_amortized([1, 2], list(circuits.values()))
