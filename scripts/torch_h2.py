"""Train on four H2 geometries and evaluate a fifth without training on it."""

import torch

from vqe.core import run_vqe
from vqe.torch_backend import torch_energy
from vqe.torch_models import fit_amortized, fit_geometry, trainability


def geometry(distance):
    return dict(
        symbols=["H", "H"],
        coordinates=[[0, 0, 0], [0, 0, distance]],
        unit="angstrom",
        ansatz_name="UCCSD",
    )


def solve(distance, **initialization):
    return run_vqe(
        **geometry(distance),
        **initialization,
        interface="torch",
        optimizer_name="LBFGS",
        steps=12,
        energy_tol=1e-10,
        plot=False,
    )


def main():
    distances = [0.6, 0.75, 1.05, 1.2]
    held_out = 0.9
    runs = [solve(r) for r in distances]
    initializer = fit_geometry(distances, runs)
    surface = fit_geometry(distances, runs, target="energy")
    pairs = [torch_energy(**geometry(r)) for r in distances]
    hybrid = fit_amortized(distances, pairs, epochs=40)

    baseline = solve(held_out)
    print(f"Surface prediction {surface([held_out]).item():.8f} Ha")
    print(f"Reference VQE {baseline['energy']:.8f} Ha")
    for name, model in [
        ("Default", None),
        ("Supervised", initializer),
        ("Hybrid", hybrid),
    ]:
        run = (
            baseline
            if model is None
            else solve(held_out, **model.initialization(held_out))
        )
        print(
            f"{name} started at {run['energies'][0]:.8f} Ha and reached "
            f"{run['energy']:.8f} Ha in {run['steps']} updates"
        )

    energy, template = torch_energy(**geometry(held_out))
    samples = torch.randn(
        (16, *template.shape),
        generator=torch.Generator().manual_seed(1),
        dtype=torch.float64,
    )
    report = trainability(energy, samples, hessian=True)
    print("Gradient variance per UCCSD parameter", report["gradient_variance"])
    print("First sample Hessian spectrum", report["hessian_eigenvalues"][0])


if __name__ == "__main__":
    main()
