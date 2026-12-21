"""Catalogue, strict experiment validation, and the scientific API boundary."""

import inspect
import json
import math

from common.geometry import generate_geometry
from common.molecules import MOLECULES
from common.persist import to_serializable
from qite.core import run_qite, run_qrte
from qpe.core import run_qpe
from vqe.adapt import run_adapt_vqe
from vqe.ansatz import ANSATZES
from vqe.core import run_vqe
from vqe.optimizer import OPTIMIZERS

DEFAULTS = {k: p.default for k, p in inspect.signature(run_vqe).parameters.items()}
ADAPT_DEFAULTS = {
    k: p.default for k, p in inspect.signature(run_adapt_vqe).parameters.items()
}
QITE_DEFAULTS = {
    k: p.default for k, p in inspect.signature(run_qite).parameters.items()
}
QRTE_DEFAULTS = {
    k: p.default for k, p in inspect.signature(run_qrte).parameters.items()
}
QPE_DEFAULTS = {k: p.default for k, p in inspect.signature(run_qpe).parameters.items()}
METHODS = {
    "vqe": "Ground-state VQE",
    "adapt_vqe": "ADAPT-VQE",
    "varqite": "VarQITE",
    "qpe": "Quantum phase estimation",
    "varqrte": "VarQRTE · H₂ real-time evolution",
}
API_NAMES = {"ansatz": "ansatz_name", "optimizer": "optimizer_name"}


def catalogue():
    def method_fields(method):
        defaults = {
            "vqe": DEFAULTS,
            "adapt_vqe": ADAPT_DEFAULTS,
            "varqite": QITE_DEFAULTS,
            "qpe": QPE_DEFAULTS,
            "varqrte": QRTE_DEFAULTS,
        }[method]

        def field(group, name, label, kind, help_text, **extra):
            default = extra.pop("default", defaults.get(API_NAMES.get(name, name)))
            if name == "basis":
                default = MOLECULES[defaults["molecule"]]["basis"].lower()
            return dict(
                group=group,
                name=name,
                label=label,
                type=kind,
                default=default,
                help=help_text,
                **extra,
            )

        fields = [
            field(
                "problem",
                "molecule",
                "Molecule",
                "enum",
                "Geometry and chemistry come from the package registry.",
                values=list(MOLECULES),
            ),
            field(
                "problem",
                "basis",
                "Basis",
                "registry",
                "Registry-controlled molecular basis.",
                values_by_molecule={
                    k: v["basis"].lower() for k, v in MOLECULES.items()
                },
            ),
            field(
                "problem",
                "mapping",
                "Qubit mapping",
                "enum",
                "Fermion-to-qubit encoding.",
                values=["jordan_wigner", "parity", "bravyi_kitaev"],
            ),
            field(
                "problem",
                "aspect_ratio",
                "Rectangle aspect ratio",
                "number",
                "Width divided by height at a fixed area of 1 Å².",
                default=1.0,
                for_molecule="H4_RECTANGLE",
                exclusive_minimum=0,
            ),
        ]
        for name, label, kind, help_text, options in [
            (
                "bond_length",
                "Li–H distance",
                "number",
                "Leave empty for the registry distance of 1.6 Å.",
                {"nullable": True, "exclusive_minimum": 0},
            ),
            (
                "unit",
                "Distance unit",
                "enum",
                "Unit for the Li–H distance.",
                {"values": ["angstrom", "bohr"]},
            ),
            (
                "active_electrons",
                "Active electrons",
                "integer",
                "Use 2 to reproduce the LiH cross-method benchmark.",
                {"nullable": True, "minimum": 1, "maximum": 4},
            ),
            (
                "active_orbitals",
                "Active spatial orbitals",
                "integer",
                "The benchmark uses 2 spatial orbitals (4 qubits).",
                {"nullable": True, "minimum": 1, "maximum": 6},
            ),
        ]:
            fields.append(
                field(
                    "problem",
                    name,
                    label,
                    kind,
                    help_text,
                    for_molecule="LiH",
                    **options,
                )
            )
        if method == "varqrte":
            fields = [f for f in fields if not f.get("for_molecule")]
            fields[0]["values"] = ["H2"]
            return fields + [
                field(
                    "settings",
                    "ansatz",
                    "Ansatz",
                    "enum",
                    "Seeded initial state for real-time propagation.",
                    default="StronglyEntanglingLayers",
                    values=["StronglyEntanglingLayers", "UCCSD"],
                ),
                field(
                    "settings",
                    "steps",
                    "Real-time steps",
                    "integer",
                    "Number of evolution updates.",
                    minimum=1,
                ),
                field(
                    "settings",
                    "dt",
                    "Time step (a.u.)",
                    "number",
                    "Physical time per update in atomic units.",
                    exclusive_minimum=0,
                ),
                field(
                    "settings",
                    "seed",
                    "Seed",
                    "integer",
                    "Initial circuit seed.",
                    minimum=0,
                    maximum=2**32 - 1,
                ),
            ]
        if method == "qpe":
            return fields + [
                field(
                    "settings",
                    "n_ancilla",
                    "Ancilla qubits",
                    "integer",
                    "Bits of phase resolution.",
                    minimum=1,
                ),
                field(
                    "settings",
                    "t",
                    "Evolution time",
                    "number",
                    "Base evolution time in atomic units.",
                    exclusive_minimum=0,
                ),
                field(
                    "settings",
                    "trotter_steps",
                    "Trotter steps",
                    "integer",
                    "Steps for the base evolution.",
                    minimum=1,
                ),
                field(
                    "settings",
                    "shots",
                    "Shots",
                    "integer",
                    "Clear for exact ancilla probabilities.",
                    nullable=True,
                    minimum=1,
                ),
                field(
                    "settings",
                    "seed",
                    "Seed",
                    "integer",
                    "Sampling seed.",
                    minimum=0,
                    maximum=2**32 - 1,
                ),
            ]
        if method in {"vqe", "varqite"}:
            fields += [
                field(
                    "settings",
                    "ansatz",
                    "Ansatz",
                    "enum",
                    "Package circuit registry; compatibility is checked by the solver.",
                    values=list(ANSATZES),
                )
            ]
        else:
            fields += [
                field(
                    "settings",
                    "pool",
                    "Operator pool",
                    "enum",
                    "UCC excitation pool used to grow the ansatz.",
                    values=["uccsd", "uccs", "uccd"],
                ),
                field(
                    "settings",
                    "max_ops",
                    "Maximum operators",
                    "integer",
                    "Operator budget; zero evaluates the Hartree–Fock reference.",
                    minimum=0,
                ),
                field(
                    "settings",
                    "grad_tol",
                    "Gradient tolerance",
                    "number",
                    "Stop growing when the largest remaining pool gradient falls below this value.",
                    minimum=0,
                ),
            ]
        fields += [
            field(
                "settings",
                "optimizer",
                "Optimizer",
                "enum",
                "Classical energy minimizer.",
                values=list(OPTIMIZERS),
            )
        ]
        if method in {"vqe", "varqite"}:
            fields += [
                field(
                    "settings",
                    "steps",
                    "Optimizer steps",
                    "integer",
                    "Fixed iteration budget; completion does not certify convergence.",
                    minimum=0,
                ),
                field(
                    "settings",
                    "stepsize",
                    "Step size",
                    "number",
                    "Leave empty for the selected optimizer's calibrated default.",
                    nullable=True,
                    exclusive_minimum=0,
                ),
            ]
        else:
            fields += [
                field(
                    "settings",
                    "inner_steps",
                    "Inner optimizer steps",
                    "integer",
                    "Optimization budget at each outer iteration.",
                    minimum=0,
                ),
                field(
                    "settings",
                    "inner_stepsize",
                    "Inner step size",
                    "number",
                    "ADAPT's explicit package default; automatic step size is not supported by this API.",
                    exclusive_minimum=0,
                ),
            ]
        fields += [
            field(
                "settings",
                "seed",
                "Seed",
                "integer",
                "Random seed passed to the solver.",
                minimum=0,
                maximum=2**32 - 1,
            )
        ]
        if method in {"vqe", "varqite"}:
            fields += [
                field(
                    "settings",
                    "energy_tol",
                    "Energy-change tolerance (Ha)",
                    "number",
                    "Optional stopping criterion; not an accuracy certificate. Leave empty for a fixed budget.",
                    nullable=True,
                    minimum=0,
                ),
                field(
                    "settings",
                    "patience",
                    "Consecutive small changes",
                    "integer",
                    "Number of consecutive updates satisfying the energy-change tolerance.",
                    minimum=1,
                ),
            ]
        if method == "varqite":
            fields = [f for f in fields if f["name"] not in {"optimizer", "stepsize"}]
            next(f for f in fields if f["name"] == "steps")[
                "label"
            ] = "Imaginary-time steps"
            fields += [
                field(
                    "settings",
                    "dtau",
                    "Imaginary-time step",
                    "number",
                    "McLachlan update time step.",
                    exclusive_minimum=0,
                ),
                field(
                    "settings",
                    "solver",
                    "Linear solver",
                    "enum",
                    "Solver for the McLachlan system.",
                    values=["solve", "pinv", "lstsq"],
                ),
                field(
                    "settings",
                    "reg",
                    "Regularization",
                    "number",
                    "Diagonal regularization of the metric.",
                    minimum=0,
                ),
                field(
                    "settings",
                    "fd_eps",
                    "Finite-difference displacement",
                    "number",
                    "State derivative displacement.",
                    exclusive_minimum=0,
                ),
                field(
                    "settings",
                    "pinv_rcond",
                    "Pseudoinverse cutoff",
                    "number",
                    "Relative singular-value cutoff.",
                    exclusive_minimum=0,
                ),
            ]
        return fields

    molecular_vqe = method_fields("vqe")
    model_fields = [
        dict(
            group="problem",
            name="model",
            label="Model Hamiltonian",
            type="enum",
            default="TFIM",
            values=["TFIM", "Hubbard dimer"],
            help="A transverse-field Ising chain or a half-filled Fermi–Hubbard dimer.",
        ),
        dict(
            group="problem",
            name="sites",
            label="Chain length",
            type="integer",
            default=4,
            minimum=2,
            maximum=12,
            for_model="TFIM",
            help="One qubit per site.",
        ),
        dict(
            group="problem",
            name="boundary",
            label="Boundary conditions",
            type="enum",
            default="open",
            values=["open", "periodic"],
            for_model="TFIM",
            help="Periodic closes the chain. Each distinct bond counts once.",
        ),
    ]
    for model, name, label, default in [
        ("TFIM", "j", "Ising coupling J", 1.0),
        ("TFIM", "g", "Transverse field g", 1.0),
        ("Hubbard dimer", "t", "Hopping t", 1.0),
        ("Hubbard dimer", "u", "On-site interaction U", 4.0),
    ]:
        model_fields.append(
            dict(
                group="problem",
                name=name,
                label=label,
                type="number",
                default=default,
                for_model=model,
                help="Energy in hartree.",
            )
        )
    model_fields.extend(
        f for f in molecular_vqe if f["group"] == "settings" and f["name"] != "ansatz"
    )
    return {
        "schema_version": 1,
        "model_vqe_fields": model_fields,
        "methods": [
            {"id": key, "label": label, "fields": method_fields(key)}
            for key, label in METHODS.items()
        ],
        "optimizer_stepsizes": {k: v["stepsize"] for k, v in OPTIMIZERS.items()},
    }


def normalize(raw):
    if not isinstance(raw, dict) or set(raw) - {
        "method",
        "problem",
        "settings",
        "refinement",
        "preparation",
    }:
        raise ValueError("Expected an experiment object with method, problem, settings")
    method = raw.get("method", "vqe")
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError("Unsupported method; choose a catalogue entry")
    schema = catalogue()
    model_mode = isinstance(raw.get("problem"), dict) and "model" in raw["problem"]
    if model_mode and (method != "vqe" or "refinement" in raw or "preparation" in raw):
        raise ValueError("The model composer supports ground-state VQE")
    fields = (
        schema["model_vqe_fields"]
        if model_mode
        else next(m["fields"] for m in schema["methods"] if m["id"] == method)
    )
    out = {"method": method, "problem": {}, "settings": {}}
    for group in ("problem", "settings"):
        values = raw.get(group, {})
        allowed = {f["name"] for f in fields if f["group"] == group}
        if not isinstance(values, dict) or set(values) - allowed:
            raise ValueError(f"Unknown fields or invalid object in {group}")
    for f in fields:
        value = raw.get(f["group"], {}).get(f["name"], f["default"])
        if f.get("for_molecule") and out["problem"]["molecule"] != f["for_molecule"]:
            if f["name"] in raw.get("problem", {}):
                raise ValueError(
                    f"{f['name']} is only available for {f['for_molecule']}"
                )
            continue
        if f.get("for_model") and out["problem"]["model"] != f["for_model"]:
            if f["name"] in raw["problem"]:
                raise ValueError(f"{f['name']} is only available for {f['for_model']}")
            continue
        kind = f["type"]
        if kind == "registry":
            expected = f["values_by_molecule"][out["problem"]["molecule"]]
            value = raw.get("problem", {}).get("basis", expected)
            if value != expected:
                raise ValueError(f"basis must be registry value {expected!r}")
        elif kind == "enum":
            if not isinstance(value, str) or value not in f["values"]:
                raise ValueError(f"Invalid {f['name']}: choose a catalogue value")
        elif value is None and f.get("nullable"):
            pass
        else:
            valid_type = (
                type(value) is int if kind == "integer" else type(value) in (int, float)
            )
            try:
                finite = valid_type and math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(f"{f['name']} must be a finite {kind}")
            if (
                value < f.get("minimum", -math.inf)
                or value > f.get("maximum", math.inf)
                or value <= f.get("exclusive_minimum", -math.inf)
            ):
                raise ValueError(f"{f['name']} outside allowed range")
        out[f["group"]][f["name"]] = value
    for key, target in (("refinement", "varqite"), ("preparation", "qpe")):
        if key in raw:
            ref = raw[key]
            if (
                method != target
                or not isinstance(ref, dict)
                or set(ref) != {"artifact", "digest"}
                or not all(isinstance(v, str) and v for v in ref.values())
            ):
                raise ValueError(
                    f"{key} requires a {target} run and source artifact/digest"
                )
            out[key] = dict(ref)
    return out


def problem_inputs(problem):
    if "model" in problem:
        from common.models import hubbard_dimer, transverse_field_ising

        if problem["model"] == "TFIM":
            sites = problem["sites"]
            hamiltonian = transverse_field_ising(
                sites, j=problem["j"], g=problem["g"], boundary=problem["boundary"]
            )
            reference = [0] * sites
        else:
            hamiltonian = hubbard_dimer(t=problem["t"], u=problem["u"])
            reference = [1, 0, 0, 1]
        return dict(
            molecule=problem["model"],
            hamiltonian=hamiltonian,
            num_qubits=len(reference),
            reference_state=reference,
            basis="model",
        )
    inputs = dict(problem)
    preset = MOLECULES[inputs["molecule"]]
    for key in ("active_electrons", "active_orbitals"):
        if key in preset:
            inputs.setdefault(key, preset[key])
    ratio = inputs.pop("aspect_ratio", None)
    if ratio is not None:
        symbols, coordinates = generate_geometry("H4_RECTANGLE", ratio)
        inputs.update(symbols=symbols, coordinates=coordinates)
    length = inputs.pop("bond_length", None)
    if length is not None:
        inputs.update(symbols=["Li", "H"], coordinates=[[0, 0, 0], [0, 0, length]])
    return inputs


def register_preview(experiment):
    """Resolve geometry and register size without building a Hamiltonian."""
    from common.hamiltonian import resolve_active_space
    from common.units import convert_coordinates

    problem = normalize(experiment)["problem"]
    if "model" in problem:
        return dict(model=problem["model"], num_qubits=problem.get("sites", 4))
    inputs = problem_inputs(problem)
    preset = MOLECULES[inputs["molecule"]]
    unit = inputs.get("unit", preset["unit"])
    symbols = inputs.get("symbols", preset["symbols"])
    coordinates = inputs.get("coordinates")
    if coordinates is None:
        coordinates = convert_coordinates(
            preset["coordinates"], from_unit=preset["unit"], to_unit=unit
        )
    electrons, qubits, _ = resolve_active_space(
        symbols=symbols,
        coordinates=coordinates,
        charge=preset["charge"],
        multiplicity=preset["multiplicity"],
        basis=inputs["basis"],
        active_electrons=inputs.get("active_electrons"),
        active_orbitals=inputs.get("active_orbitals"),
    )
    return dict(
        symbols=symbols,
        geometry=coordinates,
        unit=unit,
        active_electrons=electrons,
        active_orbitals=qubits // 2,
        num_qubits=qubits,
    )


def preview(experiment):
    from common.encoding import occupation_bits
    from common.problem import problem_metadata, resolve_problem

    config = normalize(experiment)
    problem = resolve_problem(**problem_inputs(config["problem"]))
    metadata = problem_metadata(problem)
    if "model" not in config["problem"] and metadata["active_electrons"] is None:
        metadata["active_electrons"] = int(
            occupation_bits(problem.reference_state, problem.mapping).sum()
        )
        metadata["active_orbitals"] = problem.num_qubits // 2
    return metadata


def to_kwargs(experiment):
    config = normalize(experiment)
    kwargs = {
        **problem_inputs(config["problem"]),
        **{API_NAMES.get(k, k): v for k, v in config["settings"].items()},
        "plot": False,
    }
    if "model" in config["problem"]:
        kwargs.update(
            ansatz_name=(
                "TFIM-HVA"
                if config["problem"]["model"] == "TFIM"
                else "NumberPreservingGivens"
            ),
            ansatz_kwargs={"layers": 4},
        )
    if "refinement" in config:
        kwargs.update(refinement_kwargs(config))
    if "preparation" in config:
        kwargs["preparation"] = preparation_result(config)
    return kwargs


def execute(experiment, *, progress_callback=None):
    config = normalize(experiment)
    runner = {
        "vqe": run_vqe,
        "adapt_vqe": run_adapt_vqe,
        "varqite": run_qite,
        "qpe": run_qpe,
        "varqrte": run_qrte,
    }[config["method"]]
    kwargs = to_kwargs(config)
    if progress_callback is not None and config["method"] not in {"qpe", "varqrte"}:
        kwargs["progress_callback"] = progress_callback
    return runner(**kwargs)


def json_bytes(value):
    """Stable strict JSON preserving precision and rejecting non-finite values."""
    return json.dumps(
        to_serializable(value), sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")


def refinement_kwargs(config):
    """Verify an immutable VQE artifact before transferring its parameters."""
    import numpy as np

    from common.problem import problem_metadata, resolve_problem

    from .history import artifacts

    ref = config["refinement"]
    source = artifacts().get(ref["artifact"])
    if source is None or source["artifact_digest"] != ref["digest"]:
        raise ValueError("Refinement source is missing or changed")
    c, r = source["resolved_config"], source["result"]
    if source["method"] != "vqe" or source["status"] != "completed" or c.get("noise"):
        raise ValueError("Refinement requires a successful noiseless VQE artifact")
    if c.get("ansatz") != config["settings"]["ansatz"] or c.get("ansatz_kwargs"):
        raise ValueError(
            "Refinement ansatz and parameter ordering must match the source"
        )
    problem = resolve_problem(**problem_inputs(config["problem"]))
    target = problem_metadata(problem)
    if any(json_bytes(c.get(k)) != json_bytes(v) for k, v in target.items()):
        raise ValueError(
            "Refinement requires the same resolved geometry, active space, mapping and reference"
        )
    shape = r.get("final_params_shape")
    if not isinstance(shape, list):
        raise ValueError("Source does not record its parameter shape")
    params = np.asarray(r["final_params"], dtype=float).reshape(shape)
    if not np.all(np.isfinite(params)):
        raise ValueError("Source parameters are non-finite")
    from common.termination import supplied_parameters
    from qite.engine import build_ansatz, make_device, make_state_qnode

    ansatz, template = build_ansatz(
        config["settings"]["ansatz"],
        problem.num_qubits,
        symbols=problem.symbols,
        coordinates=problem.coordinates,
        basis=problem.basis,
        charge=problem.charge,
        multiplicity=problem.multiplicity,
        mapping=problem.mapping,
        active_electrons=problem.active_electrons,
        active_orbitals=problem.active_orbitals,
        hf_state=problem.reference_state,
    )
    supplied_parameters(params, template)
    prepared = np.asarray(
        make_state_qnode(make_device(problem.num_qubits), ansatz, problem.num_qubits)(
            params
        )
    )
    original = np.asarray(r["final_state_real"]) + 1j * np.asarray(
        r["final_state_imag"]
    )
    if original.shape != prepared.shape or not np.isclose(
        abs(np.vdot(original, prepared)), 1.0, atol=1e-8, rtol=0
    ):
        raise ValueError(
            "Refinement circuit preparation differs from the source VQE state"
        )
    provenance = {
        **ref,
        "energy": r["energy"],
        "compute_runtime_s": r.get("compute_runtime_s"),
    }
    return {"initial_params": params, "initialization_source": provenance}


def preparation_result(config):
    from .history import artifacts

    ref = config["preparation"]
    row = artifacts().get(ref["artifact"])
    if row is None or row["artifact_digest"] != ref["digest"]:
        raise ValueError("QPE source is missing or changed")
    if row["status"] != "completed" or row["method"] not in {"vqe", "varqite"}:
        raise ValueError("QPE requires a completed VQE or VarQITE source")
    return {**row["result"], "config": row["resolved_config"]}
