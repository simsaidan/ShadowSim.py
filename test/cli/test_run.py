"""Tests for building a QuTiP simulator from a builder-page selection."""

import builtins
import importlib
import json
import math
import sys
import threading
import types
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from http.server import HTTPServer
from io import BytesIO
from pathlib import Path
from typing import Literal, Protocol, Union

import numpy as np
import pytest

from shadowsim.backends import listed_backends
from shadowsim.cli.catalog import listed_states
from shadowsim.cli.run import (
    _MAX_NUM_STEPS,
    _MAX_OPERATOR_QUBITS,
    _MAX_SHOTS,
    _MAX_TIME_STEPS,
    _MAX_TROTTER_DEPTH,
    RetainedRun,
    RetainedRunMismatch,
    _backend_class,
    _backend_has_shot_budget,
    _backend_record,
    _factory_kwargs,
    _initial_state,
    _integer_choices,
    _measured_result,
    _measurements,
    _model,
    _model_records,
    _observable_labels,
    _page_limits,
    _selection_positive_int,
    _simulator_arguments,
    build_simulator,
    check_page,
    run_page,
    simulation_body,
    write_page,
)
from shadowsim.cli.serve import _MAX_BODY_BYTES, _Handler, _read_body
from shadowsim.models import (
    ising,
    jaynes_cummings,
    jaynes_cummings_hubbard,
    tavis_cummings,
    tavis_cummings_hubbard,
)
from shadowsim.models.catalog import _describe_models, listed_model_terms, listed_models
from shadowsim.simulators.catalog import _chip_default, _chip_maximum, _describe_simulator, listed_simulators
from shadowsim.simulators.result import SimulationResult, _resource_record

_SIMULATOR_FIELDS = ("time_steps", "num_steps", "seed", "trotter_depth", "order")
_BACKEND_FIELDS = ("shots", "basis_gates", "max_weight", "min_abs_coeff")
_STATE_VALUES = {"basis": "basis", "gray": "gray", "angle": "angles", "amplitude": "amplitudes"}


def _state_section(overrides: Mapping[str, object]) -> dict[str, object]:
    """Return the document's state from the short names tests pass."""
    state_id = overrides.get("state", "basis")
    value = None
    if isinstance(state_id, str):
        key = _STATE_VALUES.get(state_id)
        if key is not None and key in overrides:
            value = overrides[key]
        elif state_id == "basis":
            value = "10"
    return {"id": state_id, "value": value}


def _model_section(overrides: Mapping[str, object]) -> dict[str, object]:
    """Return the document's model from the short names tests pass."""
    terms = overrides.get("terms")
    if isinstance(terms, list) and terms:
        return {"terms": terms, "qubits": overrides.get("qubits", "2")}
    model_id = overrides.get("model", "ising")
    factory = overrides.get("factory")
    if "factory" in overrides and not isinstance(factory, dict):
        return {"id": model_id, "arguments": factory}
    arguments: dict[str, object] = {}
    if isinstance(factory, dict):
        arguments.update(factory)
    takes_qubits = isinstance(model_id, str) and any(
        item["id"] == model_id and item["qubits"] for item in listed_models()
    )
    if "qubits" in overrides or takes_qubits:
        arguments["n_qubits"] = overrides.get("qubits", "2")
    if "emitters" in overrides:
        arguments["n_emitters"] = overrides["emitters"]
    if "cavities" in overrides:
        arguments["n_cavities"] = overrides["cavities"]
    if "nu" in overrides:
        arguments["nu"] = overrides["nu"]
    return {"id": model_id, "arguments": arguments}


def _pack_simulator(flat: Mapping[str, object]) -> dict[str, object]:
    """Pack one flat simulator row into an entry."""
    arguments = {key: flat[key] for key in _SIMULATOR_FIELDS if key in flat}
    if "backend" not in flat or flat["backend"] is None:
        backend: object = None
    else:
        backend = {
            "id": flat["backend"],
            "arguments": {key: flat[key] for key in _BACKEND_FIELDS if key in flat},
        }
    return {"id": flat.get("simulator", "qutip"), "arguments": arguments, "backend": backend}


def _simulator_sections(overrides: Mapping[str, object]) -> list[object]:
    """Return the document's simulators, filling shared fields into each old entry."""
    parent = {
        key: overrides[key]
        for key in ("simulator", "backend", *_SIMULATOR_FIELDS, *_BACKEND_FIELDS)
        if key in overrides
    }
    if "simulator" not in parent:
        parent["simulator"] = "qutip"
    if "backend" not in parent:
        parent["backend"] = "aer"
    raw = overrides.get("simulators")
    if not isinstance(raw, list):
        return [_pack_simulator(parent)]
    packed: list[object] = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            packed.append(entry)
            continue
        if "id" in entry and "simulator" not in entry:
            packed.append(dict(entry))
            continue
        flat = dict(parent)
        flat.update(entry)
        packed.append(_pack_simulator(flat))
    return packed


def _measure_section(overrides: Mapping[str, object]) -> dict[str, object]:
    """Return the document's measure from the short names tests pass.

    A factory model records its own measurements. An added Hamiltonian records
    ``z`` unless the test names another catalog id.
    """
    terms = overrides.get("terms")
    added = isinstance(terms, list) and bool(terms)
    measure: dict[str, object] = {
        "id": overrides.get("measure", "z" if added else "model"),
        "sites": overrides.get("sites"),
    }
    if "expression" in overrides:
        measure["expression"] = overrides["expression"]
    return measure


def _actions_section(overrides: Mapping[str, object]) -> dict[str, object]:
    """Return the document's actions. ``thens`` wins over ``then``."""
    if "thens" in overrides:
        raw = overrides["thens"]
        ids = raw if isinstance(raw, list) else []
    elif "then" in overrides:
        raw = overrides["then"]
        ids = [raw] if isinstance(raw, str) else []
    else:
        ids = ["save"]
    actions: dict[str, object] = {"ids": ids}
    if "save_path" in overrides:
        actions["save_path"] = overrides["save_path"]
    if "export_path" in overrides:
        actions["export_path"] = overrides["export_path"]
    return actions


def _selection(**overrides: object) -> dict[str, object]:
    """Return a version 1 document. Keyword arguments keep the old short names."""
    return {
        "version": overrides.get("version", 1),
        "total": overrides.get("total", "0.5"),
        "state": _state_section(overrides),
        "model": _model_section(overrides),
        "simulators": _simulator_sections(overrides),
        "measure": _measure_section(overrides),
        "actions": _actions_section(overrides),
    }


@pytest.fixture
def forbid_qutip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if building a rejected selection imports QuTiP."""
    real_import = builtins.__import__

    def guarded(
        name: str,
        globals: Mapping[str, object] | None = None,
        locals: Mapping[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        root = name.split(".", 1)[0]
        if root == "qutip" or name == "shadowsim.simulators.qutip_simulator":
            raise AssertionError(f"imported {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"backend": "qiskit"}, "unknown backend"),
        ({"backend": "other"}, "unknown backend"),
        ({"total": "0"}, "positive number"),
        ({"total": 0}, "positive number"),
        ({"total": "-1"}, "positive number"),
        ({"total": ""}, "positive number"),
        ({"qubits": "1"}, ">= 2"),
        ({"qubits": 1}, ">= 2"),
        ({"qubits": "2.5"}, "integer"),
        ({"qubits": 2.5}, "integer"),
        ({"qubits": float("nan")}, "integer"),
        ({"qubits": "nope"}, "integer"),
        ({"qubits": True}, "integer"),
        ({"qubits": None}, "integer"),
        ({"qubits": ""}, "integer"),
        ({"total": "nope"}, "positive number"),
        ({"total": True}, "positive number"),
        ({"total": float("inf")}, "positive number"),
        ({"simulator": None}, "unknown simulator"),
        ({"state": "nope"}, "unknown initial state"),
        ({"model": "nope"}, "unknown model"),
        ({"measure": "nope"}, "preexisting model records its own measurements"),
        ({"measure": "z"}, "preexisting model records its own measurements"),
    ],
)
def test_build_simulator_rejects(overrides: dict[str, object], message: str, forbid_qutip: None) -> None:
    with pytest.raises(ValueError, match=message):
        build_simulator(_selection(**overrides))


def test_a_missing_version_names_the_required_number() -> None:
    payload = _selection()
    del payload["version"]
    with pytest.raises(ValueError, match="version must be 1"):
        build_simulator(payload)


def test_an_unknown_version_names_that_value() -> None:
    with pytest.raises(ValueError, match="unknown version 2"):
        build_simulator(_selection(version=2))
    with pytest.raises(ValueError, match="unknown version True"):
        build_simulator(_selection(version=True))


def test_an_unknown_field_is_rejected() -> None:
    payload = _selection()
    payload["simulator"] = "qutip"
    with pytest.raises(ValueError, match="unknown field simulator"):
        build_simulator(payload)


def test_a_section_must_be_an_object() -> None:
    payload = _selection()
    payload["state"] = "basis"
    with pytest.raises(ValueError, match="state must be an object"):
        build_simulator(payload)


def test_simulators_must_be_a_non_empty_list() -> None:
    payload = _selection()
    payload["simulators"] = []
    with pytest.raises(ValueError, match="simulators must be a non-empty list"):
        build_simulator(payload)
    payload["simulators"] = "qutip"
    with pytest.raises(ValueError, match="simulators must be a non-empty list"):
        build_simulator(payload)


def test_actions_must_list_ids() -> None:
    payload = _selection()
    payload["actions"] = {"ids": "save"}
    with pytest.raises(ValueError, match="actions must list ids"):
        build_simulator(payload)


def test_simulator_entry_fields_must_be_objects() -> None:
    payload = _selection()
    payload["simulators"] = [{"id": "qutip", "arguments": [], "backend": None}]
    with pytest.raises(ValueError, match="simulator arguments must be an object"):
        build_simulator(payload)
    payload["simulators"] = [{"id": "qutip", "arguments": {}, "backend": "aer"}]
    with pytest.raises(ValueError, match="backend must be an object"):
        build_simulator(payload)
    payload["simulators"] = [{"id": "qutip", "arguments": {}, "backend": {"id": "aer", "arguments": []}}]
    with pytest.raises(ValueError, match="backend arguments must be an object"):
        build_simulator(payload)


def test_qutip_without_a_backend_reaches_the_simulator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shadowsim.cli.run._qutip_simulator", lambda *_args, **_kwargs: "built")
    assert build_simulator(_selection(backend=None, time_steps=2)) == "built"


@pytest.mark.qiskit
def test_circuit_simulator_without_a_backend_is_rejected(forbid_qutip: None) -> None:
    pytest.importorskip("qiskit")
    with pytest.raises(ValueError, match="unknown backend"):
        build_simulator(_selection(simulator="trotterization", backend=None))


def test_an_exported_simulator_uses_its_catalog_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    class CustomSimulator:
        """A circuit simulator the catalog has not hardcoded."""

        def __init__(self, hamiltonians: object, lindblads: object, state: object, **kwargs: object) -> None:
            del hamiltonians, lindblads, state
            self.kwargs = kwargs

    class CustomBackend:
        """Estimate expectations with one scale."""

        def __init__(self, scale: float = 2.5) -> None:
            self.scale = scale

        def run_counts(self) -> dict[str, int]:
            return {}

    sim_module = types.ModuleType("custom.simulators")
    CustomSimulator.__module__ = sim_module.__name__
    sim_module.CustomSimulator = CustomSimulator  # type: ignore[attr-defined]
    back_module = types.ModuleType("custom.backends")
    CustomBackend.__module__ = back_module.__name__
    back_module.CustomBackend = CustomBackend  # type: ignore[attr-defined]

    from shadowsim import simulators
    from shadowsim.backends import _EXPORTS as backend_exports

    monkeypatch.setitem(simulators._EXPORTS, "CustomSimulator", ("custom.simulators", None))
    monkeypatch.setitem(backend_exports, "CustomBackend", ("custom.backends", "qiskit"))
    monkeypatch.setitem(sys.modules, "custom.simulators", sim_module)
    monkeypatch.setitem(sys.modules, "custom.backends", back_module)

    simulator = build_simulator(_selection(simulator="custom", backend="custom"))
    assert isinstance(simulator, CustomSimulator)
    assert simulator.kwargs["circuit_backend"].scale == 2.5

    CustomSimulator.requires_sampling_backend = True  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="shot budget"):
        build_simulator(_selection(simulator="custom", backend="custom"))


def test_an_exported_observables_simulator_uses_its_class(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoteSimulator:
        """An observables simulator other than QuTiP."""

        def __init__(
            self,
            hamiltonians: object,
            lindblads: object,
            state: object,
            observables: object,
            **kwargs: object,
        ) -> None:
            del hamiltonians, lindblads, state
            self.observables = observables
            self.kwargs = kwargs

    module = types.ModuleType("custom.observables")
    module.NoteSimulator = NoteSimulator  # type: ignore[attr-defined]
    from shadowsim import simulators

    monkeypatch.setitem(simulators._EXPORTS, "NoteSimulator", ("custom.observables", None))
    monkeypatch.setitem(sys.modules, "custom.observables", module)

    simulator = build_simulator(_selection(simulator="note", time_steps=4))
    assert isinstance(simulator, NoteSimulator)
    assert len(simulator.observables) == 2
    assert simulator.kwargs["time_steps"] == 4
    with pytest.raises(ValueError, match="Note returns Pauli expectations"):
        build_simulator(
            _added(
                simulator="note",
                measure="counts",
                sites=[0],
                expression='counts["1"] / shots',
            )
        )


def test_an_exported_observables_simulator_uses_posted_time_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    class GridSimulator:
        """An observables simulator that names its time grid."""

        def __init__(
            self,
            hamiltonians: object,
            lindblads: object,
            state: object,
            observables: object,
            time_steps: int,
            **kwargs: object,
        ) -> None:
            del hamiltonians, lindblads, state, kwargs
            self.observables = observables
            self.time_steps = time_steps

    module = types.ModuleType("custom.grid")
    module.GridSimulator = GridSimulator  # type: ignore[attr-defined]
    from shadowsim import simulators

    monkeypatch.setitem(simulators._EXPORTS, "GridSimulator", ("custom.grid", None))
    monkeypatch.setitem(sys.modules, "custom.grid", module)
    simulator = build_simulator(_selection(simulator="grid", time_steps=7))
    assert isinstance(simulator, GridSimulator)
    assert simulator.time_steps == 7


def test_a_closed_observables_simulator_rejects_lindblads(monkeypatch: pytest.MonkeyPatch, forbid_qutip: None) -> None:
    class OdeSimulator:
        """An observables simulator that can refuse Lindblad operators."""

        def __init__(
            self,
            hamiltonians: object,
            lindblads: object,
            state: object,
            observables: object,
            **kwargs: object,
        ) -> None:
            del hamiltonians, state, observables, kwargs
            self.lindblads = lindblads

    module = types.ModuleType("custom.ode")
    module.OdeSimulator = OdeSimulator  # type: ignore[attr-defined]
    from shadowsim import simulators

    monkeypatch.setitem(simulators._EXPORTS, "OdeSimulator", ("custom.ode", None))
    monkeypatch.setitem(sys.modules, "custom.ode", module)
    OdeSimulator.closed_system = True  # type: ignore[attr-defined]

    closed = build_simulator(_selection(simulator="ode", time_steps=4))
    assert closed.lindblads == []
    lindblad_terms = [
        {"id": "hamiltonian", "matrix": _Z_MATRIX},
        {"id": "lindblad", "matrix": _JUMP, "sites": [0]},
    ]
    with pytest.raises(ValueError, match="Ode is closed-system only"):
        build_simulator(_selection(simulator="ode", model="tavis_cummings", basis="100"))
    with pytest.raises(ValueError, match="Ode is closed-system only"):
        build_simulator(_added(simulator="ode", terms=lindblad_terms))

    del OdeSimulator.closed_system  # type: ignore[attr-defined]
    opened = build_simulator(_added(simulator="ode", terms=lindblad_terms))
    embedded = opened.lindblads[0].matrix
    assert embedded.shape == (2, 2)
    assert embedded[0, 1] == 1


def test_an_export_that_is_not_a_class_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("custom.notaclass")
    module.Widget = "nope"  # type: ignore[attr-defined]
    from shadowsim import simulators

    monkeypatch.setitem(simulators._EXPORTS, "Widget", ("custom.notaclass", None))
    monkeypatch.setitem(sys.modules, "custom.notaclass", module)
    with pytest.raises(ValueError, match="unknown simulator"):
        build_simulator(_selection(simulator="widget"))


def test_a_known_backend_missing_from_the_catalog_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    class CustomSimulator:
        def __init__(self, hamiltonians: object, lindblads: object, state: object, **kwargs: object) -> None:
            del hamiltonians, lindblads, state, kwargs

    class GhostBackend:
        """A named export the catalog does not describe."""

    sim_module = types.ModuleType("custom.simulators")
    sim_module.CustomSimulator = CustomSimulator  # type: ignore[attr-defined]
    back_module = types.ModuleType("custom.ghost")
    GhostBackend.__module__ = back_module.__name__
    back_module.GhostBackend = GhostBackend  # type: ignore[attr-defined]

    from shadowsim import simulators
    from shadowsim.backends import _EXPORTS as backend_exports

    monkeypatch.setitem(simulators._EXPORTS, "CustomSimulator", ("custom.simulators", None))
    monkeypatch.setitem(backend_exports, "GhostBackend", ("custom.ghost", "qiskit"))
    monkeypatch.setitem(sys.modules, "custom.simulators", sim_module)
    monkeypatch.setitem(sys.modules, "custom.ghost", back_module)
    monkeypatch.setattr(
        "shadowsim.cli.run.listed_backends",
        lambda: [{"id": "aer", "shots": True}],
    )
    with pytest.raises(ValueError, match="unknown backend"):
        build_simulator(_selection(simulator="custom", backend="ghost"))
    with pytest.raises(ValueError, match="unknown backend"):
        build_simulator(_selection(simulator="custom", backend="ghost", shots=0))


def test_a_backend_setup_without_a_class_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="unknown backend"):
        _backend_class("not a constructor")
    with pytest.raises(ValueError, match="unknown backend"):
        _backend_class("circuit_backend = MissingBackend()")
    monkeypatch.setattr("shadowsim.cli.run.listed_backends", lambda: [])
    with pytest.raises(ValueError, match="unknown backend"):
        _backend_record("missing")
    with pytest.raises(ValueError, match="unknown backend"):
        _backend_record("numpy")
    assert _backend_has_shot_budget("numpy") is False
    assert _backend_has_shot_budget("missing") is False


@pytest.mark.parametrize(
    ("time_steps", "message"),
    [(0, "positive integer"), (True, "must be an integer"), (1.5, "must be an integer")],
)
def test_time_steps_must_be_a_positive_integer(time_steps: object, message: str, forbid_qutip: None) -> None:
    with pytest.raises(ValueError, match=message):
        build_simulator(_selection(time_steps=time_steps))


def test_missing_total_time_is_rejected(forbid_qutip: None) -> None:
    payload = _selection()
    del payload["total"]
    with pytest.raises(ValueError, match="positive number"):
        build_simulator(payload)


@pytest.mark.qutip
def test_build_simulator_runs_a_small_ising() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(_selection(time_steps=3))
    assert simulator.num_qubits == 2
    assert simulator.total_time == 0.5
    assert simulator.time_steps == 3
    assert simulator.initial_state.get_num_qubits() == 2
    result = simulator.simulate()
    assert len(result.times) == 3
    assert len(result.observables) == 2
    assert all(len(curve) == 3 for curve in result.observables)


@pytest.mark.qutip
@pytest.mark.parametrize("state", ["basis", "gray", "angle", "amplitude"])
def test_initial_state_uses_the_model_qubit_count(state: str) -> None:
    pytest.importorskip("qutip")
    overrides: dict[str, object] = {"state": state, "qubits": "3"}
    if state == "basis":
        overrides["basis"] = "100"
    elif state == "gray":
        overrides["gray"] = "100"
    elif state == "angle":
        overrides["angles"] = [0.0, 0.0, 0.0]
    elif state == "amplitude":
        overrides["amplitudes"] = [1.0, 0.0, 0.0, 0.0, 0.0]
    simulator = build_simulator(_selection(**overrides, time_steps=2))
    assert simulator.num_qubits == 3
    assert simulator.initial_state.get_num_qubits() == 3


@pytest.mark.parametrize(
    ("overrides", "name"),
    [
        ({"model": "tavis_cummings", "qubits": "1"}, "n_qubits"),
        ({"model": "tavis_cummings_hubbard", "qubits": "1"}, "n_qubits"),
        ({"model": "jaynes_cummings", "qubits": "1"}, "n_qubits"),
        ({"model": "jaynes_cummings_hubbard", "emitters": 5, "cavities": 2}, "n_emitters"),
        ({"model": "jaynes_cummings", "factory": {"cavity_levels": 3}}, "cavity_levels"),
    ],
)
def test_an_argument_the_factory_does_not_take_is_rejected(
    forbid_qutip: None,
    overrides: dict[str, object],
    name: str,
) -> None:
    with pytest.raises(ValueError, match=f"unknown argument {name}"):
        build_simulator(_selection(**overrides))


def _built_model(monkeypatch: pytest.MonkeyPatch, **overrides: object) -> object:
    """Return the model ``build_simulator`` would hand to QuTiP."""
    monkeypatch.setattr("shadowsim.cli.run._qutip_simulator", lambda model, *_args, **_kwargs: model)
    return build_simulator(_selection(**overrides, time_steps=2))


def _same_operators(got: object, expected: object) -> None:
    """Require two models to carry the same full-space operators."""
    for name in ("full_hamiltonians", "c_ops_full"):
        left = getattr(got, name)
        right = getattr(expected, name)
        assert len(left) == len(right)
        for item, reference in zip(left, right, strict=True):
            assert np.allclose(item.matrix, reference.matrix)


def test_factory_arguments_build_the_ising_model(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _built_model(
        monkeypatch,
        qubits="4",
        basis="0000",
        factory={
            "J": "0.5",
            "h": "0.25",
            "field": "classical",
            "boundary": "open",
            "edges": "0-1, 2-3",
        },
    )
    assert model.J == 0.5
    assert model.h == 0.25
    assert model.field == "classical"
    assert model.edges == [(0, 1), (2, 3)]
    assert model.topology == "custom"


def test_factory_arguments_build_jaynes_cummings(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _built_model(
        monkeypatch,
        model="jaynes_cummings",
        basis="100",
        factory={"omega_c": "10", "g": "4"},
    )
    _same_operators(model, jaynes_cummings(omega_c=10, g=4))


@pytest.mark.parametrize(
    ("model_id", "reference"),
    [
        ("jaynes_cummings_hubbard", jaynes_cummings_hubbard(n_cavities=2, nu=1.5, omega_c=10, g=4)),
        (
            "tavis_cummings_hubbard",
            tavis_cummings_hubbard(n_cavities=2, n_emitters=1, nu=1.5, omega_c=10, g=4),
        ),
    ],
)
def test_factory_arguments_build_a_hubbard_model(
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    reference: object,
) -> None:
    model = _built_model(
        monkeypatch,
        model=model_id,
        cavities=2,
        nu=1.5,
        basis="000000",
        factory={"omega_c": "10", "g": "4"},
    )
    _same_operators(model, reference)


def test_factory_arguments_accept_a_per_emitter_list(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _built_model(
        monkeypatch,
        model="tavis_cummings",
        emitters=2,
        basis="0000",
        factory={"omega_c": "10", "g": "4, 5"},
    )
    _same_operators(model, tavis_cummings(n_emitters=2, omega_c=10, g=[4, 5]))


def test_factory_arguments_accept_numbers_lists_and_parenthesized_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _built_model(
        monkeypatch,
        qubits="4",
        basis="0000",
        factory={"J": 0.5, "h": 1, "field": " classical ", "edges": "(0, 1), (2, 3)"},
    )
    assert model.J == 0.5
    assert model.h == 1.0
    assert model.field == "classical"
    assert model.edges == [(0, 1), (2, 3)]

    listed = _built_model(monkeypatch, qubits="3", basis="000", factory={"edges": [[0, 1], (1, 2)], "J": 1})
    assert listed.edges == [(0, 1), (1, 2)]

    blank = _built_model(monkeypatch, factory={"edges": "  "})
    assert blank.edges == ising(n_qubits=2).edges

    cavity = _built_model(
        monkeypatch,
        model="tavis_cummings",
        emitters=2,
        basis="0000",
        factory={"g": [4, 5]},
    )
    _same_operators(cavity, tavis_cummings(n_emitters=2, g=[4, 5]))


def test_missing_factory_keeps_the_model_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    ising_model = _built_model(monkeypatch)
    reference = ising(n_qubits=2)
    assert ising_model.J == reference.J
    assert ising_model.h == reference.h
    assert ising_model.field == reference.field
    assert ising_model.edges == reference.edges

    cavity = _built_model(monkeypatch, model="jaynes_cummings", basis="100")
    _same_operators(cavity, jaynes_cummings())
    emitters = _built_model(monkeypatch, model="tavis_cummings", emitters=2, basis="0000")
    _same_operators(emitters, tavis_cummings(n_emitters=2))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"factory": {"J": "0", "h": "0"}}, "cannot both be zero"),
        ({"factory": {"J": "inf"}}, "real number"),
        ({"factory": {"J": True}}, "real number"),
        ({"factory": {"J": float("nan")}}, "real number"),
        ({"factory": {"J": {"bad": 1}}}, "real number"),
        ({"factory": {"field": "nope"}}, "one of"),
        ({"factory": {"edges": 3}}, "pairs"),
        ({"factory": {"edges": [[0]]}}, "pairs"),
        ({"factory": {"edges": [0]}}, "pairs"),
        ({"factory": {"edges": [[True, 1]]}}, "pairs"),
        ({"factory": {"edges": "(0, 1) junk"}}, "pairs"),
        ({"factory": {"edges": ",,,"}}, "pairs"),
        ({"model": "jaynes_cummings", "factory": {"g": "1, 2"}}, "real number"),
        ({"model": "tavis_cummings", "emitters": 2, "factory": {"g": "4, "}}, "real number"),
        ({"factory": {"edges": "nope"}}, "pairs"),
        ({"factory": {"boundary": "periodic", "edges": "0-1"}}, "cannot be combined"),
        ({"factory": {"boundary": "periodic"}}, "n_qubits >= 3"),
        ({"factory": []}, "factory arguments must be an object"),
        (
            {"model": "tavis_cummings", "emitters": 2, "factory": {"g": "1, 2, 3"}},
            "sequence of length 2",
        ),
    ],
)
def test_factory_arguments_are_rejected_before_import(
    forbid_qutip: None,
    overrides: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_simulator(_selection(**overrides))


@pytest.mark.parametrize("qubits", [16, 40])
def test_ising_qubit_count_is_capped_before_the_factory(
    forbid_qutip: None,
    monkeypatch: pytest.MonkeyPatch,
    qubits: int,
) -> None:
    import shadowsim.cli.run as page_run

    def blocked(*, n_qubits: int, **_kwargs: object) -> None:
        raise AssertionError(f"ising was called with {n_qubits} qubits")

    blocked.__module__ = "shadowsim.models.ising"
    monkeypatch.setattr(page_run.models, "ising", blocked)
    with pytest.raises(ValueError, match="at most 15"):
        build_simulator(_selection(qubits=qubits))


def test_factory_kwargs_reject_a_non_object() -> None:
    with pytest.raises(ValueError, match="factory arguments must be an object"):
        _factory_kwargs([], [])


def test_integer_fields_use_the_catalog_minimum() -> None:
    counted = {"name": "n_sites", "label": "Sites", "kind": "integer", "default": "1", "minimum": 2}
    assert _factory_kwargs([counted], {"n_sites": "3"}) == {"n_sites": 3}
    with pytest.raises(ValueError, match="n_sites must be an integer of at least 2"):
        _factory_kwargs([counted], {"n_sites": 1})
    for minimum in (True, "1", None):
        loose = {"name": "n_sites", "label": "Sites", "kind": "integer", "default": "1", "minimum": minimum}
        assert _factory_kwargs([loose], {"n_sites": 1}) == {"n_sites": 1}
    omitted = {"name": "n_sites", "label": "Sites", "kind": "integer", "default": "1"}
    assert _factory_kwargs([omitted], {"n_sites": 4}) == {"n_sites": 4}


def test_a_factory_without_qubit_count_is_rejected_before_it_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    import shadowsim.cli.run as page_run

    def plain(*, omega_c: float = 1.0) -> None:
        raise AssertionError("plain was built")

    plain.__module__ = "shadowsim.models.jaynes_cummings"
    monkeypatch.setattr(page_run.models, "jaynes_cummings", plain)
    with pytest.raises(ValueError, match="does not report a qubit count"):
        _model("jaynes_cummings", {})


def test_ising_accepts_fifteen_qubits() -> None:
    model = _model("ising", {"n_qubits": 15})
    assert model.num_qubits == 15


@pytest.mark.qutip
@pytest.mark.parametrize("model_id", ["tavis_cummings", "tavis_cummings_hubbard"])
def test_tavis_cummings_sizes_from_the_emitter_count(model_id: str) -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(
        _selection(model=model_id, emitters=2, basis="0000", time_steps=2),
    )
    assert simulator.num_qubits == 4
    assert simulator.initial_state.get_num_qubits() == 4


@pytest.mark.qutip
def test_tavis_cummings_hubbard_sizes_from_cavities_and_hopping() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(
        _selection(model="tavis_cummings_hubbard", cavities=2, emitters=1, nu=1.5, basis="000000", time_steps=2),
    )
    assert simulator.num_qubits == 6
    assert len(simulator.hamiltonians) == 7


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"cavities": 0}, "n_cavities must be an integer of at least 1"),
        ({"cavities": True}, "n_cavities must be an integer of at least 1"),
        ({"nu": "nope"}, "nu must be a real number"),
        ({"nu": True}, "nu must be a real number"),
        ({"nu": []}, "nu must be a real number"),
        ({"nu": "  "}, "nu must be a real number"),
        ({"nu": float("inf")}, "nu must be a real number"),
        ({"cavities": 2, "emitters": 6}, "at most 15 qubits"),
    ],
)
def test_tavis_cummings_hubbard_page_limits(forbid_qutip: None, overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build_simulator(_selection(model="tavis_cummings_hubbard", basis="100", **overrides))


@pytest.mark.qutip
def test_jaynes_cummings_hubbard_sizes_from_cavities_and_hopping() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(
        _selection(model="jaynes_cummings_hubbard", cavities=2, nu=1.5, basis="000000", time_steps=2),
    )
    assert simulator.num_qubits == 6
    assert len(simulator.hamiltonians) == 7


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"cavities": 0}, "n_cavities must be an integer of at least 1"),
        ({"cavities": True}, "n_cavities must be an integer of at least 1"),
        ({"nu": "nope"}, "nu must be a real number"),
        ({"nu": True}, "nu must be a real number"),
        ({"nu": []}, "nu must be a real number"),
        ({"nu": "  "}, "nu must be a real number"),
        ({"nu": float("inf")}, "nu must be a real number"),
        ({"cavities": 6}, "at most 15 qubits"),
    ],
)
def test_jaynes_cummings_hubbard_page_limits(forbid_qutip: None, overrides: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        build_simulator(_selection(model="jaynes_cummings_hubbard", basis="100", **overrides))


def _block_evolution(monkeypatch: pytest.MonkeyPatch, qutip_simulator: types.ModuleType | None = None) -> None:
    """Fail the test if a check evolves the system."""

    def blocked(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("simulate was called")

    monkeypatch.setattr("shadowsim.simulators.simulator.Simulator.simulate", blocked)
    monkeypatch.setattr("shadowsim.benchmarking.benchmark.Benchmark.run", blocked)
    if qutip_simulator is not None:
        monkeypatch.setattr(qutip_simulator.QutipSimulator, "simulate", blocked)


@pytest.mark.qutip
@pytest.mark.parametrize(
    ("model_id", "overrides", "qubits"),
    [
        ("tavis_cummings_hubbard", {"cavities": 2, "emitters": 1, "nu": 1.5, "basis": "000000"}, 6),
        ("jaynes_cummings_hubbard", {"cavities": 2, "nu": 1.5, "basis": "000000"}, 6),
    ],
)
def test_check_page_returns_the_built_qubit_count(
    monkeypatch: pytest.MonkeyPatch,
    model_id: str,
    overrides: dict[str, object],
    qubits: int,
) -> None:
    pytest.importorskip("qutip")
    from shadowsim.simulators import qutip_simulator

    _block_evolution(monkeypatch, qutip_simulator)
    if model_id == "tavis_cummings_hubbard":
        built = tavis_cummings_hubbard(n_cavities=2, n_emitters=1, nu=1.5)
    else:
        built = jaynes_cummings_hubbard(n_cavities=2, nu=1.5)
    assert check_page(_selection(model=model_id, time_steps=2, **overrides)) == {
        "qubits": qubits,
        "measurements": [{"label": item.label, "qubits": list(item.qubits)} for item in built.measurements],
    }


@pytest.mark.qutip
def test_check_page_leaves_catalog_measurements_off_an_added_hamiltonian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("qutip")
    from shadowsim.simulators import qutip_simulator

    _block_evolution(monkeypatch, qutip_simulator)
    assert check_page(_added(time_steps=2)) == {"qubits": 1}


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"model": "tavis_cummings", "emitters": 14, "basis": "100"},
            "at most 15 qubits",
        ),
        ({"factory": {"edges": "0-0"}}, "self-loop"),
        (
            {"model": "jaynes_cummings_hubbard", "cavities": 6, "basis": "100"},
            "at most 15 qubits",
        ),
    ],
)
def test_check_page_rejects_emitter_count_edges_and_qubit_cap(
    forbid_qutip: None,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object],
    match: str,
) -> None:
    _block_evolution(monkeypatch)
    with pytest.raises(ValueError, match=match):
        check_page(_selection(**overrides))


@pytest.mark.parametrize("model_id", ["tavis_cummings", "tavis_cummings_hubbard"])
@pytest.mark.parametrize(
    ("emitters", "match"),
    [
        (0, "n_emitters must be an integer of at least 1"),
        (True, "n_emitters must be an integer of at least 1"),
        ("nope", "n_emitters must be an integer of at least 1"),
        (14, "at most 15 qubits"),
    ],
)
def test_tavis_emitter_count_is_rejected_before_import(
    forbid_qutip: None,
    model_id: str,
    emitters: object,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_simulator(_selection(model=model_id, emitters=emitters, basis="100"))


@pytest.mark.parametrize("model_id", ["tavis_cummings", "tavis_cummings_hubbard"])
def test_tavis_emitter_count_must_match_the_state(forbid_qutip: None, model_id: str) -> None:
    with pytest.raises(ValueError, match=r"qubit count \(4\)"):
        build_simulator(_selection(model=model_id, emitters=2, basis="000"))


def test_basis_bit_string_selects_that_state() -> None:
    state = _initial_state("basis", 2, "01")
    vector = state.to_numpy().reshape(-1)
    assert vector.shape == (4,)
    assert vector[1] == 1
    assert _initial_state("basis", 15, "1" * 15).get_num_qubits() == 15


@pytest.mark.parametrize(
    ("basis", "qubits", "match"),
    [
        (None, 2, "0 and 1"),
        ("", 2, "0 and 1"),
        ("2", 2, "0 and 1"),
        ("10 ", 2, "0 and 1"),
        ("1" * 16, 16, "15"),
        ("101", 2, "qubit count"),
    ],
)
def test_basis_bit_string_rejects_bad_input(basis: object, qubits: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _initial_state("basis", qubits, basis)


def test_gray_bit_string_prepares_the_gray_state() -> None:
    vector = _initial_state("gray", 3, "101").to_numpy().reshape(-1)
    assert vector.shape == (8,)
    assert vector[7] == 1


def test_gray_bit_string_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="0 and 1"):
        _initial_state("gray", 3, "102")
    with pytest.raises(ValueError, match="qubit count"):
        _initial_state("gray", 2, "101")


def test_angle_list_prepares_one_rotation_per_qubit() -> None:
    vector = _initial_state("angle", 1, [math.pi / 2]).to_numpy().reshape(-1)
    assert vector[0] == pytest.approx(math.cos(math.pi / 4))
    assert vector[1] == pytest.approx(math.sin(math.pi / 4))


def test_angle_list_rejects_the_wrong_length() -> None:
    with pytest.raises(ValueError, match="angles must be 2"):
        _initial_state("angle", 2, [0.0])


def test_amplitude_list_pads_to_the_model_qubit_count() -> None:
    state = _initial_state("amplitude", 2, [1.0, 0.5, 0.25])
    assert state.get_num_qubits() == 2
    with pytest.raises(ValueError, match="prepares 1 qubit"):
        _initial_state("amplitude", 2, [1.0])
    with pytest.raises(ValueError, match="non-zero"):
        _initial_state("amplitude", 1, [0.0])


def test_initial_state_rejects_an_unknown_id() -> None:
    with pytest.raises(ValueError, match="unknown initial state"):
        _initial_state("nope", 2)


@pytest.mark.qutip
def test_pauli_measurement_records_one_curve_per_qubit() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(_pair(measure="x", time_steps=2))
    assert len(simulator.observables) == 2


def test_measure_sites_rejects_an_empty_list() -> None:
    with pytest.raises(ValueError, match="measured qubits"):
        build_simulator(_pair(sites=[], time_steps=2))


def test_measure_sites_rejects_an_index_past_the_model() -> None:
    with pytest.raises(ValueError, match="indexes from 0 to 1"):
        build_simulator(_pair(sites=[2], time_steps=2))


def test_an_added_hamiltonian_rejects_model_measurements(forbid_qutip: None) -> None:
    with pytest.raises(ValueError, match="added Hamiltonian"):
        build_simulator(_added(measure="model"))


def test_model_measurements_must_match_observables() -> None:
    from dataclasses import replace

    broken = replace(ising(n_qubits=2), measurements=ising(n_qubits=2).measurements[:1])
    with pytest.raises(ValueError, match="do not match"):
        _model_records(broken)


@pytest.mark.qutip
def test_tavis_cummings_records_factory_labels() -> None:
    pytest.importorskip("qutip")
    payload = run_page(_selection(model="tavis_cummings", basis="100", time_steps=2, then="plot"))
    assert payload["labels"] == ["cavity population on 0, 1", "P(1) on 2"]
    observables = payload["observables"]
    assert isinstance(observables, list)
    assert len(observables) == len(tavis_cummings().e_ops)


@pytest.mark.qiskit
def test_a_factory_model_is_measured_in_z() -> None:
    pytest.importorskip("qiskit")
    simulator = build_simulator(_selection(simulator="splitjmatrix", model="tavis_cummings", basis="100", time_steps=2))
    assert simulator.basis == "Z" * simulator.num_qubits


@pytest.mark.qutip
def test_pauli_subset_records_the_selected_qubit() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(_pair(sites=[1], time_steps=2))
    assert len(simulator.observables) == 1
    assert simulator.observables[0].name == "IZ"


@pytest.mark.qutip
def test_integral_float_settings_build_the_simulator() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(_selection(qubits=2.0, total=0.5, time_steps=2))
    assert simulator.num_qubits == 2
    assert simulator.total_time == 0.5


@pytest.mark.qutip
def test_then_does_not_change_the_simulator() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(_selection(then="plot", time_steps=2))
    assert simulator.id == "qutip_simulator"
    assert simulator.num_qubits == 2


def test_paths_inside_the_output_directory_are_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "results"
    with pytest.raises(ValueError, match="unknown simulator"):
        run_page(_selection(simulator="nope", then="save", save_path="results/run1"), output_root=root)
    with pytest.raises(ValueError, match="unknown simulator"):
        run_page(_selection(simulator="nope", then="save", save_path=str(root / "nested")), output_root=root)
    with pytest.raises(ValueError, match="unknown simulator"):
        run_page(_selection(simulator="nope", then="export", export_path="results"), output_root=root)
    with pytest.raises(ValueError, match="unknown simulator"):
        run_page(
            _selection(simulator="nope", then="export", export_path=str(root / "metrics.json")),
            output_root=root,
        )


def test_paths_outside_the_output_directory_are_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = (tmp_path / "results").resolve()
    outside = tmp_path.parent / "outside"
    with pytest.raises(ValueError, match="save path must stay under"):
        run_page(_selection(then="save", save_path="results/../../outside"), output_root=root)
    with pytest.raises(ValueError, match="save path must stay under"):
        run_page(_selection(then="save", save_path=str(outside)), output_root=root)
    with pytest.raises(ValueError, match="export path must stay under"):
        run_page(_selection(then="export", export_path="results/../../outside"), output_root=root)
    with pytest.raises(ValueError, match="export path must stay under"):
        run_page(_selection(then="export", export_path=str(outside / "metrics.json")), output_root=root)


def test_a_symlink_that_leaves_the_output_directory_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "results"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / "metrics.json").symlink_to(outside / "metrics.json")
    resolved = root.resolve()
    with pytest.raises(ValueError, match="save path must stay under"):
        run_page(_selection(then="save", save_path="results/link"), output_root=resolved)
    with pytest.raises(ValueError, match="export path must stay under"):
        run_page(_selection(then="export", export_path="results/metrics.json"), output_root=resolved)


def test_save_rejects_an_empty_path() -> None:
    with pytest.raises(ValueError, match="save path"):
        run_page(_selection(then="save", save_path="  "))


@pytest.mark.qutip
def test_save_writes_the_result(tmp_path: Path) -> None:
    pytest.importorskip("qutip")
    destination = tmp_path / "custom"
    payload = run_page(_selection(then="save", save_path=str(destination), time_steps=2))
    assert payload["saved"] == [str(destination)]
    assert (destination / "times.npy").is_file()
    assert (destination / "observables.npz").is_file()
    assert (destination / "meta.json").is_file()


@pytest.mark.qutip
def test_save_uses_the_default_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("qutip")
    monkeypatch.chdir(tmp_path)
    payload = run_page(_selection(then="save", time_steps=2))
    assert payload["saved"] == [str(Path("results") / "run1")]
    assert (tmp_path / "results" / "run1" / "meta.json").is_file()


@pytest.mark.qutip
def test_save_writes_each_benchmark_result(tmp_path: Path) -> None:
    pytest.importorskip("qutip")
    destination = tmp_path / "bench"
    payload = run_page(
        _selection(
            then="save",
            save_path=str(destination),
            simulators=[
                {"simulator": "qutip", "time_steps": 2},
                {"simulator": "qutip", "time_steps": 2},
            ],
        )
    )
    assert payload["saved"] == [str(destination / "sim_1"), str(destination / "sim_2")]
    assert (destination / "sim_1" / "meta.json").is_file()
    assert (destination / "sim_2" / "meta.json").is_file()


def test_export_rejects_an_empty_path() -> None:
    with pytest.raises(ValueError, match="export path"):
        run_page(_selection(then="export", export_path="  "))


@pytest.mark.qutip
def test_export_writes_resource_metrics(tmp_path: Path) -> None:
    pytest.importorskip("qutip")
    destination = tmp_path / "metrics"
    payload = run_page(_selection(then="export", export_path=str(destination), time_steps=2))
    written = list(destination.glob("resource_metrics_*.json"))
    assert len(written) == 1
    assert payload["exported"] == str(written[0])
    assert "saved" not in payload
    body = json.loads(written[0].read_text())
    assert "errors" not in body
    record = body["resources"][0]
    assert record["simulator_id"] == "qutip_simulator"
    assert isinstance(record["wall_time_s"], float)
    assert record["shots_per_job"] is None
    assert record["num_jobs"] is None
    assert record["total_shots"] is None
    assert record["depth"] == "N/A"
    assert record["width"] == "N/A"
    assert record["gate_count"] == "N/A"
    assert record["t_count"] == "N/A"
    assert record["toffoli_count"] == "N/A"


@pytest.mark.qutip
def test_export_writes_a_json_file(tmp_path: Path) -> None:
    pytest.importorskip("qutip")
    destination = tmp_path / "metrics.json"
    payload = run_page(_selection(then="export", export_path=str(destination), time_steps=2))
    assert payload["exported"] == str(destination)
    assert json.loads(destination.read_text())["resources"][0]["simulator_id"] == "qutip_simulator"


@pytest.mark.qutip
def test_export_uses_the_results_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("qutip")
    monkeypatch.chdir(tmp_path)
    payload = run_page(_selection(then="export", time_steps=2))
    written = list((tmp_path / "results").glob("resource_metrics_*.json"))
    assert len(written) == 1
    assert payload["exported"] == str(written[0].relative_to(tmp_path))


@pytest.mark.qutip
def test_none_paths_use_the_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("qutip")
    monkeypatch.chdir(tmp_path)
    payload = run_page(_selection(thens=["save", "export"], save_path=None, export_path=None, time_steps=2))
    assert payload["saved"] == [str(Path("results") / "run1")]
    written = list((tmp_path / "results").glob("resource_metrics_*.json"))
    assert payload["exported"] == str(written[0].relative_to(tmp_path))


@pytest.mark.qutip
def test_export_writes_benchmark_metrics(tmp_path: Path) -> None:
    pytest.importorskip("qutip")
    destination = tmp_path / "bench-metrics"
    payload = run_page(
        _selection(
            then="export",
            export_path=str(destination),
            simulators=[
                {"simulator": "qutip", "time_steps": 2},
                {"simulator": "qutip", "time_steps": 2},
            ],
        )
    )
    written = list(destination.glob("benchmark_error_metrics_*.json"))
    assert len(written) == 1
    assert payload["exported"] == str(written[0])
    body = json.loads(written[0].read_text())
    assert body["errors"]
    assert len(body["resources"]) == 2


@pytest.mark.qutip
def test_export_writes_benchmark_metrics_to_a_json_file(tmp_path: Path) -> None:
    pytest.importorskip("qutip")
    destination = tmp_path / "bench.json"
    payload = run_page(
        _selection(
            then="export",
            export_path=str(destination),
            simulators=[
                {"simulator": "qutip", "time_steps": 2},
                {"simulator": "qutip", "time_steps": 2},
            ],
        )
    )
    assert payload["exported"] == str(destination)
    assert json.loads(destination.read_text())["errors"]


@pytest.mark.qutip
def test_write_page_saves_a_retained_result_without_simulating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("qutip")
    retain = tmp_path / "retain"
    destination = tmp_path / "written"
    selection = _selection(time_steps=2, thens=[])
    payload = run_page(selection, retain_to=retain)
    assert (retain / "meta.json").is_file()
    assert "saved" not in payload
    retained = RetainedRun(
        directory=retain,
        document=simulation_body(selection),
        resources=list(payload["resources"]),
    )

    def forbid_simulate(self: object) -> None:
        raise AssertionError("simulate")

    monkeypatch.setattr("shadowsim.simulators.simulator.Simulator.simulate", forbid_simulate)
    written = write_page(
        _selection(then="save", save_path=str(destination), time_steps=2),
        retained,
    )
    assert written["saved"] == [str(destination)]
    assert (destination / "times.npy").is_file()
    assert (destination / "observables.npz").is_file()
    assert (destination / "meta.json").is_file()


def test_write_page_keeps_states_and_counts(tmp_path: Path) -> None:
    retain = tmp_path / "retain"
    destination = tmp_path / "written"
    result = SimulationResult(
        times=np.array([0.0, 1.0]),
        observables=[np.array([0.25, 0.5])],
        states=[np.array([1.0, 0.0], dtype=np.complex128)],
        counts=[{"0": 1}, {"1": 1}],
        algorithm="crafted",
        seed=7,
    )
    result.save(retain)
    retained = RetainedRun(
        directory=retain,
        document=simulation_body(_selection(time_steps=2)),
        resources=[{"simulator_id": "crafted", "wall_time_s": 0.1}],
    )
    written = write_page(
        _selection(then="save", save_path=str(destination), time_steps=2),
        retained,
    )
    assert written["saved"] == [str(destination)]
    loaded = SimulationResult.load(destination)
    assert loaded.states is not None
    assert len(loaded.states) == 1
    assert loaded.counts == [{"0": 1}, {"1": 1}]
    assert loaded.seed == 7


@pytest.mark.qutip
def test_write_page_writes_benchmark_results_and_metrics(tmp_path: Path) -> None:
    pytest.importorskip("qutip")
    retain = tmp_path / "retain"
    destination = tmp_path / "bench"
    metrics = tmp_path / "bench.json"
    selection = _selection(
        simulators=[
            {"simulator": "qutip", "time_steps": 2},
            {"simulator": "qutip", "time_steps": 2},
        ]
    )
    payload = run_page(selection, retain_to=retain)
    assert (retain / "sim_1" / "meta.json").is_file()
    assert (retain / "sim_2" / "meta.json").is_file()
    retained = RetainedRun(
        directory=retain,
        document=simulation_body(selection),
        resources=list(payload["resources"]),
        errors=list(payload["errors"]),
    )
    written = write_page(
        {
            **selection,
            "actions": {
                "ids": ["save", "export"],
                "save_path": str(destination),
                "export_path": str(metrics),
            },
        },
        retained,
    )
    assert written["saved"] == [str(destination / "sim_1"), str(destination / "sim_2")]
    assert written["exported"] == str(metrics)
    body = json.loads(metrics.read_text())
    assert body["errors"]
    assert len(body["resources"]) == 2


@pytest.mark.qutip
def test_write_page_rejects_a_different_model(tmp_path: Path) -> None:
    pytest.importorskip("qutip")
    retain = tmp_path / "retain"
    payload = run_page(_selection(time_steps=2), retain_to=retain)
    retained = RetainedRun(
        directory=retain,
        document=simulation_body(_selection(time_steps=2)),
        resources=list(payload["resources"]),
    )
    with pytest.raises(RetainedRunMismatch, match="does not match"):
        write_page(
            _selection(then="save", save_path=str(tmp_path / "out"), time_steps=3),
            retained,
        )


def test_write_page_rejects_a_path_outside_the_output_directory(tmp_path: Path) -> None:
    root = tmp_path / "results"
    root.mkdir()
    retain = tmp_path / "retain"
    result = SimulationResult(
        times=np.array([0.0, 1.0]),
        observables=[np.array([0.25, 0.5])],
        algorithm="crafted",
    )
    result.save(retain)
    retained = RetainedRun(
        directory=retain,
        document=simulation_body(_selection(time_steps=2)),
        resources=[{"simulator_id": "crafted", "wall_time_s": 0.1}],
    )
    with pytest.raises(ValueError, match="save path must stay under"):
        write_page(
            _selection(then="save", save_path=str(tmp_path / "outside"), time_steps=2),
            retained,
            output_root=root,
        )


def test_write_page_exports_resource_metrics_to_a_directory(tmp_path: Path) -> None:
    retain = tmp_path / "retain"
    destination = tmp_path / "metrics"
    result = SimulationResult(
        times=np.array([0.0, 1.0]),
        observables=[np.array([0.25, 0.5])],
        algorithm="crafted",
    )
    result.save(retain)
    resources = [{"simulator_id": "crafted", "wall_time_s": 0.1}]
    retained = RetainedRun(
        directory=retain,
        document=simulation_body(_selection(time_steps=2)),
        resources=resources,
    )
    written = write_page(
        _selection(then="export", export_path=str(destination), time_steps=2),
        retained,
    )
    assert "saved" not in written
    exported = Path(str(written["exported"]))
    assert exported.parent == destination
    assert exported.name.startswith("resource_metrics_")
    assert json.loads(exported.read_text()) == {"resources": resources}


def test_write_page_rejects_missing_retained_results(tmp_path: Path) -> None:
    retain = tmp_path / "retain"
    retain.mkdir()
    retained = RetainedRun(
        directory=retain,
        document=simulation_body(_selection(time_steps=2)),
        resources=[{"simulator_id": "crafted", "wall_time_s": 0.1}],
    )
    with pytest.raises(FileNotFoundError, match="retained results are missing"):
        write_page(
            _selection(then="save", save_path=str(tmp_path / "out"), time_steps=2),
            retained,
        )


@pytest.mark.qutip
def test_benchmark_requires_a_recorded_result(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("qutip")
    monkeypatch.setattr("shadowsim.cli.run.Benchmark.run", lambda self: None)
    with pytest.raises(ValueError, match="Results are not available"):
        run_page(
            _selection(
                simulators=[
                    {"simulator": "qutip", "time_steps": 2},
                    {"simulator": "qutip", "time_steps": 2},
                ]
            )
        )


@pytest.mark.qutip
def test_duplicate_measure_sites_are_kept_once() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(_pair(sites=[0, 0], time_steps=2))
    assert len(simulator.observables) == 1


@pytest.mark.qiskit
def test_export_counts_shots_for_a_circuit_simulator(tmp_path: Path) -> None:
    pytest.importorskip("qiskit_aer")
    destination = tmp_path / "metrics.json"
    payload = run_page(
        _selection(
            simulator="trotterization",
            then="export",
            export_path=str(destination),
            time_steps=2,
            num_steps=1,
            shots=4,
        )
    )
    record = json.loads(destination.read_text())["resources"][0]
    assert record["shots_per_job"] == 4
    assert record["num_jobs"] == 2
    assert record["total_shots"] == 8
    assert record["width"] == 2
    assert isinstance(record["depth"], int)
    assert isinstance(record["gate_count"], int)
    assert record["depth"] > 0
    assert record["gate_count"] > 0
    assert record["t_count"] == 0
    assert record["toffoli_count"] == 0
    assert payload["resources"] == [record]
    assert payload["labels"] == ["expectation on 0", "expectation on 1"]


def test_thens_overrides_a_single_then() -> None:
    with pytest.raises(ValueError, match="export path"):
        run_page(_selection(then="save", thens=["export"], export_path="  "))


@pytest.mark.qutip
def test_save_and_export_run_together(tmp_path: Path) -> None:
    pytest.importorskip("qutip")
    destination = tmp_path / "both"
    metrics = tmp_path / "metrics.json"
    payload = run_page(
        _selection(
            thens=["plot", "save", "export"],
            save_path=str(destination),
            export_path=str(metrics),
            time_steps=2,
        )
    )
    assert payload["saved"] == [str(destination)]
    assert payload["exported"] == str(metrics)
    assert (destination / "meta.json").is_file()
    body = json.loads(metrics.read_text())
    assert body["resources"][0]["simulator_id"] == "qutip_simulator"
    assert "times" in payload


def _request(method: str, path: str, body: bytes | None = None) -> tuple[int, bytes]:
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    headers = {"Content-Type": "application/json"} if body is not None else {}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers=headers,
        method=method,
    )
    try:
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
    finally:
        thread.join(timeout=60)
        server.server_close()


def _post(body: bytes, *, path: str = "/runs") -> tuple[int, bytes]:
    return _request("POST", path, body)


def test_post_runs_rejects_a_selection() -> None:
    status, body = _post(json.dumps(_selection(simulator="nope")).encode())
    payload = json.loads(body)
    assert status == 400
    assert "unknown simulator" in payload["error"]


@pytest.mark.qiskit
def test_pauli_propagation_builds_a_trotter_run() -> None:
    pytest.importorskip("qiskit")
    simulator = build_simulator(
        _selection(
            simulator="trotterization",
            backend="paulipropagation",
            time_steps=2,
            num_steps=1,
            shots=0,
        )
    )
    assert simulator.circuit_backend.name == "pauli_propagation"
    assert simulator.circuit_backend.max_weight == math.inf
    assert simulator.circuit_backend.min_abs_coeff == 1e-10
    assert not hasattr(simulator.circuit_backend, "shots")
    record = _resource_record(simulator, 0.2)
    assert record["depth"] == "N/A"
    assert record["width"] == "N/A"
    assert record["gate_count"] == "N/A"
    assert record["t_count"] == "N/A"
    assert record["toffoli_count"] == "N/A"


@pytest.mark.qiskit
def test_pauli_propagation_uses_posted_truncation() -> None:
    pytest.importorskip("qiskit")
    simulator = build_simulator(
        _selection(
            simulator="trotterization",
            backend="paulipropagation",
            time_steps=2,
            num_steps=1,
            max_weight="4",
            min_abs_coeff="1e-8",
        )
    )
    assert simulator.circuit_backend.max_weight == 4
    assert simulator.circuit_backend.min_abs_coeff == 1e-8
    with pytest.raises(ValueError, match="max weight"):
        build_simulator(
            _selection(
                simulator="trotterization",
                backend="paulipropagation",
                time_steps=2,
                max_weight="-1",
            )
        )


@pytest.mark.qiskit
def test_pauli_propagation_checks_every_posted_truncation() -> None:
    pytest.importorskip("qiskit")
    posted = dict(simulator="trotterization", backend="paulipropagation", time_steps=2, num_steps=1)
    simulator = build_simulator(_selection(**posted, max_weight=4, min_abs_coeff=1e-8))
    assert simulator.circuit_backend.max_weight == 4
    assert simulator.circuit_backend.min_abs_coeff == 1e-8
    unlimited = build_simulator(_selection(**posted, max_weight=" infinity ", min_abs_coeff="0"))
    assert unlimited.circuit_backend.max_weight == math.inf
    assert unlimited.circuit_backend.min_abs_coeff == 0.0
    for overrides, message in (
        ({"max_weight": ""}, "max weight"),
        ({"max_weight": "nope"}, "max weight"),
        ({"min_abs_coeff": "inf"}, "min coefficient"),
        ({"min_abs_coeff": "nan"}, "min coefficient"),
    ):
        with pytest.raises(ValueError, match=message):
            build_simulator(_selection(**posted, **overrides))
    for overrides, message in (
        ({"max_weight": True}, "max weight"),
        ({"min_abs_coeff": None}, "min coefficient"),
    ):
        with pytest.raises(TypeError, match=message):
            build_simulator(_selection(**posted, **overrides))


@pytest.mark.qiskit
def test_pauli_propagation_rejects_split_j() -> None:
    pytest.importorskip("qiskit")
    with pytest.raises(ValueError, match="shot budget"):
        build_simulator(_selection(simulator="splitjmatrix", backend="paulipropagation", time_steps=2))


@pytest.mark.qiskit
def test_qulacs_rejects_split_j() -> None:
    pytest.importorskip("qiskit")
    with pytest.raises(ValueError, match="shot budget"):
        build_simulator(_selection(simulator="splitjmatrix", backend="qulacs", time_steps=2))


@pytest.mark.qiskit
def test_cirq_rejects_split_j() -> None:
    pytest.importorskip("qiskit")
    with pytest.raises(ValueError, match="shot budget"):
        build_simulator(_selection(simulator="splitjmatrix", backend="cirq", time_steps=2))


@pytest.mark.qiskit
def test_aer_uses_posted_basis_gates() -> None:
    pytest.importorskip("qiskit_aer")
    posted = {"simulator": "trotterization", "time_steps": 2, "num_steps": 1}
    assert build_simulator(_selection(**posted)).circuit_backend.basis_gates is None
    assert build_simulator(_selection(**posted, basis_gates="  ")).circuit_backend.basis_gates is None
    named = build_simulator(_selection(**posted, basis_gates="RX, ry, rx, cx"))
    assert named.circuit_backend.basis_gates == ("rx", "ry", "cx")
    listed = build_simulator(_selection(**posted, basis_gates=["u", "cx"]))
    assert listed.circuit_backend.basis_gates == ("u", "cx")
    with pytest.raises(ValueError, match=r"^Unknown gate foo\.$"):
        build_simulator(_selection(**posted, basis_gates="foo"))
    with pytest.raises(ValueError, match=r"^Enter at least one gate\.$"):
        build_simulator(_selection(**posted, basis_gates=",,,"))
    with pytest.raises(ValueError, match="sequence of gate names"):
        build_simulator(_selection(**posted, basis_gates=1))
    with pytest.raises(ValueError, match="sequence of gate names"):
        build_simulator(_selection(**posted, basis_gates=["cx", 1]))


@pytest.mark.qiskit
def test_aer_posted_basis_that_cannot_compile_is_a_value_error() -> None:
    pytest.importorskip("qiskit")
    pytest.importorskip("qiskit_aer")
    from qiskit import QuantumCircuit

    simulator = build_simulator(
        _selection(simulator="trotterization", time_steps=2, num_steps=1, basis_gates="x, y, z")
    )
    circuit = QuantumCircuit(1)
    circuit.t(0)
    from shadowsim.backends.circuit import from_qiskit

    with pytest.raises(ValueError, match=r"^Cannot compile .+ into x, y, and z\.$"):
        simulator.circuit_backend.t_count(from_qiskit(circuit))


@pytest.mark.qiskit
def test_pauli_propagation_ignores_basis_gates() -> None:
    pytest.importorskip("qiskit")
    simulator = build_simulator(
        _selection(
            simulator="trotterization",
            backend="paulipropagation",
            time_steps=2,
            num_steps=1,
            basis_gates="foo",
        )
    )
    assert simulator.circuit_backend.name == "pauli_propagation"


@pytest.mark.qiskit
@pytest.mark.parametrize("simulator_id", ["trotterization", "splitjmatrix"])
def test_circuit_simulator_runs_ising_on_aer(simulator_id: str) -> None:
    pytest.importorskip("qiskit_aer")
    simulator = build_simulator(_selection(simulator=simulator_id))
    assert simulator.time_steps == 11
    assert simulator.num_steps == 4
    assert simulator.circuit_backend.shots == 256
    assert simulator.seed == 0
    simulator.simulate()
    result = _measured_result(simulator, _selection(simulator=simulator_id))
    assert len(result.times) == 11
    assert len(result.observables) == 2
    assert all(len(curve) == 11 for curve in result.observables)


@pytest.mark.qiskit
def test_trotterization_rejects_an_open_model() -> None:
    pytest.importorskip("qiskit")
    with pytest.raises(ValueError, match="closed-system"):
        build_simulator(_selection(simulator="trotterization", model="tavis_cummings", basis="100"))


@pytest.mark.qiskit
def test_shot_parameters_are_validated() -> None:
    pytest.importorskip("qiskit")
    with pytest.raises(ValueError, match="shots"):
        build_simulator(_selection(simulator="splitjmatrix", shots=0))
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        build_simulator(_selection(simulator="trotterization", order=3))
    with pytest.raises(ValueError, match="seed must be an integer"):
        build_simulator(_selection(simulator="trotterization", seed="nope"))


@pytest.mark.qutip
def test_qutip_time_steps_come_from_the_selection() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(_selection(time_steps="4"))
    assert simulator.time_steps == 4


@pytest.mark.qiskit
def test_circuit_simulator_records_counts_and_measures_the_selected_qubit() -> None:
    pytest.importorskip("qiskit_aer")
    selection = _pair(simulator="trotterization", sites=[0], time_steps=2)
    simulator = build_simulator(selection)
    assert simulator.basis == "Z" * simulator.num_qubits
    assert simulator.simulate().observables == []
    result = _measured_result(simulator, selection)
    assert result.metadata["measurements"] == [
        {"qubits": [0], "expression": '(counts["0"] - counts["1"]) / shots', "label": "expectation on 0"}
    ]


@pytest.mark.qiskit
def test_split_j_reads_system_qubits_without_an_ancilla_offset() -> None:
    pytest.importorskip("qiskit_aer")
    selection = _selection(simulator="splitjmatrix", sites=[0, 1], time_steps=1)
    simulator = build_simulator(selection)
    simulator.simulate()
    result = _measured_result(simulator, selection)
    assert [item["qubits"] for item in result.metadata["measurements"]] == [[0], [1]]
    np.testing.assert_allclose(np.array(result.observables), [[-1.0], [1.0]])


@pytest.mark.qiskit
def test_counts_measurement_evaluates_the_expression_on_aer() -> None:
    pytest.importorskip("qiskit_aer")
    selection = _pair(
        simulator="trotterization",
        measure="counts",
        sites=[1, 0],
        expression='counts["01"] / shots',
        time_steps=1,
    )
    simulator = build_simulator(selection)
    simulator.simulate()
    result = _measured_result(simulator, selection)
    assert result.metadata["measurements"] == [
        {"qubits": [1, 0], "expression": 'counts["01"] / shots', "label": 'counts["01"] / shots'}
    ]
    np.testing.assert_allclose(result.observables[0], [1.0])


def test_counts_measurement_rejects_an_observables_simulator() -> None:
    selection = _added(measure="counts", sites=[0], expression='counts["1"] / shots', simulator="qutip")
    with pytest.raises(ValueError, match="QuTiP returns Pauli expectations"):
        build_simulator(selection)


@pytest.mark.qiskit
def test_counts_measurement_rejects_a_backend_without_shots() -> None:
    pytest.importorskip("qiskit")
    selection = _added(
        measure="counts",
        sites=[0],
        expression='counts["1"] / shots',
        simulator="trotterization",
        backend="paulipropagation",
    )
    with pytest.raises(ValueError, match="PauliPropagation returns Pauli"):
        build_simulator(selection)


@pytest.mark.parametrize(
    ("expression", "message"),
    [
        (None, "needs an expression"),
        ('counts["11"] / shots', "1 characters"),
        ("__import__('os')", "cannot use"),
    ],
)
def test_counts_measurement_rejects_a_bad_expression(expression: object, message: str) -> None:
    selection = _added(measure="counts", simulator="trotterization", sites=[0], expression=expression)
    with pytest.raises(ValueError, match=message):
        build_simulator(selection)


@pytest.mark.qutip
def test_qutip_result_is_already_measured() -> None:
    pytest.importorskip("qutip")
    selection = _selection(time_steps=2)
    simulator = build_simulator(selection)
    with pytest.raises(ValueError, match="Results are not available"):
        _measured_result(simulator, selection)
    simulated = simulator.simulate()
    assert _measured_result(simulator, selection) is simulated


@pytest.mark.qiskit
def test_hybrid_wml_ignores_trotter_settings() -> None:
    pytest.importorskip("qiskit_aer")
    simulator = build_simulator(
        _selection(
            simulator="hybridwml",
            time_steps=2,
            num_steps=3,
            trotter_depth=0,
            order=3,
            shots=16,
            seed=4,
        )
    )
    assert simulator.num_steps == 3
    assert simulator.seed == 4
    assert simulator.circuit_backend.shots == 16
    assert not hasattr(simulator, "trotter_depth")
    assert not hasattr(simulator, "order")


@pytest.mark.qiskit
@pytest.mark.parametrize("simulator_id", ["trotterization", "splitjmatrix"])
def test_circuit_parameters_come_from_the_selection(simulator_id: str) -> None:
    pytest.importorskip("qiskit_aer")
    simulator = build_simulator(
        _selection(
            simulator=simulator_id,
            time_steps=2,
            num_steps=2,
            trotter_depth=2,
            shots=32,
            seed=-3,
            order=2,
        )
    )
    assert simulator.time_steps == 2
    assert simulator.num_steps == 2
    assert simulator.trotter_depth == 2
    assert simulator.circuit_backend.shots == 32
    assert simulator.seed == -3
    assert simulator.order == 2


def test_observable_labels_name_each_measured_qubit() -> None:
    assert _observable_labels({"id": "z", "sites": [0, 1]}, 2) == ["⟨Z⟩ on 0", "⟨Z⟩ on 1"]
    assert _observable_labels({"id": "x", "sites": [1]}, 2) == ["⟨X⟩ on 1"]
    assert _observable_labels({"id": "y", "sites": [0]}, 1) == ["⟨Y⟩ on 0"]
    counts = {"id": "counts", "sites": [0, 1], "expression": ' counts["01"] / shots '}
    assert _observable_labels(counts, 2) == ['counts["01"] / shots']
    with pytest.raises(ValueError, match="unknown measurement"):
        _observable_labels({"id": "w", "sites": [0]}, 1)
    with pytest.raises(ValueError, match="unknown measurement"):
        _measurements({"id": "w", "sites": [0]}, 1)


@pytest.mark.qutip
def test_run_payload_names_the_selected_qubits() -> None:
    pytest.importorskip("qutip")
    payload = run_page(_pair(measure="x", sites=[1], time_steps=2, then="plot"))
    assert payload["labels"] == ["⟨X⟩ on 1"]
    rotated = run_page(_pair(measure="y", sites=[1], time_steps=2, then="plot"))
    assert rotated["labels"] == ["⟨Y⟩ on 1"]
    assert isinstance(rotated["observables"], list)
    assert len(rotated["observables"]) == 1
    observables = payload["observables"]
    assert isinstance(observables, list)
    assert len(observables) == 1
    resources = payload["resources"]
    assert isinstance(resources, list)
    assert resources[0]["simulator_id"] == "qutip_simulator"
    assert resources[0]["wall_time_s"] == payload["runtime"]
    assert resources[0]["shots_per_job"] is None


@pytest.mark.qutip
def test_two_simulators_form_a_benchmark() -> None:
    pytest.importorskip("qutip")
    payload = run_page(
        _selection(
            simulators=[
                {"simulator": "qutip", "time_steps": 3},
                {"simulator": "qutip", "time_steps": 3},
            ]
        )
    )
    assert payload["algorithm"] == "benchmark"
    series = payload["series"]
    assert isinstance(series, list)
    assert [item["name"] for item in series] == ["QuTiP#1", "QuTiP#2"]
    assert [item["labels"] for item in series] == [
        ["QuTiP#1 · expectation on 0", "QuTiP#1 · expectation on 1"],
        ["QuTiP#2 · expectation on 0", "QuTiP#2 · expectation on 1"],
    ]
    assert payload["labels"] == ["expectation on 0", "expectation on 1"]
    resources = payload["resources"]
    assert isinstance(resources, list)
    assert [item["simulator_id"] for item in resources] == ["qutip_simulator#1", "qutip_simulator#2"]
    assert [item["title"] for item in resources] == ["QuTiP#1", "QuTiP#2"]
    assert payload["runtime"] == pytest.approx(sum(item["wall_time_s"] for item in resources))
    errors = payload["errors"]
    assert isinstance(errors, list)
    assert errors[0]["challenger_id"] == "qutip_simulator#2"
    assert errors[0]["observables"][0]["linf"] == pytest.approx(0)


@pytest.mark.qiskit
@pytest.mark.pauli_propagation
def test_benchmark_runs_trotter_on_aer_and_pauli_propagation() -> None:
    pytest.importorskip("qiskit_aer")
    from backends.test_pauli_propagation import _pauli_propagation_skip_reason

    reason = _pauli_propagation_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    payload = run_page(
        _selection(
            then="plot",
            simulator="trotterization",
            time_steps=2,
            num_steps=1,
            simulators=[
                {"simulator": "trotterization", "backend": "aer", "shots": 4},
                {"simulator": "trotterization", "backend": "paulipropagation"},
            ],
        )
    )
    assert payload["algorithm"] == "benchmark"
    series = payload["series"]
    assert isinstance(series, list)
    assert [item["name"] for item in series] == ["Trotter#1", "Trotter#2"]
    for item in series:
        observables = item["observables"]
        assert isinstance(observables, list)
        assert len(observables) == 2
        assert all(len(curve) == 2 for curve in observables)
    resources = payload["resources"]
    assert isinstance(resources, list)
    assert [item["simulator_id"] for item in resources] == [
        "trotterization_simulator#1",
        "trotterization_simulator#2",
    ]
    assert [item["title"] for item in resources] == ["Trotter#1", "Trotter#2"]
    assert resources[0]["shots_per_job"] == 4
    assert resources[0]["num_jobs"] == 2
    assert resources[0]["total_shots"] == 8
    assert resources[1]["shots_per_job"] is None
    assert resources[1]["num_jobs"] is None
    assert resources[1]["total_shots"] is None
    assert isinstance(resources[0]["depth"], int)
    assert resources[0]["width"] == 2
    assert isinstance(resources[0]["gate_count"], int)
    assert resources[0]["t_count"] == 0
    assert resources[0]["toffoli_count"] == 0
    assert resources[1]["depth"] == "N/A"
    assert resources[1]["width"] == "N/A"
    assert resources[1]["gate_count"] == "N/A"
    assert resources[1]["t_count"] == "N/A"
    assert resources[1]["toffoli_count"] == "N/A"
    errors = payload["errors"]
    assert isinstance(errors, list)
    assert errors[0]["challenger_id"] == "trotterization_simulator#2"


@pytest.mark.qutip
def test_benchmark_requires_one_time_grid() -> None:
    pytest.importorskip("qutip")
    with pytest.raises(ValueError, match="time grid"):
        run_page(
            _selection(
                simulators=[
                    {"simulator": "qutip", "time_steps": 3},
                    {"simulator": "qutip", "time_steps": 4},
                ]
            )
        )


@pytest.mark.qutip
def test_an_entry_does_not_inherit_another_entrys_time_steps() -> None:
    pytest.importorskip("qutip")
    with pytest.raises(ValueError, match="time grid"):
        run_page(
            _selection(
                then="plot",
                simulators=[
                    {"id": "qutip", "arguments": {"time_steps": 2}, "backend": None},
                    {"id": "qutip", "arguments": {}, "backend": None},
                ],
            )
        )


def test_benchmark_rejects_a_simulator_that_is_not_an_object() -> None:
    with pytest.raises(ValueError, match="each simulator must be an object"):
        run_page(_selection(simulators=["qutip", "qutip"]))


@pytest.mark.qiskit
@pytest.mark.parametrize("simulator_id", ["trotterization", "splitjmatrix"])
def test_circuit_simulator_measures_x_expectation(simulator_id: str) -> None:
    pytest.importorskip("qiskit_aer")
    simulator = build_simulator(_pair(simulator=simulator_id, measure="x", sites=[1]))
    assert simulator.basis == "".join("X" if qubit == 1 else "Z" for qubit in range(simulator.num_qubits))


@pytest.mark.qiskit
@pytest.mark.parametrize("simulator_id", ["trotterization", "splitjmatrix"])
def test_circuit_simulator_measures_y_expectation(simulator_id: str) -> None:
    pytest.importorskip("qiskit_aer")
    simulator = build_simulator(_pair(simulator=simulator_id, measure="y", sites=[1]))
    assert simulator.basis == "".join("Y" if qubit == 1 else "Z" for qubit in range(simulator.num_qubits))


def test_post_runs_rejects_malformed_json() -> None:
    status, body = _post(b"not-json")
    payload = json.loads(body)
    assert status == 400
    assert payload["error"] == "request body must be JSON"


def test_post_runs_rejects_a_json_list() -> None:
    status, body = _post(b"[1]")
    payload = json.loads(body)
    assert status == 400
    assert payload["error"] == "request body must be a JSON object"


def test_read_body_rejects_a_missing_or_invalid_length() -> None:
    stream = BytesIO(b"{}")
    with pytest.raises(ValueError, match="request body must be JSON"):
        _read_body({}, stream)
    with pytest.raises(ValueError, match="request body must be JSON"):
        _read_body({"Content-Length": "nope"}, stream)
    with pytest.raises(ValueError, match="request body must be JSON"):
        _read_body({"Content-Length": "-1"}, stream)
    with pytest.raises(ValueError, match="request body must be JSON"):
        _read_body({"Content-Length": ["4"]}, stream)


def test_read_body_rejects_an_oversize_claim_without_reading() -> None:
    stream = BytesIO(b"x")
    with pytest.raises(ValueError, match="request body is too large"):
        _read_body({"Content-Length": str(_MAX_BODY_BYTES + 1)}, stream)
    assert stream.tell() == 0


def test_read_body_reads_up_to_the_limit() -> None:
    class _Limit:
        def read(self, size: int) -> bytes:
            assert size == _MAX_BODY_BYTES
            return b"ok"

    assert _read_body({"Content-Length": str(_MAX_BODY_BYTES)}, _Limit()) == b"ok"
    assert _read_body({"Content-Length": "4"}, BytesIO(b"abcd")) == b"abcd"


def test_post_runs_rejects_oversize_time_steps() -> None:
    status, body = _post(json.dumps(_selection(time_steps=_MAX_TIME_STEPS + 1)).encode())
    payload = json.loads(body)
    assert status == 400
    assert payload["error"] == f"time steps must be from 1 to {_MAX_TIME_STEPS}"


def test_post_elsewhere_is_not_found() -> None:
    status, _body = _post(b"{}", path="/other")
    assert status == 404


def test_post_runs_reports_a_simulator_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def explode(selection: Mapping[str, object], output_root: object = None) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("shadowsim.cli.serve._run_in_child", explode)
    status, body = _post(json.dumps(_selection()).encode())
    payload = json.loads(body)
    assert status == 500
    assert payload == {"error": "internal error"}
    assert "boom" in capsys.readouterr().err
    assert b"boom" not in body


def test_listed_backends_reads_concrete_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("shadowsim.backends.aer")

    class CircuitBackend(Protocol):
        def run_counts(self) -> None: ...

    class ExpectationBackend(Protocol):
        def z_expectations(self) -> None: ...

    class AerCircuitBackend:
        """Run a circuit on Qiskit Aer and return shot counts."""

        def __init__(self) -> None:
            return None

        def run_counts(self) -> None:
            return None

    class BareCircuitBackend:
        def __init__(self) -> None:
            return None

        def run_counts(self) -> None:
            return None

    class NoteCircuitBackend:
        """Not executable."""

        def __init__(self) -> None:
            return None

    class PauliCircuitBackend:
        """Return Pauli expectations."""

        def __init__(self) -> None:
            return None

        def z_expectations(self) -> None:
            return None

    class NeededCircuitBackend:
        """Needs one argument."""

        def __init__(self, qubits: int, shots: int = 1, scale: int = 2) -> None:
            return None

        def run_counts(self) -> None:
            return None

    BareCircuitBackend.__doc__ = None
    for cls in (
        CircuitBackend,
        ExpectationBackend,
        AerCircuitBackend,
        BareCircuitBackend,
        NoteCircuitBackend,
        PauliCircuitBackend,
        NeededCircuitBackend,
    ):
        cls.__module__ = module.__name__
        setattr(module, cls.__name__, cls)

    def helper() -> None:
        return None

    module.helper = helper  # type: ignore[attr-defined]

    class Foreign:
        """Imported type."""

        def run_counts(self) -> None:
            return None

    Foreign.__module__ = "qiskit"
    module.Foreign = Foreign  # type: ignore[attr-defined]

    def fake_import(name: str, *, extra: str) -> types.ModuleType:
        if name != "shadowsim.backends.aer":
            raise ImportError(name)
        assert extra == "qiskit"
        return module

    def fake_module(name: str) -> types.ModuleType:
        raise ImportError(name)

    monkeypatch.setattr("shadowsim.backends.catalog.import_optional", fake_import)
    monkeypatch.setattr("shadowsim.backends.catalog.importlib.import_module", fake_module)
    assert listed_backends() == [
        {
            "id": "aer",
            "title": "Aer",
            "detail": "Run a circuit on Qiskit Aer and return shot counts.",
            "phrase": "Aer",
            "setup": "circuit_backend = AerCircuitBackend()",
            "shots": False,
            "fields": [],
        },
        {
            "id": "bare",
            "title": "Bare",
            "detail": "Bare",
            "phrase": "Bare",
            "setup": "circuit_backend = BareCircuitBackend()",
            "shots": False,
            "fields": [],
        },
        {
            "id": "pauli",
            "title": "Pauli",
            "detail": "Return Pauli expectations.",
            "phrase": "Pauli",
            "setup": "circuit_backend = PauliCircuitBackend()",
            "shots": False,
            "fields": [],
        },
        {
            "id": "needed",
            "title": "Needed",
            "detail": "Needs one argument.",
            "phrase": "Needed",
            "setup": "circuit_backend = NeededCircuitBackend(qubits, shots={shots}, scale={scale})",
            "shots": True,
            "fields": [{"name": "scale", "label": "scale", "default": "2", "allow_inf": False}],
        },
    ]


def test_listed_backends_reraises_the_first_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_import(name: str, *, extra: str) -> types.ModuleType:
        raise ImportError(f"missing {name}")

    def fake_module(name: str) -> types.ModuleType:
        raise ImportError(f"missing {name}")

    monkeypatch.setattr("shadowsim.backends.catalog.import_optional", fake_import)
    monkeypatch.setattr("shadowsim.backends.catalog.importlib.import_module", fake_module)

    with pytest.raises(ImportError, match="missing shadowsim.backends.aer"):
        listed_backends()


def test_listed_backends_rejects_an_empty_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_import(name: str, *, extra: str) -> types.ModuleType:
        return types.ModuleType(name)

    def fake_module(name: str) -> types.ModuleType:
        return types.ModuleType(name)

    monkeypatch.setattr("shadowsim.backends.catalog.import_optional", fake_import)
    monkeypatch.setattr("shadowsim.backends.catalog.importlib.import_module", fake_module)

    with pytest.raises(ImportError, match="no circuit backends"):
        listed_backends()


@pytest.mark.qiskit
def test_listed_backends_matches_the_circuit_module() -> None:
    pytest.importorskip("qiskit")
    pytest.importorskip("qiskit_aer")
    listed = listed_backends()
    assert [item["id"] for item in listed] == ["aer", "numpy", "qulacs", "cirq", "paulipropagation"]
    from shadowsim.backends.aer import AerCircuitBackend

    assert listed[0]["setup"] == "circuit_backend = AerCircuitBackend(shots={shots}, basis_gates={basis_gates})"
    assert listed[0]["shots"] is True
    assert listed[0]["fields"] == [
        {
            "name": "basis_gates",
            "label": "Gates",
            "default": "",
            "allow_inf": False,
            "kind": "gates",
            "choices": list(AerCircuitBackend.BASIS_GATE_NAMES),
        }
    ]
    assert "store" not in listed[0]["fields"][0]["choices"]
    assert "cx" in listed[0]["fields"][0]["choices"]
    assert "Aer" in listed[0]["detail"]
    assert listed[1]["setup"] == "circuit_backend = NumpyCircuitBackend()"
    assert listed[1]["shots"] is False
    assert listed[1]["fields"] == []
    assert "NumPy" in listed[1]["detail"]
    assert listed[2]["setup"] == "circuit_backend = QulacsCircuitBackend()"
    assert listed[2]["shots"] is False
    assert listed[2]["fields"] == []
    assert "Qulacs" in listed[2]["detail"]
    assert listed[3]["setup"] == "circuit_backend = CirqCircuitBackend()"
    assert listed[3]["shots"] is False
    assert listed[3]["fields"] == []
    assert "Cirq" in listed[3]["detail"]
    assert listed[4]["setup"] == (
        "circuit_backend = PauliPropagationBackend(max_weight={max_weight}, min_abs_coeff={min_abs_coeff})"
    )
    assert listed[4]["shots"] is False
    assert listed[4]["fields"] == [
        {"name": "max_weight", "label": "Max weight", "default": "inf", "allow_inf": True},
        {"name": "min_abs_coeff", "label": "Min coefficient", "default": "1e-10", "allow_inf": False},
    ]
    assert "Pauli" in listed[4]["detail"]


def test_describe_models_formats_each_default_kind() -> None:
    module = types.ModuleType("shadowsim.models")

    def varied(
        *,
        text: str = "hi",
        count: int = 3,
        flag: bool = False,
        other: object = None,
        bare: float | Sequence = 1.0,
        old: Union[float, list[float]] = 1.0,
        mixed: Literal["a", 1] = "a",
    ) -> None:
        """Varied defaults."""

    varied.__module__ = "shadowsim.models.varied"
    module.__all__ = ["varied"]  # type: ignore[attr-defined]
    module.varied = varied  # type: ignore[attr-defined]
    params = {item["name"]: item for item in _describe_models(module)[0]["params"]}
    assert params["text"]["default"] == "hi"
    assert params["count"] == {
        "name": "count",
        "label": "count",
        "kind": "integer",
        "default": "3",
        "minimum": 1,
    }
    assert params["flag"]["default"] == ""
    assert params["other"]["default"] == ""
    assert params["bare"]["kind"] == "number_or_list"
    assert params["old"]["kind"] == "number"
    assert params["mixed"]["kind"] == "choice"
    assert params["mixed"]["choices"] == ["a"]


def test_describe_models_reads_factories() -> None:
    module = types.ModuleType("shadowsim.models")

    def ising(*, n_qubits: int, h: float = 0.0) -> None:
        """Build a classical or transverse-field Ising model."""
        del n_qubits, h

    def odd(*, edges: int) -> None:
        """Odd ``model``."""
        del edges

    def bare() -> None:
        return None

    class IsingModel:
        """Not a factory."""

    def helper() -> None:
        """Defined outside the models package."""
        return None

    bare.__doc__ = None
    bare.__module__ = "shadowsim.models.bare"
    ising.__module__ = "shadowsim.models.ising"
    odd.__module__ = "shadowsim.models.odd"
    IsingModel.__module__ = "shadowsim.models.ising"
    helper.__module__ = "other"
    module.__all__ = ["IsingModel", "ising", "odd", "bare", "helper"]  # type: ignore[attr-defined]
    module.IsingModel = IsingModel  # type: ignore[attr-defined]
    module.ising = ising  # type: ignore[attr-defined]
    module.odd = odd  # type: ignore[attr-defined]
    module.bare = bare  # type: ignore[attr-defined]
    module.helper = helper  # type: ignore[attr-defined]

    assert _describe_models(module) == [
        {
            "id": "ising",
            "title": "Ising",
            "detail": "Build a classical or transverse-field Ising model.",
            "phrase": "Ising",
            "setup": "model = ising(n_qubits={qubits})",
            "qubits": True,
            "params": [{"name": "h", "label": "h", "kind": "number", "default": "0"}],
        },
        {
            "id": "odd",
            "title": "Odd",
            "detail": "Odd model.",
            "phrase": "Odd",
            "setup": "model = odd(edges)",
            "qubits": False,
            "params": [],
        },
        {
            "id": "bare",
            "title": "Bare",
            "detail": "Bare",
            "phrase": "Bare",
            "setup": "model = bare()",
            "qubits": False,
            "params": [],
        },
    ]


def _cavity_params(*, sequence: bool) -> list[dict[str, object]]:
    """Return the shared cavity-emitter chip fields."""
    varied = "number_or_list" if sequence else "number"
    return [
        {"name": "omega_c", "label": "omega_c", "kind": "number", "default": "245000"},
        {"name": "omega_e", "label": "omega_e", "kind": varied, "default": "245000"},
        {"name": "kappa", "label": "kappa", "kind": "number", "default": format(math.sqrt(24.5), ".16g")},
        {"name": "gamma", "label": "gamma", "kind": varied, "default": format(math.sqrt(0.4), ".16g")},
        {"name": "g", "label": "g", "kind": varied, "default": "100"},
    ]


def _integer_param(name: str, label: str) -> dict[str, object]:
    """Return one catalog integer field with the page minimum."""
    return {"name": name, "label": label, "kind": "integer", "default": "1", "minimum": 1}


def test_listed_models_reads_the_package_factories() -> None:
    listed = listed_models()
    assert [item["id"] for item in listed] == [
        "ising",
        "jaynes_cummings",
        "jaynes_cummings_hubbard",
        "tavis_cummings",
        "tavis_cummings_hubbard",
    ]
    assert listed[0]["title"] == "Ising"
    assert listed[0]["qubits"] is True
    assert listed[0]["setup"] == "model = ising(n_qubits={qubits})"
    assert listed[0]["params"] == [
        {"name": "J", "label": "J", "kind": "number", "default": "1"},
        {"name": "h", "label": "h", "kind": "number", "default": "0"},
        {
            "name": "field",
            "label": "field",
            "kind": "choice",
            "default": "transverse",
            "choices": ["classical", "transverse"],
        },
        {
            "name": "topology",
            "label": "topology",
            "kind": "choice",
            "default": "chain",
            "choices": ["chain"],
            "disables": ["edges"],
        },
        {
            "name": "boundary",
            "label": "boundary",
            "kind": "choice",
            "default": "open",
            "choices": ["open", "periodic"],
            "disables": ["edges"],
        },
        {
            "name": "edges",
            "label": "edges",
            "kind": "edges",
            "default": "",
            "disables": ["topology", "boundary"],
        },
    ]
    scalars = _cavity_params(sequence=False)
    sequences = _cavity_params(sequence=True)
    emitters = _integer_param("n_emitters", "Emitters")
    cavities = _integer_param("n_cavities", "Cavities")
    hopping = {"name": "nu", "label": "Hopping", "kind": "number", "default": "0"}
    assert listed[1]["title"] == "Jaynes-Cummings"
    assert listed[1]["qubits"] is False
    assert listed[1]["params"] == scalars
    assert listed[2]["title"] == "Jaynes-Cummings-Hubbard"
    assert listed[2]["qubits"] is False
    assert listed[2]["setup"] == "model = jaynes_cummings_hubbard()"
    assert listed[2]["params"] == [*scalars, cavities, hopping]
    assert listed[3]["setup"] == "model = tavis_cummings()"
    assert listed[3]["params"] == [*sequences, emitters]
    assert listed[4]["title"] == "Tavis-Cummings-Hubbard"
    assert listed[4]["qubits"] is False
    assert listed[4]["setup"] == "model = tavis_cummings_hubbard()"
    assert listed[4]["params"] == [*sequences, emitters, cavities, hopping]
    skipped = {"n_qubits", "cavity_levels", "initial_fock"}
    for item in listed:
        assert skipped.isdisjoint(param["name"] for param in item["params"])
    kappa = next(param for param in scalars if param["name"] == "kappa")
    gamma = next(param for param in scalars if param["name"] == "gamma")
    assert float(kappa["default"]) == math.sqrt(24.5)
    assert float(gamma["default"]) == math.sqrt(0.4)


def test_listed_model_terms_reads_operator_classes() -> None:
    listed = listed_model_terms()
    assert [item["id"] for item in listed] == ["hamiltonian", "local_hamiltonian", "lindblad"]
    assert [item["title"] for item in listed] == [
        "Add a Hamiltonian",
        "Add a Local Hamiltonian",
        "Add a Lindblad operator",
    ]
    assert listed[0]["setup"] == "{name} = Hamiltonian(matrix)"
    assert listed[1]["setup"] == "{name} = LocalHamiltonian(matrix, sites)"
    assert listed[2]["setup"] == "{name} = Operator(matrix)"
    assert listed[0]["adds"] is True
    assert "Hamiltonian" in listed[0]["detail"]
    assert listed[2]["symbol"] == "Operator"


def test_listed_simulators_skips_imports_that_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    from shadowsim import simulators
    from shadowsim.simulators.simulator import Simulator

    class BareSimulator(Simulator):
        def __init__(self, hamiltonians: object) -> None:
            del hamiltonians

    class NoteSimulator(Simulator):
        """Simulate with a ``note``."""

        def __init__(self, observables: object) -> None:
            del observables

    class Plain:
        """Not a simulator."""

    BareSimulator.__doc__ = None
    module = types.ModuleType("shadowsim.simulators.fake")
    module.BareSimulator = BareSimulator  # type: ignore[attr-defined]
    module.NoteSimulator = NoteSimulator  # type: ignore[attr-defined]
    module.Plain = Plain  # type: ignore[attr-defined]
    module.Simulator = Simulator  # type: ignore[attr-defined]
    plain = types.ModuleType("plain.mod")
    plain.Widget = "nope"  # type: ignore[attr-defined]

    real_import_module = importlib.import_module

    def fake_import_module(name: str) -> types.ModuleType:
        if name == "plain.mod":
            return plain
        return real_import_module(name)

    def fake_optional(name: str, *, extra: str) -> types.ModuleType:
        assert extra == "qiskit"
        if name == "missing.simulator":
            raise ImportError("missing extra")
        return module

    monkeypatch.setattr(
        simulators,
        "_EXPORTS",
        {
            "Widget": ("plain.mod", None),
            "Gone": ("missing.simulator", "qiskit"),
            "Plain": ("shadowsim.simulators.fake", "qiskit"),
            "Simulator": ("shadowsim.simulators.fake", "qiskit"),
            "BareSimulator": ("shadowsim.simulators.fake", "qiskit"),
            "NoteSimulator": ("shadowsim.simulators.fake", "qiskit"),
        },
    )
    monkeypatch.setattr("shadowsim.simulators.catalog.importlib.import_module", fake_import_module)
    monkeypatch.setattr("shadowsim.simulators.catalog.import_optional", fake_optional)
    listed = listed_simulators()
    assert [item["id"] for item in listed] == ["bare", "note"]
    assert listed[0]["detail"] == "Base class for quantum simulation backends."
    assert listed[0]["observables"] is False
    assert listed[0]["samples"] is False
    assert listed[0]["closed_system"] is False
    assert listed[0]["fields"] == []
    assert "trotter" not in listed[0]
    assert listed[0]["setup"] == "{name} = BareSimulator(\n    {hamiltonians},\n)"
    assert listed[1]["detail"] == "Simulate with a note."
    assert listed[1]["observables"] is True
    assert listed[1]["samples"] is False
    assert listed[1]["closed_system"] is False
    assert listed[1]["fields"] == []
    assert "trotter" not in listed[1]
    assert listed[1]["setup"] == "{name} = NoteSimulator(\n    e_ops,\n)"


def test_describe_simulator_uses_the_title_without_a_docstring(monkeypatch: pytest.MonkeyPatch) -> None:
    class BareSimulator:
        def __init__(self) -> None:
            return None

    monkeypatch.setattr("shadowsim.simulators.catalog.inspect.getdoc", lambda cls: None)
    described = _describe_simulator(BareSimulator)
    assert described["id"] == "bare"
    assert described["title"] == "Bare"
    assert described["phrase"] == "Bare"
    assert described["detail"] == "Bare"
    assert described["observables"] is False
    assert described["samples"] is False
    assert described["closed_system"] is False
    assert described["fields"] == []
    assert described["setup"] == "{name} = BareSimulator()"
    assert "trotter" not in described

    class ClosedSimulator:
        closed_system = True

        def __init__(self) -> None:
            return None

    assert _describe_simulator(ClosedSimulator)["closed_system"] is True

    class NamedSimulator:
        title = "Pretty Name"

        def __init__(self) -> None:
            return None

    named = _describe_simulator(NamedSimulator)
    assert named["id"] == "named"
    assert named["title"] == "Pretty Name"
    assert named["phrase"] == "Pretty Name"
    assert named["detail"] == "Named"

    class BlankSimulator:
        title = ""

        def __init__(self) -> None:
            return None

    assert _describe_simulator(BlankSimulator)["title"] == "Blank"


def test_describe_simulator_reads_constructor_fields() -> None:
    class DepthSimulator:
        def __init__(
            self,
            hamiltonians: object,
            *,
            time_steps: int,
            num_steps: int,
            trotter_depth: int = 3,
            order: Literal[1, 2] = 2,
            verbose: bool = False,
            seed: int | None = None,
            workers: int = 1,
            circuit_backend: object = None,
            basis: str | None = None,
        ) -> None:
            del (
                hamiltonians,
                time_steps,
                num_steps,
                trotter_depth,
                order,
                verbose,
                seed,
                workers,
                circuit_backend,
                basis,
            )

    described = _describe_simulator(DepthSimulator)
    assert [field["name"] for field in described["fields"]] == [
        "time_steps",
        "num_steps",
        "trotter_depth",
        "order",
        "seed",
    ]
    assert described["fields"][0]["default"] == "11"
    assert described["fields"][2]["default"] == "3"
    assert described["fields"][3] == {
        "name": "order",
        "label": "Order",
        "kind": "choice",
        "default": "2",
        "choices": ["1", "2"],
    }
    assert described["setup"] == (
        "{name} = DepthSimulator(\n"
        "    {hamiltonians},\n"
        "    time_steps={time_steps},\n"
        "    num_steps={num_steps},\n"
        "    trotter_depth={trotter_depth},\n"
        "    order={order},\n"
        "    seed={seed},\n"
        "    circuit_backend={backend}{basis},\n"
        ")"
    )
    assert "verbose" not in described["setup"]
    assert "workers" not in described["setup"]

    class ReferenceSimulator:
        def __init__(self, observables: object, *, time_steps: int, matrix: object) -> None:
            del observables, time_steps, matrix

    reference = _describe_simulator(ReferenceSimulator)
    assert reference["observables"] is True
    assert reference["fields"] == [
        {
            "name": "time_steps",
            "label": "Time steps",
            "kind": "integer",
            "default": "101",
            "minimum": 1,
            "maximum": _MAX_TIME_STEPS,
        }
    ]
    assert reference["setup"] == (
        "{name} = ReferenceSimulator(\n    e_ops,\n    time_steps={time_steps},\n    matrix,\n)"
    )

    class PlainOrder:
        def __init__(self, *, order: int = 1) -> None:
            del order

    assert _describe_simulator(PlainOrder)["fields"] == [
        {"name": "order", "label": "Order", "kind": "integer", "default": "1"}
    ]

    class FlagOrder:
        def __init__(self, *, order: Literal[True] = True) -> None:
            del order

    assert _describe_simulator(FlagOrder)["fields"] == []

    class BareOrder:
        def __init__(self, *, order: int) -> None:
            del order

    assert _describe_simulator(BareOrder)["fields"] == [
        {"name": "order", "label": "Order", "kind": "integer", "default": "1"}
    ]

    class BareDepth:
        def __init__(self, *, trotter_depth: int) -> None:
            del trotter_depth

    described_depth = _describe_simulator(BareDepth)["fields"][0]
    assert described_depth["default"] == "1"

    class BasisFirst:
        def __init__(self, basis: str | None = None) -> None:
            del basis

    assert _describe_simulator(BasisFirst)["setup"] == "{name} = BasisFirst(\n    {basis},\n)"


def test_chip_helpers_cover_the_page_default_and_an_unbounded_name() -> None:
    assert _chip_default("seed") == "0"
    with pytest.raises(KeyError, match="seed"):
        _chip_maximum("seed")


def test_simulator_arguments_follow_the_constructor_fields() -> None:
    class Plain:
        def __init__(self, *, time_steps: int, seed: int | None = None) -> None:
            del time_steps, seed

    assert _simulator_arguments(Plain, {"trotter_depth": 0, "order": 9, "num_steps": 3}) == {
        "time_steps": 11,
        "seed": 0,
    }
    with pytest.raises(ValueError, match=f"time steps must be from 1 to {_MAX_TIME_STEPS}"):
        _simulator_arguments(Plain, {"time_steps": _MAX_TIME_STEPS + 1})

    class Depth:
        def __init__(self, *, trotter_depth: int = 3, order: Literal[1, 2] = 2) -> None:
            del trotter_depth, order

    assert _simulator_arguments(Depth, {}) == {"trotter_depth": 3, "order": 2}
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        _simulator_arguments(Depth, {"order": 4})
    with pytest.raises(ValueError, match=f"Trotter depth must be from 1 to {_MAX_TROTTER_DEPTH}"):
        _simulator_arguments(Depth, {"trotter_depth": _MAX_TROTTER_DEPTH + 1})


def test_describe_simulator_publishes_signature_chips() -> None:
    class PrecisionSimulator:
        def __init__(
            self,
            hamiltonians: object,
            *,
            time_steps: int,
            precision: float = 0.01,
            num_samples: int = 1000,
            sampling_distribution: Literal["uniform", "weighted"] = "uniform",
            phase_method: str = "qsp",
            optional_scale: float | None = None,
            required_text: str,
            required_choice: Literal["left", "right"],
            workers: int = 1,
            verbose: bool = False,
            shots: int | None = None,
            progress: object = None,
            circuit_backend: object = None,
            basis: str | None = None,
            mixed: int | str = 1,
            flag: bool = False,
            other: object = None,
        ) -> None:
            del (
                hamiltonians,
                time_steps,
                precision,
                num_samples,
                sampling_distribution,
                phase_method,
                optional_scale,
                required_text,
                required_choice,
                workers,
                verbose,
                shots,
                progress,
                circuit_backend,
                basis,
                mixed,
                flag,
                other,
            )

    described = _describe_simulator(PrecisionSimulator)
    assert [field["name"] for field in described["fields"]] == [
        "time_steps",
        "precision",
        "num_samples",
        "sampling_distribution",
        "phase_method",
        "optional_scale",
        "required_text",
        "required_choice",
    ]
    precision = next(field for field in described["fields"] if field["name"] == "precision")
    assert precision == {"name": "precision", "label": "Precision", "kind": "number", "default": "0.01"}
    samples = next(field for field in described["fields"] if field["name"] == "num_samples")
    assert samples == {"name": "num_samples", "label": "Num samples", "kind": "integer", "default": "1000"}
    distribution = next(field for field in described["fields"] if field["name"] == "sampling_distribution")
    assert distribution == {
        "name": "sampling_distribution",
        "label": "Sampling distribution",
        "kind": "choice",
        "default": "uniform",
        "choices": ["uniform", "weighted"],
    }
    method = next(field for field in described["fields"] if field["name"] == "phase_method")
    assert method == {"name": "phase_method", "label": "Phase method", "kind": "text", "default": "qsp"}
    scale = next(field for field in described["fields"] if field["name"] == "optional_scale")
    assert scale == {"name": "optional_scale", "label": "Optional scale", "kind": "number", "default": "1"}
    required_text = next(field for field in described["fields"] if field["name"] == "required_text")
    assert required_text["default"] == ""
    required_choice = next(field for field in described["fields"] if field["name"] == "required_choice")
    assert required_choice["default"] == "left"
    assert "workers" not in described["setup"]
    assert "verbose" not in described["setup"]
    assert "shots" not in described["setup"]
    assert "progress" not in described["setup"]
    assert "precision={precision}" in described["setup"]

    class UnionChoice:
        def __init__(self, *, mode: Union[Literal["a", "b"], None] = None) -> None:
            del mode

    assert _describe_simulator(UnionChoice)["fields"][0]["choices"] == ["a", "b"]

    class BareLiteral:
        def __init__(self, *, mode: Literal[()] = ()) -> None:  # type: ignore[valid-type]
            del mode

    assert _describe_simulator(BareLiteral)["fields"] == []

    class OddDefault:
        def __init__(self, *, scale: float = True) -> None:  # type: ignore[assignment]
            del scale

    assert _describe_simulator(OddDefault)["fields"][0]["default"] == "1"

    class ObjectDefault:
        def __init__(self, *, label: str = object()) -> None:  # type: ignore[assignment]
            del label

    assert _describe_simulator(ObjectDefault)["fields"][0]["default"] == ""


def test_simulator_arguments_parse_number_text_and_string_choices() -> None:
    class Precision:
        def __init__(
            self,
            *,
            precision: float = 0.01,
            sampling_distribution: Literal["uniform", "weighted"] = "uniform",
            phase_method: str = "qsp",
        ) -> None:
            del precision, sampling_distribution, phase_method

    assert _simulator_arguments(Precision, {}) == {
        "precision": 0.01,
        "sampling_distribution": "uniform",
        "phase_method": "qsp",
    }
    assert _simulator_arguments(
        Precision,
        {"precision": "0.001", "sampling_distribution": "weighted", "phase_method": "qsvt"},
    ) == {"precision": 0.001, "sampling_distribution": "weighted", "phase_method": "qsvt"}
    assert _simulator_arguments(Precision, {"precision": 2}) == {
        "precision": 2.0,
        "sampling_distribution": "uniform",
        "phase_method": "qsp",
    }
    with pytest.raises(ValueError, match="precision must be a finite number"):
        _simulator_arguments(Precision, {"precision": "nope"})
    with pytest.raises(ValueError, match="precision must be a finite number"):
        _simulator_arguments(Precision, {"precision": True})
    with pytest.raises(ValueError, match="precision must be a finite number"):
        _simulator_arguments(Precision, {"precision": ""})
    with pytest.raises(ValueError, match="precision must be a finite number"):
        _simulator_arguments(Precision, {"precision": float("inf")})
    with pytest.raises(ValueError, match="precision must be a finite number"):
        _simulator_arguments(Precision, {"precision": None})
    with pytest.raises(ValueError, match="sampling distribution must be uniform or weighted"):
        _simulator_arguments(Precision, {"sampling_distribution": "other"})
    with pytest.raises(ValueError, match="sampling distribution must be uniform or weighted"):
        _simulator_arguments(Precision, {"sampling_distribution": 1})
    with pytest.raises(ValueError, match="phase method must be a string"):
        _simulator_arguments(Precision, {"phase_method": 3})

    class PaddedChoice:
        def __init__(self, *, mode: Literal["01", "02"] = "01") -> None:
            del mode

    assert _integer_choices([]) is True
    assert _integer_choices(["01", "02"]) is False
    assert _simulator_arguments(PaddedChoice, {"mode": "02"}) == {"mode": "02"}


def test_an_exported_simulator_takes_signature_chips(monkeypatch: pytest.MonkeyPatch) -> None:
    class PrecisionSimulator:
        """A circuit simulator whose accuracy knob is a precision."""

        def __init__(
            self,
            hamiltonians: object,
            lindblads: object,
            state: object,
            *,
            num_qubits: int,
            total_time: float,
            time_steps: int,
            precision: float = 0.01,
            sampling_distribution: Literal["uniform", "weighted"] = "uniform",
            phase_method: str = "qsp",
            circuit_backend: object = None,
        ) -> None:
            del hamiltonians, lindblads, state, num_qubits, total_time, circuit_backend
            self.time_steps = time_steps
            self.precision = precision
            self.sampling_distribution = sampling_distribution
            self.phase_method = phase_method

    module = types.ModuleType("custom.precision")
    module.PrecisionSimulator = PrecisionSimulator  # type: ignore[attr-defined]
    from shadowsim import simulators

    monkeypatch.setitem(simulators._EXPORTS, "PrecisionSimulator", ("custom.precision", None))
    monkeypatch.setitem(sys.modules, "custom.precision", module)
    selection = _selection(simulator="precision", backend="numpy", time_steps=2)
    arguments = selection["simulators"][0]["arguments"]  # type: ignore[index]
    assert isinstance(arguments, dict)
    arguments.update({"precision": "0.001", "sampling_distribution": "weighted", "phase_method": "qsvt"})
    simulator = build_simulator(selection)
    assert isinstance(simulator, PrecisionSimulator)
    assert simulator.precision == 0.001
    assert simulator.sampling_distribution == "weighted"
    assert simulator.phase_method == "qsvt"


def test_an_exported_observables_simulator_takes_signature_chips(monkeypatch: pytest.MonkeyPatch) -> None:
    class KnobSimulator:
        """An observables simulator with one extra chip."""

        def __init__(
            self,
            hamiltonians: object,
            lindblads: object,
            state: object,
            observables: object,
            *,
            num_qubits: int,
            total_time: float,
            time_steps: int,
            precision: float = 0.5,
        ) -> None:
            del hamiltonians, lindblads, state, observables, num_qubits, total_time
            self.time_steps = time_steps
            self.precision = precision

    module = types.ModuleType("custom.knob")
    module.KnobSimulator = KnobSimulator  # type: ignore[attr-defined]
    from shadowsim import simulators

    monkeypatch.setitem(simulators._EXPORTS, "KnobSimulator", ("custom.knob", None))
    monkeypatch.setitem(sys.modules, "custom.knob", module)
    selection = _selection(simulator="knob", backend=None, time_steps=3)
    arguments = selection["simulators"][0]["arguments"]  # type: ignore[index]
    assert isinstance(arguments, dict)
    arguments["precision"] = "0.25"
    simulator = build_simulator(selection)
    assert isinstance(simulator, KnobSimulator)
    assert simulator.time_steps == 3
    assert simulator.precision == 0.25


def test_an_observables_simulator_rejects_non_integer_time_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    class FloatGridSimulator:
        """An observables simulator whose time grid is a real number."""

        def __init__(
            self,
            hamiltonians: object,
            lindblads: object,
            state: object,
            observables: object,
            *,
            num_qubits: int,
            total_time: float,
            time_steps: float = 3.0,
        ) -> None:
            del hamiltonians, lindblads, state, observables, num_qubits, total_time, time_steps

    module = types.ModuleType("custom.floatgrid")
    module.FloatGridSimulator = FloatGridSimulator  # type: ignore[attr-defined]
    from shadowsim import simulators

    monkeypatch.setitem(simulators._EXPORTS, "FloatGridSimulator", ("custom.floatgrid", None))
    monkeypatch.setitem(sys.modules, "custom.floatgrid", module)
    with pytest.raises(ValueError, match="time steps must be a positive integer"):
        build_simulator(_selection(simulator="floatgrid", backend=None))


def test_listed_simulators_fail_when_none_import(monkeypatch: pytest.MonkeyPatch) -> None:
    from shadowsim import simulators

    monkeypatch.setattr(simulators, "_EXPORTS", {"Gone": ("missing.simulator", "qiskit")})

    def explode(name: str, *, extra: str) -> types.ModuleType:
        del name, extra
        raise ImportError("missing extra")

    monkeypatch.setattr("shadowsim.simulators.catalog.import_optional", explode)
    with pytest.raises(ImportError, match="no simulators"):
        listed_simulators()


@pytest.mark.qutip
@pytest.mark.qiskit
def test_listed_simulators_reads_the_package_classes() -> None:
    pytest.importorskip("qutip")
    pytest.importorskip("qiskit_aer")
    listed = listed_simulators()
    assert [item["id"] for item in listed] == ["hybridwml", "qutip", "splitjmatrix", "trotterization"]
    assert [item["title"] for item in listed] == ["Hybrid WML", "QuTiP", "Split J", "Trotter"]
    assert [item["phrase"] for item in listed] == ["Hybrid WML", "QuTiP", "Split J", "Trotter"]
    assert listed[0]["observables"] is False
    assert listed[0]["samples"] is True
    assert listed[0]["closed_system"] is False
    assert [field["name"] for field in listed[0]["fields"]] == ["time_steps", "num_steps", "seed"]
    assert "trotter" not in listed[0]
    assert listed[0]["setup"] == (
        "{name} = HybridWMLSimulator(\n"
        "    {hamiltonians},\n"
        "    {lindblads},\n"
        "    state,\n"
        "    num_qubits={qubits},\n"
        "    total_time={total},\n"
        "    time_steps={time_steps},\n"
        "    num_steps={num_steps},\n"
        "    seed={seed},\n"
        "    circuit_backend={backend}{basis},\n"
        ")"
    )
    assert listed[1]["observables"] is True
    assert listed[1]["samples"] is False
    assert listed[1]["closed_system"] is False
    assert listed[1]["fields"] == [
        {
            "name": "time_steps",
            "label": "Time steps",
            "kind": "integer",
            "default": "101",
            "minimum": 1,
            "maximum": _MAX_TIME_STEPS,
        }
    ]
    assert listed[1]["setup"] == (
        "{name} = QutipSimulator(\n"
        "    {hamiltonians},\n"
        "    {lindblads},\n"
        "    state,\n"
        "    e_ops,\n"
        "    num_qubits={qubits},\n"
        "    total_time={total},\n"
        "    time_steps={time_steps},\n"
        ")"
    )
    assert listed[2]["observables"] is False
    assert listed[2]["samples"] is True
    assert listed[2]["closed_system"] is False
    assert [field["name"] for field in listed[2]["fields"]] == [
        "time_steps",
        "num_steps",
        "trotter_depth",
        "order",
        "seed",
    ]
    assert listed[2]["setup"].startswith("{name} = SplitJMatrixSimulator(\n")
    assert "trotter_depth={trotter_depth}" in listed[2]["setup"]
    assert "{backend}{basis}" in listed[2]["setup"]
    assert listed[3]["samples"] is False
    assert listed[3]["closed_system"] is True
    assert [field["name"] for field in listed[3]["fields"]] == [
        "time_steps",
        "num_steps",
        "trotter_depth",
        "order",
        "seed",
    ]
    order = next(field for field in listed[3]["fields"] if field["name"] == "order")
    assert order["kind"] == "choice"
    assert order["choices"] == ["1", "2"]
    assert order["default"] == "1"
    depth = next(field for field in listed[3]["fields"] if field["name"] == "trotter_depth")
    assert depth["default"] == "1"
    assert depth["minimum"] == 1
    assert depth["maximum"] == _MAX_TROTTER_DEPTH
    steps = next(field for field in listed[3]["fields"] if field["name"] == "num_steps")
    assert steps["default"] == "4"
    assert steps["maximum"] == _MAX_NUM_STEPS
    seed = next(field for field in listed[3]["fields"] if field["name"] == "seed")
    assert seed == {"name": "seed", "label": "Seed", "kind": "integer", "default": "0"}
    assert listed[3]["setup"].startswith("{name} = TrotterizationSimulator(\n")
    assert "QuTiP" in listed[1]["detail"]


@pytest.mark.parametrize(
    ("path", "key", "ids"),
    [
        ("/states", "states", ["basis", "gray", "angle", "amplitude"]),
        ("/measurements", "measurements", ["z", "x", "y", "counts"]),
        ("/actions", "actions", ["plot", "save", "export"]),
    ],
)
def test_get_page_catalogs_return_the_package_lists(path: str, key: str, ids: list[str]) -> None:
    status, body = _request("GET", path)
    payload = json.loads(body)
    assert status == 200
    assert [item["id"] for item in payload[key]] == ids


def test_an_unknown_action_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown action"):
        check_page(_selection(thens=["print"]))
    with pytest.raises(ValueError, match="unknown action"):
        run_page(_selection(thens=["print"]))


def test_get_models_returns_the_package_factories() -> None:
    status, body = _request("GET", "/models")
    payload = json.loads(body)
    assert status == 200
    assert [item["id"] for item in payload["models"]] == [
        "ising",
        "jaynes_cummings",
        "jaynes_cummings_hubbard",
        "tavis_cummings",
        "tavis_cummings_hubbard",
        "hamiltonian",
        "local_hamiltonian",
        "lindblad",
    ]


def test_get_simulators_reports_an_import_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def explode() -> list[object]:
        raise ImportError("no simulators could be imported")

    monkeypatch.setattr("shadowsim.cli.serve.listed_simulators", explode)
    status, body = _request("GET", "/simulators")
    payload = json.loads(body)
    assert status == 500
    assert payload == {"error": "internal error"}
    assert "no simulators could be imported" in capsys.readouterr().err
    assert b"no simulators" not in body


def test_get_backends_returns_the_package_list(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = [
        {
            "id": "aer",
            "title": "Aer",
            "detail": "Run a circuit on Qiskit Aer and return shot counts.",
            "phrase": "Aer",
            "setup": "circuit_backend = AerCircuitBackend()",
        }
    ]
    monkeypatch.setattr("shadowsim.cli.serve.listed_backends", lambda: sample)
    status, body = _request("GET", "/backends")
    assert status == 200
    assert json.loads(body) == {"backends": sample}


def test_get_backends_reports_an_import_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def explode() -> list[object]:
        raise ImportError("/home/builder/shadowsim/backends/circuit.py requires the qiskit extra")

    monkeypatch.setattr("shadowsim.cli.serve.listed_backends", explode)
    status, body = _request("GET", "/backends")
    payload = json.loads(body)
    assert status == 500
    assert payload == {"error": "internal error"}
    assert "/home/builder/shadowsim/backends/circuit.py" in capsys.readouterr().err
    assert b"/home/builder" not in body


@pytest.mark.qutip
def test_post_runs_returns_traces() -> None:
    pytest.importorskip("qutip")
    status, body = _post(json.dumps(_selection()).encode())
    payload = json.loads(body)
    assert status == 200
    assert payload["algorithm"] == "qutip_simulator"
    assert isinstance(payload["runtime"], float)
    assert len(payload["times"]) == 101
    assert len(payload["observables"]) == 2
    assert payload["labels"] == ["expectation on 0", "expectation on 1"]
    resources = payload["resources"]
    assert len(resources) == 1
    assert resources[0]["simulator_id"] == "qutip_simulator"
    assert resources[0]["wall_time_s"] == payload["runtime"]
    assert resources[0]["shots_per_job"] is None
    assert resources[0]["num_jobs"] is None
    assert resources[0]["total_shots"] is None
    assert all(len(curve) == 101 for curve in payload["observables"])
    assert "states" not in payload


_Z_MATRIX = [[[1, 0], [0, 0]], [[0, 0], [-1, 0]]]
_JUMP = [[[0, 0], [1, 0]], [[0, 0], [0, 0]]]


def _added(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "qubits": "1",
        "basis": "0",
        "terms": [{"id": "hamiltonian", "matrix": _Z_MATRIX}],
    }
    base.update(overrides)
    return _selection(**base)


def _pair(**overrides: object) -> dict[str, object]:
    """Return a two-qubit added Hamiltonian so a catalog measurement can name sites."""
    base: dict[str, object] = {
        "qubits": "2",
        "basis": "10",
        "terms": [{"id": "local_hamiltonian", "matrix": _Z_MATRIX, "sites": [0]}],
    }
    base.update(overrides)
    return _selection(**base)


@pytest.mark.qutip
def test_added_hamiltonian_is_built_for_qutip() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(_added())
    matrix = simulator.hamiltonians[0].matrix
    assert matrix.shape == (2, 2)
    assert matrix[0, 0] == 1
    assert matrix[1, 1] == -1


@pytest.mark.qutip
def test_added_local_hamiltonian_keeps_its_sites() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(
        _added(
            qubits="2",
            basis="00",
            terms=[{"id": "local_hamiltonian", "matrix": _Z_MATRIX, "sites": [0]}],
        )
    )
    assert simulator.hamiltonians[0].sites == [0]


@pytest.mark.qutip
def test_added_lindblad_is_embedded_for_qutip() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(
        _added(terms=[{"id": "hamiltonian", "matrix": _Z_MATRIX}, {"id": "lindblad", "matrix": _JUMP, "sites": [0]}])
    )
    embedded = simulator.lindblads[0].matrix
    assert embedded.shape == (2, 2)
    assert embedded[0, 1] == 1
    assert embedded[1, 0] == 0


@pytest.mark.qiskit
def test_added_lindblad_stays_local_for_a_circuit() -> None:
    pytest.importorskip("qiskit")
    simulator = build_simulator(
        _added(
            simulator="splitjmatrix",
            terms=[{"id": "hamiltonian", "matrix": _Z_MATRIX}, {"id": "lindblad", "matrix": _JUMP, "sites": [0]}],
        )
    )
    assert simulator.hamiltonians[0].sites == [0]
    assert simulator.lindblads[0].sites == [0]
    assert simulator.lindblads[0].matrix[0, 1] == 1


def test_added_terms_fail_before_optional_imports(forbid_qutip: None) -> None:
    with pytest.raises(ValueError, match="add a Hamiltonian"):
        build_simulator(_added(terms=[{"id": "lindblad", "matrix": _JUMP, "sites": [0]}]))
    with pytest.raises(ValueError, match="Hermitian"):
        build_simulator(_added(terms=[{"id": "hamiltonian", "matrix": _JUMP}]))
    with pytest.raises(ValueError, match="square"):
        build_simulator(_added(terms=[{"id": "hamiltonian", "matrix": [1, 0]}]))
    with pytest.raises(ValueError, match="contiguous"):
        build_simulator(
            _added(
                qubits="3",
                basis="000",
                terms=[{"id": "local_hamiltonian", "matrix": _Z_MATRIX, "sites": [0, 2]}],
            )
        )
    with pytest.raises(ValueError, match="4×4"):
        build_simulator(
            _added(
                qubits="2",
                basis="00",
                terms=[{"id": "local_hamiltonian", "matrix": _Z_MATRIX, "sites": [0, 1]}],
            )
        )


def test_a_posted_shot_count_is_rejected_when_the_backend_was_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(module: str, *, extra: str) -> object:
        raise ImportError(f"{module} requires the {extra} extra")

    monkeypatch.setattr("shadowsim.cli.run.listed_backends", lambda: [{"id": "numpy", "shots": False}])
    monkeypatch.setattr("shadowsim.cli.run.import_optional", missing)
    with pytest.raises(ValueError, match="shots must be a positive integer"):
        build_simulator(_selection(simulator="trotterization", time_steps=2, shots=0))
    with pytest.raises(ValueError, match=f"shots must be from 1 to {_MAX_SHOTS}"):
        build_simulator(_selection(simulator="trotterization", time_steps=2, shots=_MAX_SHOTS + 1))


def test_a_posted_shot_count_is_rejected_when_no_backend_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode() -> list[object]:
        raise ImportError("no circuit backends could be imported")

    monkeypatch.setattr("shadowsim.cli.run.listed_backends", explode)
    with pytest.raises(ValueError, match="shots must be a positive integer"):
        build_simulator(_selection(simulator="trotterization", time_steps=2, shots=0))


def test_ignored_actions_and_bad_numbers_fail_before_import(forbid_qutip: None) -> None:
    with pytest.raises(ValueError, match="unknown simulator"):
        run_page(_selection(simulator="nope", thens=1))
    with pytest.raises(ValueError, match="unknown measurement"):
        build_simulator(_added(simulator="trotterization", measure="w"))
    with pytest.raises(ValueError, match="time steps must be an integer"):
        build_simulator(_selection(time_steps=True))
    with pytest.raises(ValueError, match="time steps must be an integer"):
        build_simulator(_selection(simulator="trotterization", time_steps=2.5))
    with pytest.raises(ValueError, match="time steps must be an integer"):
        build_simulator(_selection(simulator="trotterization", time_steps=float("nan")))
    with pytest.raises(ValueError, match="time steps must be an integer"):
        build_simulator(_selection(simulator="trotterization", time_steps="  "))
    with pytest.raises(ValueError, match="time steps must be an integer"):
        build_simulator(_selection(simulator="trotterization", time_steps="2.5"))
    with pytest.raises(ValueError, match="time steps must be an integer"):
        build_simulator(_selection(simulator="trotterization", time_steps="nan"))
    with pytest.raises(ValueError, match="time steps must be an integer"):
        build_simulator(_selection(simulator="trotterization", time_steps=None))
    with pytest.raises(ValueError, match="shots must be a positive integer"):
        build_simulator(_selection(simulator="trotterization", time_steps=2.0, shots=0))


def test_page_limits_use_the_catalog_caps() -> None:
    assert _page_limits() == {
        "states": {item["id"]: item["field"]["cap"] for item in listed_states()},
        "operatorQubits": _MAX_OPERATOR_QUBITS,
        "timeSteps": _MAX_TIME_STEPS,
        "numSteps": _MAX_NUM_STEPS,
        "trotterDepth": _MAX_TROTTER_DEPTH,
        "shots": _MAX_SHOTS,
    }


def test_posted_workload_limits_fail_before_import(forbid_qutip: None) -> None:
    with pytest.raises(ValueError, match=f"time steps must be from 1 to {_MAX_TIME_STEPS}"):
        build_simulator(_selection(time_steps=_MAX_TIME_STEPS + 1))
    with pytest.raises(ValueError, match=f"time steps must be from 1 to {_MAX_TIME_STEPS}"):
        build_simulator(_selection(simulator="trotterization", time_steps=_MAX_TIME_STEPS + 1))
    with pytest.raises(ValueError, match=f"shots must be from 1 to {_MAX_SHOTS}"):
        build_simulator(_selection(simulator="trotterization", time_steps=2, shots=_MAX_SHOTS + 1))


def test_selection_positive_int_enforces_the_page_maximum() -> None:
    assert (
        _selection_positive_int(
            {"time_steps": _MAX_TIME_STEPS}, "time_steps", 11, "time steps", maximum=_MAX_TIME_STEPS
        )
        == _MAX_TIME_STEPS
    )
    assert _selection_positive_int({}, "num_steps", 4, "product steps", maximum=_MAX_NUM_STEPS) == 4
    with pytest.raises(ValueError, match=f"product steps must be from 1 to {_MAX_NUM_STEPS}"):
        _selection_positive_int(
            {"num_steps": _MAX_NUM_STEPS + 1}, "num_steps", 4, "product steps", maximum=_MAX_NUM_STEPS
        )
    with pytest.raises(ValueError, match=f"Trotter depth must be from 1 to {_MAX_TROTTER_DEPTH}"):
        _selection_positive_int(
            {"trotter_depth": _MAX_TROTTER_DEPTH + 1},
            "trotter_depth",
            1,
            "Trotter depth",
            maximum=_MAX_TROTTER_DEPTH,
        )


@pytest.mark.qiskit
def test_circuit_workload_limits_are_enforced() -> None:
    pytest.importorskip("qiskit_aer")
    with pytest.raises(ValueError, match=f"product steps must be from 1 to {_MAX_NUM_STEPS}"):
        build_simulator(_selection(simulator="trotterization", time_steps=2, num_steps=_MAX_NUM_STEPS + 1))
    with pytest.raises(ValueError, match=f"Trotter depth must be from 1 to {_MAX_TROTTER_DEPTH}"):
        build_simulator(
            _selection(simulator="trotterization", time_steps=2, num_steps=1, trotter_depth=_MAX_TROTTER_DEPTH + 1)
        )
    simulator = build_simulator(
        _selection(
            simulator="trotterization",
            time_steps=_MAX_TIME_STEPS,
            num_steps=_MAX_NUM_STEPS,
            trotter_depth=_MAX_TROTTER_DEPTH,
            shots=_MAX_SHOTS,
        )
    )
    assert simulator.time_steps == _MAX_TIME_STEPS
    assert simulator.num_steps == _MAX_NUM_STEPS
    assert simulator.trotter_depth == _MAX_TROTTER_DEPTH
    assert simulator.circuit_backend.shots == _MAX_SHOTS


@pytest.mark.qutip
def test_qutip_accepts_the_time_step_limit() -> None:
    pytest.importorskip("qutip")
    simulator = build_simulator(_selection(time_steps=_MAX_TIME_STEPS))
    assert simulator.time_steps == _MAX_TIME_STEPS


def test_added_operator_details_fail_before_import(forbid_qutip: None) -> None:
    bare = [[1, 2], [0, 1]]
    with pytest.raises(ValueError, match="from 1 to 8"):
        build_simulator(_added(qubits="0"))
    with pytest.raises(ValueError, match="from 1 to 8"):
        build_simulator(_added(qubits="9"))
    with pytest.raises(ValueError, match="operator objects"):
        build_simulator(_added(terms=["nope"]))
    with pytest.raises(ValueError, match="must be 4×4"):
        build_simulator(_added(qubits="2", basis="00", terms=[{"id": "hamiltonian", "matrix": _Z_MATRIX}]))
    with pytest.raises(ValueError, match="local Hamiltonian matrix must be Hermitian"):
        build_simulator(_added(terms=[{"id": "local_hamiltonian", "matrix": _JUMP, "sites": [0]}]))
    with pytest.raises(ValueError, match="unknown operator"):
        build_simulator(_added(terms=[{"id": "nope", "matrix": _Z_MATRIX}]))
    with pytest.raises(ValueError, match="square"):
        build_simulator(_added(terms=[{"id": "hamiltonian", "matrix": [[[1, 0], [0, 0]], [[0, 0]]]}]))
    with pytest.raises(ValueError, match="power of two"):
        build_simulator(_added(terms=[{"id": "hamiltonian", "matrix": [[[1, 0]]]}]))
    with pytest.raises(ValueError, match="Hermitian"):
        build_simulator(_added(terms=[{"id": "hamiltonian", "matrix": bare}]))
    with pytest.raises(ValueError, match="finite numbers"):
        build_simulator(_added(terms=[{"id": "hamiltonian", "matrix": [[True, 0], [0, 1]]}]))
    with pytest.raises(ValueError, match="finite numbers"):
        text_matrix = [[["nope", 0], [0, 0]], [[0, 0], [1, 0]]]
        build_simulator(_added(terms=[{"id": "hamiltonian", "matrix": text_matrix}]))
    with pytest.raises(ValueError, match="finite numbers"):
        nan_matrix = [[[float("nan"), 0], [0, 0]], [[0, 0], [1, 0]]]
        build_simulator(_added(terms=[{"id": "hamiltonian", "matrix": nan_matrix}]))
    with pytest.raises(ValueError, match="non-empty list"):
        build_simulator(_added(terms=[{"id": "local_hamiltonian", "matrix": _Z_MATRIX, "sites": []}]))
    with pytest.raises(ValueError, match="indexes from 0 to 0"):
        build_simulator(_added(terms=[{"id": "local_hamiltonian", "matrix": _Z_MATRIX, "sites": [1]}]))
    with pytest.raises(ValueError, match="indexes from 0 to 0"):
        build_simulator(_added(terms=[{"id": "local_hamiltonian", "matrix": _Z_MATRIX, "sites": [True]}]))
    with pytest.raises(ValueError, match="unique"):
        build_simulator(_added(terms=[{"id": "local_hamiltonian", "matrix": _Z_MATRIX, "sites": [0, 0]}]))


def test_angle_list_rejects_non_finite_numbers(forbid_qutip: None) -> None:
    with pytest.raises(ValueError, match="finite real numbers"):
        build_simulator(_selection(state="angle", angles=[True, 0.0]))
    with pytest.raises(ValueError, match="finite real numbers"):
        build_simulator(_selection(state="angle", angles=["0", 0.0]))
    with pytest.raises(ValueError, match="finite real numbers"):
        build_simulator(_selection(state="angle", angles=[float("nan"), 0.0]))


@pytest.mark.qiskit
def test_trotterization_rejects_an_added_lindblad() -> None:
    pytest.importorskip("qiskit")
    with pytest.raises(ValueError, match="closed-system only"):
        build_simulator(
            _added(
                simulator="trotterization",
                terms=[{"id": "hamiltonian", "matrix": _Z_MATRIX}, {"id": "lindblad", "matrix": _JUMP, "sites": [0]}],
            )
        )
