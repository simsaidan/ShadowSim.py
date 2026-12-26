"""List the concrete simulators for the builder page."""

import importlib
import inspect
import types
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict, Union, get_args, get_origin

from shadowsim import simulators
from shadowsim._optional import import_optional
from shadowsim.simulators.simulator import Simulator

# Page budgets for names the builder already caps. A new chip does not need an
# entry here: its kind, default, and label come from the constructor.
_TIME_STEPS = "time_steps"
_NUM_STEPS = "num_steps"
_TROTTER_DEPTH = "trotter_depth"
_ORDER = "order"
_SEED = "seed"

_ChipKind = Literal["integer", "choice", "number", "text"]


@dataclass(frozen=True)
class _PagePolicy:
    """Page label, default, and bounds for one already-capped chip name."""

    label: str
    default: str
    minimum: int | None = None
    maximum: int | None = None
    observables_default: str | None = None
    use_constructor_default: bool = False


_PAGE_POLICY: dict[str, _PagePolicy] = {
    _TIME_STEPS: _PagePolicy("Time steps", "11", minimum=1, maximum=500, observables_default="101"),
    _NUM_STEPS: _PagePolicy("Product steps", "4", minimum=1, maximum=100),
    _TROTTER_DEPTH: _PagePolicy("Trotter depth", "1", minimum=1, maximum=100, use_constructor_default=True),
    _ORDER: _PagePolicy("Order", "1", use_constructor_default=True),
    _SEED: _PagePolicy("Seed", "0"),
}

# Constructor parameters the page fills. ``basis`` is glued onto the previous
# argument so an empty measurement leaves that argument unchanged.
_STRUCTURAL: dict[str, str] = {
    "hamiltonians": "{hamiltonians}",
    "lindblads": "{lindblads}",
    "initial_state": "state",
    "observables": "e_ops",
    "num_qubits": "num_qubits={qubits}",
    "total_time": "total_time={total}",
    "circuit_backend": "circuit_backend={backend}",
}

# Constructor knobs the page does not edit. Backend ``shots`` is the shot
# budget. ``basis`` is filled from the measurement.
_HIDDEN = frozenset({"workers", "verbose", "progress", "shots", "basis"})


class ListedSimulatorField(TypedDict):
    """One constructor setting the builder page can edit.

    ``choices`` is present when ``kind`` is ``choice``. ``minimum`` and
    ``maximum`` are present when the integer is bounded. ``default`` is the
    text that fills the chip. A missing posted value uses that default.
    """

    name: str
    label: str
    kind: _ChipKind
    default: str
    choices: NotRequired[list[str]]
    minimum: NotRequired[int]
    maximum: NotRequired[int]


class ListedSimulator(TypedDict):
    """Display record for one concrete simulator."""

    id: str
    title: str
    detail: str
    phrase: str
    setup: str
    observables: bool
    samples: bool
    closed_system: bool
    fields: list[ListedSimulatorField]


def listed_simulators() -> list[ListedSimulator]:
    """Return the exported simulator classes whose modules import successfully.

    :class:`~shadowsim.simulators.simulator.Simulator` itself is omitted. A class
    is skipped when its extra is not installed. ``observables`` is true when the
    constructor takes ``observables``, so the page uses the explicit-operator
    path. ``samples`` is true when the class sets ``requires_sampling_backend``,
    so the page pairs it only with a backend that has a shot budget.
    ``closed_system`` is true when the class sets that attribute. ``title`` and
    ``phrase`` are the class ``title`` attribute. A class without one uses its
    name with ``Simulator`` removed.

    ``fields`` lists the chip parameters that constructor takes, in signature
    order. Structural arguments the page fills are omitted, as are ``workers``,
    ``verbose``, ``progress``, ``shots``, and ``basis``. Remaining parameters
    become chips when the annotation is ``int``, ``float``, ``str``, one of
    those with ``None``, or a ``Literal`` of ints or strings. ``time_steps``
    defaults to 101 when the constructor records observables and 11 otherwise.
    ``num_steps`` defaults to 4 and ``seed`` to 0. ``trotter_depth`` and
    ``order`` use the constructor default. A bounded integer carries
    ``minimum`` and ``maximum``. Any other chip uses the constructor default,
    or a type default when that parameter is required.

    ``setup`` names the class and walks the constructor. The page's values stay
    as placeholders: ``{name}``, ``{hamiltonians}``, ``{lindblads}``, ``state``,
    ``e_ops``, ``{qubits}``, ``{total}``, and ``{backend}``. ``{basis}`` is
    glued to the argument before ``basis``. Each chip parameter is written
    ``name={name}``. An optional parameter that is not a chip is omitted. A
    required parameter the page does not fill is left as its name.

    Returns:
        Simulators the builder page can offer.

    Raises:
        ImportError: None of the simulator modules could be imported.
    """
    listed: list[ListedSimulator] = []
    for class_name, (module_name, extra) in simulators._EXPORTS.items():
        try:
            module = (
                importlib.import_module(module_name) if extra is None else import_optional(module_name, extra=extra)
            )
        except ImportError:
            continue
        value = getattr(module, class_name, None)
        if not isinstance(value, type) or not issubclass(value, Simulator) or value is Simulator:
            continue
        listed.append(_describe_simulator(value))
    if not listed:
        raise ImportError("no simulators could be imported")
    return listed


def _chip_default(name: str, *, observables: bool = False) -> str:
    """Return the page default for the chip parameter ``name``.

    Args:
        name: A key of :data:`_PAGE_POLICY`.
        observables: Use the observables default when that parameter has one.
    """
    spec = _PAGE_POLICY[name]
    if observables and spec.observables_default is not None:
        return spec.observables_default
    return spec.default


def _chip_maximum(name: str) -> int:
    """Return the inclusive upper bound for the chip parameter ``name``.

    Args:
        name: A key of :data:`_PAGE_POLICY` whose spec sets ``maximum``.

    Raises:
        KeyError: ``name`` is not a bounded chip parameter.
    """
    maximum = _PAGE_POLICY[name].maximum
    if maximum is None:
        raise KeyError(name)
    return maximum


def _catalog_title(cls: type, stem: str) -> str:
    """Return the board title for ``cls``.

    A class ``title`` is that string. Otherwise ``stem`` is the class name with
    ``Simulator`` removed, so a simulator that does not set ``title`` still lists.
    """
    title = getattr(cls, "title", None)
    if isinstance(title, str) and title:
        return title
    return stem


def _describe_simulator(cls: type) -> ListedSimulator:
    """Describe one simulator class."""
    stem = cls.__name__.removesuffix("Simulator")
    title = _catalog_title(cls, stem)
    document = inspect.getdoc(cls)
    detail = stem if document is None else document.split("\n", 1)[0].replace("``", "")
    parameters = [
        parameter
        for parameter in inspect.signature(cls).parameters.values()
        if parameter.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        and parameter.name not in {"self", "cls"}
    ]
    observables = any(parameter.name == "observables" for parameter in parameters)
    return {
        "id": stem.lower(),
        "title": title,
        "detail": detail,
        "phrase": title,
        "setup": _simulator_setup(cls, parameters),
        "observables": observables,
        "samples": bool(getattr(cls, "requires_sampling_backend", False)),
        "closed_system": bool(getattr(cls, "closed_system", False)),
        "fields": _simulator_fields(parameters, observables),
    }


def _simulator_fields(parameters: list[inspect.Parameter], observables: bool) -> list[ListedSimulatorField]:
    """Return chip fields for the constructor parameters the page can edit."""
    listed: list[ListedSimulatorField] = []
    for parameter in parameters:
        field = _simulator_field(parameter, observables)
        if field is not None:
            listed.append(field)
    return listed


def _simulator_field(parameter: inspect.Parameter, observables: bool) -> ListedSimulatorField | None:
    """Describe one chip parameter, or ``None`` when the page does not edit it."""
    if parameter.name in _STRUCTURAL or parameter.name in _HIDDEN:
        return None
    kind = _chip_kind(parameter.annotation)
    if kind is None:
        return None
    policy = _PAGE_POLICY.get(parameter.name)
    default = _field_default(parameter, kind, policy, observables)
    label = policy.label if policy is not None else _chip_label(parameter.name)
    if kind == "choice":
        return {
            "name": parameter.name,
            "label": label,
            "kind": "choice",
            "default": default,
            "choices": _literal_choices(parameter.annotation) or [],
        }
    listed: ListedSimulatorField = {
        "name": parameter.name,
        "label": label,
        "kind": kind,
        "default": default,
    }
    if kind == "integer" and policy is not None:
        if policy.minimum is not None:
            listed["minimum"] = policy.minimum
        if policy.maximum is not None:
            listed["maximum"] = policy.maximum
    return listed


def _is_chip_parameter(parameter: inspect.Parameter) -> bool:
    """Return whether ``parameter`` is a chip the page can edit."""
    if parameter.name in _STRUCTURAL or parameter.name in _HIDDEN:
        return False
    return _chip_kind(parameter.annotation) is not None


def _chip_kind(annotation: object) -> _ChipKind | None:
    """Return the chip kind for ``annotation``, or ``None`` when it is unsupported."""
    annotation = _unwrap_optional(annotation)
    if _literal_choices(annotation) is not None:
        return "choice"
    if annotation is int:
        return "integer"
    if annotation is float:
        return "number"
    if annotation is str:
        return "text"
    return None


def _unwrap_optional(annotation: object) -> object:
    """Return ``annotation`` without a surrounding ``None`` union."""
    origin = get_origin(annotation)
    if origin not in (Union, types.UnionType):
        return annotation
    args = [item for item in get_args(annotation) if item is not type(None)]
    if len(args) == 1:
        return args[0]
    return annotation


def _chip_label(name: str) -> str:
    """Return the card label for chip parameter ``name``."""
    return name.replace("_", " ").capitalize()


def _field_default(
    parameter: inspect.Parameter,
    kind: _ChipKind,
    policy: _PagePolicy | None,
    observables: bool,
) -> str:
    """Return the chip text for ``parameter``."""
    if policy is not None:
        if observables and policy.observables_default is not None:
            return policy.observables_default
        if policy.use_constructor_default:
            text = _constructor_default_text(parameter.default)
            if text:
                return text
        return policy.default
    text = _constructor_default_text(parameter.default)
    if text:
        return text
    if kind == "choice":
        choices = _literal_choices(parameter.annotation) or []
        return choices[0] if choices else ""
    if kind == "text":
        return ""
    return "1"


def _constructor_default_text(value: object) -> str:
    """Return chip text for a constructor default, or an empty string."""
    if value is inspect.Parameter.empty or value is None or isinstance(value, bool):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        return format(value, ".16g")
    if isinstance(value, int):
        return str(value)
    return ""


def _literal_choices(annotation: object) -> list[str] | None:
    """Return string members of a ``Literal`` annotation."""
    annotation = _unwrap_optional(annotation)
    if get_origin(annotation) is not Literal:
        return None
    choices: list[str] = []
    for item in get_args(annotation):
        if isinstance(item, bool) or not isinstance(item, (str, int)):
            return None
        choices.append(str(item))
    return choices or None


def _simulator_setup(cls: type, parameters: list[inspect.Parameter]) -> str:
    """Return the preview call for ``cls``, with page values left as placeholders."""
    arguments: list[str] = []
    for parameter in parameters:
        name = parameter.name
        if name == "basis":
            if arguments:
                arguments[-1] = f"{arguments[-1]}{{basis}}"
            else:
                arguments.append("{basis}")
            continue
        structural = _STRUCTURAL.get(name)
        if structural is not None:
            arguments.append(structural)
            continue
        if _is_chip_parameter(parameter):
            arguments.append(f"{name}={{{name}}}")
            continue
        if parameter.default is inspect.Parameter.empty:
            arguments.append(name)
    if not arguments:
        return f"{{name}} = {cls.__name__}()"
    body = "".join(f"    {argument},\n" for argument in arguments)
    return f"{{name}} = {cls.__name__}(\n{body})"
