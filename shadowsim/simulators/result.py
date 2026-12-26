"""Structured simulation result with metadata and serialize/reload."""

import json
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import NpzFile

from shadowsim.backends.circuit import from_qiskit
from shadowsim.backends.program import Program

# Real, integer, and complex arrays. Object arrays are excluded: NumPy stores
# them as pickles, and unpickling runs the payload.
_NUMERIC_KINDS = frozenset("biufc")


def package_version() -> str:
    """Return the installed ``shadowsim`` version, or ``"unknown"`` if unavailable."""
    try:
        return version("shadowsim")
    except PackageNotFoundError:
        return "unknown"


def _as_float_array(values: Sequence[float] | np.ndarray) -> npt.NDArray[np.float64]:
    return np.asarray(values, dtype=np.float64)


def _numeric_array(values: np.ndarray, label: str) -> np.ndarray:
    """Return ``values`` when it can be stored without pickle."""
    array = np.asarray(values)
    if array.dtype.hasobject or array.dtype.kind not in _NUMERIC_KINDS:
        raise ValueError(f"{label} must be a numeric array, got dtype {array.dtype}")
    return array


def _write_archive(path: Path, arrays: Sequence[np.ndarray]) -> None:
    """Write numeric arrays to ``path`` as ``arr0``, ``arr1``, ...

    One entry per array keeps jagged shapes. Each entry is saved with
    ``allow_pickle=False``. ``np.savez`` is not given that keyword: NumPy 2.0
    stores it as an array named ``allow_pickle``.
    """
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for index, array in enumerate(arrays):
            numeric = _numeric_array(array, f"{path.name} entry {index}")
            buffer = BytesIO()
            np.save(buffer, numeric, allow_pickle=False)
            archive.writestr(f"arr{index}.npy", buffer.getvalue())


def _is_pickle_refusal(exc: BaseException) -> bool:
    return "pickle" in str(exc).lower()


def _read_array_file(path: Path) -> np.ndarray | NpzFile:
    """Load ``path`` with ``allow_pickle=False``.

    Raises:
        ValueError: If NumPy refuses the file because it contains a pickle.
            The payload is not executed.
    """
    try:
        return np.load(path, allow_pickle=False)
    except ValueError as exc:
        if _is_pickle_refusal(exc):
            raise ValueError(f"{path.name} contains a pickle payload and was not loaded") from exc
        raise


def _read_npy(path: Path) -> np.ndarray:
    loaded = _read_array_file(path)
    if isinstance(loaded, np.ndarray):
        return np.array(loaded, copy=True)
    loaded.close()
    raise ValueError(f"expected an array in {path}")


def _array_index(name: str) -> int | None:
    prefix = "arr"
    if not name.startswith(prefix):
        return None
    suffix = name[len(prefix) :]
    if not suffix.isascii() or not suffix.isdigit():
        return None
    return int(suffix)


def _ordered_archive_names(names: Sequence[str], path: Path) -> list[str]:
    indexed: list[tuple[int, str]] = []
    for name in names:
        index = _array_index(name)
        if index is None:
            raise ValueError(f"unexpected array {name!r} in {path.name}")
        indexed.append((index, name))
    indexed.sort()
    indexes = [index for index, _name in indexed]
    if indexes != list(range(len(indexes))):
        raise ValueError(f"{path.name} is missing an array or contains a duplicate name")
    return [name for _index, name in indexed]


def _read_archive(path: Path) -> list[np.ndarray]:
    loaded = _read_array_file(path)
    if isinstance(loaded, np.ndarray):
        raise ValueError(f"expected an array archive at {path}")
    with loaded:
        names = _ordered_archive_names(loaded.files, path)
        try:
            arrays = [np.array(loaded[name], copy=True) for name in names]
        except ValueError as exc:
            if _is_pickle_refusal(exc):
                raise ValueError(f"{path.name} contains a pickle payload and was not loaded") from exc
            raise
    return [_numeric_array(array, f"{path.name} entry {index}") for index, array in enumerate(arrays)]


def _observables_from_npy(raw: np.ndarray) -> list[npt.NDArray[np.float64]]:
    """Read a numeric ``observables.npy`` written by an older version.

    A stacked 2D array is one trace per row. A 1D array and a scalar are one trace.
    """
    if raw.ndim == 0:
        return [_as_float_array(raw)]
    if raw.ndim == 1:
        return [_as_float_array(raw)]
    return [_as_float_array(row) for row in raw]


def _load_observables(root: Path) -> list[npt.NDArray[np.float64]]:
    archive = root / "observables.npz"
    if archive.is_file():
        return [_as_float_array(array) for array in _read_archive(archive)]
    legacy = root / "observables.npy"
    if legacy.is_file():
        return _observables_from_npy(_read_npy(legacy))
    raise FileNotFoundError(f"missing observables.npz in {root}")


def _load_states(root: Path) -> list[np.ndarray]:
    archive = root / "states.npz"
    if archive.is_file():
        return _read_archive(archive)
    if (root / "states.npy").is_file():
        raise ValueError(f"states.npy is an older object-array format; re-save states as a numeric {archive.name}")
    raise FileNotFoundError(f"meta.json claims states but {archive} is missing")


def _load_counts(root: Path) -> list[dict[str, int]]:
    """Read ``counts.json``: one dict of bitstring to shot count per time point."""
    path = root / "counts.json"
    if not path.is_file():
        raise FileNotFoundError(f"meta.json claims counts but {path} is missing")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path.name} must be a list of counts")
    counts: list[dict[str, int]] = []
    for item in raw:
        if not isinstance(item, dict) or not all(
            isinstance(key, str) and isinstance(value, int) and not isinstance(value, bool)
            for key, value in item.items()
        ):
            raise ValueError(f"{path.name} must map bitstrings to integer shot counts")
        counts.append(dict(item))
    return counts


@dataclass(frozen=True)
class SimulationResult:
    """Outputs from a simulator ``simulate()`` / ``run()`` call.

    Attributes:
        times: Simulation time grid.
        observables: One expectation trajectory per measured observable / group.
        states: Optional state trajectory (``None`` when the backend does not store states).
        seed: Random seed used for the run, if any.
        algorithm: Backend identifier (typically the simulator ``id``).
        runtime: Wall-clock seconds for the ``simulate()`` call, if recorded.
        metadata: Reproducibility and parameter metadata (version, params, …).
        counts: One shot-count dict per entry of ``times`` (``None`` when the
            backend does not sample). Bit ``i`` of a key is system qubit ``i``.
    """

    times: npt.NDArray[np.float64]
    observables: list[npt.NDArray[np.float64]]
    states: list[np.ndarray] | None = None
    seed: int | None = None
    algorithm: str = ""
    runtime: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    counts: list[dict[str, int]] | None = None

    def save(self, path: str | Path) -> Path:
        """Write this result to a directory as numeric arrays plus ``meta.json``.

        Layout::

            path/
              times.npy
              observables.npz
              states.npz   # only when ``states`` is not None
              counts.json  # only when ``counts`` is not None
              meta.json

        Traces and states keep their shapes, including jagged traces. Archives
        contain only numeric arrays, so ``load`` can read them with
        ``allow_pickle=False``.
        """
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "times.npy", np.asarray(self.times))
        _write_archive(out / "observables.npz", [_as_float_array(obs) for obs in self.observables])
        states_path = out / "states.npz"
        if self.states is None:
            states_path.unlink(missing_ok=True)
        else:
            _write_archive(states_path, self.states)
        counts_path = out / "counts.json"
        if self.counts is None:
            counts_path.unlink(missing_ok=True)
        else:
            counts_path.write_text(json.dumps(self.counts, sort_keys=True) + "\n", encoding="utf-8")
        # Drop the previous object-array files so a re-save cannot be loaded as a pickle.
        (out / "observables.npy").unlink(missing_ok=True)
        (out / "states.npy").unlink(missing_ok=True)
        meta = {
            "seed": self.seed,
            "algorithm": self.algorithm,
            "runtime": self.runtime,
            "metadata": self.metadata,
            "has_states": self.states is not None,
            "has_counts": self.counts is not None,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "SimulationResult":
        """Reload a result previously written by ``save``.

        Array files are read with ``allow_pickle=False``. A numeric
        ``observables.npy`` from an older save still loads. Object-dtype arrays
        and other pickle payloads are rejected and not executed. ``states.npy``
        from an older save is refused, because that file was an object array.
        """
        root = Path(path)
        if not root.is_dir():
            raise FileNotFoundError(f"SimulationResult directory not found: {root}")
        meta_path = root / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"missing meta.json in {root}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        times = _read_npy(root / "times.npy")
        observables = _load_observables(root)
        states: list[np.ndarray] | None = None
        if meta.get("has_states", False):
            states = _load_states(root)
        counts: list[dict[str, int]] | None = None
        if meta.get("has_counts", False):
            counts = _load_counts(root)
        return cls(
            times=times,
            observables=observables,
            states=states,
            seed=meta.get("seed"),
            algorithm=str(meta.get("algorithm", "")),
            runtime=meta.get("runtime"),
            metadata=dict(meta.get("metadata") or {}),
            counts=counts,
        )


_CIRCUIT_METRIC_NAMES = ("depth", "width", "gate_count", "t_count", "toffoli_count")


def _circuit_metric_fields(simulator: object) -> dict[str, int | str]:
    """Return transpiled circuit metrics for ``simulator``.

    The circuit is the one ``metrics_circuit`` builds, measured by the methods
    of the same names on ``circuit_backend``. Every field is ``"N/A"`` when
    that backend or circuit is missing, a method is missing, a method raises
    ``NotImplementedError``, or a method returns a non-integer.
    """
    unavailable: dict[str, int | str] = {name: "N/A" for name in _CIRCUIT_METRIC_NAMES}
    backend = getattr(simulator, "circuit_backend", None)
    build = getattr(simulator, "metrics_circuit", None)
    if backend is None or not callable(build):
        return unavailable
    methods: list[Callable[[object], object]] = []
    for name in _CIRCUIT_METRIC_NAMES:
        method = getattr(backend, name, None)
        if not callable(method):
            return unavailable
        methods.append(method)
    try:
        circuit = build()
        if not isinstance(circuit, Program) and hasattr(circuit, "data"):
            circuit = from_qiskit(circuit)
        values = [method(circuit) for method in methods]
    except NotImplementedError:
        return unavailable
    counted: list[int] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            return unavailable
        counted.append(value)
    return dict(zip(_CIRCUIT_METRIC_NAMES, counted, strict=True))


def _int_metric(value: object) -> int | None:
    """Return ``value`` when it is an ``int`` other than ``bool``."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _shot_fields(simulator: object) -> dict[str, int | None]:
    """Return shot totals for ``simulator``.

    After a run, ``last_result`` supplies the jobs that finished. A result
    without those fields reports ``None``. With no result, ``num_jobs`` is
    ``len(tlist)`` and ``total_shots`` is ``shots_per_job * num_jobs``.
    """
    empty: dict[str, int | None] = {"shots_per_job": None, "num_jobs": None, "total_shots": None}
    result = getattr(simulator, "last_result", None)
    if result is not None:
        metadata = getattr(result, "metadata", None)
        if isinstance(metadata, dict):
            num_jobs = _int_metric(metadata.get("num_jobs"))
            total_shots = _int_metric(metadata.get("total_shots"))
            if num_jobs is not None and total_shots is not None:
                return {
                    "shots_per_job": _int_metric(metadata.get("shots_per_job")),
                    "num_jobs": num_jobs,
                    "total_shots": total_shots,
                }
        return empty
    backend = getattr(simulator, "circuit_backend", None)
    shots_per_job = _int_metric(getattr(simulator if backend is None else backend, "shots", None))
    if shots_per_job is None:
        return empty
    num_jobs = len(getattr(simulator, "tlist"))
    return {
        "shots_per_job": shots_per_job,
        "num_jobs": num_jobs,
        "total_shots": shots_per_job * num_jobs,
    }


def _resource_record(simulator: object, wall_time: float | None) -> dict[str, object]:
    """Return one simulator's runtime, shot budget, and circuit metrics."""
    return {
        "simulator_id": getattr(simulator, "id"),
        "wall_time_s": wall_time,
        **_shot_fields(simulator),
        **_circuit_metric_fields(simulator),
    }


def save_resource_metrics(
    simulator: object,
    wall_time: float | None,
    *,
    path: Path | None = None,
    output_dir: str | Path = "results",
) -> Path:
    """Write one simulator's runtime and shot budget as JSON.

    When ``path`` is set, that file is written and ``output_dir`` is ignored.
    Otherwise a timestamped ``resource_metrics_*.json`` file is written under
    ``output_dir`` (default ``results/``), which is created if it does not exist.

    The payload is ``{"resources": [record]}``. After a sampling run, shot
    fields come from ``last_result``. With no result, ``num_jobs`` is
    ``len(tlist)`` and ``total_shots`` is ``shots_per_job * num_jobs``. Shot
    fields are ``None`` when the run did not sample. ``depth``, ``width``,
    ``gate_count``, ``t_count``, and ``toffoli_count`` are integers when the
    backend can measure ``metrics_circuit``. Each is ``"N/A"`` when it cannot.
    """
    if path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = Path(output_dir) / f"resource_metrics_{stamp}.json"
    else:
        path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"resources": [_resource_record(simulator, wall_time)]}
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
