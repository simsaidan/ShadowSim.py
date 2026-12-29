"""Shared product-formula simulator run loop."""

from collections.abc import Callable, Sequence
from time import perf_counter
from typing import Any, Literal, cast

from shadowsim._optional import import_optional
from shadowsim.backends._arguments import _require_shots
from shadowsim.backends.circuit import (
    CircuitBackend,
    ExpectationBackend,
    SamplingBackend,
    backend_capabilities,
    backend_samples,
    backend_shots,
)
from shadowsim.backends.program import Barrier, Hadamard, Measure, Operation, Program, Unitary
from shadowsim.simulators._time_points import TimeCall, map_time_points
from shadowsim.simulators.reducers import QUBIT_EXPECTATIONS
from shadowsim.simulators.result import SimulationResult
from shadowsim.simulators.simulator import Simulator
from shadowsim.utils.flip_dict import flip_dict

__all__ = ["ProductFormulaSimulator"]

ProgressCallback = Callable[[int, int], None]


def _check_order(order: int) -> None:
    """Reject product-formula orders other than 1 or 2."""
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")


def _check_seed(seed: object) -> None:
    """Raise unless ``seed`` is an ``int`` or ``None``.

    Raises:
        TypeError: ``seed`` is a ``bool`` or some other non-integer.
    """
    if isinstance(seed, bool) or (seed is not None and not isinstance(seed, int)):
        raise TypeError("seed must be an int or None")


def _check_workers(workers: object) -> int:
    """Return ``workers`` when it is a positive integer.

    Raises:
        TypeError: ``workers`` is not an ``int``. ``bool`` is rejected.
        ValueError: ``workers`` is less than 1.
    """
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError("workers must be an int")
    if workers < 1:
        raise ValueError("workers must be a positive integer")
    return workers


def _checked_basis(basis: str | None, num_qubits: int) -> str:
    """Return one measurement basis letter per qubit. ``None`` is all ``Z``."""
    if basis is None:
        return "Z" * num_qubits
    if not isinstance(basis, str) or len(basis) != num_qubits or any(letter not in "XYZ" for letter in basis):
        raise ValueError(f"basis must be {num_qubits} letters from X, Y, and Z, one per qubit")
    return basis


# S†. Named gates other than Hadamard stay out of a program.
_S_DAGGER = ((1, 0), (0, -1j))


def _default_circuit_backend() -> CircuitBackend:
    """Return Aer. The import happens only when a caller omitted a backend."""
    aer = import_optional("shadowsim.backends.aer", extra="qiskit")
    return aer.AerCircuitBackend()


def _rotate_to_basis(basis: str | None, num_qubits: int, *, offset: int = 0) -> list[Operation]:
    """Return rotations so a following Z measurement reads ``basis``.

    ``X`` appends a Hadamard. ``Y`` appends ``S†`` and then a Hadamard. ``Z``
    appends nothing. Qubit ``i`` is recorded at index ``offset + i``.

    Args:
        basis: Measurement letters, one per qubit. ``None`` is all ``Z``.
        num_qubits: Number of system qubits.
        offset: Index of system qubit 0. An ancilla before the body uses ``1``.

    Returns:
        The rotations, in qubit order.

    Raises:
        ValueError: ``basis`` is not one ``X``, ``Y``, or ``Z`` per qubit.
    """
    operations: list[Operation] = []
    for qubit, letter in enumerate(_checked_basis(basis, num_qubits)):
        index = offset + qubit
        if letter == "Y":
            operations.append(Unitary(_S_DAGGER, (index,)))
        if letter in "XY":
            operations.append(Hadamard(index))
    return operations


def _measure_all(num_qubits: int) -> list[Operation]:
    """Return the barrier and one measurement per qubit that ``measure_all`` appends.

    Args:
        num_qubits: Qubits to measure, starting at index 0.

    Returns:
        A barrier across those qubits, then ``Measure(i, i)`` for each one.
    """
    qubits = tuple(range(num_qubits))
    return [Barrier(qubits), *[Measure(qubit, qubit) for qubit in qubits]]


def _measure_system(num_qubits: int, offset: int) -> list[Operation]:
    """Return one measurement of each system qubit onto classical bits ``0..n-1``.

    Args:
        num_qubits: Number of system qubits.
        offset: Index of system qubit 0. An ancilla before the body uses ``1``.

    Returns:
        ``Measure(offset + i, i)`` for each system qubit.
    """
    return [Measure(offset + index, index) for index in range(num_qubits)]


def _with_operations(program: Program, extra: Sequence[Operation], *, num_clbits: int) -> Program:
    """Return ``program`` with ``extra`` appended and ``num_clbits`` classical bits."""
    return Program(program.num_qubits, num_clbits, (*program.operations, *extra))


def _sample_program(
    program: Program,
    *,
    shots: int,
    seed: int | None,
    circuit_backend: SamplingBackend,
) -> dict[str, int]:
    """Run one finished program and return shot counts.

    The function is module-level so a process pool can pickle it.

    Args:
        program: Measured program to execute.
        shots: Number of shots.
        seed: Optional shot seed.
        circuit_backend: Sampling backend.

    Returns:
        Mapping from bitstring to shot count.
    """
    return circuit_backend.run_counts(program, shots=shots, seed=seed)


def _system_counts(counts: dict[str, int], skip: int = 0) -> dict[str, int]:
    """Return counts with bit ``i`` of each key as system qubit ``i``.

    ``counts`` uses Qiskit keys, where the rightmost bit is circuit qubit 0. The
    first ``skip`` circuit qubits are not system qubits. Their bits are dropped
    and the shots that differ only there are added together.
    """
    system: dict[str, int] = {}
    for bitstring, shot_count in flip_dict(counts).items():
        key = bitstring[skip:]
        system[key] = system.get(key, 0) + shot_count
    return system


def _resolve_execution(
    backend: object,
    shots: int | None,
    *,
    requires_sampling: bool,
    sampling_error: str,
) -> tuple[bool, int | None]:
    """Return whether this run samples, and the shot count when it does.

    A requested ``shots`` samples when the backend can. A backend that stores
    ``shots`` keeps that budget, and a requested count must match it. With no
    request, the backend's default mode is used.
    """
    capabilities = backend_capabilities(backend)
    requested = None if shots is None else _require_shots(shots)
    stores_shots = hasattr(backend, "shots")
    if requested is not None:
        if not capabilities.sampling:
            raise ValueError("this backend does not support shot counts")
        if stores_shots:
            stored = backend_shots(backend)
            if stored != requested:
                raise ValueError("shots must match the backend shot budget")
            return True, stored
        return True, requested
    if backend_samples(backend):
        return True, backend_shots(backend)
    if requires_sampling:
        raise ValueError(sampling_error)
    if not capabilities.expectations:
        raise ValueError("this backend returns neither shot counts nor Pauli expectations")
    return False, None


class ProductFormulaSimulator(Simulator):
    """Check shared run settings and simulate each time point.

    A subclass checks its own operators, calls ``_configure_run``, and supplies
    the unmeasured program for one time. ``_evolution_program`` is that hook.
    The runner rotates each system qubit into ``basis``, adds the measurement
    for a sampling run, and talks to the backend. ``simulate`` runs every time
    in ``tlist``, serially or on a process pool.

    A subclass that still implements ``_time_point_call`` keeps that sampling
    path until it moves onto ``_evolution_program``. ``requires_sampling_backend``
    rejects a run that does not sample. ``sampling_backend_error`` is the
    message. ``counts_skip`` is how many leading circuit qubits are dropped
    from each counts key. ``system_offset`` is the index of system qubit 0.
    ``measure_full_register`` measures every circuit qubit; otherwise only the
    system qubits are measured. An expectation run stays in the calling
    process. A subclass on the old path that accepts one implements
    ``_expectation_samples``.
    """

    requires_sampling_backend: bool = False
    sampling_backend_error: str = ""
    counts_skip: int = 0
    system_offset: int = 0
    measure_full_register: bool = True
    _records_product_order: bool = False

    num_steps: int
    trotter_depth: int
    order: Literal[1, 2]
    verbose: bool
    seed: int | None
    circuit_backend: SamplingBackend | ExpectationBackend
    basis: str
    progress: ProgressCallback | None
    workers: int
    shots: int | None
    _sampling: bool
    _shot_jobs: list[int]

    def _configure_run(
        self,
        *,
        num_steps: int,
        verbose: bool,
        seed: int | None,
        progress: ProgressCallback | None,
        workers: int,
        circuit_backend: SamplingBackend | ExpectationBackend | None,
        basis: str | None,
        trotter_depth: int | None = None,
        order: Literal[1, 2] | None = None,
        shots: int | None = None,
    ) -> None:
        """Check and store the shared run settings.

        ``Simulator.__init__`` has already stored ``num_qubits``. ``num_steps`` is
        stored as given; the subclass checks it. Pass ``trotter_depth`` and
        ``order`` together, or omit both.

        Args:
            num_steps: Product steps in one time sample.
            verbose: Print each time point as it runs.
            seed: Shot seed. ``None`` leaves the backend unseeded. ``bool`` is rejected.
            progress: Optional ``(index, total)`` callback.
            workers: Process-pool size. ``1`` runs in this process.
            circuit_backend: Sampling or expectation backend. ``None`` uses Aer.
            basis: Measurement letters, one per qubit. ``None`` is all ``Z``.
            trotter_depth: Slices inside one time sample. Omit it when the subclass
                has no product-formula depth.
            order: Product order ``1`` or ``2``. Omit it with ``trotter_depth``.
            shots: Shot count for this run. ``None`` uses the backend default.

        Raises:
            TypeError: ``seed`` or ``workers`` has the wrong type, or backend
                capabilities have the wrong type.
            ValueError: ``workers`` or ``trotter_depth`` is not positive, ``order``
                is not 1 or 2, ``basis`` is malformed, the shot count is invalid,
                a sampling-only subclass is not sampling, the backend cannot
                sample a requested shot count, the requested count does not match
                the backend budget, the backend returns neither counts nor
                expectations, or an expectation run is paired with ``workers``
                greater than 1.
        """
        _check_seed(seed)
        checked_workers = _check_workers(workers)
        if trotter_depth is not None and trotter_depth <= 0:
            raise ValueError("trotter_depth must be a positive integer")
        if order is not None:
            _check_order(order)
        chosen = circuit_backend if circuit_backend is not None else _default_circuit_backend()
        sampling, resolved_shots = _resolve_execution(
            chosen,
            shots,
            requires_sampling=self.requires_sampling_backend,
            sampling_error=self.sampling_backend_error,
        )
        if not sampling and checked_workers != 1:
            raise ValueError("a backend without a shot budget runs in the calling process")
        checked_basis = _checked_basis(basis, self.num_qubits)

        self.num_steps = num_steps
        self.verbose = verbose
        self.seed = seed
        self.progress = progress
        self.workers = checked_workers
        self.circuit_backend = chosen
        self.basis = checked_basis
        self.shots = resolved_shots
        self._sampling = sampling
        self._shot_jobs = []
        self._records_product_order = trotter_depth is not None and order is not None
        if trotter_depth is not None:
            self.trotter_depth = trotter_depth
        if order is not None:
            self.order = order

    def _builds_programs(self) -> bool:
        """Return whether this subclass supplies an unmeasured evolution program."""
        return type(self)._evolution_program is not ProductFormulaSimulator._evolution_program

    def _evolution_program(self, t: float, index: int) -> Program:
        """Return the unmeasured program for time ``t`` at ``index``.

        The program is the algorithm body: prepare, evolution, and resets.
        Basis rotations and measurement are added by the runner.

        Raises:
            NotImplementedError: The subclass did not supply a program.
        """
        raise NotImplementedError("subclasses supply the evolution program")

    def _shot_seed(self, index: int) -> int | None:
        """Return the shot seed for time point ``index``.

        The default is the run seed. A subclass whose circuit depends on the
        time index can mix that index into the seed.
        """
        del index
        return self.seed

    def _rotated_program(self, t: float, index: int) -> Program:
        """Return the evolution program with basis rotations and no measurement."""
        body = self._evolution_program(t, index)
        rotations = _rotate_to_basis(self.basis, self.num_qubits, offset=self.system_offset)
        return _with_operations(body, rotations, num_clbits=0)

    def _measured_program(self, t: float, index: int) -> Program:
        """Return the rotated program with the sampling measurement appended."""
        rotated = self._rotated_program(t, index)
        if self.measure_full_register:
            return _with_operations(rotated, _measure_all(rotated.num_qubits), num_clbits=rotated.num_qubits)
        return _with_operations(
            rotated,
            _measure_system(self.num_qubits, self.system_offset),
            num_clbits=self.num_qubits,
        )

    def _measured_call(self, t: float, index: int) -> TimeCall:
        """Return the picklable shared sampling call for time ``t``."""
        return (
            _sample_program,
            (self._measured_program(t, index),),
            {
                "shots": self._sampling_shots(),
                "seed": self._shot_seed(index),
                "circuit_backend": cast(SamplingBackend, self.circuit_backend),
            },
        )

    def metrics_circuit(self) -> Program:
        """Return the program executed at the final time.

        A sampling run includes the computational-basis measurement. An
        expectation run returns the rotated program with no measurement.

        Raises:
            NotImplementedError: This subclass still builds its own metrics circuit.
        """
        if not self._builds_programs():
            raise NotImplementedError("subclasses supply the metrics circuit")
        index = len(self.tlist) - 1
        moment = float(self.tlist[-1])
        verbose = self.verbose
        self.verbose = False
        try:
            if self._sampling:
                return self._measured_program(moment, index)
            return self._rotated_program(moment, index)
        finally:
            self.verbose = verbose

    def _time_point_call(self, t: float, index: int) -> TimeCall:
        """Return the picklable ``(function, args, kwargs)`` for time ``t``.

        ``index`` is the position of ``t`` in ``tlist``. A subclass on the
        program path uses the shared sampler. An older subclass returns a
        module-level name in its own module, so a test can replace it.

        Raises:
            NotImplementedError: The subclass did not supply a circuit call.
        """
        if self._builds_programs():
            return self._measured_call(t, index)
        raise NotImplementedError("subclasses supply the circuit call")

    def _expectation_samples(self, t: float) -> list[float]:
        """Return one Pauli expectation per qubit at time ``t``.

        A sampling backend does not call this. The program path needs the time
        index as well; ``_expectations_at`` supplies it.

        Raises:
            NotImplementedError: This simulator reads shot counts.
        """
        raise NotImplementedError("this simulator reads shot counts, not Pauli expectations")  # pragma: no cover

    def _program_expectations(self, t: float, index: int) -> list[float]:
        """Return each system qubit's ``basis`` expectation from the rotated program."""
        circuit = self._rotated_program(t, index)
        qubits = [self.system_offset + qubit for qubit in range(self.num_qubits)]
        backend = cast(ExpectationBackend, self.circuit_backend)
        values = backend.z_expectations(circuit, qubits, shots=1, seed=self._shot_seed(index))
        return [float(value) for value in values]

    def _expectations_at(self, t: float, index: int) -> list[float]:
        """Return one Pauli expectation per system qubit at time ``t``."""
        if self._builds_programs():
            return self._program_expectations(t, index)
        return self._expectation_samples(t)

    def _on_parallel_result(self, index: int, raw: dict[str, int]) -> dict[str, int]:
        """Return a finished time point's system counts. Runs in the parent process."""
        if self.verbose:
            print(f"Working on time step {round(float(self.tlist[index]), 3)}")
        return _system_counts(raw, skip=self.counts_skip)

    def _on_parallel_progress(self, index: int, total: int) -> None:
        """Forward one finished parallel time point to the user and the active job."""
        if self.progress is not None:
            self.progress(index, total)
        self._report_completed_step(total)

    def _simulate_serial(self) -> tuple[list[list[float]], list[dict[str, int]] | None]:
        """Run every time point on this process, in ``tlist`` order."""
        sampling = self._sampling
        width = 0 if sampling else self.num_qubits
        results: list[list[float]] = [[] for _ in range(width)]
        counts_by_time: list[dict[str, int]] = []
        total = len(self.tlist)
        self._begin_step_progress(total)
        for index, t in enumerate(self.tlist):
            if self.progress is not None:
                self.progress(index, total)
            if self.verbose:
                print(f"Working on time step {round(float(t), 3)}")
            moment = float(t)
            if sampling:
                function, args, kwargs = self._time_point_call(moment, index)
                raw = cast(dict[str, int], function(*args, **kwargs))
                self._record_shot_job(kwargs)
                counts_by_time.append(_system_counts(raw, skip=self.counts_skip))
            else:
                for qubit, sample in enumerate(self._expectations_at(moment, index)):
                    results[qubit].append(sample)
            self._report_completed_step(total)
        return results, counts_by_time if sampling else None

    def _simulate_parallel(self) -> tuple[list[list[float]], list[dict[str, int]]]:
        """Run one sampled process-pool task per time point and return counts in ``tlist`` order."""
        self._begin_step_progress(len(self.tlist))
        calls = [self._time_point_call(float(t), index) for index, t in enumerate(self.tlist)]
        counts = cast(
            list[dict[str, int]],
            map_time_points(
                self.workers,
                calls,
                progress=self._on_parallel_progress,
                on_result=self._on_parallel_result,
            ),
        )
        for _function, _args, kwargs in calls:
            self._record_shot_job(kwargs)
        return [], counts

    def _extra_metadata(self) -> dict[str, Any]:
        """Return subclass metadata. The default adds nothing."""
        return {}

    def _metadata(self) -> dict[str, Any]:
        """Return result metadata for this run.

        A sampling run also stores ``shots_per_job``, ``num_jobs``, and
        ``total_shots`` from the circuits that finished.
        """
        metadata: dict[str, Any] = {"num_steps": self.num_steps}
        if self._records_product_order:
            metadata["trotter_depth"] = self.trotter_depth
            metadata["order"] = self.order
        metadata["basis"] = self.basis
        metadata["circuit_backend"] = self.circuit_backend.name
        if self._sampling:
            metadata["shots"] = self._sampling_shots()
            metadata["shots_per_job"] = self._sampling_shots()
            metadata["num_jobs"] = len(self._shot_jobs)
            metadata["total_shots"] = sum(self._shot_jobs)
        else:
            metadata["observable_kind"] = QUBIT_EXPECTATIONS
        metadata.update(self._extra_metadata())
        return metadata

    def simulate(self) -> SimulationResult:
        """Run every time point and store counts, or Pauli expectations without shots.

        ``workers`` of 1 runs in this process, in ``tlist`` order. A larger pool
        runs one sampled task per time point. Results stay in ``tlist`` order.

        Returns:
            The stored simulation result.
        """
        started = perf_counter()
        self._shot_jobs = []
        if self.workers == 1:
            results, counts = self._simulate_serial()
        else:
            results, counts = self._simulate_parallel()
        runtime = perf_counter() - started
        self.results = results
        return self._make_result(results, runtime=runtime, seed=self.seed, counts=counts, **self._metadata())

    def _product_formula_fields(self) -> str:
        """Return the ``trotter_depth`` and ``order`` text, or an empty string."""
        if not self._records_product_order:
            return ""
        return f"trotter_depth={self.trotter_depth}, order={self.order}, "

    def _sampling_shots(self) -> int:
        """Return the shot count for a sampling run."""
        if self.shots is None:
            raise RuntimeError("sampling shots are missing")  # pragma: no cover
        return self.shots

    def _record_shot_job(self, kwargs: dict[str, Any]) -> None:
        """Record the shot count of one finished sampling call."""
        self._shot_jobs.append(_require_shots(kwargs.get("shots")))

    def _shots_field(self) -> str:
        """Return the shot budget for ``str`` and ``repr``, or an empty string."""
        if not self._sampling:
            return ""
        return f"shots={self._sampling_shots()}, "

    def __str__(self) -> str:
        """Return a short string representation of the simulator."""
        return (
            f"{type(self).__name__}("
            f"num_qubits={self.num_qubits}, "
            f"num_steps={self.num_steps}, "
            f"{self._product_formula_fields()}"
            f"time_steps={self.time_steps}, "
            f"{self._shots_field()}"
            f"seed={self.seed}"
            ")"
        )

    def __repr__(self) -> str:
        """Return a detailed string representation of the simulator."""
        return (
            f"{type(self).__name__}("
            f"hamiltonians={self.hamiltonians!r}, "
            f"lindblads={self.lindblads!r}, "
            f"initial_state={self.initial_state!r}, "
            f"num_qubits={self.num_qubits}, "
            f"total_time={self.total_time}, "
            f"time_steps={self.time_steps}, "
            f"num_steps={self.num_steps}, "
            f"{self._product_formula_fields()}"
            f"basis={self.basis!r}, "
            f"verbose={self.verbose!r}, "
            f"{self._shots_field()}"
            f"seed={self.seed!r}, "
            f"workers={self.workers}, "
            f"progress={self.progress!r}"
            ")"
        )
