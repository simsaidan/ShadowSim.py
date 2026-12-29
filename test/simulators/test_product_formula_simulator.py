"""Tests for the shared product-formula runner."""

from concurrent.futures import Future

import numpy as np
import pytest

import shadowsim.simulators._time_points as time_points
from shadowsim.backends.program import Barrier, Hadamard, Measure, Operation, Prepare, Program
from shadowsim.core import Hamiltonian, State
from shadowsim.simulators.product_formula_simulator import ProductFormulaSimulator, _sample_program

Z = np.diag([1.0, -1.0]).astype(np.complex128)
_ZERO = State(np.array([1.0, 0.0], dtype=np.complex128), 1)


class _Sampler:
    """Record each measured program and return a sure zero bitstring."""

    name = "sampler"
    shots = 4

    def __init__(self) -> None:
        self.programs: list[Program] = []
        self.seeds: list[int | None] = []

    def run_counts(self, program: Program, *, shots: int, seed: int | None) -> dict[str, int]:
        self.programs.append(program)
        self.seeds.append(seed)
        width = program.num_clbits
        return {"0" * width: shots}


class _Expectations:
    """Record the rotated program and return one expectation per requested qubit."""

    name = "expectations"

    def __init__(self) -> None:
        self.program: Program | None = None
        self.qubits: list[int] = []

    def z_expectations(
        self,
        program: Program,
        qubits: list[int],
        *,
        shots: int,
        seed: int | None,
    ) -> list[float]:
        del shots, seed
        self.program = program
        self.qubits = list(qubits)
        return [1.0 for _ in qubits]

    def x_expectations(
        self,
        program: Program,
        qubits: list[int],
        *,
        shots: int,
        seed: int | None,
    ) -> list[float]:
        del program, shots, seed
        return [0.0 for _ in qubits]


class _ProgramSimulator(ProductFormulaSimulator):
    """One-qubit algorithm that returns an unmeasured body program."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(
            [Hamiltonian(Z)],
            [],
            _ZERO,
            num_qubits=1,
            total_time=0.2,
            time_steps=2,
            id="program_simulator",
        )
        self._configure_run(
            num_steps=1,
            verbose=False,
            seed=3,
            progress=None,
            workers=int(kwargs.get("workers", 1)),  # type: ignore[arg-type]
            circuit_backend=kwargs.get("circuit_backend"),  # type: ignore[arg-type]
            basis=kwargs.get("basis"),  # type: ignore[arg-type]
            shots=kwargs.get("shots"),  # type: ignore[arg-type]
        )

    def _evolution_program(self, t: float, index: int) -> Program:
        del t, index
        width = self.system_offset + self.num_qubits
        qubits = tuple(range(width))
        operations: list[Operation] = []
        if self.system_offset:
            operations.append(Prepare(np.array([1.0, 0.0], dtype=np.complex128), (0,)))
        operations.append(Prepare(_ZERO.to_numpy(), (self.system_offset,)))
        operations.append(Barrier(qubits))
        return Program(width, 0, operations)


class _AncillaSimulator(_ProgramSimulator):
    """Split-J-shaped program: ancilla at qubit 0, measure the full register."""

    system_offset = 1
    counts_skip = 1
    measure_full_register = True


class _SystemMeasureSimulator(_ProgramSimulator):
    """Hybrid-WML-shaped program: measure only the system qubit."""

    system_offset = 1
    measure_full_register = False


class _LegacySimulator(ProductFormulaSimulator):
    """Subclass that still uses the old circuit-call hook."""

    def __init__(self) -> None:
        super().__init__(
            [Hamiltonian(Z)],
            [],
            _ZERO,
            num_qubits=1,
            total_time=0.2,
            time_steps=2,
            id="legacy_simulator",
        )
        self._configure_run(
            num_steps=1,
            verbose=False,
            seed=None,
            progress=None,
            workers=1,
            circuit_backend=_Sampler(),
            basis=None,
        )

    def _time_point_call(self, t: float, index: int) -> tuple[object, tuple[object, ...], dict[str, object]]:
        del t, index

        def counts(*, shots: int) -> dict[str, int]:
            return {"0": shots}

        return (counts, (), {"shots": 4})


class _InlinePool:
    """Run pool submissions in this process."""

    def __init__(self, max_workers: int, mp_context: object | None = None) -> None:
        del max_workers, mp_context

    def submit(self, function: object, /, *args: object, **kwargs: object) -> Future[object]:
        future: Future[object] = Future()
        future.set_result(function(*args, **kwargs))  # type: ignore[operator]
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        del wait, cancel_futures


def test_base_simulator_requires_an_evolution_program() -> None:
    sim = ProductFormulaSimulator(
        [Hamiltonian(Z)],
        [],
        _ZERO,
        num_qubits=1,
        total_time=0.2,
        time_steps=2,
        id="base",
    )
    with pytest.raises(NotImplementedError, match="evolution program"):
        sim._evolution_program(0.0, 0)
    with pytest.raises(NotImplementedError, match="circuit call"):
        sim._time_point_call(0.0, 0)


class _LegacyExpectations(_LegacySimulator):
    """Legacy subclass that still returns Pauli expectations itself."""

    def __init__(self) -> None:
        ProductFormulaSimulator.__init__(
            self,
            [Hamiltonian(Z)],
            [],
            _ZERO,
            num_qubits=1,
            total_time=0.2,
            time_steps=2,
            id="legacy_expectations",
        )
        self._configure_run(
            num_steps=1,
            verbose=False,
            seed=None,
            progress=None,
            workers=1,
            circuit_backend=_Expectations(),
            basis=None,
        )

    def _expectation_samples(self, t: float) -> list[float]:
        del t
        return [0.5]


def test_legacy_subclass_still_requires_its_own_metrics_circuit() -> None:
    sim = _LegacySimulator()
    with pytest.raises(NotImplementedError, match="metrics circuit"):
        sim.metrics_circuit()
    result = sim.simulate()
    assert result.counts == [{"0": 4}, {"0": 4}]


def test_legacy_subclass_can_still_return_expectations() -> None:
    result = _LegacyExpectations().simulate()
    assert result.counts is None
    assert list(result.observables[0]) == [0.5, 0.5]


def test_sampling_run_measures_the_finished_program() -> None:
    backend = _Sampler()
    sim = _ProgramSimulator(circuit_backend=backend, basis="X")
    result = sim.simulate()

    assert result.counts == [{"0": 4}, {"0": 4}]
    assert backend.seeds == [3, 3]
    executed = backend.programs[-1]
    assert any(isinstance(operation, Hadamard) for operation in executed.operations)
    assert any(isinstance(operation, Measure) for operation in executed.operations)
    assert sim.metrics_circuit() == executed


def test_expectation_run_omits_measurement() -> None:
    backend = _Expectations()
    sim = _ProgramSimulator(circuit_backend=backend, basis="Z")
    result = sim.simulate()

    assert result.counts is None
    assert backend.program is not None
    assert backend.qubits == [0]
    assert not any(isinstance(operation, Measure) for operation in backend.program.operations)
    assert sim.metrics_circuit() == backend.program
    assert list(result.observables[0]) == [1.0, 1.0]


def test_ancilla_sampling_drops_the_leading_bit() -> None:
    class AncillaSampler(_Sampler):
        def run_counts(self, program: Program, *, shots: int, seed: int | None) -> dict[str, int]:
            super().run_counts(program, shots=shots, seed=seed)
            return {"01": shots}

    backend = AncillaSampler()
    sim = _AncillaSimulator(circuit_backend=backend, basis="X")
    result = sim.simulate()

    executed = backend.programs[-1]
    assert executed.num_qubits == 2
    assert executed.num_clbits == 2
    assert any(isinstance(operation, Hadamard) and operation.qubit == 1 for operation in executed.operations)
    assert result.counts == [{"0": 4}, {"0": 4}]
    assert sim.metrics_circuit() == executed


def test_system_measurement_leaves_the_ancilla_unmeasured() -> None:
    backend = _Sampler()
    sim = _SystemMeasureSimulator(circuit_backend=backend)
    sim.simulate()

    executed = backend.programs[-1]
    measures = [operation for operation in executed.operations if isinstance(operation, Measure)]
    assert executed.num_qubits == 2
    assert executed.num_clbits == 1
    assert measures == [Measure(1, 0)]
    assert sim.metrics_circuit() == executed


def test_parallel_sampling_uses_the_shared_program_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time_points, "ProcessPoolExecutor", _InlinePool)
    backend = _Sampler()
    sim = _ProgramSimulator(circuit_backend=backend, workers=2)
    result = sim.simulate()

    assert result.counts == [{"0": 4}, {"0": 4}]
    function, _args, kwargs = sim._time_point_call(0.0, 0)
    assert function is _sample_program
    assert kwargs["seed"] == 3
