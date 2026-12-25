"""CircuitBackend is available without importing Qiskit."""

import importlib
import subprocess
import sys

import pytest

from shadowsim import backends
from shadowsim._optional import import_optional
from shadowsim.backends import BackendCapabilities, CircuitBackend, CircuitMetrics, ExpectationBackend, SamplingBackend
from shadowsim.backends.circuit import backend_capabilities, backend_samples


def test_protocol_import_does_not_load_qiskit() -> None:
    script = """
import sys
import shadowsim.backends.circuit as circuit
from shadowsim.backends import (
    BackendCapabilities,
    CircuitBackend,
    CircuitMetrics,
    ExpectationBackend,
    SamplingBackend,
)
assert CircuitBackend is circuit.CircuitBackend
assert BackendCapabilities is circuit.BackendCapabilities
assert SamplingBackend is circuit.SamplingBackend
assert ExpectationBackend is circuit.ExpectationBackend
assert CircuitMetrics is circuit.CircuitMetrics
assert "qiskit" not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr + result.stdout


def test_qiskit_translation_exports_require_qiskit(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(name: str, package: str | None = None):
        if name == "qiskit" or name.startswith("qiskit."):
            raise ModuleNotFoundError("No module named 'qiskit'", name="qiskit")
        return importlib.import_module(name, package)

    monkeypatch.delitem(backends.__dict__, "from_qiskit", raising=False)
    monkeypatch.delitem(backends.__dict__, "to_qiskit", raising=False)
    monkeypatch.setattr("shadowsim._optional.importlib.import_module", missing)

    with pytest.raises(ImportError, match=r"shadowsim\[qiskit\]"):
        import_optional("qiskit", extra="qiskit")
    with pytest.raises(ImportError, match=r"shadowsim\[qiskit\]"):
        backends.from_qiskit
    with pytest.raises(ImportError, match=r"shadowsim\[qiskit\]"):
        backends.to_qiskit


def test_backend_capabilities_are_exported() -> None:
    assert BackendCapabilities is backends.BackendCapabilities
    assert SamplingBackend is backends.SamplingBackend
    assert ExpectationBackend is backends.ExpectationBackend
    assert CircuitMetrics is backends.CircuitMetrics
    assert CircuitBackend is backends.CircuitBackend
    assert "BackendCapabilities" in dir(backends)
    assert "SamplingBackend" in dir(backends)
    assert "ExpectationBackend" in dir(backends)
    assert "CircuitMetrics" in dir(backends)
    capabilities = BackendCapabilities(sampling=True, expectations=True)
    assert capabilities.sampling is True
    assert capabilities.expectations is True
    assert capabilities.metrics is False
    assert BackendCapabilities() == BackendCapabilities(sampling=False, expectations=False, metrics=False)
    counted = BackendCapabilities(sampling=True, expectations=True, metrics=True)
    assert counted.metrics is True


def test_declared_capabilities_are_returned() -> None:
    backend = type(
        "Declared",
        (),
        {"capabilities": BackendCapabilities(sampling=True, expectations=False)},
    )()

    assert backend_capabilities(backend) == BackendCapabilities(sampling=True, expectations=False)
    assert backend_samples(backend) is True


def test_declared_dual_backend_defaults_to_expectations_without_shots() -> None:
    backend = type(
        "Dual",
        (),
        {"capabilities": BackendCapabilities(sampling=True, expectations=True)},
    )()

    assert backend_capabilities(backend) == BackendCapabilities(sampling=True, expectations=True)
    assert backend_samples(backend) is False


def test_declared_sampling_backend_with_shots_samples() -> None:
    backend = type(
        "Sampling",
        (),
        {
            "capabilities": BackendCapabilities(sampling=True, expectations=True),
            "shots": 16,
        },
    )()

    assert backend_samples(backend) is True


def test_declared_backend_with_neither_capability_does_not_sample() -> None:
    backend = type(
        "Neither",
        (),
        {"capabilities": BackendCapabilities()},
    )()

    assert backend_samples(backend) is False


def test_declared_backend_with_shots_does_not_sample_when_sampling_is_false() -> None:
    backend = type(
        "Expectations",
        (),
        {
            "capabilities": BackendCapabilities(sampling=False, expectations=True),
            "shots": 16,
        },
    )()

    assert backend_samples(backend) is False


def test_missing_capabilities_fall_back_to_the_shot_budget() -> None:
    sampling = type("Sampling", (), {"shots": 8})()
    expectations = type("Expectations", (), {})()

    assert backend_capabilities(sampling) == BackendCapabilities(sampling=True, expectations=True)
    assert backend_samples(sampling) is True
    assert backend_capabilities(expectations) == BackendCapabilities(sampling=False, expectations=True)
    assert backend_samples(expectations) is False


def test_split_protocols_are_available_without_qiskit() -> None:
    assert SamplingBackend.__name__ == "SamplingBackend"
    assert ExpectationBackend.__name__ == "ExpectationBackend"
    assert CircuitMetrics.__name__ == "CircuitMetrics"
    assert CircuitBackend.__name__ == "CircuitBackend"
    assert SamplingBackend in CircuitBackend.__mro__
    assert ExpectationBackend in CircuitBackend.__mro__
    assert CircuitMetrics in CircuitBackend.__mro__


def test_capabilities_must_be_a_backend_capabilities() -> None:
    backend = type("Bad", (), {"capabilities": {"sampling": True}})()

    with pytest.raises(TypeError, match="capabilities must be a BackendCapabilities"):
        backend_capabilities(backend)
    with pytest.raises(TypeError, match="capabilities must be a BackendCapabilities"):
        backend_samples(backend)
