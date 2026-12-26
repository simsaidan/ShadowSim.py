import json
from pathlib import Path

import numpy as np
import pytest

from shadowsim.benchmarking import Benchmark
from shadowsim.benchmarking.benchmark import _chart_title
from shadowsim.core import Hamiltonian, State
from shadowsim.simulators.result import SimulationResult
from shadowsim.simulators.simulator import Simulator

Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)


class StubSimulator(Simulator):
    """Minimal simulator with canned expectation traces."""

    def __init__(
        self,
        *,
        total_time: float = 1.0,
        time_steps: int = 3,
        curves: list[np.ndarray] | None = None,
        id: str = "stub",
    ):
        super().__init__(
            [Hamiltonian(Z)],
            [],
            State(np.array([1.0, 0.0], dtype=np.complex128), 1),
            num_qubits=1,
            total_time=total_time,
            time_steps=time_steps,
            id=id,
        )
        if curves is None:
            t = self.tlist
            curves = [np.cos(t), np.sin(t)]
        self._curves = [np.asarray(c, dtype=float) for c in curves]

    def simulate(self):
        self.results = list(self._curves)
        return self.results


def _pair(**kwargs):
    return StubSimulator(id="a", **kwargs), StubSimulator(id="b", **kwargs)


def test_benchmark_rejects_no_challengers():
    a = StubSimulator(id="a")
    with pytest.raises(ValueError, match="at least one challenger"):
        Benchmark(a)


def test_benchmark_rejects_mismatched_tlist():
    a = StubSimulator(time_steps=3)
    b = StubSimulator(time_steps=4)
    with pytest.raises(ValueError, match="same time grid"):
        Benchmark(a, b)


def test_benchmark_rejects_mismatched_tlist_among_challengers():
    ref = StubSimulator(id="ref", time_steps=3)
    c1 = StubSimulator(id="c1", time_steps=3)
    c2 = StubSimulator(id="c2", time_steps=4)
    with pytest.raises(ValueError, match="same time grid"):
        Benchmark(ref, c1, c2)


def test_benchmark_run_and_get_results():
    a, b = _pair()
    benchmark = Benchmark(a, b)

    assert np.array_equal(benchmark.get_tlist(), a.tlist)
    assert benchmark.simulators == [a, b]

    benchmark.run()
    all_results = benchmark.get_results()
    assert len(all_results) == 2
    assert np.allclose(all_results[0][0], a.get_results(0))
    assert np.allclose(all_results[1][1], b.get_results(1))

    first_results = benchmark.get_results(0)
    assert np.allclose(first_results[0], a.get_results(0))
    assert np.allclose(first_results[1], b.get_results(0))


def test_benchmark_run_and_get_results_three_simulators():
    ref = StubSimulator(id="ref")
    c1 = StubSimulator(id="c1")
    c2 = StubSimulator(id="c2")
    c1._curves = [np.cos(c1.tlist) + 0.1, np.sin(c1.tlist) - 0.1]
    c2._curves = [np.cos(c2.tlist) + 0.2, np.sin(c2.tlist) - 0.2]
    benchmark = Benchmark(ref, c1, c2)

    assert benchmark.simulators == [ref, c1, c2]
    benchmark.run()
    all_results = benchmark.get_results()
    assert len(all_results) == 3
    assert np.allclose(all_results[0][0], ref.get_results(0))
    assert np.allclose(all_results[1][0], c1.get_results(0))
    assert np.allclose(all_results[2][1], c2.get_results(1))

    first_results = benchmark.get_results(0)
    assert len(first_results) == 3
    assert np.allclose(first_results[2], c2.get_results(0))


@pytest.mark.viz
def test_benchmark_save_result_plot_writes_three_files(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    a, b = _pair()
    # Distinct curves so the abs-diff plot is nontrivial.
    b._curves = [np.cos(b.tlist) + 0.1, np.sin(b.tlist) - 0.1]
    benchmark = Benchmark(a, b)
    benchmark.run()

    paths = benchmark.save_result_plot(
        labels=["cavity", "emitter"],
        titles=["A", "B"],
        title="diff",
        dpi=80,
    )

    assert len(paths) == 3
    pa, pb, pdiff = paths
    assert pa.is_file()
    assert pb.is_file()
    assert pdiff.is_file()
    assert pa.parent == Path("results")
    assert pdiff.name.startswith("benchmark_abs_diff_b_")


@pytest.mark.viz
def test_benchmark_save_result_plot_uses_output_dir(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    a, b = _pair()
    b._curves = [np.cos(b.tlist) + 0.1, np.sin(b.tlist) - 0.1]
    benchmark = Benchmark(a, b)
    benchmark.run()

    out = tmp_path / "plots"
    paths = benchmark.save_result_plot(dpi=80, output_dir=out)

    assert len(paths) == 3
    for path in paths:
        assert path.is_file()
        assert path.parent == out
    assert paths[2].name.startswith("benchmark_abs_diff_b_")
    assert not (tmp_path / "results").exists()


@pytest.mark.viz
def test_benchmark_save_result_plot_writes_five_files_for_three_sims(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    ref = StubSimulator(id="ref")
    c1 = StubSimulator(id="c1")
    c2 = StubSimulator(id="c2")
    c1._curves = [np.cos(c1.tlist) + 0.1, np.sin(c1.tlist) - 0.1]
    c2._curves = [np.cos(c2.tlist) + 0.2, np.sin(c2.tlist) - 0.2]
    benchmark = Benchmark(ref, c1, c2)
    benchmark.run()

    paths = benchmark.save_result_plot(
        labels=["cavity", "emitter"],
        titles=["Ref", "C1", "C2"],
        title="diff",
        dpi=80,
    )

    assert len(paths) == 5
    for path in paths:
        assert path.is_file()
    assert paths[3].name.startswith("benchmark_abs_diff_c1_")
    assert paths[4].name.startswith("benchmark_abs_diff_c2_")


def test_benchmark_abs_diff_requires_results():
    a, b = _pair()
    benchmark = Benchmark(a, b)
    with pytest.raises(ValueError, match="Results are not available"):
        benchmark._save_abs_diff_plot(b, indices=None, dpi=80, title=None)


@pytest.mark.viz
def test_benchmark_abs_diff_with_explicit_indices_and_no_title(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    a, b = _pair()
    a.results = a._curves
    b.results = b._curves
    benchmark = Benchmark(a, b)

    path = benchmark._save_abs_diff_plot(b, indices=[0], dpi=80, title=None)
    assert path.is_file()
    assert path.name.startswith("benchmark_abs_diff_b_")


def test_benchmark_abs_diff_rejects_mismatched_observable_counts():
    a = StubSimulator(id="a", curves=[np.zeros(3), np.ones(3)])
    b = StubSimulator(id="b", curves=[np.zeros(3)])
    a.results = a._curves
    b.results = b._curves
    benchmark = Benchmark(a, b)

    with pytest.raises(ValueError, match="Mismatched observable counts"):
        benchmark._save_abs_diff_plot(b, indices=None, dpi=80, title=None)


def test_benchmark_str_and_repr():
    a, b = _pair()
    benchmark = Benchmark(a, b)

    assert str(benchmark) == "Benchmark(reference=StubSimulator, challengers=[StubSimulator])"
    assert "reference=" in repr(benchmark)
    assert "challengers=" in repr(benchmark)
    assert "StubSimulator(" in repr(benchmark)


def test_error_metrics_exact_values():
    ref = StubSimulator(
        id="ref",
        time_steps=3,
        curves=[np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.0, 0.0])],
    )
    challenger = StubSimulator(
        id="c",
        time_steps=3,
        curves=[np.array([0.0, 1.0, 0.0]), np.array([1.0, 1.0, 1.0])],
    )
    benchmark = Benchmark(ref, challenger)
    benchmark.run()

    metrics = benchmark.error_metrics()
    assert len(metrics) == 1
    assert metrics[0]["challenger_id"] == "c"
    obs = metrics[0]["observables"]
    assert len(obs) == 2
    assert obs[0]["index"] == 0
    assert obs[0]["linf"] == 2.0
    assert obs[0]["l2"] == 2.0
    assert obs[0]["mae"] == pytest.approx(2.0 / 3.0)
    assert obs[0]["rmse"] == pytest.approx(np.sqrt(4.0 / 3.0))
    assert obs[1]["index"] == 1
    assert obs[1]["linf"] == 1.0
    assert obs[1]["l2"] == pytest.approx(np.sqrt(3.0))
    assert obs[1]["mae"] == 1.0
    assert obs[1]["rmse"] == 1.0


def test_error_metrics_multi_challenger_and_indices():
    ref = StubSimulator(id="ref", time_steps=3, curves=[np.zeros(3), np.ones(3)])
    c1 = StubSimulator(id="c1", time_steps=3, curves=[np.full(3, 0.5), np.full(3, 0.5)])
    c2 = StubSimulator(id="c2", time_steps=3, curves=[np.full(3, 1.0), np.full(3, 2.0)])
    benchmark = Benchmark(ref, c1, c2)
    benchmark.run()

    metrics = benchmark.error_metrics(indices=[1])
    assert [m["challenger_id"] for m in metrics] == ["c1", "c2"]
    assert metrics[0]["observables"] == [
        {
            "index": 1,
            "linf": 0.5,
            "l2": pytest.approx(np.sqrt(0.75)),
            "mae": 0.5,
            "rmse": 0.5,
        }
    ]
    assert metrics[1]["observables"] == [
        {
            "index": 1,
            "linf": 1.0,
            "l2": pytest.approx(np.sqrt(3.0)),
            "mae": 1.0,
            "rmse": 1.0,
        }
    ]


def test_error_metrics_requires_results():
    a, b = _pair()
    benchmark = Benchmark(a, b)
    with pytest.raises(ValueError, match="Results are not available"):
        benchmark.error_metrics()


def test_error_metrics_rejects_mismatched_observable_counts():
    a = StubSimulator(id="a", curves=[np.zeros(3), np.ones(3)])
    b = StubSimulator(id="b", curves=[np.zeros(3)])
    a.results = a._curves
    b.results = b._curves
    benchmark = Benchmark(a, b)

    with pytest.raises(ValueError, match="Mismatched observable counts"):
        benchmark.error_metrics()


def test_chart_title_uses_the_class_title_and_keeps_the_suffix():
    class SplitLike(StubSimulator):
        title = "Split J"

    class Blank(StubSimulator):
        title = ""

    split = SplitLike(id="split_jmatrix_simulator")
    assert _chart_title(split, "split_jmatrix_simulator") == "Split J"
    assert _chart_title(split, "split_jmatrix_simulator#2") == "Split J#2"
    plain = StubSimulator(id="qutip_simulator")
    assert _chart_title(plain, "qutip_simulator") == "qutip"
    assert _chart_title(plain, "qutip_simulator#2") == "qutip#2"
    assert _chart_title(Blank(id="qutip_simulator"), "qutip_simulator#1") == "qutip#1"


def test_resource_row_uses_the_display_title(monkeypatch):
    clock = iter((1.0, 1.1, 1.1, 1.2, 1.2, 1.4, 1.4, 1.5))
    monkeypatch.setattr("shadowsim.benchmarking.benchmark.time.perf_counter", lambda: next(clock))

    class QuTiPLike(StubSimulator):
        title = "QuTiP"

    class SplitLike(StubSimulator):
        title = "Split J"

    benchmark = Benchmark(
        QuTiPLike(id="qutip_simulator", curves=[np.zeros(3)]),
        QuTiPLike(id="qutip_simulator", curves=[np.ones(3)]),
        SplitLike(id="split_jmatrix_simulator", curves=[np.zeros(3)]),
        SplitLike(id="split_jmatrix_simulator", curves=[np.ones(3)]),
    )
    benchmark.run()
    resources = benchmark.resource_metrics()
    assert [row["simulator_id"] for row in resources] == [
        "qutip_simulator#1",
        "qutip_simulator#2",
        "split_jmatrix_simulator#1",
        "split_jmatrix_simulator#2",
    ]
    assert [row["title"] for row in resources] == ["QuTiP#1", "QuTiP#2", "Split J#1", "Split J#2"]


def test_shared_simulator_id_keeps_each_wall_time(monkeypatch):
    clock = iter((10.0, 10.3, 10.3, 10.35))
    monkeypatch.setattr("shadowsim.benchmarking.benchmark.time.perf_counter", lambda: next(clock))
    shared = "qutip_simulator"
    ref = StubSimulator(id=shared, curves=[np.zeros(3)])
    challenger = StubSimulator(id=shared, curves=[np.ones(3)])
    benchmark = Benchmark(ref, challenger)
    benchmark.run()

    resources = benchmark.resource_metrics()
    assert [row["simulator_id"] for row in resources] == [f"{shared}#1", f"{shared}#2"]
    assert resources[0]["wall_time_s"] == pytest.approx(0.3)
    assert resources[1]["wall_time_s"] == pytest.approx(0.05)

    metrics = benchmark.error_metrics()
    assert len(metrics) == 1
    assert metrics[0]["challenger_id"] == f"{shared}#2"
    assert metrics[0]["observables"][0]["linf"] == 1.0


def test_resource_metrics_records_wall_time():
    a, b = _pair()
    benchmark = Benchmark(a, b)
    benchmark.run()

    resources = benchmark.resource_metrics()
    assert [r["simulator_id"] for r in resources] == ["a", "b"]
    for entry in resources:
        assert entry["wall_time_s"] >= 0.0
        assert entry["shots_per_job"] is None
        assert entry["num_jobs"] is None
        assert entry["total_shots"] is None


def test_resource_metrics_shot_budget():
    a = StubSimulator(id="a", time_steps=3)
    b = StubSimulator(id="b", time_steps=3)
    b.shots = 10
    benchmark = Benchmark(a, b)
    benchmark.run()

    resources = benchmark.resource_metrics()
    assert resources[0]["shots_per_job"] is None
    assert resources[0]["num_jobs"] is None
    assert resources[0]["total_shots"] is None
    assert resources[1]["shots_per_job"] == 10
    assert resources[1]["num_jobs"] == 3
    assert resources[1]["total_shots"] == 30


def test_resource_metrics_reads_shots_from_the_circuit_backend():
    sampled = StubSimulator(id="a", time_steps=3)
    sampled.circuit_backend = type("Backend", (), {"shots": 4})()
    benchmark = Benchmark(sampled, StubSimulator(id="b", time_steps=3))
    benchmark.run()

    resources = benchmark.resource_metrics()
    assert resources[0]["shots_per_job"] == 4
    assert resources[0]["num_jobs"] == 3
    assert resources[0]["total_shots"] == 12
    assert resources[1]["shots_per_job"] is None


def test_resource_metrics_reads_recorded_shot_jobs():
    sampled = StubSimulator(id="a", time_steps=3)
    sampled.circuit_backend = type("Backend", (), {"shots": 4})()
    sampled.last_result = SimulationResult(
        times=sampled.tlist,
        observables=[],
        metadata={"shots_per_job": 4, "num_jobs": 6, "total_shots": 24},
    )
    benchmark = Benchmark(sampled, StubSimulator(id="b", time_steps=3))
    benchmark.run()

    resources = benchmark.resource_metrics()
    assert resources[0]["shots_per_job"] == 4
    assert resources[0]["num_jobs"] == 6
    assert resources[0]["total_shots"] == 24
    assert resources[1]["shots_per_job"] is None


def test_resource_metrics_records_circuit_metrics():
    class Counting:
        def depth(self, circuit: object) -> int:
            del circuit
            return 8

        def width(self, circuit: object) -> int:
            del circuit
            return 2

        def gate_count(self, circuit: object) -> int:
            del circuit
            return 11

        def t_count(self, circuit: object) -> int:
            del circuit
            return 0

        def toffoli_count(self, circuit: object) -> int:
            del circuit
            return 4

    class Raising:
        def depth(self, circuit: object) -> int:
            del circuit
            raise NotImplementedError("circuit metrics")

        def width(self, circuit: object) -> int:
            del circuit
            return 1

        def gate_count(self, circuit: object) -> int:
            del circuit
            return 1

        def t_count(self, circuit: object) -> int:
            del circuit
            return 1

        def toffoli_count(self, circuit: object) -> int:
            del circuit
            return 1

    counted = StubSimulator(id="counted", time_steps=2)
    counted.circuit_backend = Counting()
    counted.metrics_circuit = lambda: "final"
    unsupported = StubSimulator(id="unsupported", time_steps=2)
    unsupported.circuit_backend = Raising()
    unsupported.metrics_circuit = lambda: "final"
    benchmark = Benchmark(counted, unsupported)
    benchmark.run()

    resources = benchmark.resource_metrics()
    assert resources[0]["depth"] == 8
    assert resources[0]["width"] == 2
    assert resources[0]["gate_count"] == 11
    assert resources[0]["t_count"] == 0
    assert resources[0]["toffoli_count"] == 4
    assert resources[1]["depth"] == "N/A"
    assert resources[1]["width"] == "N/A"
    assert resources[1]["gate_count"] == "N/A"
    assert resources[1]["t_count"] == "N/A"
    assert resources[1]["toffoli_count"] == "N/A"


def test_resource_metrics_requires_run():
    a, b = _pair()
    benchmark = Benchmark(a, b)
    with pytest.raises(ValueError, match="Results are not available"):
        benchmark.resource_metrics()


def test_save_error_metrics_writes_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ref = StubSimulator(
        id="ref",
        time_steps=3,
        curves=[np.array([0.0, 1.0, 2.0])],
    )
    challenger = StubSimulator(
        id="c",
        time_steps=3,
        curves=[np.array([0.0, 1.0, 0.0])],
    )
    challenger.shots = 10
    benchmark = Benchmark(ref, challenger)
    benchmark.run()

    path = benchmark.save_error_metrics()
    assert path.is_file()
    assert path.parent == Path("results")
    assert path.name.startswith("benchmark_error_metrics_")

    payload = json.loads(path.read_text())
    assert payload["errors"] == [
        {
            "challenger_id": "c",
            "observables": [
                {
                    "index": 0,
                    "linf": 2.0,
                    "l2": 2.0,
                    "mae": pytest.approx(2.0 / 3.0),
                    "rmse": pytest.approx(np.sqrt(4.0 / 3.0)),
                }
            ],
        }
    ]
    assert [r["simulator_id"] for r in payload["resources"]] == ["ref", "c"]
    assert payload["resources"][0]["shots_per_job"] is None
    assert payload["resources"][0]["num_jobs"] is None
    assert payload["resources"][0]["total_shots"] is None
    assert payload["resources"][1]["shots_per_job"] == 10
    assert payload["resources"][1]["num_jobs"] == 3
    assert payload["resources"][1]["total_shots"] == 30
    assert payload["resources"][0]["wall_time_s"] >= 0.0
    assert payload["resources"][1]["wall_time_s"] >= 0.0

    custom = tmp_path / "out" / "metrics.json"
    assert benchmark.save_error_metrics(path=custom) == custom
    assert json.loads(custom.read_text()) == payload

    out = tmp_path / "metrics"
    metrics_path = benchmark.save_error_metrics(output_dir=out)
    assert metrics_path.is_file()
    assert metrics_path.parent == out
    assert metrics_path.name.startswith("benchmark_error_metrics_")
    assert json.loads(metrics_path.read_text()) == payload

    explicit = tmp_path / "elsewhere" / "explicit.json"
    assert benchmark.save_error_metrics(path=explicit, output_dir=out) == explicit
    assert explicit.is_file()
    assert json.loads(explicit.read_text()) == payload
    assert not (out / explicit.name).exists()
