"""Tests for the new-simulator scaffolding CLI."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import shadowsim.simulators as sims
from shadowsim.cli import new_simulator as ns
from shadowsim.cli.new_simulator import (
    ScaffoldError,
    check_collisions,
    create_simulator,
    derive_names,
    main,
    normalize_base_name,
    patch_init_file,
    render_stub,
)
from shadowsim.core import Hamiltonian, Operator, State

REPO_ROOT = Path(__file__).resolve().parents[2]

_FAKE_INIT = """\
\"\"\"Quantum simulator implementations.\"\"\"

from shadowsim.simulators.simulator import Simulator

_EXPORTS: dict[str, tuple[str, str | None]] = {
    "QutipSimulator": ("shadowsim.simulators.qutip_simulator", "qutip"),
    "SplitJMatrixSimulator": ("shadowsim.simulators.splitjmatrix_simulator", "qiskit"),
}
"""


def _fake_repo(tmp_path: Path) -> Path:
    simulators = tmp_path / "shadowsim" / "simulators"
    simulators.mkdir(parents=True)
    (tmp_path / "test" / "simulators").mkdir(parents=True)
    (simulators / "__init__.py").write_text(_FAKE_INIT, encoding="utf-8")
    return tmp_path


def test_normalize_rejects_invalid_names():
    with pytest.raises(ScaffoldError, match="empty"):
        normalize_base_name("")
    with pytest.raises(ScaffoldError, match="spaces"):
        normalize_base_name("Foo Bar")
    with pytest.raises(ScaffoldError, match="underscores or hyphens"):
        normalize_base_name("Foo_Bar")
    with pytest.raises(ScaffoldError, match="PascalCase"):
        normalize_base_name("trotterization")
    with pytest.raises(ScaffoldError, match="reserved"):
        normalize_base_name("Simulator")
    with pytest.raises(ScaffoldError, match="reserved"):
        normalize_base_name("SimulatorSimulator")


def test_derive_names_strips_simulator_suffix():
    names = derive_names("TrotterizationSimulator")
    assert names.base_name == "Trotterization"
    assert names.class_name == "TrotterizationSimulator"
    assert names.module_name == "trotterization_simulator"
    assert names.simulator_id == "trotterization_simulator"


def test_default_repo_root_from_cwd(tmp_path, monkeypatch):
    root = _fake_repo(tmp_path)
    monkeypatch.chdir(root)
    assert ns.default_repo_root() == root


def test_default_repo_root_from_package_location(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert ns.default_repo_root() == REPO_ROOT


def test_default_repo_root_raises_when_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = tmp_path / "pkg" / "cli" / "new_simulator.py"
    fake.parent.mkdir(parents=True)
    fake.write_text("#", encoding="utf-8")
    monkeypatch.setattr(ns, "__file__", str(fake))
    with pytest.raises(ScaffoldError, match="Could not find"):
        ns.default_repo_root()


def test_existing_backend_name_collides_in_real_repo():
    names = derive_names("Qutip")
    with pytest.raises(ScaffoldError, match="already exists"):
        check_collisions(REPO_ROOT, names)


def test_check_collisions_missing_init(tmp_path):
    (tmp_path / "shadowsim" / "simulators").mkdir(parents=True)
    (tmp_path / "test" / "simulators").mkdir(parents=True)
    with pytest.raises(ScaffoldError, match="init is missing"):
        check_collisions(tmp_path, derive_names("Foo"))


def test_check_collisions_module_registered_without_class(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    init.write_text(
        "_EXPORTS: dict[str, tuple[str, str | None]] = {\n"
        '    "OtherThing": ("shadowsim.simulators.foo_simulator", None),\n'
        "}\n",
        encoding="utf-8",
    )
    with pytest.raises(ScaffoldError, match="module already registered"):
        check_collisions(root, derive_names("Foo"))


def test_create_simulator_writes_stub_init_and_test(tmp_path):
    root = _fake_repo(tmp_path)
    names = create_simulator("Trotterization", repo_root=root)

    stub = root / "shadowsim" / "simulators" / "trotterization_simulator.py"
    test = root / "test" / "simulators" / "test_trotterization_simulator.py"
    init_text = (root / "shadowsim" / "simulators" / "__init__.py").read_text(encoding="utf-8")

    assert stub.is_file()
    assert test.is_file()
    assert '"TrotterizationSimulator": ("shadowsim.simulators.trotterization_simulator", None),' in init_text
    # Alphabetical by module name: after splitjmatrix.
    assert init_text.index("splitjmatrix_simulator") < init_text.index("trotterization_simulator")
    assert names.class_name == "TrotterizationSimulator"


def test_second_create_fails_without_changes(tmp_path):
    root = _fake_repo(tmp_path)
    create_simulator("Foo", repo_root=root)
    stub = root / "shadowsim" / "simulators" / "foo_simulator.py"
    init = root / "shadowsim" / "simulators" / "__init__.py"
    before_stub = stub.read_text(encoding="utf-8")
    before_init = init.read_text(encoding="utf-8")

    with pytest.raises(ScaffoldError, match="already exists"):
        create_simulator("Foo", repo_root=root)

    assert stub.read_text(encoding="utf-8") == before_stub
    assert init.read_text(encoding="utf-8") == before_init


def test_generated_stub_imports_and_raises(tmp_path):
    root = _fake_repo(tmp_path)
    create_simulator("Bar", repo_root=root)
    stub = root / "shadowsim" / "simulators" / "bar_simulator.py"

    stub_text = stub.read_text(encoding="utf-8")
    assert "class BarSimulator(ProductFormulaSimulator):" in stub_text
    assert "def _evolution_program" in stub_text
    test_text = (root / "test" / "simulators" / "test_bar_simulator.py").read_text(encoding="utf-8")
    assert "circuit_backend=_Backend()" in test_text
    assert "ProductFormulaSimulator" in test_text

    spec = importlib.util.spec_from_file_location("bar_simulator_scaffold", stub)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = module.BarSimulator

    z = np.diag([1.0, -1.0]).astype(np.complex128)

    class Backend:
        name = "stub"

    sim = cls(
        [Hamiltonian(z)],
        [],
        State(np.array([1.0, 0.0], dtype=np.complex128), 1),
        num_qubits=1,
        total_time=0.1,
        time_steps=3,
        circuit_backend=Backend(),
    )
    assert sim.id == "bar_simulator"
    with pytest.raises(NotImplementedError, match="TODO: implement"):
        sim.simulate()
    assert "BarSimulator(" in str(sim)
    assert "BarSimulator(" in repr(sim)


def test_patch_init_rejects_duplicate_export(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    names = derive_names("Qutip")
    with pytest.raises(ScaffoldError, match="already exported"):
        patch_init_file(init, names)


def test_patch_init_rejects_duplicate_module(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    init.write_text(
        "_EXPORTS: dict[str, tuple[str, str | None]] = {\n"
        '    "OtherThing": ("shadowsim.simulators.foo_simulator", None),\n'
        "}\n",
        encoding="utf-8",
    )
    with pytest.raises(ScaffoldError, match="module already registered"):
        patch_init_file(init, derive_names("Foo"))


def test_patch_init_requires_exports_map(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    init.write_text('"""Empty package."""\n', encoding="utf-8")
    with pytest.raises(ScaffoldError, match="no _EXPORTS"):
        patch_init_file(init, derive_names("Alpha"))


def test_patch_init_rejects_unclosed_exports_map(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    init.write_text(
        "_EXPORTS: dict[str, tuple[str, str | None]] = {\n"
        '    "QutipSimulator": ("shadowsim.simulators.qutip_simulator", "qutip"),\n',
        encoding="utf-8",
    )
    with pytest.raises(ScaffoldError, match="unclosed _EXPORTS"):
        patch_init_file(init, derive_names("Alpha"))


def test_patch_init_inserts_into_empty_exports_map(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    init.write_text("_EXPORTS: dict[str, tuple[str, str | None]] = {\n}\n", encoding="utf-8")
    patch_init_file(init, derive_names("Alpha"))
    text = init.read_text(encoding="utf-8")
    assert '"AlphaSimulator": ("shadowsim.simulators.alpha_simulator", None),' in text


def test_patch_init_inserts_into_single_line_empty_exports_map(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    init.write_text("_EXPORTS: dict[str, tuple[str, str | None]] = {}", encoding="utf-8")
    patch_init_file(init, derive_names("Alpha"))
    text = init.read_text(encoding="utf-8")
    entry = '"AlphaSimulator": ("shadowsim.simulators.alpha_simulator", None),'
    assert text.index("{") < text.index(entry) < text.index("}")
    compile(text, str(init), "exec")


def test_patch_init_inserts_before_later_module(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    patch_init_file(init, derive_names("Aer"))
    text = init.read_text(encoding="utf-8")
    assert text.index("aer_simulator") < text.index("qutip_simulator")


def test_patch_init_inserts_between_modules(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    patch_init_file(init, derive_names("Rabi"))
    text = init.read_text(encoding="utf-8")
    assert text.index("qutip_simulator") < text.index("rabi_simulator") < text.index("splitjmatrix_simulator")


def test_patch_init_scans_nested_braces(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    init.write_text(
        "_EXPORTS: dict[str, tuple[str, str | None]] = {\n"
        "    # {nested}\n"
        '    "QutipSimulator": ("shadowsim.simulators.qutip_simulator", "qutip"),\n'
        "}\n",
        encoding="utf-8",
    )
    patch_init_file(init, derive_names("Alpha"))
    text = init.read_text(encoding="utf-8")
    assert text.index("alpha_simulator") < text.index("qutip_simulator")


def test_insert_export_line_without_trailing_newline():
    body = '    "AaaSimulator": ("shadowsim.simulators.aaa_simulator", None),'
    text = ns._insert_export_line(body, derive_names("Zebra"))
    assert text.index("aaa_simulator") < text.index("zebra_simulator")
    assert 'None),    "ZebraSimulator"' in text


def test_patch_init_inserts_after_last_module(tmp_path):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    patch_init_file(init, derive_names("Zebra"))
    text = init.read_text(encoding="utf-8")
    assert '"ZebraSimulator": ("shadowsim.simulators.zebra_simulator", None),' in text
    assert text.index("splitjmatrix_simulator") < text.index("zebra_simulator")


def test_create_rolls_back_when_patch_fails(tmp_path, monkeypatch):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    before_init = init.read_text(encoding="utf-8")

    def _boom(*_args, **_kwargs):
        raise RuntimeError("patch failed")

    monkeypatch.setattr(ns, "patch_init_file", _boom)
    with pytest.raises(RuntimeError, match="patch failed"):
        create_simulator("Rollback", repo_root=root)

    stub = root / "shadowsim" / "simulators" / "rollback_simulator.py"
    test = root / "test" / "simulators" / "test_rollback_simulator.py"
    assert not stub.exists()
    assert not test.exists()
    assert init.read_text(encoding="utf-8") == before_init


def test_create_rollback_skips_missing_stub(tmp_path, monkeypatch):
    """Cover the stub.exists() false branch during rollback cleanup."""
    root = _fake_repo(tmp_path)
    real_write = Path.write_text

    def _write(self, data, encoding=None, errors=None, newline=None):
        kwargs = {"encoding": encoding, "errors": errors, "newline": newline}
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        if self.parent.name == "simulators" and self.name.endswith("_simulator.py"):
            return None
        return real_write(self, data, **kwargs)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("patch failed")

    monkeypatch.setattr(Path, "write_text", _write)
    monkeypatch.setattr(ns, "patch_init_file", _boom)
    with pytest.raises(RuntimeError, match="patch failed"):
        create_simulator("Ghost", repo_root=root)

    assert not (root / "shadowsim" / "simulators" / "ghost_simulator.py").exists()


def test_create_rolls_back_when_test_write_fails(tmp_path, monkeypatch):
    root = _fake_repo(tmp_path)
    init = root / "shadowsim" / "simulators" / "__init__.py"
    before_init = init.read_text(encoding="utf-8")
    real_write = Path.write_text

    def _write(self, data, encoding=None, errors=None, newline=None):
        kwargs = {"encoding": encoding, "errors": errors, "newline": newline}
        kwargs = {k: v for k, v in kwargs.items() if v is not None}
        if self.name.startswith("test_") and self.suffix == ".py":
            real_write(self, data, **kwargs)
            raise OSError("fail after writing test")
        return real_write(self, data, **kwargs)

    monkeypatch.setattr(Path, "write_text", _write)
    with pytest.raises(OSError, match="fail after writing test"):
        create_simulator("Partial", repo_root=root)

    stub = root / "shadowsim" / "simulators" / "partial_simulator.py"
    test = root / "test" / "simulators" / "test_partial_simulator.py"
    assert not stub.exists()
    assert not test.exists()
    assert init.read_text(encoding="utf-8") == before_init


def test_main_rejects_invalid_name(capsys):
    assert main(["--name", "not-valid"]) == 1
    err = capsys.readouterr().err
    assert "error:" in err


def _bind_repo(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    def _create(raw_name, *, repo_root=None, kind="circuit", closed_system=False):
        return create_simulator(raw_name, repo_root=root, kind=kind, closed_system=closed_system)

    monkeypatch.setattr(ns, "create_simulator", _create)


def test_main_prompts_for_name(tmp_path, monkeypatch, capsys):
    root = _fake_repo(tmp_path)
    answers = iter(["Prompted", "circuit"])

    _bind_repo(monkeypatch, root)
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "Created PromptedSimulator" in out
    assert "kind:   circuit" in out


def test_prompt_name_eof(monkeypatch):
    def _eof(_prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", _eof)
    with pytest.raises(ScaffoldError, match="No name provided"):
        ns._prompt_name()


def test_main_success_on_fake_repo(tmp_path, monkeypatch, capsys):
    root = _fake_repo(tmp_path)
    monkeypatch.chdir(root)

    _bind_repo(monkeypatch, root)
    assert main(["--name", "Baz", "--kind", "circuit"]) == 0
    out = capsys.readouterr().out
    assert "Created BazSimulator" in out
    assert "kind:   circuit" in out
    assert "Next: implement _evolution_program() (look for TODO)." in out
    assert (root / "shadowsim" / "simulators" / "baz_simulator.py").is_file()


def test_export_without_extra_uses_plain_import(monkeypatch):
    def _fail(*_args, **_kwargs):
        raise AssertionError("import_optional should not be used when extra is None")

    monkeypatch.setitem(sims._EXPORTS, "SimulatorNames", ("shadowsim.cli.new_simulator", None))
    monkeypatch.setattr(sims, "import_optional", _fail)
    try:
        assert sims.SimulatorNames is ns.SimulatorNames
    finally:
        sims.__dict__.pop("SimulatorNames", None)


def test_render_stub_contains_todo():
    text = render_stub(derive_names("Demo"))
    assert 'title = "Demo"' in text
    assert "# TODO: implement your simulator here" in text
    assert 'raise NotImplementedError("TODO: implement your simulator here")' in text
    assert "ProductFormulaSimulator" in text
    assert "def _evolution_program" in text
    assert "circuit_backend" in text
    assert "observables" not in text


def test_normalize_kind_and_lindblads():
    assert ns.normalize_kind(" Classical ") == "classical"
    assert ns.normalize_kind("circuit") == "circuit"
    with pytest.raises(ScaffoldError, match="Kind must"):
        ns.normalize_kind("ode")
    assert ns.normalize_lindblads("Y") is True
    assert ns.normalize_lindblads("yes") is True
    assert ns.normalize_lindblads("n") is False
    assert ns.normalize_lindblads("no") is False
    with pytest.raises(ScaffoldError, match="yes"):
        ns.normalize_lindblads("")


def test_create_simulator_rejects_unknown_kind(tmp_path):
    root = _fake_repo(tmp_path)
    with pytest.raises(ScaffoldError, match="Kind must"):
        create_simulator("Foo", repo_root=root, kind="ode")
    assert not (root / "shadowsim" / "simulators" / "foo_simulator.py").exists()


def test_create_simulator_rejects_closed_circuit(tmp_path):
    root = _fake_repo(tmp_path)
    with pytest.raises(ScaffoldError, match="closed_system"):
        create_simulator("Foo", repo_root=root, kind="circuit", closed_system=True)
    assert not (root / "shadowsim" / "simulators" / "foo_simulator.py").exists()


@pytest.mark.parametrize("closed_system", [True, False])
def test_generated_classical_stub_imports(tmp_path, closed_system):
    root = _fake_repo(tmp_path)
    create_simulator("Bar", repo_root=root, kind="classical", closed_system=closed_system)
    stub = root / "shadowsim" / "simulators" / "bar_simulator.py"
    test = root / "test" / "simulators" / "test_bar_simulator.py"
    flag = "True" if closed_system else "False"
    summary = "closed quantum dynamics" if closed_system else "open or closed quantum dynamics"

    stub_text = stub.read_text(encoding="utf-8")
    assert f"closed_system = {flag}" in stub_text
    assert summary in stub_text
    assert "observables: list[Operator]" in stub_text
    assert "circuit_backend" not in stub_text
    note = "``closed_system`` is true, so Lindblad operators are rejected."
    rejection = 'raise ValueError("BarSimulator is closed-system only; lindblads must be empty")'
    test_text = test.read_text(encoding="utf-8")
    assert "[Operator(Z)]" in test_text
    assert f"sim.closed_system is {flag}" in test_text
    if closed_system:
        assert note in stub_text
        assert rejection in stub_text
        assert "def test_bar_simulator_rejects_lindblads" in test_text
    else:
        assert note not in stub_text
        assert "closed-system only" not in stub_text
        assert "rejects_lindblads" not in test_text

    spec = importlib.util.spec_from_file_location(f"bar_classical_{flag}", stub)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    z = np.diag([1.0, -1.0]).astype(np.complex128)
    sim = module.BarSimulator(
        [Hamiltonian(z)],
        [],
        State(np.array([1.0, 0.0], dtype=np.complex128), 1),
        [Operator(z)],
        num_qubits=1,
        total_time=0.1,
        time_steps=3,
    )
    assert sim.closed_system is closed_system
    assert len(sim.observables) == 1
    assert "observable_count=1" in str(sim)
    assert "observables=" in repr(sim)
    with pytest.raises(NotImplementedError, match="TODO: implement"):
        sim.simulate()

    jump = Operator(z)
    if closed_system:
        with pytest.raises(ValueError, match="closed-system only"):
            module.BarSimulator(
                [Hamiltonian(z)],
                [jump],
                State(np.array([1.0, 0.0], dtype=np.complex128), 1),
                [jump],
                num_qubits=1,
                total_time=0.1,
                time_steps=3,
            )
    else:
        opened = module.BarSimulator(
            [Hamiltonian(z)],
            [jump],
            State(np.array([1.0, 0.0], dtype=np.complex128), 1),
            [jump],
            num_qubits=1,
            total_time=0.1,
            time_steps=3,
        )
        assert len(opened.lindblads) == 1


def test_main_prompts_kind_then_lindblads(tmp_path, monkeypatch, capsys):
    root = _fake_repo(tmp_path)
    prompts: list[str] = []
    answers = iter(["classical", "no"])

    def _input(prompt: str) -> str:
        prompts.append(prompt)
        return next(answers)

    _bind_repo(monkeypatch, root)
    monkeypatch.setattr("builtins.input", _input)
    assert main(["--name", "Ode"]) == 0
    assert prompts == [
        "Simulator kind (classical/circuit): ",
        "Accept Lindblad operators? (yes/no): ",
    ]
    assert "lindblads: no" in capsys.readouterr().out
    stub = (root / "shadowsim" / "simulators" / "ode_simulator.py").read_text(encoding="utf-8")
    assert "closed_system = True" in stub


def test_main_classical_open_from_flags(tmp_path, monkeypatch, capsys):
    root = _fake_repo(tmp_path)
    _bind_repo(monkeypatch, root)
    assert main(["--name", "Ode", "--kind", "classical", "--lindblads", "yes"]) == 0
    captured = capsys.readouterr().out
    assert "lindblads: yes" in captured
    assert "Next: implement simulate() (look for TODO)." in captured
    stub = (root / "shadowsim" / "simulators" / "ode_simulator.py").read_text(encoding="utf-8")
    assert "closed_system = False" in stub
    assert "Simulate open or closed quantum dynamics with Ode." in stub


def test_main_kind_eof(monkeypatch, capsys):
    def _eof(_prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", _eof)
    assert main(["--name", "Ode"]) == 1
    assert "No kind provided" in capsys.readouterr().err


def test_main_lindblads_eof(monkeypatch, capsys):
    def _eof(_prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", _eof)
    assert main(["--name", "Ode", "--kind", "classical"]) == 1
    assert "No Lindblad answer provided" in capsys.readouterr().err


def test_main_rejects_bad_kind(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _prompt: "ode")
    assert main(["--name", "Ode"]) == 1
    assert "Kind must" in capsys.readouterr().err


def test_main_rejects_bad_lindblads(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _prompt: "maybe")
    assert main(["--name", "Ode", "--kind", "classical"]) == 1
    assert "yes" in capsys.readouterr().err


def test_main_rejects_lindblads_for_circuit(capsys):
    assert main(["--name", "Ode", "--kind", "circuit", "--lindblads", "no"]) == 1
    assert "--lindblads applies only to a classical simulator" in capsys.readouterr().err
