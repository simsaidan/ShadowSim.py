# Contributing

Contributions are welcome and appreciated. For larger changes, please open an
issue first to discuss scope and design.

## Development installation

Install [uv](https://docs.astral.sh/uv/), then fork and clone the repository:

```bash
git clone https://github.com/<your-github-username>/ShadowSim.py.git
cd ShadowSim.py
```

Sync the project (creates `.venv` and installs the core package, optional extras,
and test tools from `uv.lock`):

```bash
uv sync --all-extras
```

## Tests and coverage

```bash
uv sync --all-extras
uv run --all-extras pytest --cov=shadowsim --cov-config=.coveragerc --cov-report=term-missing
```

Optional extras are selected with pytest markers (`qutip`, `qiskit`, `viz`,
`qulacs`, `cirq`, `cross_extra`). Tests that need more than one extra use `cross_extra` and run
only in the full all-extras jobs. Qulacs and Cirq tests also need the `qiskit` extra, so they
carry `cross_extra` along with `qulacs` or `cirq`.

Pushes and pull requests run [`.github/workflows/test-coverage.yml`](.github/workflows/test-coverage.yml):

- Locked `--all-extras` suite on Ubuntu, macOS, and Windows for Python 3.12 and 3.13
  (coverage upload from Ubuntu 3.12 only)
- Core-only install on Ubuntu for 3.12 and 3.13 (`check_core_install.py` plus
  tests without optional-extra markers)
- One-extra jobs on Ubuntu 3.12 for `qutip`, `qiskit`, `viz`, and `circuits`
- A circuits-isolation job on Ubuntu 3.12 installs `circuits` alone, `circuits` with `qulacs`, and `circuits` with `cirq`, each without Qiskit, and runs one closed Trotter step (`check_circuits_install.py`)
- NumPy/SciPy floor (`numpy==2.0.0`, `scipy==1.14.0`) and newest compatible
  releases on Ubuntu 3.12 with all extras
- mypy on Ubuntu for Python 3.12 (`uv sync --locked --all-extras --group types`)

Coverage uploads to
[Codecov](https://app.codecov.io/gh/simsaidan/ShadowSim.py) (enable the
[Codecov GitHub app](https://github.com/apps/codecov) for this repo the first
time so uploads succeed).

## Linting

Install the lint tools, then run [Ruff](https://docs.astral.sh/ruff/) check and
format (CI runs the same checks):

```bash
uv sync --all-extras --group lint
uv run --group lint ruff check .
uv run --group lint ruff format .
# CI equivalent of the format gate:
uv run --group lint ruff format --check .
```

The builder page scripts are checked with [Biome](https://biomejs.dev/) and tested
with Node. CI runs the same commands. Node must be 22.22.2 or newer on the 22
line, 24.15.0 or newer on the 24 line, or 26 or newer.

```bash
npm ci
npm run lint
npm test
```

`npm run coverage` reports JavaScript coverage and does not fail the build.

## Type checking

Install [mypy](https://mypy.readthedocs.io/) with the optional extras so QuTiP and
Qiskit imports resolve, then run it. CI runs the same check on Python 3.12.
Public modules must be annotated. The CLI, tests, and examples are not part of
that check yet.

```bash
uv sync --all-extras --group types
uv run --group types mypy
```

## Adding a simulator

From a development install, scaffold a new simulator with:

```bash
uv sync --all-extras
uv run --all-extras new-simulator --name WaveMatrix --kind circuit
uv run --all-extras new-simulator --name OdeSolver --kind classical --lindblads no
```

Omit `--name`, `--kind`, or `--lindblads` to be prompted. The name must be
**PascalCase** (no spaces). `--kind classical` writes a reference solver that
records `observables` and takes no circuit backend, the same shape as QuTiP.
`--lindblads no` sets `closed_system = True` on that class; `--lindblads yes`
leaves the solver able to take Lindblad operators. `--kind circuit` writes a
`ProductFormulaSimulator` subclass. Implement `_evolution_program` so it returns
the unmeasured program for one time. The shared runner adds basis rotations and
measurement, samples or reads expectations, and builds `metrics_circuit`. Names
that already exist are refused. The command writes:

- `shadowsim/simulators/{name}_simulator.py` — stub with
  `# TODO: implement your simulator here`
- an export in `shadowsim/simulators/__init__.py`
- `test/simulators/test_{name}_simulator.py` — minimal tests that pass until you
  implement `_evolution_program()` for a circuit simulator, or `simulate()` for
  a classical simulator

After scaffolding, extra constructor knobs with supported annotations (`int`,
`float`, `str`, or a `Literal` of ints or strings) show up on the builder card,
in the version 1 run document, and as `shadowsim simulate` flags. The page still
fills the model, state, backend, and measurement. `workers`, `verbose`,
`progress`, `shots`, and `basis` stay off the card.

## Adding a backend

From a development install, scaffold a new circuit backend with:

```bash
uv sync --all-extras
uv run --all-extras new-backend --name Cirq --kind expectation
uv run --all-extras new-backend --name Aer --kind sampling
```

Omit `--name` or `--kind` to be prompted. The name must be **PascalCase** (no
spaces). A trailing `CircuitBackend` or `Backend` is stripped, so `Cirq` and
`CirqCircuitBackend` both become `CirqCircuitBackend`. `Backend`, `Circuit`,
`CircuitBackend`, `SamplingBackend`, `ExpectationBackend`, and `CircuitMetrics`
are reserved. Names that already exist are refused.
`--kind expectation` writes dual capabilities and no `shots` attribute, the same
shape as NumPy. `--kind sampling` writes a backend that stores `shots`, the same
shape as Aer. The command writes:

- `shadowsim/backends/{name}.py` — stub whose `run_counts`, `z_expectations`,
  and `x_expectations` raise `NotImplementedError`. Metric methods are omitted.
- an export in `shadowsim/backends/__init__.py` (`_EXPORTS`, the
  `TYPE_CHECKING` import, and `__all__`)
- `test/backends/test_{name}_backend.py` — minimal tests that pass until you
  implement those three methods

The export records no optional extra. Adding a library later means editing that
extra and `pyproject.toml`.

## Pull requests

1. Fork the repository and clone your fork (see [Development installation](#development-installation)).
2. Create a feature branch:
```bash
git checkout -b feature/your-change
```
3. Make your changes and keep commits focused.
4. Run tests, Ruff, the Node checks, and mypy locally (`uv run pytest`, the
   [linting](#linting) commands, and the [type checking](#type-checking)
   commands above).
5. Open a pull request with a clear description of what changed and why.
