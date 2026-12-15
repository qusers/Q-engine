# Q-engine

Q-engine is a molecular dynamics (MD) and free-energy perturbation (FEP) monorepo for the [`qusers/Q`](https://github.com/qusers/Q) ecosystem. It contains two native engines, a Rust CPU/Metal engine (formerly `rustFEP`) and a C++/CUDA engine (`QGPU`), and a common MIT-licensed Python frontend (`q_engine`). Both engines read and write Q's `.top`, `.fep`, `.inp`, `.re`, `.dcd`, and `.en` files.

## Architecture

`q_engine` finds installed native engines through the `q_engine.backends` Python entry point. This keeps the MIT-licensed workflow code separate from the LGPL-2.1-or-later engines:

```text
                       ┌───────────────────────────────────────────────┐
                       │          q_engine  (python/, MIT)             │
                       │  Engine · Config · RunResult · WorkerPool     │
                       │  workflows/ (Minimize, Equilibrate,           │
                       │              LambdaWalk, HREX)                │
                       │  analysis/  (qfep, foreign_bar)               │
                       └───────────────────────┬───────────────────────┘
                                               │  entry_points("q_engine.backends")
                       ┌───────────────────────┴───────────────────────┐
                       ▼                                               ▼
        ┌─────────────────────────────┐                 ┌─────────────────────────────┐
        │   q-engine-rust (LGPL-2.1+) │                 │   q-engine-cuda12           │
        │     engines/rust/ (PyO3)    │                 │   (LGPL-2.1+, pybind11)     │
        ├──────────────┬──────────────┤                 ├─────────────────────────────┤
        │   rust-cpu   │    metal     │                 │            cuda             │
        │ (f64 / SIMD) │ (Apple GPU)  │                 │        (NVIDIA GPU)         │
        └──────────────┴──────────────┘                 └─────────────────────────────┘
```

QGPU supports CUDA today. HIP (AMD GPUs) is on branch `feature/qgpu_support_hip`, not yet merged.

Backend auto-selection (`backend="auto"`) ranks available backends by priority (`cuda > metal > rust-cpu`) and validates explicit `precision` (`"double"` or `"spfp"`) and feature requirements against each backend's `Capabilities` (see [`specifications/engine-protocol.md`](specifications/engine-protocol.md)).

## Repository Layout

```text
Q-engine/
├── python/                 # Pure-Python `q-engine` frontend (MIT)
├── engines/
│   ├── rust/               # Rust CPU + macOS Metal backend `q-engine-rust` (LGPL-2.1-or-later)
│   └── qgpu/               # C++17 / CUDA backend `q-engine-cuda12` (LGPL-2.1-or-later)
│       └── benchmarks/     # QGPU performance benchmark scripts
├── specifications/         # Engine-independent physics, file-format and protocol specs
├── validation/             # Backend-parametrized conformance tests and synthetic fixtures
├── legacy/qprep/           # Temporary minimal Fortran `qprep` (removal tracked in issue #1)
├── docs/migration/         # Migration records
├── LICENSES/               # SPDX license texts (LGPL-2.1-or-later and MIT)
├── .github/                # CI workflows and CODEOWNERS
├── AGENTS.md               # Contributor and agent guidelines
└── pyproject.toml          # Root ruff and pytest configuration
```

## Quickstart

### Install from a development checkout

Install the Rust backend and the Python frontend into a virtual environment with [`uv`](https://docs.astral.sh/uv/) and `maturin`:

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install maturin==1.16.0 numpy pytest ruff

# Build and install the Rust backend (`--features metal` is for Apple Silicon macOS)
maturin develop --release \
  --manifest-path engines/rust/crates/rustfep-py/Cargo.toml \
  --features metal

# Install the Python frontend
uv pip install -e python/
```

On Linux, omit `--features metal`. To add the CUDA backend, see [QGPU C++ / CUDA](#qgpu-c--cuda-enginesqgpu) below.

### Python usage

```python
import q_engine
from q_engine.analysis import qfep
from q_engine.workflows import Equilibrate, LambdaWalk, Minimize, Workflow

# Installed backends and their capabilities, highest priority first
print(q_engine.available_backends())

with q_engine.Engine("equil.inp", backend="auto") as eng:
    result = eng.run(steps=1000)
    print(f"{eng.backend} ({eng.precision}): final Upot {result.final_upot:.3f} kcal/mol")

    # Run several stages on the same engine
    pipeline = Workflow(
        [
            Minimize(steps=200),
            Equilibrate(steps=1000, temperature=300.0),
            LambdaWalk(lambdas=[(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)], steps=2000),
        ]
    )
    outputs = pipeline.run(eng)

# qfep analysis; returns the report text
print(qfep("qfep.inp"))
```

`q_engine.analysis` (`qfep`, `foreign_bar`, `read_energy_file`, `table_columns`) calls into the Rust backend and raises `BackendUnavailableError` if `q-engine-rust` (`rustfep`) is not installed. This holds even if you run simulations on QGPU.

## Build and test

### Rust CPU & Metal (`engines/rust/`)

The Rust toolchain is pinned in [`engines/rust/rust-toolchain.toml`](engines/rust/rust-toolchain.toml).

```sh
cd engines/rust

# Format, lint and fixture-free tests (what CI runs; needs no external fixtures)
scripts/check.sh fmt clippy fixture-free

# Check that the Metal feature compiles (macOS)
cargo check -p rustfep --features metal

# Build a release Python wheel (abi3-py310)
maturin build --release --manifest-path crates/rustfep-py/Cargo.toml --features metal
```

`scripts/check.sh` with no arguments runs the full suite, which needs Q reference fixtures. Point `RUSTFEP_REFERENCE` (or `Q_FIXTURES_DIR`) at them; see [`engines/rust/AGENTS.md`](engines/rust/AGENTS.md).

### QGPU C++ / CUDA (`engines/qgpu/`)

Requires CMake 3.24 or newer, Ninja, the CUDA Toolkit 12.x, Python development headers and `pybind11`. See [`engines/qgpu/README.md`](engines/qgpu/README.md) for all options.

```sh
# Configure and build the qdyn CLI, the Python extension modules and the tests
cmake -S engines/qgpu -B build/qgpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DQGPU_BUILD_PYTHON=ON \
  -DQDYN_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/qgpu --parallel

# Build and install the Python package (`q-engine-cuda12`, import name `qgpu`).
# Set QGPU_RELEASE_WHEEL=1 to build for SM 70 to 90.
python -m pip install engines/qgpu/python
```

AMD GPU (HIP) support is on branch `feature/qgpu_support_hip`, not yet merged into `main`.

### Python frontend and conformance suite (`python/`, `validation/`)

```sh
ruff check python/ validation/
pytest validation/
```

## `legacy/qprep/` (temporary)

> **Deprecated.** Removal is tracked in [issue #1](https://github.com/qusers/Q-engine/issues/1).
>
> [`legacy/qprep/`](legacy/qprep/) contains a minimal 15-file Fortran extraction of `qprep`, kept only to build Q topologies until the Rust OpenFF/XML force-field preparation (work in progress on branch `feature/rust-offxml-forcefields`) replaces it. Do not add new features to `legacy/qprep/`.

To build the standalone `qprep` binary (requires `gfortran`):

```sh
make -C legacy/qprep
./legacy/qprep/bin/qprep
```

## Licensing

Q-engine uses two licenses. The full texts are in [`LICENSES/`](LICENSES/):

- **`engines/rust/`, `engines/qgpu/`, `legacy/qprep/`:** GNU Lesser General Public License v2.1 or later ([`LICENSES/LGPL-2.1-or-later.txt`](LICENSES/LGPL-2.1-or-later.txt)).
- **`python/`:** MIT License ([`LICENSES/MIT.txt`](LICENSES/MIT.txt)).
