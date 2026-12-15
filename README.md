# Q-engine

**Q-engine** is the next-generation molecular dynamics (MD) and free-energy perturbation (FEP) engine monorepo for the [`qusers/Q`](https://github.com/qusers/Q) ecosystem. It consolidates the **Rust CPU/Metal** engine (`rustFEP`) and the **C++/CUDA** engine (`QGPU`) behind a single, MIT-licensed Python frontend (`q_engine`) while preserving full file-format compatibility with Q's `.top`, `.fep`, `.inp`, `.re`, `.dcd`, and `.en` conventions.

## Architecture

`q-engine` discovers installed native simulation engines dynamically through standard Python `q_engine.backends` entry points, separating MIT-licensed workflow code from LGPL-2.1-or-later native kernels:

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
├── python/                 # Pure-Python `q-engine` package (MIT)
├── engines/
│   ├── rust/               # Rust CPU + macOS Metal backend `q-engine-rust` (LGPL-2.1-or-later)
│   └── qgpu/               # C++17 / CUDA backend `q-engine-cuda12` (LGPL-2.1-or-later)
├── specifications/         # Shared engine-independent physics, file-format & protocol specs
├── validation/             # Backend-parametrized conformance test suite & synthetic fixtures
├── benchmarks/qgpu/        # QGPU performance benchmark scripts
├── legacy/qprep/           # Temporary minimal Fortran `qprep` (removal tracked in issue #1)
├── docs/migration/         # Upstream git provenance maps & preserved branch reference
├── LICENSES/               # Full SPDX license texts (LGPL-2.1-or-later & MIT)
├── .github/                # Path-filtered CI workflows & CODEOWNERS
├── AGENTS.md               # Multi-engine contributor & agent guidelines
└── pyproject.toml          # Root ruff & pytest configuration
```

## Quickstart

### Installation (Development Checkout)

Using [`uv`](https://docs.astral.sh/uv/) and `maturin` to install the Rust backend and unified Python frontend in a local virtual environment:

```sh
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install maturin==1.16.0 numpy pytest ruff

# Build & install the Rust backend (add `--features metal` on Apple Silicon macOS)
maturin develop --release \
  --manifest-path engines/rust/crates/rustfep-py/Cargo.toml \
  --features metal

# Install the pure-Python `q_engine` frontend
uv pip install -e python/
```

On Linux machines without Apple Metal, omit `--features metal`. To install the CUDA backend alongside `q_engine`, see the [QGPU developer build](#qgpu-c--cuda-enginesqgpu) instructions below.

### Python Usage

```python
import q_engine
from q_engine.analysis import qfep
from q_engine.workflows import Equilibrate, LambdaWalk, Minimize, Workflow

# Inspect installed backends and capabilities
print(q_engine.available_backends())

# Run single-window dynamics on the highest-priority available backend
with q_engine.Engine("equil.inp", backend="auto") as eng:
    result = eng.run(steps=1000)
    print(f"Backend: {eng.backend} ({eng.precision}), final Upot: {result.final_upot:.3f} kcal/mol")

# Compose multi-stage FEP workflows over the backend-agnostic API
pipeline = Workflow(
    [
        Minimize(steps=200),
        Equilibrate(steps=1000, temperature=300.0),
        LambdaWalk(lambdas=[(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)], steps_per_window=2000),
    ]
)
outputs = pipeline.run("equil.inp", backend="auto")

# Run Fortran-free qfep free-energy analysis (delegates to the Rust backend)
report = qfep("qfep.inp")
print(report.text)
```

## Developer Build & Test Instructions

### Rust CPU & Metal (`engines/rust/`)

Rust toolchain pinning is declared in [`engines/rust/rust-toolchain.toml`](engines/rust/rust-toolchain.toml).

```sh
cd engines/rust

# Format, lint, and fixture-free verification (runs in CI without external fixtures)
scripts/check.sh fmt
scripts/check.sh clippy
scripts/check.sh fixture-free

# Check Metal GPU feature compilation (macOS)
cargo check -p rustfep --features metal

# Build a release Python wheel (abi3-py310)
maturin build --release --manifest-path crates/rustfep-py/Cargo.toml --features metal
```

To run the full Q reference oracle suite locally, point `RUSTFEP_REFERENCE` (or `Q_FIXTURES_DIR`) to your local Q fixture directory before running `cargo test --workspace -- --include-ignored`.

### QGPU C++ / CUDA (`engines/qgpu/`)

Requires CMake >= 3.24, Ninja (optional), CUDA Toolkit 12.x, Python development headers, and `pybind11`.

```sh
# Configure and build C++ CLI, Python extensions (_core & _core_spfp), and tests
cmake -S engines/qgpu -B build/qgpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DQGPU_BUILD_PYTHON=ON \
  -DQDYN_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build/qgpu --parallel

# Build & install the Python wheel (`q-engine-cuda12`)
# Set QGPU_RELEASE_WHEEL=1 to compile multi-arch SM 70..90 wheels
pip install --no-build-isolation -e engines/qgpu/python
```

AMD GPU (HIP) support is on branch `feature/qgpu_support_hip`, not yet merged into `main`.

### Python Frontend & Shared Conformance Suite (`python/`, `validation/`)

```sh
ruff check python/ validation/
pytest validation/
```

## Temporary Notice: `legacy/qprep/`

> **Deprecated.** Removal is tracked in [issue #1](https://github.com/qusers/Q-engine/issues/1).
>
> [`legacy/qprep/`](legacy/qprep/) contains a minimal 15-file Fortran extraction of `qprep`, kept only to build Q topologies until the Rust OpenFF/XML force-field preparation (work in progress on branch `feature/rust-offxml-forcefields`) replaces it. Do not add new features to `legacy/qprep/`.

If you need the standalone `qprep` binary in the meantime (requires `gfortran`):

```sh
make -C legacy/qprep
./legacy/qprep/bin/qprep
```

## Git Provenance

Full commit history from both upstream repositories (`David-Araripe/rustFEP` and `qusers/Q` `feature/qgpu*`) was preserved with `Original-Commit:` trailers and commit lookup tables. See [`docs/migration/README.md`](docs/migration/README.md) for lookup instructions and preserved branches.

## Licensing

`Q-engine` uses a dual-license architecture with full SPDX license texts stored in [`LICENSES/`](LICENSES/):

- **Native Engines & Legacy `qprep` (`engines/rust/`, `engines/qgpu/`, `legacy/qprep/`):** Licensed under the **GNU Lesser General Public License v2.1 or later** ([`LICENSES/LGPL-2.1-or-later.txt`](LICENSES/LGPL-2.1-or-later.txt)).
- **Python Frontend & Workflows (`python/`):** Licensed under the **MIT License** ([`LICENSES/MIT.txt`](LICENSES/MIT.txt)).
