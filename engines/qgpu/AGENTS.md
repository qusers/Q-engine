# AGENTS.md — `engines/qgpu/`

Scoped engineering rules for the C++17 / CUDA molecular dynamics engine
(`q-engine-cuda12`, Python module `qgpu`). CUDA today; HIP (AMD ROCm) is on branch
`feature/qgpu_support_hip`, not yet merged.

## Scope & Licensing

- **License:** Everything under `engines/qgpu/` is licensed under **`LGPL-2.1-or-later`**
  (see `engines/qgpu/LICENSE`). Do **not** introduce GPL-only code or copy LGPL code
  into the MIT-licensed `python/` frontend.
- **Discovery Contract:** `engines/qgpu/python/pyproject.toml` distributes the wheel as
  `q-engine-cuda12` (keeping the `qgpu` Python import namespace under `src/qgpu/`) and
  exposes the `q_engine.backends` entry point via `qgpu._q_engine_backend:get_backends`.
  Follow `specifications/engine-protocol.md` for all cross-engine protocol, capability,
  `State`, `RunResult`, and error contracts.

## Build & Precision Modes (`double` and `spfp`)

- QGPU builds **two** precision variants from the same C++17/CUDA core using the
  compile-time switch `-DQDYN_SPFP=OFF|ON` (`common/include/precision.h`):
  - `double` (`qgpu._core`): full IEEE-754 double precision for forces and accumulation.
  - `spfp` (`qgpu._core_spfp`): single-precision forces with fixed-point accumulation.
- Any kernel, force-term, energy-record, or pybind11 change MUST build and pass checks
  in **both** `double` and `spfp` modes unless explicitly gated and documented.
- Keep `CUDA_SEPARABLE_COMPILATION OFF` on the core libraries so `nvcc` can inline
  device functions across translation units.
- Keep build outputs inside the build tree (`OUT_BIN_DIR` defaults to
  `${CMAKE_CURRENT_BINARY_DIR}/bin`); do not write binaries into the repository root.

## Multi-Architecture CUDA & HIP Portability

- **Local development default:** `QGPU_CUDA_ARCH` defaults to `"89"` for fast iteration.
- **Release wheels:** Set `QGPU_RELEASE_WHEEL=1` (when `QGPU_CUDA_ARCH` is unset) to
  compile fatbins across `"70;75;80;86;89;90"` (Volta through Hopper).
- Avoid hardcoding single-architecture PTX assumptions or warp-size constants outside
  the backend abstraction layer, so the HIP port on `feature/qgpu_support_hip` can merge cleanly.
- Keep host/device physics logic separated cleanly across `common/`, `cpu/`, and
  `cuda/` (and a future `hip/`), ensuring `cpu/` stays valid standard C++17.
- Performance benchmark scripts live in `engines/qgpu/benchmarks/` (see its README);
  write their results under that directory's `results/` or the launch directory, never the repo root.

## Shared Specifications & Cross-Engine Parity

- Before changing `.inp` parsing, defaults, energy output formats (`.en`, `.fhe`),
  restraints, soft-core potentials, REST2 scaling, or thermostat behavior, check
  `specifications/` (`specifications/engine-protocol.md` and format specs).
- Native exceptions (`qgpu.errors.*`) and `Config`/`RunResult`/`State` fields must stay
  compatible with `q_engine`'s QGPU backend adapter.
- Do not hardcode personal home directories or local machine paths in source, CMake, or
  test files; use environment variables or test fixtures instead.

## Verification & PR Workflow

- Work on a dedicated feature branch and open a focused PR against `main`.
- When modifying Python files under `engines/qgpu/python/`, verify syntax at minimum:
  ```bash
  python3 -m py_compile engines/qgpu/python/setup.py engines/qgpu/python/src/qgpu/*.py
  ```
- When modifying C++/CUDA sources or `CMakeLists.txt`, run CTest targets
  (`QDYN_BUILD_TESTS=ON`, `ctest --test-dir <build_dir> --output-on-failure`) and verify
  both `double` and `spfp` builds on a CUDA-capable host before merging.
