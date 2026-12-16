# Agent Guidelines for `qusers/Q-engine`

`Q-engine` is a multi-engine molecular dynamics monorepo combining native Rust CPU/Metal and C++/CUDA simulation backends behind a unified Python frontend. Follow these guardrails whenever working in this repository.

## 1. Read Before Editing

1. Read [`specifications/engine-protocol.md`](specifications/engine-protocol.md) before changing any Python API, backend adapter, configuration schema, or cross-engine behavior.
2. Read the physics and file-format specs under `specifications/` before touching numerical kernels or parsers.
3. Read the scoped engine guide for your target subsystem:
   - Rust CPU / Metal: [`engines/rust/AGENTS.md`](engines/rust/AGENTS.md)
   - C++ / CUDA: [`engines/qgpu/AGENTS.md`](engines/qgpu/AGENTS.md)

## 2. Directory Boundaries

Keep every pull request scoped to the directories it owns:

- `engines/rust/` — Rust CPU & macOS Metal engine (`q-engine-rust`).
- `engines/qgpu/` — C++17 / CUDA engine (`q-engine-cuda12`). CUDA today; HIP is on branch `feature/qgpu_support_hip`, not yet merged.
- `python/` — Pure-Python unified frontend, backend adapters, workflows, and analysis helpers (`q-engine`).
- `specifications/` — Engine-independent physics, file-format, and protocol contracts. Changes need review from both `@qusers/core` and `@qusers/qgpu` (see `.github/CODEOWNERS`).
- `validation/` — Shared, backend-parametrized conformance tests and lightweight synthetic fixtures.
- `legacy/qprep/` — Temporary minimal Fortran `qprep` build only (removal tracked in [issue #1](https://github.com/qusers/Q-engine/issues/1)). Do not add features here.
- `docs/` — Repository-level documentation (currently `docs/migration/` records).

## 3. Naming and Overlapping Workflow Code

- The Rust engine keeps its historical `rustfep` name in crate names (`rustfep`, `rustfep-cli`, `rustfep-py`), the Python module `rustfep`, and `RUSTFEP_*` environment variables. Do not rename these piecemeal; a rename needs one coordinated change.
- The engine Python packages (`rustfep`, `qgpu`) still ship their own workflow helpers (HREX, lambda walks, config handling) that overlap with `python/src/q_engine`. Put new workflow code in `python/`; consolidation is planned.

## 4. Dual-Licensing Boundary

This repository maintains a strict SPDX licensing split:

- **`LGPL-2.1-or-later`** (`LICENSES/LGPL-2.1-or-later.txt`): `engines/rust/`, `engines/qgpu/`, and `legacy/qprep/`.
- **`MIT`** (`LICENSES/MIT.txt`): `python/` (`q-engine` communicates with native engines strictly via Python entry points).

The Q-derived Fortran patches in `engines/rust/reference/q6/` (and the Fortran helpers `engines/rust/scripts/reference/reader_dump.f90` and `softcore_grid.f90`) were relicensed from GPLv3 to `LGPL-2.1-or-later` with the agreement of Q's original author.

Never copy LGPL source code into `python/`, and never commit files under incompatible copyleft licenses.

## 5. Team Workflow & Hygiene

- **PR-only merges:** Land all changes on feature branches via pull requests reviewed per `.github/CODEOWNERS`.
- **No scratchpads on `main`:** Never commit personal agent diaries, prompt logs, benchmark dumps, or `startup-handoff.md` files to `main`.
- **Zero hardcoded paths:** Never embed personal home directories, cluster account IDs, or machine-specific paths in code, tests, docs, or scripts. Configure external fixture corpora via environment variables (e.g., `RUSTFEP_REFERENCE`, `Q_FIXTURES_DIR`).
- **Verify locally before opening a PR:** Run the relevant checks: `engines/rust/scripts/check.sh` (its default steps need Q reference fixtures; `scripts/check.sh fmt clippy fixture-free` is the fixture-free subset, see `engines/rust/AGENTS.md`), `ruff check python/ validation/`, `pytest validation/`, a CMake build of `engines/qgpu/`, or `make -C legacy/qprep`.
