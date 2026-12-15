# AGENTS.md — Rust CPU + Metal Engine (`engines/rust`)

Scoped operating guide for coding agents working under `engines/rust/`.
The entire `engines/rust/` subtree (workspace crates, CLI, and `q-engine-rust`
PyO3 bindings) is licensed under `LGPL-2.1-or-later` (see [LICENSE](LICENSE)).

## 1. Precision & GPU Policy

- **`f64` is the default precision.** All CPU kernels, bonded/Q-atom terms,
  constraints, integrators, and free-energy evaluations compute in IEEE 754
  `f64`.
  - **Exact mode** (`RUSTFEP_FAST=0`, library and test default) preserves
    serial Q summation order across thread counts.
  - **Fast mode** (`rustfep qdyn` default) uses block-ordered sums and
    vectorised kernels that are bit-identical across thread counts and differ
    from exact mode in floating-point rounding only.
- **Mixed-precision GPU execution is opt-in and gated.** The macOS Metal path
  (`--features metal`, `RUSTFEP_METAL=1`) may use reduced/mixed precision only
  under **pre-registered accuracy gates** committed before evaluation (static
  force/energy bounds, NVE drift, free-energy BAR agreement, and run-to-run
  repeatability; see [docs/metal.md](docs/metal.md) and
  [docs/metal-precision.md](docs/metal-precision.md)). Energies that enter free
  energies are evaluated in `f64` on the CPU at output steps.

## 2. Correctness & Q Parity

- **Do not preserve Q defects.** Where upstream Q contains a verified
  mathematical or algorithmic bug (for example, sequence-restraint centre-force
  distribution, missing Urey-Bradley / improper gradient terms, planar dihedral
  singularities, incomplete cross-molecule SHAKE rechecking, or unreset
  water-polarisation statistics after minimisation), fix it in the default path
  and document the deliberate deviation rather than reproducing the bug.
- **Follow shared specifications.** Engine-independent protocols, file formats,
  and physics contracts live in [`../../specifications/`](../../specifications/README.md)
  (including [`engine-protocol.md`](../../specifications/engine-protocol.md) and
  [`q-conventions.md`](../../specifications/q-conventions.md)). Keep the
  `q-engine-rust` entry point (`[project.entry-points."q_engine.backends"]` in
  `crates/rustfep-py/pyproject.toml` and `rustfep._q_engine_backend:get_backends`)
  aligned with `specifications/engine-protocol.md`.

## 3. Verification Before Committing

Run `engines/rust/scripts/check.sh` before every commit and pull request:

```sh
# Always run (works without reference fixtures, matches CI):
(cd engines/rust && scripts/check.sh fmt clippy fixture-free)

# Full local verification when Q reference fixtures are present
# (located via $RUSTFEP_REFERENCE, $Q_FIXTURES_DIR, or engines/rust/reference/system/):
(cd engines/rust && scripts/check.sh)

# When touching Metal or shared kernel code (macOS):
cargo check --manifest-path engines/rust/Cargo.toml -p rustfep --features metal
```

- `scripts/check.sh fixture-free` enforces that no fixture-dependent test
  passes vacuously. If you add a new unit test that genuinely runs without
  reference fixtures, inspect it and update
  `engines/rust/scripts/ci/fixture_free_tests.txt`.
- Keep `unsafe_code = "deny"` and zero `clippy` warnings (`-D warnings`) across
  both the main workspace and `crates/rustfep-py`.

## 4. Workflow & Repository Hygiene

- **PR-based workflow only.** Do not commit session scratchpads or handoff
  files (such as `startup-handoff.md`) to `main`. Keep design notes and
  acceptance criteria concise and linked to PRs.
- **Zero personal or cluster paths.** Never commit personal home paths,
  hostnames, or cluster account IDs into code, tests, scripts, or docs. Use
  environment variables (`$Q_REPO`, `$RUSTFEP_REFERENCE`, `$Q_FIXTURES_DIR`,
  `$SCRATCH`) or generic placeholders (`<path-to-Q>`).
- **No build artifacts in the tree.** Do not commit `target/`, virtual
  environments, or regenerated `reference/system/` fixtures.
