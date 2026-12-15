# Test infrastructure

Branch `chore/test-infra` (round 2). Covers four things: stray fixtures, the
Python crate under fmt and clippy, ignored tests in the debug pass, and one
entry point (`scripts/check.sh`) plus CI. Q reference: `main` `ebb00769`
(`scripts/reference/q_revision.py`). No Q binary was built for this work.

## Acceptance criteria (written before evaluating)

**I1 Stray fixtures.** Find the origin of `qfep-dev/missing_file.energies.csv`
and `qfep-dev/missing_file.qfep.inp` (on disk under `reference/system`, not
listed in `reference/fixtures.sha256`). Met when the origin is shown with
evidence and either (a) they are real fixtures: hashes added and generation
deterministic, or (b) they are a by-product: no committed script can produce
them again unnoticed, and the files that should be deleted are named in the
report (this agent may not delete them).

**I2 Python crate.** `crates/rustfep-py` passes `cargo fmt --check` and
`cargo clippy --all-targets -- -D warnings`, both run by `scripts/check.sh`;
`cargo test --workspace` still needs no Python; `scripts/python/test.sh`
passes; no behaviour change (any lint fix is a refactor only).

**I3 Ignored tests in the debug pass.** Measure
`cargo test --workspace -- --include-ignored` under the test profile
(opt-level 3, debug assertions and overflow checks on): pass/fail per test
binary and wall time. Any test that fails here but passes in the release
pass is a finding: fixed here if it is a real bug and small, otherwise a
GitHub issue with a reproducer. Decision rule, fixed now:

- The release pass (`--release -- --include-ignored`) stays: it is the
  profile users run (thin LTO, one codegen unit), so it stays standard
  regardless of the result below.
- The debug pass gains `-- --include-ignored` (so the standard verification
  stays two passes, but both run everything) if it passes completely and its
  wall time is at most 1.5× that of the release `--include-ignored` pass
  measured in the same session (shared machine: wall times are indicative;
  the factor is coarse on purpose). Otherwise the debug pass stays as it is
  and the reason is recorded.
- "One pass" (dropping either pass) is not adopted: the debug pass is the
  only one with overflow checks and debug assertions, the release pass the
  only one of the shipped profile.

**I4 One entry point and CI.**

- I4a `scripts/check.sh` runs the whole standard verification: fmt and
  clippy (workspace and Python crate), `verify_fixtures.py`, the debug and
  release test passes, the Python suite. It stops at the first failure,
  names the failing step, and exits non-zero. The README's verification
  section points to it.
- I4b Without `reference/system`, no test passes vacuously. Checked by
  running `cargo test --workspace -- --include-ignored` in a fixture-free
  export of the tree: every test that passes there is inspected and must
  need no fixture; every test that needs a fixture fails with a message
  naming the missing fixture. The fixture-free set is committed as an
  allowlist; CI fails if a test outside it passes (a new vacuous pass) or a
  test inside it fails.
- I4c A GitHub Actions workflow on macOS arm64 runs, on pushes and pull
  requests: fmt and clippy (both crates), the build, and the fixture-free
  check of I4b. It runs green on this branch's pull request. Its cost per
  run (billed minutes) is reported, as is what it does not cover.
- I4d Regenerating a fixture subset in CI: decide with evidence (Q's licence
  and repository visibility, toolchain, run time) and record the decision.

## Results (2026-11-22, Apple M4, shared machine)

Logs were kept outside git in `build/testinfra/`. Wall times are from a
machine shared with three other agents, so treat them as indicative.

| Criterion | Status | Evidence |
|---|---|---|
| I1 Stray fixtures | met (deletion pending) | By-product, not fixtures; see below. `qfep_csv_cases.py` now refuses to finish while unlisted files are in `qfep-dev/` (`c7c0358`). |
| I2 Python crate | met | `cargo fmt --check` and `cargo clippy --all-targets -D warnings` on `crates/rustfep-py` were clean as found. Nothing needed fixing, so behaviour did not change. Both run in `scripts/check.sh` (steps `fmt` and `clippy`) and in CI. |
| I3 Ignored tests, debug pass | met: debug pass gains `--include-ignored` | Both passes ran the same 160 tests in 45 targets, with 0 failures. No test fails only with debug assertions or overflow checks. Summed per-binary run times: debug 315 s (wall 335 s), release 276 s (wall 420 s, including waits for the lock). Ratio 1.14 ≤ 1.5. |
| I4a `scripts/check.sh` | met | The steps behave as specified. An unknown step exits 2; a failing step stops the run and is named (seen with `fixtures`). The README points to the script. |
| I4b No vacuous passes | met | See below: 49 pass, 111 fail with the missing-fixture panic, 0 other failures. The allowlist is `scripts/ci/fixture_free_tests.txt`. A negative control (one listed test dropped, one bogus test added) is rejected with both problems named. |
| I4c CI | met | `.github/workflows/ci.yml` of the original standalone repository, `macos-15` (arm64). The first run on PR #19 was green (run 45046233557), with the fixture-free step reporting 49 passed and 111 failed loudly. Cost is below. |
| I4d Fixture subset in CI | decided: not added | See below. |

Full local run on `f56c4ff`: `scripts/check.sh fmt clippy debug release python`
passed. The debug pass ran at `RUSTFEP_THREADS=1` and `=4`; with the
release pass that is 3 × 160 Rust tests, 0 failed. The Python suite had 22
passed. Step times: clippy 92 s, debug (both thread counts) 687 s,
release 405 s, python 201 s, including waits for the lock. The step
`fixtures` was run separately and fails only for the reasons under I1.

### I1: where `missing_file.*` came from

- The committed `qfep_csv_cases.py` (`fc072e2`, 15:18) never writes a
  `missing_file` case: its cases are the qfep inputs plus `skip_too_many`.
  No commit on any branch mentions `missing_file` (`git log --all -S`).
- The files are dated 15:00. Every other `qfep-dev/` file is dated 15:03,
  the run of the committed script.
- `missing_file.qfep.inp` is byte-identical to `qfep/evb_two_state.qfep.inp`.
  `missing_file.energies.csv` holds windows w0, w1, w3 and w4 but not w2.
  This is a draft case with one energy file left out. The comment kept in
  the script explains why it was dropped: Q then reads the next input line
  as a replacement file name, which rustFEP does not.
- The script writes into the existing directory without clearing it, so the
  draft output survived. Nothing reads these files: not `cases.json`, not
  `qfep_dev_oracle.rs`.

Conclusion: delete `reference/system/qfep-dev/missing_file.energies.csv` and
`reference/system/qfep-dev/missing_file.qfep.inp` by hand. This agent may
not delete files. Until then `verify_fixtures.py` exits 1. It also lists
the in-progress `softcore-constraints/` fixtures of the `test/softcore-constraints`
agent, whose hashes are on that branch. All 7198 listed fixtures match.

### I2: why rustfep-py stays outside the workspace

The crate is a PyO3 `cdylib` with `extension-module` and `abi3-py310`, built
by maturin, with its own `Cargo.lock` (docs/python-api.md). As a workspace
member, `cargo test --workspace` and `cargo build --workspace` would build
and link it. That needs a Python interpreter for PyO3's build script, and
linking a `cdylib` with unresolved Python symbols depends on maturin's link
flags on macOS. It would also add PyO3 to the main lock file.
`default-members` does not help, because `--workspace` ignores it. The
least intrusive option is a second explicit invocation with `--manifest-path`.
It shares `target/` (`--target-dir target`) so no third build tree is
created.

### I4b: tests without fixtures

Method: `git archive HEAD` into `build/nofix/` (no `reference/system`), then
`cargo test --workspace --no-fail-fast -- --include-ignored` with its own
target directory.

- All 111 failures panic in `rustfep::reference::fixture` with "missing Q
  reference fixture … regenerate with …". That includes
  `reference::tests::manifest_names_the_pinned_q_revision` and
  `solvent::pw_shell_tests`.
- The 49 passes were inspected: unit tests of readers and formatters
  (`fortran`, `prmfile`, `trajectory`, `energy_file`, `energy_table`,
  `qgpu_log::c_formatting`, `qfep` helpers), synthetic constraint solvers
  (`lincs`, `settle`, `shake` threaded paths, `neighbours`), the solvent
  group-box test, `build_profile` (the overflow canary), `send`, and the
  in-memory parts of `constraints_input`, `fire_fix` (C2, C3) and
  `qgpu_log_oracle::split_masks_numbers_only`. None of them reads
  `reference/system`. The only fixture accessor in `src/` is in
  `reference.rs` and `solvent::pw_shell_tests`; tests call
  `reference::fixture`, which asserts that the file exists.
- `scripts/ci/fixture_free.py` keeps this property: a newly passing test
  outside the list fails CI until someone inspects it and adds it with
  `--write`.

### I4c: what CI costs and what it does not cover

The figures below were measured in the original standalone repository. In
the monorepo, `.github/workflows/rust-metal.yml` at the repository root
runs the same steps for changes under `engines/rust/`, plus a `metal`
feature check and a Metal wheel build.

- The repository is private (`gh repo view`: `PRIVATE`). GitHub bills macOS
  minutes on private repositories at 10× the Linux rate, each job rounded
  up to the whole minute. The job took 69 s on the first run (no cache):
  toolchain 6 s, clippy 12 s, fixture-free tests 35 s. That is 2 billed
  macOS minutes, or 20 Linux-equivalent included minutes per run. The
  billing API showed 0 ms billable for that run (possibly delayed; the
  account's plan was not visible to the token). Runs are limited to PRs
  (plus manual dispatch), superseded runs are cancelled, and the cargo
  build is cached. Since 2026-11-24, pushes to `main` no longer trigger CI
  and PRs that change only `docs/**` or Markdown are skipped: 55 runs in
  the first 3 days (~110 billed macOS minutes) would have used a 2,000
  minute monthly quota in about a week.
- Not covered in CI: every Q oracle (they need fixtures), the release
  pass, the Python suite, `verify_fixtures.py`, the Metal feature, and
  thread-count runs.

### I4d: regenerating fixtures in CI

Q (`qusers/Q`) is public and open-source, so a clone needs no secret, and
rustFEP is LGPL-2.1-or-later. Even so, it is not added:

- the fixtures come from a patched serial qdyn built from several pinned
  revisions (`q_revision.py`) with gfortran. The local fixtures used
  Homebrew GCC 15.2.0 (`manifest.json`); a runner would need the same
  compiler for the hashes in `fixtures.sha256` to hold, or the Q side
  would differ from the local reference.
- each regeneration adds a gfortran install, a Q clone and the build at
  10× billing, for the subset that runs in ~20 s locally (vacuum, FEP,
  windows).

A follow-up could cache a small fixture subset built once with the pinned
compiler. That was not measured here.

## Validation status

- [ ] `scripts/check.sh` passes before every PR (fmt, clippy for both
  crates, fixtures, debug and release passes with `--include-ignored`,
  Python suite).
- [ ] CI (`.github/workflows/rust-metal.yml` at the repository root) is
  green on every PR. It covers fmt, clippy, the fixture-free tests and the
  `metal` feature build.
- [ ] Fixture generators never leave unlisted files in `reference/system`;
  `verify_fixtures.py` is clean on `main`.
