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

## Proposed goal.md checklist rows

(Filled in with the results.)
