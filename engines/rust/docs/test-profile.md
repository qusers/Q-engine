# Optimised test profile

`cargo test --workspace` (debug) took 17–36 min on this machine, almost all
of it running numerical oracle tests (MD trajectories, minimisers,
finite-difference force checks) at `opt-level = 0`. The same tests run in
about 5 min under `--release`. This note records the change to the test
profile, what it must not lose, and the evidence.

## What the debug pass is for

The debug pass is the only one that runs with `debug-assertions` and
`overflow-checks` on (the release pass checks the same results with both
off). Optimisation does not have to give these up: they are independent
rustc flags. The change must keep both on and must not change which tests
run or what they compute.

## Acceptance criteria (written before measuring)

Measured on a detached worktree of local `main` at `75cca2a` (the merged
PRs, which include the slowest tests). The only variable is the test-profile
opt-level, set through `CARGO_PROFILE_TEST_OPT_LEVEL` with a separate
`CARGO_TARGET_DIR` per variant; same toolchain (`rust-toolchain.toml`), same
fixtures, otherwise idle machine.

- **C1 coverage.** `cargo test --workspace` under the new profile passes
  with the same passed/ignored counts per test binary as at `opt-level = 0`.
- **C2 checks kept.** Every workspace crate compiled for `cargo test` gets
  `-C debug-assertions=on` and `-C overflow-checks=on` (`cargo test -v`), and
  a canary test fails the build's test run if debug assertions are on but
  integer overflow does not panic.
- **C3 numerics unchanged.** Rust does not contract or reassociate
  floating-point operations at any opt-level, so `f64` results should be
  bit-identical. Check: the same qdyn run produces byte-identical outputs
  (energy file, restart, log apart from timings) from the CLI built at
  `opt-level = 0` and at the new opt-level.
- **C4 speed.** Screen: median of 3 interleaved runs (order rotated each
  round) of the four slowest test binaries (`watpol_minimize`,
  `softcore_oracle`, `energy_table`, `softcore_fd`) at opt-levels 0, 1 and 3,
  binaries prebuilt. Accept the chosen level if its median is at least 3×
  faster than `opt-level = 0`. Then one full `cargo test --workspace` (build
  + run, dependencies cached) per chosen level and `opt-level = 0`. Report
  the extra compile time (clean build of the workspace crates, and the
  rebuild after touching one source file), which is the cost of the change.

## Results

Pending.
