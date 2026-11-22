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

## Results (2026-11-22, Apple Silicon, 10 cores)

Decision: `[profile.test] opt-level = 3`, with `debug-assertions` and
`overflow-checks` set explicitly. All four criteria pass. Logs were kept
outside git (`../rustFEP-testprof-bench/bench-out/`, scripts `bench.sh`
and `c3.sh` there).

- **C1.** Full `cargo test --workspace` at opt-levels 0, 1 and 3: the
  per-target `test result` lines of all 45 targets are identical (138
  passed, 0 failed, 22 ignored), including the canary.
- **C2.** In `cargo test -v`, the `rustfep` library and every test crate get
  `-C opt-level=3 -C debug-assertions=on -C debuginfo=2`. Cargo does not
  pass `-C overflow-checks` because it matches rustc's default (overflow
  checks follow debug assertions). The canary `tests/build_profile.rs`
  confirms at run time that overflow panics.
- **C3.** The CLI was built from the test profile at opt-levels 0 and 3 and
  run with `RUSTFEP_THREADS=4` on `vacuum_seed` and `thrombin_restart`, in
  fast and exact modes. `run.en`, `run.dcd` and `final.re` are
  byte-identical. The logs differ only in the `MD loop: … ms` timing line.
- **C4.** Wall time in seconds. Each screen round ran the four slowest
  binaries with the build already done. Round order rotated (0 1 3, 1 3 0,
  3 0 1).

  | opt-level | screen runs | median | full suite (run) | clean build | rebuild after `touch lib.rs` |
  |---|---|---|---|---|---|
  | 0 | 2164, 1953, 1957 | 1957 | 3135 | 18 | 5.6 |
  | 1 | 72.5, 68.2, 68.2 | 68.2 | 172 | 31 | 4.2 |
  | 3 | 57.6, 55.7, 56.7 | 56.7 | 144 | 57 | 6.2 |

  opt-level 3 is 34.5× faster than 0 on the screen and 22× faster on the
  full suite. It costs about 40 s more on a clean build. The incremental
  rebuild cost is negligible, but a `touch` does not change code; rebuilds
  after real edits to the large `rustfep` crate will take longer at
  opt-level 3. opt-level 1 compiles faster but runs about 20% slower.

## What is still not covered

- The release pass (`--release -- --include-ignored`) is still the only run
  of the ignored long tests, and it runs without debug assertions. The
  optimised debug pass is now cheap enough to add
  `-- --include-ignored` to it as well. That is not done here.
- Stepping through tests in a debugger is less faithful at opt-level 3
  (inlined frames, optimised-out variables). For that, use
  `CARGO_PROFILE_TEST_OPT_LEVEL=0 cargo test …`.
- Plain `cargo build` / `cargo run` (dev profile) remain at opt-level 0.
