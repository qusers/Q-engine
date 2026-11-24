# Python API (`rustfep` package, branch `feat/python-api`)

A Python package that drives rustFEP's qdyn in-process: the system is read
once from Q's inputs and stays in memory; runs continue from the state the
previous run left, lambdas and other settings change between runs, and
energies come back as numpy arrays. Requested by the user (2026-11-21) as a
main reason for the port; the QGPU Python API on Q's `feature/qgpu*`
branches does the same for the CUDA engine.

## References (design only)

No numerics and no code come from these; they fix the use cases and the
names a QGPU user already knows (`scripts/reference/q_revision.py`):

- Q `feature/persistent-qdyn` @ `fe6a98480f`: `qgpu.fortran.FortranEngine`
  (persistent `qdyn --serve`, `run()` returning `RunResult`, state carried
  run to run, seed only on the first run, "results are the same" as one
  qdyn process per run).
- Q `feature/qgpu_support_python_api` @ `cd41722fde` (PR #139): `Engine`
  (`run`, `update_config`, `get_state`/`set_state`), `energy.RunResult`,
  `fep.run_window`/`walk` and `run_walk` (lambda walks that stop short of
  the end points).

The numerical reference is unchanged: Q main `ebb00769` through the
existing oracles; the Python engine runs the same code as `rustfep qdyn`.

## Semantics (decisions)

- **One `run()` is one `rustfep qdyn` run.** The engine keeps the parsed
  topology and FEP file and the dynamic state a restart file carries
  (coordinates, velocities, periodic box, water-polarisation `theta_corr`).
  Each `run()` builds the per-run machinery from the current settings and
  that state exactly as `rustfep qdyn` does after reading a restart file.
  A sequence of `run()` calls is therefore, by construction, the chain of
  `rustfep qdyn` runs that pass restart files, which is what Q users do
  and what `FortranEngine` documents ("results are the same"). Per-run
  state that a restart file does not carry (pair-list step counter,
  polarisation running averages, Berendsen history, NEQ work, MC volume
  random stream) starts afresh each run, as in Q.
- `random_seed`/`initial_temperature` apply to the first `run()` only
  (as `FortranEngine._FIRST_RUN_ONLY`); later runs continue with the
  current velocities unless `update_config(seed=...)` sets a new seed.
- Files: a run writes what the input names (energy, trajectory, restart),
  relative to the engine's working directory (the input file's folder).
  `update_config(energy_file="")` etc. switch a file off; energies are
  recorded in memory whenever `energy > 0`.
- Threads and the fast mode are process-wide, as in the library
  (`RUSTFEP_THREADS`, `RUSTFEP_FAST`). `rustfep.set_threads(n)` and
  `rustfep.set_fast(b)` set them before the first engine is built. The
  default mode is the command's (fast), so Python and `rustfep qdyn` give
  the same bits by default.

## Install

The package is `crates/rustfep-py` (PyO3 0.30.1, abi3 for CPython ≥ 3.10,
built with maturin 1.16.0; its only Python dependency is numpy, pandas is
optional). It is outside the Cargo workspace, so `cargo test --workspace`
needs no Python; `scripts/check.sh` runs fmt and clippy on it separately
(docs/test-infra.md).

```sh
export PATH=/opt/homebrew/opt/rustup/bin:$PATH
uv venv .venv && uv pip install -p .venv/bin/python maturin==1.16.0 numpy pytest
cd crates/rustfep-py && VIRTUAL_ENV=../../.venv ../../.venv/bin/maturin develop --release
# or a wheel: maturin build --release  (target/wheels/rustfep-*-abi3-*.whl)
# Metal: maturin develop --release --features metal
```

Tests (criteria P2–P10; builds the release CLI and extension first):

```sh
python3 scripts/bench/locked.py scripts/python/test.sh              # all but the slow tests
python3 scripts/bench/locked.py scripts/python/test.sh -m slow      # solvated thrombin
RUSTFEP_THREADS=4 python3 scripts/bench/locked.py scripts/python/test.sh
scripts/python/cli_identity.sh                                      # P1: CLI unchanged vs 82738c6
```

## Usage

`crates/rustfep-py/examples/fep_windows.py` is a notebook-style walk
through (`# %%` cells) on the vacuum benzene fixture. In short:

```python
import rustfep

rustfep.set_threads(4)                     # process-wide, before the first run
engine = rustfep.Engine("md_0500_0500.inp")   # topology, FEP, restart read once
r = engine.run()                           # RunResult; writes the files the input names
r.q_energy                                 # (n_frames, n_states), exactly the .en totals
engine.update_config(lambdas=(0.6, 0.4), steps=5000, energy=10,
                     energy_file="", final_file="")   # "": in memory only
r2 = engine.run()                          # continues from where r ended
r2.append_csv("energy_table.csv", run="md_0600_0400")  # one table per campaign (label exists: error/continue/replace)
report = rustfep.qfep("qfep.inp", {"md_0500_0500.en": r, "md_0600_0400.en": r2})
# like `rustfep qfep`: Q dev's report and energies.csv; energies_csv=False: Q main's

frame = engine.compute()                   # energies and forces (n_atoms, 3) now
s = engine.get_state()                     # coords, velocities, box, theta_corr
engine.positions = s["coords"]             # setters: velocities, box, theta_corr too
engine.write_restart("now.re"); engine.load_restart("now.re")
print(engine.input_text)                   # the qdyn input the next run() equals
```

API summary:

| Name | What it does |
|---|---|
| `Engine(inp, workdir=None)` | load a qdyn input (path or text); files resolve in `workdir` (default: the input's folder) |
| `Engine.run(steps=None)` | one qdyn run from the current state → `RunResult`; state unchanged on error |
| `Engine.update_config(...)` | `steps, stepsize, temperature, bath_coupling, seed, initial_temperature, shake_*, output, non_bond, energy, trajectory, lambdas, energy_file, trajectory_file, final_file` |
| `Engine.set_input(inp)` | replace the whole qdyn input (any setting; topology, FEP file and box type fixed) |
| `Engine.input_text`, `get_setting(section, key)` | the equivalent qdyn input |
| `Engine.compute(istep=0)` | `FrameEnergies` (Q energies, terms, `upot`, `forces`) of the current coordinates |
| `get_state`/`set_state`, `positions`, `velocities`, `box`, `theta_corr` | state access (QGPU's keys `coords`, `velocities`, `theta_corr`, plus `box`) |
| `write_restart`, `load_restart`, `restart_bytes` | Q restart files |
| `RunResult` | QGPU's fields (`lambdas, steps, q_energy, upot, ukin, utot, final_q, final_upot, final_ukin, final_utot`) plus `time_ps, temperature, tfree, tfree_solute, tfree_solvent, q_terms, system_terms, final_*`, `energy_file_bytes()`, `append_csv`, `to_records`, `to_dataframe` |
| `qfep(inp, energies, workdir=None, energies_csv=True)` | `rustfep qfep`'s output from `RunResult`s, bytes or files (Q dev, writing `energies.csv` into `workdir`; `energies_csv=False`: Q main, as `--no-energies-csv`); `QfepError` on failure |
| `read_energy_file(path_or_bytes, n_states, n_offdiag=0)` | the `.en` records as arrays |
| `RunResult.append_csv(path, run, if_exists="error")` | append to the energy table; a label already there is refused, or added as the next part (`"continue"`), or replaced (`"replace"`) |
| `RunResult.softcore_method`, `softcore_parameters` | nonlinear soft-core runs: `"gapsys"`/`"beutler"` and its parameters (table columns `softcore_method`, `softcore_param_k`) |
| `RunResult.foreign_lambdas`, `foreign_work` | nonlinear soft-core runs: target state-2 weights (M,) and works H(target) − H(source) (n_frames, M), the table's `foreign_lambda_k`, `W_k`; `None` otherwise. Such runs write no `.en`/`.fhe` file (docs/foreign-work-table.md) |
| `foreign_bar(tables, temperature=298.0, skip=100, stride=1)` | `rustfep bar`: QligFEP's foreign-work BAR on energy tables → dict (the keys of `PREFIX.json`) |
| `set_threads`, `threads`, `set_fast`, `fast` | process-wide settings (environment variables take precedence) |

Units: Q's. Energies kcal/mol, coordinates Å, velocities Å per Q time unit
(as in restart files), forces kcal/(mol·Å), `time_ps` from `stepsize` (fs).

## Energy table

The table is `rustfep::energy_table` (docs/energy-table.md, PR #3), the
writer of `rustfep qdyn input.inp --energy-table FILE [--run LABEL]`.
A run collects its frames through `qdyn::table_frame`, the constructor the
CLI path uses, at the `.en` steps; `RunResult`'s per-frame arrays are those
records, and `RunResult.append_csv(path, run=label)` calls
`energy_table::append`. So the same runs give byte-identical tables from the
CLI and from Python (tested over two appended runs). The table holds exactly
the `.en` frames: the final state (`final_*`, qdyn's FINAL block) is in
`RunResult` only. Columns and names are `energy_table.rs`'s (`Temp` is Q's
temperature, all atoms); reals are Rust `{:?}`; the header is written once
and a file with another header is refused (`ValueError`, file untouched).
`time_ps` and `step` start at 0 in every run.

`RunResult` array ↔ table columns: `utot, upot, ukin, temperature, tfree,
tfree_solute, tfree_solvent` ↔ `Utot … Tfree_solvent`; `system_terms`
(`system_term_names`) ↔ `p_Ubond … Urestr`; `q_terms[:, k]`
(`q_term_names`) ↔ `SUM_k … qw_Uvdw_k`; `q_energy = q_terms[:, :, 0]`.

## Acceptance criteria (written before evaluation)

Fixtures: Q main `ebb00769` systems under `reference/system` (vacuum benzene
`benzene_arithmetic_synthetic.top` + `fep/benzene_fep_arithmetic_synthetic.fep`,
the `qdyn/vacuum_seed` input; the solvated thrombin system with water
polarisation and restraints; a periodic box case; the
`windows/*.json` FEP window sets with their `qfep.inp`). "Identical" means
byte-identical files or bit-identical floats (`numpy.array_equal` on the
float64 values, compared as bits where NaN could occur).

- **P1 CLI unchanged.** After the `qdyn` refactor, `rustfep qdyn` writes
  byte-identical `.en`, `.dcd` and restart files to the pre-change binary
  (`main` at `82738c6`) on the vacuum (seed and restart), thrombin and
  periodic inputs, and the log is identical except for the timing line
  (`MD loop: ...`). All existing oracles pass unchanged.
- **P2 One run.** `Engine.from_inp(inp).run()` writes `.en`, `.dcd` and
  restart files byte-identical to `rustfep qdyn inp` (same seed) for the
  vacuum, thrombin (short) and periodic inputs.
- **P3 Continuation and windows.** Three `run()` calls with a lambda change
  and a step-count change between them (seed on the first run only) give
  energy, trajectory and restart files byte-identical to three chained
  `rustfep qdyn` runs that pass restart files; also for thrombin
  (polarisation `theta_corr` and restraints carried) and the periodic box.
- **P4 Energies in memory.** `RunResult.q_energy`, `lambdas`, `steps` and
  every per-state term (`q_terms`) equal the energy-file contents bit for
  bit (read back with the library's reader); `RunResult.energy_file_bytes()`
  equals the `.en` file byte for byte, also when no file is written.
- **P5 qfep from memory.** `rustfep.qfep(input, energies)` with in-memory
  `RunResult`s of an FEP window set returns text byte-identical to
  `rustfep qfep < input` on the files of the same runs, and to Q's report
  for the fixture windows.
- **P6 Restarts.** `Engine.write_restart(path)` equals the run's restart
  file; an engine started from that file (or `load_restart`) and run on
  equals the CLI run from it.
- **P7 State access.** `positions`, `velocities`, `box`, `theta_corr`
  round-trip exactly; after `set_state` with arrays taken from a restart
  file, `run()` equals `rustfep qdyn` from that restart file. Wrong shapes
  raise `ValueError` without changing the engine.
- **P8 Current frame.** `Engine.compute()` returns energies and forces of the
  current coordinates: its potential and Q-state energies equal the
  previous run's `final_*` bit for bit (both are Q's post-run
  `pot_energy`; vacuum system, no water polarisation), and its forces agree
  with central finite differences of the potential (h = 1e-5 Å, 10 atoms,
  |F − F_fd| ≤ 1e-5 kcal/mol/Å + 1e-6 |F|).
- **P9 Threads.** P2/P3 hold with `RUSTFEP_THREADS=1` and `=4` and via
  `rustfep.set_threads(4)`; in the fast (default) mode the files are
  identical between 1 and 4 threads; `set_threads` after the pool exists
  with another count raises.
- **P10 Energy table** (revised 2026-11-21 by the coordinator's follow-up,
  before re-evaluation, once PR #3's `energy_table.rs` existed; the
  original version asked for the brief's draft columns and a final-state
  row). `RunResult` keeps QGPU's fields with QGPU's names, shapes and
  meanings; its per-frame arrays and `append_csv` are built on
  `rustfep::energy_table::Frame`, `header()` and `append()`. The same
  input through `rustfep qdyn --energy-table` and through `append_csv`
  gives byte-identical tables, including two appended runs. The table
  holds exactly the `.en` frames (no final-state row); its columns are
  `energy_table.rs`'s; its per-state columns equal the `.en` records bit
  for bit; reals parse back exactly; the header is written once and a
  file with another header is refused untouched.
- **P11 Hygiene.** `cargo fmt --check`, `cargo clippy` (workspace and the
  Python crate) clean; the full test suite green at `RUSTFEP_THREADS=1`
  and `=4`; the Python suite green.

## Deviations from Q and QGPU, and limitations

- No numerical deviation: the engine runs `qdyn::run_loaded`, the code of
  `rustfep qdyn`. Continuation semantics are those of a chain of qdyn runs
  through restart files (also `FortranEngine`'s); QGPU's CUDA engine keeps
  more state between runs, which rustFEP deliberately does not.
- `update_config` covers the common `[MD]`, `[intervals]`, `[lambdas]` and
  `[files]` settings by name; any other setting (restraints, cut-offs,
  sphere, PBC, NEQ, minimisation) goes through `set_input` (whole qdyn
  input). QGPU's restraint classes and `Config` are not reproduced.
- Each `run()` rebuilds the per-run machinery (`System`) from the loaded
  topology; for large systems that costs a fraction of a second per run
  (not measured; timing deferred on the shared machine).
- A run releases the GIL but does not check for signals: Ctrl-C takes
  effect when the run returns.
- Threads and the fast/exact mode are process-wide and fixed by the first
  run (as in the library); one process cannot mix thread counts.
- The QGPU `fep.py` lambda walk (`run_window`, `walk`) is not
  ported: the API provides its building blocks (`run`, `update_config`,
  `get_state`/`set_state`, `RunResult.q_energy`), and `examples/fep_windows.py`
  shows a window sequence.
- Untested: the Metal build of the package (`--features metal`), Linux,
  Python versions other than 3.14 (abi3 targets ≥ 3.10), NEQ
  (`lambda_scaling`) and minimisation through the engine (they run the same
  code as the CLI, but no Python test covers them), EVB off-diagonal
  energy files from memory (qfep fixtures with off-diagonals were not used).

## Open questions (for the coordinator)

The three questions of the first version are resolved by the follow-up:
the table holds only the `.en` frames, reals are `{:?}` (the writer's),
and Python appends with `energy_table::append`. One consequence of the
merge to note: `rustfep.qfep()` follows the command's new default (Q dev's
qfep, writing `energies.csv` into `workdir`); `energies_csv=False` gives Q
main's report, as `rustfep qfep --no-energies-csv`.

## Proposed rows for docs/goal.md

| Feature | Status |
|---|---|
| Python API: persistent in-memory engine (load once, run/continue, lambda changes, state get/set, energies and forces, restarts, qfep from memory), `RunResult` QGPU-compatible, energy table | done (feat/python-api, criteria P1–P11 in docs/python-api.md) |

## Files likely to conflict with other branches

- `crates/rustfep/src/qdyn.rs` (split into `load`/`run_loaded`; merged
  with PR #3: `Options`, `Summary::energy_table`, `run_with` and
  `run_input_with` kept, the table frames collected through the
  `on_frame` observer and `table_frame`).
- `crates/rustfep/src/par.rs` (two small accessors; `perf/phase-timers-pgo`
  may touch the same file).
- `Cargo.toml` (workspace `exclude`), `.gitignore`, `README.md` (new
  section before License), `scripts/reference/q_revision.py` (appended
  constants).

## Results (2026-11-21, Apple M4, shared machine)

Evidence commands are in Install; logs were kept outside git
(`build/python-evidence/`). Library sources (`crates/rustfep`) are those of
`fb6611a` throughout; Python suite on `45390ac`.

| Criterion | Status | Evidence |
|---|---|---|
| P1 CLI unchanged | met | `scripts/python/cli_identity.sh 82738c6 fb6611a`: `.en`, `.dcd`, restart files and logs (timing line removed) identical for vacuum seed, vacuum restart, thrombin (100 steps, polarisation, restraints) and the periodic NPT driver; `cargo test --release --workspace` green (75 passed, 15 ignored as before). The `--ignored` long oracles were not rerun; the thrombin and periodic CLI outputs are covered by the byte comparison. |
| P2 One run | met | `test_single_run_matches_cli` (vacuum seed/restart, pbc NPT, thrombin): files and run log identical |
| P3 Continuation | met | `test_continuation_matches_cli_chain` (vacuum, pbc NPT with MC volume moves carrying the box, thrombin carrying `theta_corr`): 3 runs with lambda and step changes = 3 chained CLI runs, all files identical |
| P4 Energies in memory | met | `test_energies_equal_energy_file`, `test_energies_in_memory_without_file` |
| P5 qfep from memory | met | `test_qfep_from_memory` (benzene arithmetic, Na softcore window sets): = `rustfep qfep` byte for byte and = Q's report |
| P6 Restarts | met | `test_restart_write_and_load` |
| P7 State access | met | `test_state_from_restart_file`, `test_state_round_trip_and_errors` |
| P8 Current frame | met | `test_compute_equals_final_and_finite_differences` (bit-equal to `final_*`; 30 force components within the declared tolerance) |
| P9 Threads | met | `test_thread_counts[fast, exact]`, `test_set_threads_errors`; the whole Python suite passes with `RUSTFEP_THREADS=1` (21 passed) and `=4` (21 passed) |
| P10 Energy table (revised) | met | `test_energy_table_equals_cli`: two appended runs through `rustfep qdyn --energy-table` and through `append_csv` give byte-identical files; `test_energy_table`: only the `.en` frames, columns as docs/energy-table.md (written out in the test), per-state columns = `.en` records bit for bit, exact reals, refusal of another header; `test_run_result_fields` |
| P11 Hygiene | met | `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` clean for the workspace and `crates/rustfep-py`; Rust suite green at `RUSTFEP_THREADS=1` and `=4`; Python suite green at both |

A first Python run at 4 threads failed `test_example` only: the example
called `set_threads(1)`, which `set_threads` refuses by design when
`RUSTFEP_THREADS` sets another count; the example now defers to the
variable (`45390ac`).

After merging PR #3 (`cb2a4b5`) and moving the table onto
`rustfep::energy_table` (`5dd44d9`), everything was rerun on `5dd44d9`:
`cargo test --release --workspace` 85 passed, 15 ignored at
`RUSTFEP_THREADS=1` and `=4`; `scripts/python/cli_identity.sh 82738c6 HEAD`
all 28 files identical; Python suite 22 passed at `RUSTFEP_THREADS=1` and
`=4` (slow thrombin tests included); fmt and clippy `-D warnings` clean on
both crates. P5 now also checks Q dev mode: `rustfep.qfep()` equals
`rustfep qfep` and writes the same `energies.csv`, and with
`energies_csv=False` equals `rustfep qfep --no-energies-csv` and Q's report.

No speed claim is made: timing on the shared machine is deferred.
