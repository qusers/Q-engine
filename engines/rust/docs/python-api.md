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
- A fresh run draws velocities when the input supplies an initial
  temperature and a positive seed. Calling `load_restart` or passing
  velocities to `set_state` cancels that draw, including for all-zero
  velocities. Updating only coordinates keeps the draw. To reinitialize
  velocities after a run, call
  `engine.update_config(seed=123, initial_temperature=298.0)`. A new
  positive seed alone can't request a draw without a temperature.
- `engine.config` describes settings, not the state arrays. If no restart
  was written, a snapshot has no restart path. To create another engine
  from that snapshot, write a restart and pass its path with
  `dataclasses.replace(snapshot, restart=path)`, or set a new seed and
  initial temperature.
- `Config.from_inp` resolves file names, including output paths, against
  the input file's folder. To write elsewhere, override the output paths.
  Use `update_config(energy_file="")` to disable the file but keep the
  sampled energies in memory. An empty trajectory file name disables
  trajectory writes. A string or sequence of lines in `trajectory_atoms`
  is retained even with the output interval set to zero.
- Direct `Config(...)` uses QGPU's LINCS and SETTLE defaults. A template
  keeps its Q main or Q dev constraint rules. Passing `shake_*` or
  `constrain_*` to `update_config` changes the selected bonds, not the
  algorithms. To change solvers, supply an explicit algorithm pair in a
  new config or use `set_input`.
- After changing a resolved config with `dataclasses.replace`, paired
  values remain explicit. For example, to turn off both water polarization
  and its charge correction, pass `polarisation=False, charge_correction=False`.
  For a template with no explicit charge correction,
  `Config.from_inp(path, polarisation=False)` disables both.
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

For the fixture-free API checks after installing the extension, use
`--noconftest` only with the self-contained test modules. The CLI
equivalence tests require the fixtures and must run with their usual
configuration.

```sh
python3 scripts/bench/locked.py .venv/bin/python -m pytest -q --noconftest \
  crates/rustfep-py/tests/{test_hmr,test_qgpu_parity,test_config_state}.py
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
| `Engine(inp, workdir=None, *, device=0, precision="double", log=None)` | load a `Config` or qdyn input (path or text); files resolve in `workdir` (default: the input's folder); `precision` must be `"double"` (`device` ignored; `log` writes run logs to a file). Supports `close()` and `with Engine(...) as e:` |
| `Config`, `FIXED`, `Config.from_inp(path, **overrides)` | QGPU-compatible frozen configuration resolved by rustFEP's own `.inp` parser (including `thermostat`, `langevin_friction`, `langevin_seed`, `hmr`, `hmr_target_mass`, `rest_scale`, `foreign_rest`); restraint dataclasses `Coord`, `SeqRestraint`, `PosRestraint`, `DistRestraint`, `AngRestraint`, `WallRestraint` |
| `Engine.run(steps=None)` | one qdyn run from the current state → `RunResult`; state unchanged on error (`ConstraintError` on SHAKE/LINCS/SETTLE failure) |
| `Engine.update_config(...)` | `steps, stepsize, temperature, thermostat, bath_coupling, langevin_friction, langevin_seed, seed, initial_temperature, rest_scale, shake_*, constrain_*, separate_scaling, shell_force, hmr, hmr_target_mass, output, non_bond, energy, trajectory, lambdas, foreign_lambdas, foreign_rest, trajectory_atoms, *_restraints, energy_file, trajectory_file, final_file` |
| `Engine.set_input(inp)` | replace the whole qdyn input (any setting; topology, FEP file and box type fixed) |
| `Engine.config`, `Engine.precision`, `Engine.log`, `Engine.input_text`, `get_setting(section, key)` | frozen `Config` snapshot, `"double"`, most recent run log, and the equivalent qdyn input |
| `Engine.compute(istep=0)` | `FrameEnergies` (Q energies, terms, `upot`, `forces`) of the current coordinates |
| `get_state`/`set_state`, `coordinates(atoms=None)`, `positions`, `velocities`, `box`, `theta_corr` | state access (QGPU's keys `coords`, `velocities`, `theta_corr`, plus `box`; `coordinates` returns `(n, 3)` `float32`) |
| `rustfep.qgpu_compat` (`install()`, `uninstall()`) | one-line workflow switch aliasing `qgpu` to rustFEP and adapting QGPU's unmodified `fep` package (`precision="spfp"` accepted/ignored, in-process `InProcessAsyncEngine`) |
| `write_restart`, `load_restart`, `restart_bytes` | Q restart files |
| `QgpuError`, `InputError`, `ConstraintError`, `CudaError` | QGPU-compatible exception hierarchy (`InputError` also subclasses `ValueError`) |
| `RunResult` | QGPU's fields (`lambdas, steps, q_energy, upot, ukin, utot, final_q, final_upot, final_ukin, final_utot, foreign_lambdas, foreign_work, final_foreign_work`) plus `time_ps, temperature, tfree, tfree_solute, tfree_solvent, q_terms, system_terms, final_*`, `energy_file_bytes()`, `append_csv`, `to_records`, `to_dataframe` |
| `qfep(inp, energies, workdir=None, energies_csv=True)` | `rustfep qfep`'s output from `RunResult`s, bytes or files (Q dev, writing `energies.csv` into `workdir`; `energies_csv=False`: Q main, as `--no-energies-csv`); `QfepError(QgpuError)` on failure |
| `read_energy_file(path_or_bytes, n_states, n_offdiag=0)` | the `.en` records as arrays |
| `RunResult.append_csv(path, run, if_exists="error")` | append to the energy table; a label already there is refused, or added as the next part (`"continue"`), or replaced (`"replace"`) |
| `RunResult.softcore_method`, `softcore_parameters` | nonlinear soft-core runs: `"gapsys"`/`"beutler"` and its parameters (table columns `softcore_method`, `softcore_param_k`) |
| `RunResult.foreign_lambdas`, `foreign_work`, `final_foreign_work` | nonlinear soft-core runs: target state-2 weights (M,), per-frame works H(target) − H(source) (n_frames, M), and final-state works (M,); `None` for linear runs. Nonlinear runs write no `.en`/`.fhe` file ([specifications/foreign-work-table.md](../../../specifications/foreign-work-table.md)) |
| `foreign_bar(tables, temperature=298.0, skip=100, stride=1)` | `rustfep bar`: QligFEP's foreign-work BAR on energy tables → dict (the keys of `PREFIX.json`) |
| `set_threads`, `threads`, `set_fast`, `fast` | process-wide settings (environment variables take precedence) |

Units: Q's. Energies kcal/mol, coordinates Å, velocities Å per Q time unit
(as in restart files), forces kcal/(mol·Å), `time_ps` from `stepsize` (fs).

## Energy table

The table is `rustfep::energy_table` ([specifications/energy-table.md](../../../specifications/energy-table.md), PR #3), the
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
- `update_config` covers the common `[MD]`, `[intervals]`, `[sphere]`,
  `[lambdas]`, `[foreign_lambdas]`, `[trajectory_atoms]`, restraint and
  `[files]` settings by name; any other setting (cut-offs, PBC, NEQ,
  minimisation) goes through `set_input` (whole qdyn input). `Config` and
  QGPU's restraint dataclasses are provided for QGPU workflow compatibility.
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
| P10 Energy table (revised) | met | `test_energy_table_equals_cli`: two appended runs through `rustfep qdyn --energy-table` and through `append_csv` give byte-identical files; `test_energy_table`: only the `.en` frames, columns as [specifications/energy-table.md](../../../specifications/energy-table.md) (written out in the test), per-state columns = `.en` records bit for bit, exact reals, refusal of another header; `test_run_result_fields` |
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

## QGPU parity (`88b776a5`, `03daf0a4`, `cd32f09f`) — G6 criterion A1 & G7 criteria I1–I3

Every public name and behaviour of `qgpu` at PR #139 (`88b776a5`),
`Engine.load_restart` (`03daf0a4`), PR #144, and `feature/qgpu_fep_workflow`
(`cd32f09f`), compared with `rustfep` (`crates/rustfep-py`) and checked
mechanically by `crates/rustfep-py/tests/test_qgpu_surface.py`.

### Top-level exports and exceptions

| `qgpu` name / behaviour | `rustfep` equivalent | Status / notes |
| --- | --- | --- |
| `qgpu.QgpuError(RuntimeError)` | `rustfep.QgpuError(RuntimeError)` | Equivalent (base for engine errors and `QfepError`) |
| `qgpu.InputError(QgpuError)` | `rustfep.InputError(QgpuError, ValueError)` | Equivalent; also subclasses `ValueError` for backward compatibility |
| `qgpu.ConstraintError(QgpuError)` | `rustfep.ConstraintError(QgpuError)` | Equivalent; raised on SHAKE, LINCS and SETTLE failures with state unchanged |
| `qgpu.CudaError(QgpuError)` | `rustfep.CudaError(QgpuError)` | Defined and exported for `except` compatibility; never raised (no CUDA backend) |
| `qgpu.Config`, `qgpu.config.FIXED` | `rustfep.Config`, `rustfep.FIXED` | Equivalent (frozen dataclass resolved by rustFEP's `.inp` parser) |
| `qgpu.Engine` | `rustfep.Engine` | Equivalent (accepts `Config`, path or `.inp` text) |
| `qgpu.RunResult` | `rustfep.RunResult` | Equivalent superset (adds energy-table arrays and CSV/BAR helpers) |
| `qgpu.Coord` | `rustfep.Coord` | Equivalent |
| `qgpu.SeqRestraint` | `rustfep.SeqRestraint` | Equivalent |
| `qgpu.PosRestraint` | `rustfep.PosRestraint` | Equivalent (`ipsi` mapped to Q `.inp`'s 8th column in `[atom_restraints]`) |
| `qgpu.DistRestraint` | `rustfep.DistRestraint` | Equivalent |
| `qgpu.AngRestraint` | `rustfep.AngRestraint` | Equivalent (`ipsi` mapped to Q `.inp`'s 6th column in `[angle_restraints]`) |
| `qgpu.WallRestraint` | `rustfep.WallRestraint` | Equivalent |

### `Config` fields and methods

| `qgpu.Config` member | `rustfep.Config` | Status / notes |
| --- | --- | --- |
| `Config.from_inp(path, **overrides)` | `Config.from_inp(path, **overrides)` | Equivalent; resolves relative `[files]` paths against `path.parent`; missing file raises `InputError`. When rendering `.inp` text for `Engine`, paths under `workdir` are written relative to `workdir`, and paths that cannot fit within Q's 80-character file-name limit raise `InputError` |
| `FIXED` (`topology, fep, restart, seed, initial_temperature, shell_radius, exclude_bonded, solute_solute, solvent_solvent, solute_solvent, q_atom, lrf, lrf_cutoff, radial_force, polarisation, polarisation_force, charge_correction, non_bond, hmr, hmr_target_mass, solute_constraint_algorithm, solvent_constraint_algorithm`) | `rustfep.FIXED` | Equivalent (exact match to QGPU `cd32f09f`, 22 fields) |
| `polarisation`, `polarisation_force` | `Config.polarisation`, `Config.polarisation_force` | Equivalent field names; serialized to Q6's American spelling `polarization`/`polarization_force` in `.inp` |
| `steps, stepsize, temperature, bath_coupling, constrain_solvent, constrain_solute, constrain_hydrogens, separate_scaling, shell_force, lambdas, foreign_lambdas, seq_restraints, dist_restraints, ang_restraints, wall_restraints, pos_restraints, output, energy, trajectory, energy_file, trajectory_file, final_file, trajectory_atoms` | Same names on `Config` and `Engine.update_config` | Equivalent; deliberate improvement: `energy > 0` with `energy_file=""` is accepted (in-memory recording without `.en`) |
| `thermostat`, `langevin_friction`, `langevin_seed` | `Config.thermostat`, `langevin_friction`, `langevin_seed` | Parsed for QGPU config compatibility under `thermostat="berendsen"` (G7 I1/I2); `thermostat="langevin"` raises `InputError` referencing PR #40 (G1 deferred until HPC clusters return) |
| `hmr`, `hmr_target_mass` | `Config.hmr`, `Config.hmr_target_mass` | Equivalent (G2 + G7 I2; in `FIXED`) |
| `rest_scale`, `foreign_rest` | `Config.rest_scale`, `foreign_rest` | Equivalent (G5 + G7 I2; updating `foreign_lambdas` without `foreign_rest` clears `foreign_rest`) |

### `Engine` methods, properties and keyword arguments

| `qgpu.Engine` member | `rustfep.Engine` | Status / notes |
| --- | --- | --- |
| `Engine(config, device=0, precision="double")` | `Engine(inp, workdir=None, *, device=0, precision="double", log=None)` | Equivalent for `Config` + `"double"`; also accepts path or text (`Engine.from_inp`). `device` is ignored (no CUDA); `precision != "double"` raises `InputError` on `rustfep.Engine` (`rustfep.qgpu_compat.Engine` accepts and ignores `"spfp"`, computing in f64) |
| `engine.config` | `engine.config` | Equivalent (frozen `Config` snapshot of current settings) |
| `engine.precision` | `engine.precision` | Equivalent (always `"double"`) |
| `engine.n_atoms` | `engine.n_atoms` | Equivalent (plus `n_states`, `runs`, `lambdas`, `stepsize`, `rest_scale`, `foreign_lambdas`, `foreign_rest`, `input_text`, `workdir`) |
| `engine.log` | `engine.log` | Most recent run's log string (`""` before the first run); `Engine(..., log=path)` also writes run logs to `path` (G7 I2) |
| `engine.coordinates(atoms)` (`AsyncEngine`) | `engine.coordinates(atoms=None)` | Returns `(n, 3)` `float32` coordinates for 0-based `atoms` (or all atoms if `None`) (G7 I2) |
| `engine.close()`, `__enter__`, `__exit__` (`AsyncEngine`) | `engine.close()`, `__enter__`, `__exit__` | Releases the native engine (idempotent; subsequent calls raise `QgpuError`) (G7 I2) |
| `engine.update_config(**kwargs)` | `engine.update_config(**kwargs)` | Explicit keyword signature for all 28 QGPU changeable parameters (including G1/G2/G5 keys), plus rustFEP extras `shake_*`, `seed`, `initial_temperature`, `non_bond`, `hmr`, `hmr_target_mass`. `constrain_*` and `shake_*` are kept mutually exclusive in `.inp` |
| `engine.run()` | `engine.run(steps=None)` | Equivalent (optional `steps` override). Deliberate difference: each `run()` rebuilds per-run state as chained `rustfep qdyn` restarts; state is unchanged on error |
| `engine.get_state()` | `engine.get_state()` | Returns `coords`, `velocities`, `theta_corr`, plus `box` (for PBC). `rustfep.Engine` returns `theta_corr=None` on 0-shell systems; `rustfep.qgpu_compat.Engine` returns `np.empty(0, float64)` for `save_states`/`load_states` parity |
| `engine.set_state(state)` | `engine.set_state(state)` | Equivalent; accepts partial dicts, `box`, and empty `theta_corr=[]` on 0-shell systems; preserves non-zero loaded velocities on fresh-start engines; raises `InputError` (`ValueError`) on bad shapes/keys |
| `engine.load_restart(path)` (`03daf0a4`) | `engine.load_restart(path)` | Equivalent; relative paths resolve against `workdir`; preserves restart velocities on fresh-start engines; missing or malformed file raises `InputError` |
| Engine broken-state guard (`guard()`) | Not needed (absent with reason) | `rustfep`'s `NativeEngine::run` runs on a cloned `State` and only replaces `self.state` on success, so a failed `run()` leaves the engine cleanly usable without requiring `set_state()` |
| `fep.async_engine.AsyncEngine`, `qgpu.hrex.Workers` | `rustfep.qgpu_compat.InProcessAsyncEngine`, `Workers` | Activated by `rustfep.qgpu_compat.install()` (G7 I3); runs in-process on rustFEP's shared Rayon thread pool (avoiding `spawn` and thread oversubscription) |

### `RunResult` fields and methods

| `qgpu.energy.RunResult` member | `rustfep.RunResult` | Status / notes |
| --- | --- | --- |
| `lambdas` `(n_states,)` | `RunResult.lambdas` | Equivalent |
| `steps` `(n_frames,)` | `RunResult.steps` | Equivalent (`int64`) |
| `q_energy` `(n_frames, n_states)` | `RunResult.q_energy` | Equivalent |
| `upot`, `ukin`, `utot` `(n_frames,)` | `RunResult.upot`, `ukin`, `utot` | Equivalent |
| `final_q` `(n_states,)` | `RunResult.final_q` | Equivalent |
| `final_upot`, `final_ukin`, `final_utot` (`float`) | `RunResult.final_upot`, `final_ukin`, `final_utot` | Equivalent |
| `n_frames`, `n_states` properties | `RunResult.n_frames`, `n_states` | Equivalent |
| `foreign_lambdas`, `foreign_work`, `final_foreign_work` (PR #144) | `RunResult.foreign_lambdas` `(M,)`, `foreign_work` `(n_frames, M)`, `final_foreign_work` `(M,)` | Available for linear and nonlinear runs with targets, including when `n_frames == 0`; `None` without targets. Use [the REST2 energy table](qgpu-rest-output.md) for scaled windows. |
| `RunResult.from_energy_file(path, n_states)` | `rustfep.read_energy_file(path_or_bytes, n_states, n_offdiag=0)` | Equivalent capability as a top-level function returning full 15-field Q `.en` records and off-diagonals |

### `qgpu.fep` and `qgpu.run_walk` helpers

| `qgpu` module / name | `rustfep` | Status / notes |
| --- | --- | --- |
| `qgpu.fep`: `ScanWindow`, `Stability`, `Window`, `Overlap`, `stability`, `run_window`, `overlap`, `next_lambda`, `walk`, `pairs` | Absent (with reason) | `rustfep` provides the engine building blocks (`Engine`, `RunResult`, `foreign_bar`, `qfep`, `examples/fep_windows.py`) without adopting `fep.py`'s multi-`.en`-file walk that stops short of endpoints; HREX workflow is ported in G5 |
| `qgpu.run_walk`: `main`, CLI driver | Absent (with reason) | Same reason as `qgpu.fep` (writes per-window `.en` files rather than the single energy table) |
| `qgpu.fortran.FortranEngine` | Absent (with reason) | `qgpu` wrapper around `qdyn --serve` for Fortran comparison; `rustfep.Engine` is already an in-process Q-exact engine |

### PR #139 input default changes

| PR #139 default / rule (`88b776a5`) | `rustfep` (`crates/rustfep/src/input.rs`) | Status / notes |
| --- | --- | --- |
| `steps`, `stepsize`, `temperature` required | Required (`input.rs:399-408`) | Equivalent |
| `bath_coupling` defaults to `10.0` | `10.0` (`input.rs:409`) | Equivalent |
| `non_bond` `10`, `output` `10`, `trajectory` `0`, `energy` `0` | `10, 10, 0, 0` (`input.rs:577-594`) | Equivalent |
| `shell_radius` defaults to `0.85` (`<= 1` fraction of exclusion radius) | `0.85f32 as f64` (`input.rs:294, 527, 535`, `restraints.rs:115-117`) | Equivalent |
| FEP file without `[lambdas]` means one state at `1.0` | `q.lambdas.push(1.0)` (`input.rs:667-669`) | Equivalent |
| `polarisation_force` / `polarization_force` accepted | `polarization_force` accepted in `.inp` (`input.rs:566`); `Config.polarisation_force` translates to it | Equivalent (Q6 spelling in `.inp`) |
| `initial_temperature` has no default: given draws velocities (also on restart); absent requires a restart file | Exact match (`input.rs:437-444, 628-630`) | Equivalent |
