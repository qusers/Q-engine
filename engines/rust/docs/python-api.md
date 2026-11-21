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
- **P10 Energy table.** `RunResult` has QGPU's fields with QGPU's names,
  shapes and meanings plus the extras of the energy-table brief;
  `append_csv(path, run=label)` writes the brief's columns in order,
  writes the header once, refuses to append to a file with another
  header, and every real parses back (`float(text)`) to the exact value;
  its `EQ_k` columns equal the `.en` totals. The final state is the last
  row (step = `steps`).
- **P11 Hygiene.** `cargo fmt --check`, `cargo clippy` (workspace and the
  Python crate) clean; the full test suite green at `RUSTFEP_THREADS=1`
  and `=4`; the Python suite green.

## Results

(Filled in after evaluation.)
