# Energy table: one appendable CSV per campaign

User request (2026-11-21): append the energies of every run (FEP window,
replicate, stage) to a single file, each row identifying where it came
from (run label, step, lambdas), with the FEP energies, the individual
Q-atom contributions per state for later diagnostics, and the system
temperatures; compatible with Q PR #139 (`feature/qgpu_support_python_api`
@ `cd41722fde`, QGPU's Python `RunResult`). The Python API
(`feat/python-api`) returns the same records in memory and appends with the
same writer. This complements, and does not replace, the binary `.en` file
(qfep's input) and Q dev's qfep `energies.csv`
(Rust implementation note:
[qfep-energies-csv.md](../engines/rust/docs/qfep-energies-csv.md)).

## Design (coordinator decision)

- (2026-11-24, [foreign-work-table.md](foreign-work-table.md)) Runs with `[foreign_lambdas]`
  (nonlinear soft-core) add `foreign_lambda_1..M, W_1..M` after the
  per-state columns, write no `.en` or `.fhe` file, and are appended by
  default to `energy_table.csv`.
- (2026-11-24, increment 2 of [foreign-work-table.md](foreign-work-table.md)) Columns start
  `run, part, step`; rows are streamed while the run goes; the default
  label is the energy file's stem; a label already in the table is
  refused unless `--continue-run` (next part) or `--replace-run`. Foreign
  runs carry `softcore_method, softcore_param_1..3`.

- `crates/rustfep/src/energy_table.rs`: a frame record and an appending CSV
  writer. One row per energy frame, at the `.en` steps (QGPU's
  `EnergyRecorder`: step > 0 and step % energy == 0).
- `rustfep qdyn input.inp --energy-table FILE [--run LABEL]` appends the
  run's frames (label default: the input file name). Without the flag
  nothing changes.
- Wide rows, so a pandas `read_csv` gives one row per frame; the header is
  written when the file is new or empty, and appending to a file whose
  header differs (other state count) is an error that leaves the file
  untouched. Reals use Rust's shortest round-trip form, so every value
  reads back exactly.
- Columns (names follow QGPU's run-log sections):
  `run, step, time_ps, lambda_1..N, Utot, Upot, Ukin, Temp, Tfree,
  Tfree_solute, Tfree_solvent, p_Ubond, p_Uangle, p_Utor, p_Uimp, w_Ubond,
  w_Uangle, w_Utor, w_Uimp, qp_Ubond, qp_Uangle, qp_Utor, qp_Uimp,
  pp_Ucoul, pp_Uvdw, pw_Ucoul, pw_Uvdw, ww_Ucoul, ww_Uvdw, qx_Ucoul,
  qx_Uvdw, LRF, Uradx, Upolx, Ushell, Ufix, Upres, Urestr`, then for each
  state k: `SUM_k, Ubond_k, Uangle_k, Utor_k, Uimp_k, Ucoul_k, Uvdw_k,
  Urestr_k, qq_Ucoul_k, qq_Uvdw_k, qp_Ucoul_k, qp_Uvdw_k, qw_Ucoul_k,
  qw_Uvdw_k` (unweighted as in the `.en` file).

## Acceptance criteria (written before evaluation)

T1. On the qdyn driver fixtures with energy files (vacuum FEP and solvated
    sphere runs in `reference/system`), the table has exactly one row per
    `.en` frame, and its step, lambda and per-state columns equal the `.en`
    file's records bit for bit (the `.en` stores all 15 per-state values).
T2. The system and temperature columns equal what the run log prints at the
    same steps: formatting each table value with the log's own formatter
    reproduces the log's line for every step that has both a log block and
    an energy frame.
T3. Every real in the file parses back to the identical `f64`.
T4. Appending: two runs into one file give one header and the rows of both
    in order; appending a run with another state count fails and leaves
    the file byte-identical.
T5. With `--energy-table`, the `.en`, restart, trajectory and log outputs
    are byte-identical to the run without it.
T6. Full test suite green at `RUSTFEP_THREADS=1` and `=4`; fmt and clippy
    clean.

## Results (2026-11-21, all met)

Test: `cargo test --release --test energy_table` (about 25 s; Q's
`qdyn/vacuum_seed` FEP run, 2,500 steps, and `qdyn/thrombin_seed`, 100
steps of the solvated sphere with LRF).

- T1 met: one row per `.en` frame in both runs; step, λ and all 14
  per-state values equal the `.en` records bit for bit; `time_ps` is the
  step times the input stepsize.
- T2 met, with one refinement made before running it: QGPU's log prints
  the temperature only as `Temp`/`Tfree` computed with QGPU's Boltzmann
  constant (binary64 0.001986), while the table holds Q's own values
  (`temperature` with Q's `REAL` boltz, the ones that drive the
  thermostat). The test therefore converts the table's `Temp` and `Tfree`
  to QGPU's constant and requires agreement with the log to its last
  printed digit (5e-7), at every frame. All 27 system terms reproduce the
  log lines exactly through the log's formatter, and `Utot = Upot + Ukin`.
- T3 met: every real parses back to the identical `f64` (Rust's `{:?}`,
  the shortest round-trip form, with an exponent only for extreme values).
- T4 met: two runs append under one header; a label with a comma is
  quoted; a three-state frame against the two-state file fails and leaves
  the file byte-identical.
- T5 met: `run.en`, `run.dcd`, `final.re` equal those without the table
  and Q's fixtures; the log differs only in its wall-clock line (as any
  two runs do).
- T6 met: the full suite passes at `RUSTFEP_THREADS=1` and `=4`; fmt and
  clippy are clean.

Limitations: the table is appended when the run ends successfully (a
failed run adds nothing; its `.en` keeps the frames written so far); the
EVB off-diagonal elements of the `.en` file are not in the table;
minimisation steps are not recorded (as in the `.en` file).

## NEQ switching columns (Rust implementation note: engines/rust/docs/neq.md, work item 1)

Runs with `[lambda_scaling]` add three columns after all others:
`neq_lambda` (the switched λ of state 1 at the step; state 2 is
1 − λ), `neq_dUdl` (dU/dλ of that step's `pot_energy` call, kcal/mol) and
`neq_work` (the work accumulated after that step, kcal/mol: the values the
log's `At step S, work accumulated was … and dU and dlambda were …` line
prints at the same step). The `lambda_k` columns stay the input λ, as in
the `.en` file. Tables without NEQ runs are byte-identical to before. As
with foreign works, NEQ and non-NEQ runs do not mix in one table (the
header differs; refused before the run, file untouched).

Python: `RunResult.neq_lambda`, `neq_dudl` and `neq_work_frames`
(`(n_frames,)`, `None` without NEQ; empty for a NEQ run without energy
frames), next to `neq_work` (the run's final work);
`rustfep.table_columns(n_states, n_targets, neq=True)`.

Tests: `energy_table::tests::neq_columns` (header, rows, refusal both
ways), `sphere_oracle::sphere_neq_work_reported` (every frame's work and
dU/dλ equal the log's NEQ line at its step, λ equals the schedule; no NEQ
values without `[lambda_scaling]`), `crates/rustfep-py/tests/test_neq.py`
(Engine arrays against the log, Q's REAL schedule, CLI table byte-identical
to `append_csv`, refusal of a plain run).

## Validation status

| Energy table (`--energy-table`, user request 2026-11-21) | done | `energy_table` test |
