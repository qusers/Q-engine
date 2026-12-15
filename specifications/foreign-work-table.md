# Foreign work in the energy table (no `.fhe` files)

User request (2026-11-24): remove the `<energy file>.fhe` sidecar, kept from
the first port of Q branch `feature/softcore-charge-changing` (`998f7498a4`,
[softcore-nonlinear.md](softcore-nonlinear.md)), and send its contents to
the single appendable energy table ([energy-table.md](energy-table.md)).
Q's habit of writing many files per window is a weakness rustFEP does not
need to copy. Kernels and numerical results must not change.

For linear FEP with foreign targets, the table uses `softcore_method=none`.
If the source or any target has a nonunit REST2 scale, use the
[REST2 table layout and analysis guidance](../engines/rust/docs/qgpu-rest-output.md)
(Rust implementation note). These
rows include the source and target scales, use `rest_W_k` instead of `W_k`,
and are unsuitable for `rustfep bar` or qfep.

## Decisions (agent, 2026-11-24)

1. **Columns.** A run with `[foreign_lambdas]` adds, after the per-state
   columns, `foreign_lambda_1..M` (target state-2 weights, as in the
   input) and `W_1..M` (H(target) − H(source), kcal/mol, the `.fhe`
   values). Runs without foreign targets keep the existing header, so
   tables of linear runs are unchanged. A table refuses rows with another
   header (other state or target count), as before.
2. **One output for nonlinear runs.** A nonlinear soft-core run writes
   neither `.fhe` nor `.en`: the table holds every per-state term of the
   `.en` record bit for bit (energy-table T1) plus the works. Without an
   `.en` file, qfep cannot be given a nonlinear run, which its linear
   reconstruction would analyse wrongly. The `.fhe` file guarded against this
   before. `rustfep qdyn` appends such runs to `--energy-table FILE`, or
   by default to `energy_table.csv` in the working directory (one file
   per replicate directory, as QligFEP's analysis expects one directory).
   The run log says where the energies went. Trajectory and restart files
   are unchanged. qfep keeps refusing an `.en` file that has a `.fhe`
   sidecar (files written by the Q branch itself).
3. **Analysis in rustFEP.** QligFEP's `analyze_fhe.py` (at `998f7498a4`)
   reads `.fhe` files only. Its estimator (count-corrected BAR in log space,
   Fermi acceptance, ESS, overlap gap, burn-in `skip`, `stride`) is ported
   to Rust (`rustfep::foreign_bar`). It reads the table, and each run label
   plays the role of one sidecar. It runs as `rustfep bar TABLE [-T K]
   [--skip N] [--stride N] [-o PREFIX]` and as Python
   `rustfep.foreign_bar`, writing the same `PREFIX.json`/`PREFIX.csv`
   fields.
4. The table is still written when the run ends, unlike the `.fhe` file,
   which was written row by row. A failed nonlinear run therefore leaves
   no energies, in the same way as a failed run of a linear table.

## Acceptance criteria (written before evaluation)

F1. No rustFEP run (CLI, library, Python) writes a `.fhe` file, and no
    rustFEP code writes that format. Test helpers may format the table
    values Q's way to compare with Q's fixtures.
F2. For the six soft-core driver fixtures (correction, direct and validate
    modes) and every soft-core constraint case with foreign targets, in
    exact mode: formatting the table's frame index, source λ and `W_k` with Q's
    edits (`I10`, `ES24.16`) reproduces every data row of Q's `.fhe`
    fixture byte for byte. Formatting `foreign_lambda_k` the same way
    reproduces its `# target_state2_weights` line.
F3. In those runs the table's per-state columns equal Q's `.en` records
    bit for bit (one row per record), and the trajectories and restarts
    stay byte-identical to Q's.
F4. Nonlinear runs write no `.en` file. The CLI appends to the given or
    default table. Every existing oracle of linear runs passes unchanged
    (`.en`, logs, tables).
F5. `rustfep::foreign_bar` on the tables of the exact-mode soft-core
    constraint windows (l000, l050, l100 per method and LJ set) agrees
    with QligFEP's `analyze_fhe` on Q's `.fhe` fixtures of the same
    windows (`skip` 0 and the default). The ΔG per window and the total
    agree within 1e-9 kcal/mol, the other diagnostics within 1e-9
    relative, and the frame counts exactly. It refuses what `analyze_fhe`
    refuses: fewer than two windows, a target without a source window, a
    source λ changing within a run, non-zero source→source work, and no
    frames left after `skip`/`stride`.
F6. Python: `RunResult.foreign_lambdas` (M,) and `foreign_work`
    (n_frames, M) equal the table values; `to_dataframe` has the columns;
    `None` for runs without foreign targets.
F7. `scripts/check.sh` (fmt, clippy, fixtures, debug and release passes at
    `RUSTFEP_THREADS=1` and `=4`, Python suite) passes.

## Results (2026-11-24)

| Criterion | Status | Evidence |
| --- | --- | --- |
| F1 no `.fhe` | met | `write_fhe_row` and the sidecar are gone from `qdyn.rs`. The oracles assert that no `.en`/`.fhe` file exists after nonlinear runs (`foreign_table::assert_no_energy_files`), as do `softcore_threads.py` and `test_foreign.py` (CLI and `Engine.run`) |
| F2 works = Q's `.fhe` | met | `tests/support/foreign_table.rs::check`, `c6_c7_drivers_energy_table_holds_q_energy_and_fhe_files` (six drivers) and `sc4_all_cases_match_q`, SC6 and SC9 (all 49 constraint cases with foreign targets), `--include-ignored`, `RUSTFEP_THREADS=1` and `=4` |
| F3 per-state = Q's `.en`; dcd/re | met | same tests: the table's columns packed as `put_ene` records equal Q's `run.en` byte for byte, and `run.dcd` and `final.re` equal Q's |
| F4 outputs | met | `sc10_library_outputs_of_a_nonlinear_run` (no `.en` with `Outputs::energy` set; the log names the table); CLI default `energy_table.csv` (`test_foreign.py`); linear oracles unchanged (F7) |
| F5 BAR | met | `softcore_constraint_threads.py`: `rustfep bar` on rustFEP's exact-mode tables against `analyze_fhe` on Q's `.fhe` for 8 method × set series. The largest ΔG difference is 1.4e-14 kcal/mol and every diagnostic is within tolerance for skip 0 and for skip 3 stride 2. With the default skip both refuse. Fast-mode tables are identical on 1 and 4 threads, and their ΔG lies within 1.3e-12 of exact. Refusals: `foreign_bar` unit tests |
| F6 Python | met | `crates/rustfep-py/tests/test_foreign.py` (4 tests) |
| F7 suite | met | `scripts/check.sh debug release python` passed: debug at `RUSTFEP_THREADS=1` and `=4` with `--include-ignored`, release, and the Python suite (26 tests); fmt and clippy pass. The `fixtures` step reports two unexpected files, `qfep-dev/missing_file.*`, in the shared fixture directory; `main` reports the same) |

Notes:

- Run labels identify the window runs, so rerunning a window into the same
  table repeats its label, and `rustfep bar` refuses it (steps not
  increasing). Use a fresh table or a new label.
- The table carries no soft-core method metadata (the `.fhe` header's
  `# method`/`# softcore_parameters`); `analyze_fhe`'s refusal to mix
  methods has no counterpart. The run log still records the method.
- QligFEP's generated run scripts call `qligfep_fhe_analyze .`. With
  rustFEP that line becomes `rustfep bar energy_table.csv -T "$temperature"
  -o foreign_bar` (same output files). The T15 campaign runs the older
  binary (`ad5e5a8`) and is not affected.
- `scripts/reference/softcore_minimise_check.py` (builds Q) now compares
  Q's `.en`/`.fhe` with rustFEP's table (`energy_table_vs_q.py`); not rerun
  for this change (it needs a Q build; the kernels are unchanged).

## Increment 2: streaming, run labels and parts, method columns

User decisions (2026-11-24): the label is the run name used with qfep
(`eq_…`, `md_…`); a run must not silently land twice in one table, but
rerunning a window for more sampling must stay possible; the soft-core
method and its parameters go into the table and the analysis refuses to
mix them; the table is written while the run goes.

Design (agent):

- Columns `run, part, step, …`: `part` numbers the runs that share one
  label (1 for the first). After the per-state columns, foreign runs add
  `softcore_method, softcore_param_1, softcore_param_2, softcore_param_3`
  (Gapsys: α_LJ, α_Q, σ_Q; Beutler: α_LJ, α_C and an empty third), then
  `foreign_lambda_k, W_k`.
- Default label (`rustfep qdyn`): the stem of the input's energy file (the
  name qfep reads, `md_0500_0500` for `md_0500_0500.en`), else the input
  file's stem; `--run LABEL` overrides it.
- A label already in the table: refused before the run starts (the
  message names both options), unless `--continue-run` (append as the
  next part: more sampling of the same window) or `--replace-run` (drop
  the label's rows first, e.g. after a crash). Python:
  `RunResult.append_csv(path, run, if_exists="error"|"continue"|"replace")`.
- The CLI opens the table (header and label checks) before the run and
  writes and flushes each row at its energy step. A failed run keeps the
  rows written so far, as its `.en` file does.
- `rustfep bar`: a label's parts are concatenated in order (burn-in
  `skip` applies to the start of the label, not of each part); rows must
  increase in (part, step); all runs must share one method and parameter
  set (else refused, as `analyze_fhe` refuses mixed metadata); the JSON
  gains `softcore_method` and `softcore_parameters`.

Criteria (written before evaluation):

G1. F2–F3 still hold, and the method and parameter columns, formatted as Q
    formats them, reproduce the `# method` and `# softcore_parameters`
    lines of Q's `.fhe` fixtures (drivers and constraint cases, threads 1
    and 4).
G2. Streaming: the rows of a run that fails after its first energy frames
    are in the table (test: a log writer that fails mid-run), and every
    row is in the file when written (flushed). Rows of a finished run are
    byte-identical to those `energy_table::rows` makes from the collected
    frames.
G3. Labels: a second run with the same label is refused before it starts
    and leaves the file byte-identical; `continue` adds part 2;
    `replace` leaves the table without the label's old rows, with the
    others unchanged and in order; the CLI default label is the energy
    file's stem.
G4. `rustfep bar` concatenates parts (equal to the analysis of the
    concatenated works under one part) and refuses mixed methods or
    parameters; on the constraint windows it still agrees with
    `analyze_fhe` as in F5 (method and parameters equal to Q's).
G5. Energy-table criteria T1–T5 and the Python suite hold with the new
    `part` column; `scripts/check.sh` passes as in F7.

Results (2026-11-24, increment 2):

| Criterion | Status | Evidence |
| --- | --- | --- |
| G1 method columns | met | `foreign_table::check` also requires Q's `# method` and `# softcore_parameters` lines from the table's columns; all soft-core oracles `--include-ignored` pass at threads 1 and 4 |
| G2 streaming | met | `energy_table::rows_are_written_as_the_run_goes`: the streamed file equals header + `rows()` of the collected frames; a run whose log fails half-way leaves its first rows (identical to the finished run's) |
| G3 labels | met | `run_labels_are_guarded` (refused before the run, files unchanged; continue gives part 2; replace keeps the other rows in order), `default_label_is_the_energy_file_stem`; Python `test_energy_table` and `test_default_label_and_guard` (CLI) |
| G4 BAR | met | `parts_concatenate_and_methods_do_not_mix` (unit); `softcore_constraint_threads.py` as in F5, with method and parameters equal to Q's |
| G5 suite | met | `energy_table` T1–T5 with the `part` column; `scripts/check.sh debug release python` passed (debug at `RUSTFEP_THREADS=1` and `=4`, `--include-ignored`; Python 27 tests); fmt and clippy clean |

How labels and parts work (for users and agents):

- One table usually serves one replicate directory or one campaign. Each
  row belongs to a run label (default: the energy file's stem, the name
  qfep uses, e.g. `md_0500_0500`, `eq_1`) and a part.
- A second run under a label already in the table is refused before it
  starts. `--continue-run` (Python `if_exists="continue"`) adds it as the
  next part, for more sampling of the same window; `rustfep bar` joins the
  parts in order and applies its burn-in `skip` once, at the start of the
  label. `--replace-run` (`"replace"`) drops the label's rows first, e.g.
  after a crashed run (whose rows written so far stay in the table).
- `rustfep bar` refuses a table whose runs differ in soft-core method or
  parameters.

## Amendment 1: windows with different numbers of foreign targets (2026-11-24)

**Defect** (found by the S6 rerun of docs/perf-softcore.md on habrok, array
34866773): QligFEP gives the end-point windows two foreign targets
(`md_1000_0000`: 0.000, 0.001) and the inner windows three. All windows of
a replicate append to one `energy_table.csv`, and the table refuses a run
whose target count differs from its header (decision 1), so every
replicate stopped at its first end-point window with "its header differs".
No campaign had run with the table before (T15 used `ad5e5a8`, which wrote
`.fhe` files). Q's branch writes one `.fhe` per window and has no such
limit.

**Fix (decision).** The table's foreign columns are as many as the widest
run in it needs. A run with fewer targets leaves its surplus
`foreign_lambda_k` and `W_k` cells empty; a run with more targets widens
the table first: header and every existing row are rewritten with empty
cells for the new columns (atomically, beside the file and renamed, as
`--replace-run`). Linear runs (no foreign columns) and foreign-work runs
still do not mix in one table, nor do runs with other state counts.

**Criteria (written before the code).**
- E1 A table written by runs with equal target counts is byte-identical
  to before (existing energy-table and foreign-table tests pass unchanged).
- E2 Unit tests: three targets after two (widening, earlier rows keep
  their values and get empty cells), two after three (padding), the
  `--replace-run` and `--continue-run` paths on a widened table, and a
  linear run refused on a foreign-work table.
- E3 `read_table`/`rustfep bar` read a mixed table: a row's target list is
  its non-empty `foreign_lambda_k` cells; a row whose `foreign_lambda_k`
  and `W_k` are not both empty or both filled is refused; BAR on a mixed
  table equals BAR on the same runs written to separate tables.
- E4 Full suite (`scripts/check.sh fmt clippy debug release python`).
- E5 On habrok: a QligFEP soft-core replicate tree (edge 6e→1b, both
  legs) runs all 106 windows into one table and `rustfep bar` gives a ΔG
  (the S6 rerun of docs/perf-softcore.md, with this fix merged).
