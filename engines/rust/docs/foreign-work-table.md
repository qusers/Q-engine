# Foreign work in the energy table (no `.fhe` files)

User request (2026-11-24): remove the `<energy file>.fhe` sidecar, kept from
the first port of Q branch `feature/softcore-charge-changing` (`998f7498a4`,
[softcore-nonlinear.md](softcore-nonlinear.md)), and send its contents to
the single appendable energy table ([energy-table.md](energy-table.md)).
Q's habit of writing many files per window is a weakness rustFEP does not
need to copy. Kernels and numerical results must not change.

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

## Results

Not evaluated yet.
