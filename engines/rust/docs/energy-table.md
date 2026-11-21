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
([qfep-energies-csv.md](qfep-energies-csv.md)).

## Design (coordinator decision)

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

## Results

(Filled in after evaluation.)
