# qfep `energies.csv` (Q `dev`)

User request (2026-11-21): port the `energies.csv` output that Q `dev`'s qfep
writes (commit `c1ae0c6f`, unchanged up to the pinned `dev` revision
`74f4739c2a`). The user added it to Q as a workaround because Q's binary
energy files are hard to analyse; the in-memory Python API
(`feat/python-api`) is the long-term route, but the CSV keeps rustFEP
interchangeable with Q `dev` workflows.

What Q `dev` changes in qfep (`git diff ebb00769 74f4739c2a -- src/q6/qfep.f90`):

1. Before any free-energy calculation, every energy record read in part 0 is
   written to `energies.csv` in the working directory, one row per frame and
   state: `source_file,file_index,frame,state,lambda,SUM,Ubond,Uangle,Utor,
   Uimp,Ucoul,Uvdw,Urestr` (file name in double quotes, integers `i0`, reals
   `f0.6`; the Q-atom bonded terms, Q–X electrostatics and van der Waals, and
   the restraint energy). The file is closed, then stdout gets
   `# Consolidated energy CSV written before free-energy calculations: energies.csv`.
2. The BAR self-consistency loop stops after 10,000 iterations per window
   with a warning line (Q `main` loops forever if it never converges).
3. `nnoffd = noffd` after reading the state count. rustFEP rejects
   `noffd > 0` like before (its later read of the off-diagonal count sets
   `nnoffd` in both revisions), so this has no effect here.

## Decisions

- The library keeps Q `main`'s behaviour in `qfep::run` (existing oracles
  unchanged); a separate entry point adds the CSV sink.
- `rustfep qfep` follows Q `dev` by default (writes `energies.csv` and the
  stdout line); `--no-energies-csv` gives Q `main`'s output byte for byte.
- The BAR iteration cap applies in both modes: it only changes runs that
  would otherwise never terminate.

## Acceptance criteria (written before evaluation)

C1. For every qfep fixture case (the sampled windows under
    `reference/system/windows/` and the cases of
    `scripts/reference/qfep_cases.py`), Q `dev` qfep built from
    `git archive 74f4739c2a` with the fixture flags gives an `energies.csv`
    and a stdout that rustFEP's CSV mode reproduces byte for byte.
C2. The `f0.6` writer matches gfortran on a value list covering zero, ±0,
    |x| < 1, rounding ties, large magnitudes and the energy files' range
    (oracle: a gfortran program built with the fixture flags).
C3. Q `main` mode is unchanged: the existing qfep and qdyn→qfep oracles pass
    unchanged, and `rustfep qfep --no-energies-csv` reproduces the Q `main`
    `*.qfep.out` fixtures.
C4. The CSV is complete when an error occurs after part 0 (Q writes and
    closes it before the estimators); tested with an input that fails after
    reading the energy files.
C5. Full test suite green at `RUSTFEP_THREADS=1` and `=4`; `cargo fmt
    --check` and `cargo clippy` clean.

The BAR cap has no Q oracle (no fixture fails to converge); it is ported by
inspection and covered only by a unit test of the loop bound if one can be
constructed cheaply.

## Results (2026-11-21, evaluated once, all met)

Fixtures: `python3 scripts/reference/qfep_csv_cases.py $Q` (Q `dev`
`74f4739c2acb`, built from `git archive` with the fixture flags) writes
`reference/system/qfep-dev/`; hashes are in `reference/fixtures.sha256`.
Test: `cargo test --release --test qfep_dev_oracle`.

- C1 met: all 11 qfep cases (8 sampled windows, 3 extra cases) give Q
  dev's `energies.csv` and report byte for byte, through the library and
  through `rustfep qfep` (checked by hand in a scratch directory). In every
  case Q dev's report is Q main's plus the one `# Consolidated …` line.
- C2 met: `fortran::f0_edit` matches gfortran on 40 values. gfortran's
  `F0.6` drops the leading zero (`.500000`), keeps the sign of values that
  round to zero (`-.000000`) and rounds exact binary ties half to even
  (`0.0078125` → `.007812`), which is what Rust's exact formatting does.
- C3 met: the existing qfep and qdyn→qfep oracles pass unchanged, and
  `rustfep qfep --no-energies-csv` reproduces every Q main `*.qfep.out`
  from the first prompt on and writes no CSV.
- C4 met: with more points to skip than a file holds, Q dev stops inside
  part 0; rustFEP returns the same partial report and the same 800-row CSV,
  and the CLI writes the CSV before reporting the failure. A missing energy
  file is not a comparable case: Q then reads the next input line as a
  replacement name, rustFEP stops (an earlier, documented deviation).
- C5 met: the full suite passes at `RUSTFEP_THREADS=1` and `=4`;
  `cargo fmt --check` and `cargo clippy --release --all-targets` are clean.

Not covered by a Q oracle: the BAR iteration cap (no fixture fails to
converge; before this change rustFEP returned an error after 100,000
iterations) and non-finite energies in the CSV.

## Proposed goal.md row

| qfep `energies.csv` (Q dev `c1ae0c6f`) | done | `qfep_dev_oracle`, `qfep_csv_cases.py` |
