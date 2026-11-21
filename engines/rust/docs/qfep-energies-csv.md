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

## Results

(Filled in after evaluation.)
