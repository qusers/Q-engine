# Nonlinear soft-core with minimisation

> **2026-11-24:** rustFEP no longer writes `.en` or `.fhe` files for nonlinear
> soft-core runs; the energy table holds both ([specifications/foreign-work-table.md](../../../specifications/foreign-work-table.md)).
> The byte comparisons with Q's `run.en`/`run.en.fhe` below are now made on
> the table (`tests/support/foreign_table.rs`), and the foreign-work BAR is
> `rustfep bar`. Results below are as recorded at the time.

Open item of [specifications/softcore-constraints.md](../../../specifications/softcore-constraints.md) ("neither tested nor refused").
The QligFEP protocol minimises in its first stage, so a Gapsys or Beutler
campaign needs it (user, 2026-11-23: test it).

## Reference

Q `feature/softcore-charge-changing` `998f7498` (`SOFTCORE_REVISION`) plus
the two local patches, as local branch `softcore-firefix` (`2128a7fd`,
worktree `<path-to-Q-softcore-firefix>`; **not pushed**,
user): the FIRE constraint projection (`3932ff16`, cherry-picked cleanly)
and the water-polarisation repairs (`4568cb49`, cherry-picked cleanly). The
branch itself already keeps the minimiser out of the polarisation
statistics (`7d2342bc`, by skipping the updates during minimisation;
rustFEP clears the sums afterwards, docs/watpol-minimize.md).

## Criterion (written before the first run)

`python3 scripts/reference/softcore_minimise_check.py
$Q_REPO 2128a7fd`: the
charge-changing Na⁺/benzene/water fixture at λ 0.5 with foreign lambdas,
`minimize on` (at most 200 minimiser steps) and 120 MD steps of 1 fs, for
Gapsys and Beutler × {LINCS + SETTLE, strict SHAKE} × {FIRE, steepest
descent} × {the fixture's non-adaptive polarisation with zero offsets,
adaptive polarisation}: 16 cases, serial Q against rustFEP exact mode on
one thread.

- **N1** In every case both programs complete and the energy file, its
  `.fhe` sidecar, the restart and the trajectory are byte-identical; or
  both refuse the input. A case that one program runs and the other
  refuses, or any differing byte, fails and is investigated.
- **N2** The outcome becomes a test in the default suite (fixtures from
  this reference) once N1 holds; until then nothing is claimed in goal.md.

Not covered here: fast mode, threads, the geometric rule, restarts.

**Amendment (2026-11-23, after the first run, before the added cases
ran).** First run: all 8 FIRE cases byte-identical. All 8 steepest-descent
cases were refused by rustFEP by design ("steepest descent does not hold
constraints on moving solute atoms", docs/minimise-constraints.md decision
3), because both sets constrain solute atoms that steepest descent moves;
Q ran the LINCS + SETTLE ones with those constraints unheld and stopped
with "shake failure" in the strict-SHAKE ones. So those cases say nothing
about soft-core. Added: the `settle` set (solvent constraints only), which
steepest descent is allowed with, for both methods, minimisers and
polarisation settings (8 more cases). N1 is judged on the 8 FIRE cases of
the first two sets and the 8 `settle` cases; the 8 refused cases are
reported as the documented deviation.

## Results (2026-11-23)

- **N1 met.** FIRE: 12 of 12 cases (Gapsys and Beutler × LINCS + SETTLE,
  strict SHAKE, SETTLE only × both polarisation settings) complete in both
  programs with energy file, `.fhe` sidecar, restart and trajectory
  byte-identical. Steepest descent with the `settle` set: 4 of 4
  byte-identical. The 8 steepest-descent cases with solute constraints are
  refused by rustFEP as designed (Q runs four of them with the constraints
  unheld and stops with "shake failure" in the other four).
- **N2 not done:** this is a script run against a local Q build, not yet a
  test in the default suite with committed fixtures.
- Not covered, as stated: fast mode, threads, the geometric rule, restarts.
