# Nonlinear soft-core with minimisation

Open item of docs/softcore-constraints.md ("neither tested nor refused").
The QligFEP protocol minimises in its first stage, so a Gapsys or Beutler
campaign needs it (user, 2026-11-23: test it).

## Reference

Q `feature/softcore-charge-changing` `998f7498` (`SOFTCORE_REVISION`) plus
the two local patches, as local branch `softcore-firefix` (`2128a7fd`,
worktree `/Users/davidararipe/projects/Q-softcore-firefix`; **not pushed**,
user): the FIRE constraint projection (`3932ff16`, cherry-picked cleanly)
and the water-polarisation repairs (`4568cb49`, cherry-picked cleanly). The
branch itself already keeps the minimiser out of the polarisation
statistics (`7d2342bc`, by skipping the updates during minimisation;
rustFEP clears the sums afterwards, docs/watpol-minimize.md).

## Criterion (written before the first run)

`python3 scripts/reference/softcore_minimise_check.py
/Users/davidararipe/projects/Q-softcore-firefix 2128a7fd`: the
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

## Results

None yet.
