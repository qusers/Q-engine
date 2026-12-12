# Require simultaneous SHAKE convergence (#51)

Q main `ebb00769` sets a ready bit when it visits a bond within
tolerance, corrects the bond anyway, then skips that bond for
the rest of the solve (`src/q6/md.f90:16208–16256`). The bit
doesn't expire when another bond moves the same atom. Rust's
`ShakeOwners::main` selects this rule, including for implicit
solvent SHAKE. The strict solver from Q dev `8fd45975` (merged in
`baf32470`) rechecks a whole group after corrections. Rust already
has this solver on CPU and Metal. Use it with **both** input
dialects. Keep the current ownership, degree counts, target lengths,
thermostat and minimisation defaults. Don't change the LINCS +
SETTLE protocol or quietly map all old inputs to dev rules.

## Acceptance before evaluation

Control: `1cd6e22`. Test with the pinned toolchain and a private
fixture directory. Keep old records, digests and campaign inputs
intact.

- Check a coupled three-site trial with the first bond initially
  satisfied. Demonstrate a residual outside tolerance on the old
  engine. On the repair require every final squared distance to
  satisfy `|d² − target²| < 1e-4 × target²` in binary64, not just
  the last corrected pair. Check finite positions, conservation
  of the mass-weighted centre (absolute error below 1e-12 Å) and
  rejection of a singular reference projection. Check serial
  versus threaded identity, including iteration counts.
- For frozen, independently generated Q main SHAKE kernel steps,
  check residuals in Q's own returned coordinates. Check that the
  strict solver meets the bound starting from the same trials.
  Include both startup SHAKE calls and a dynamics update with the
  legacy input keys. Check default solver selection for implicit
  solvent, explicit main, legacy switches and dev algorithms.
- Against the Q dev strict-SHAKE reference (`74f4739c`, unrelated
  bonded rounding reverted as in [C1–C8](lincs-settle.md)), run
  the FEP override/addition at both endpoints and the midpoint
  with the **original legacy keys**. Require byte-identical energy,
  trajectory and final restart files as for explicit dev rules.
  Verify the generated files used against `reference/fixtures.sha256`.
  Preserve comparisons to uncorrected Q main through explicit
  oracle-only selection, never an input default. Check T5.2, the
  available T5.3 startup/trajectory and affected sphere comparisons
  at their original bounds. No compatibility selection in any
  workflow or speed comparison.
- Metal: on the linear thrombin restart with legacy keys run
  CPU fast and resident Metal from the same start for 500 steps.
  Require the absolute squared-distance rule above on **every**
  constraint after **every** step on each backend, zero rollbacks
  and evidence of all 500 GPU steps. Keep the failed historical
  diagnostic about CPU-relative maxima separate. Require the C1
  single-step bounds (including 1e-9 Å vs CPU), 500-step checks,
  interval invariance, rollback, NVE and coverage to pass. Retain
  C2/C3 and the CPU bonded, Q-pair and small fast-mode checks
  on the integrated engine. Check format and Metal-feature Clippy.
- Scope: convergence of SHAKE groups, not a new mixed-solver
  algorithm. Audit groups that share atoms: a later group can
  invalidate a previously converged one. If present, require a
  separate coupled-group regression and fix rather than weakening
  any bound. No claim about long-time drift, free energies, speed,
  restart continuity or the outcome of prior campaign gates.

### Cross-group check before changing the solver

The frozen all-bond thrombin kernel contains atoms assigned to
multiple SHAKE groups. Also test a synthetic chain split across
groups: one initially satisfied pair, then another that moves
their common atom. Show whether per-molecule strict convergence
alone passes the existing bounds. Require any shared groups
to converge as a unit on CPU and Metal, including a transitive
overlap. Keep constraint targets, membership, bond removals and
degrees of freedom unchanged. Independent groups must keep their
order and solve independently. Preserve the original group
partition only for explicit unpatched-Q comparisons. Exercise the
CPU parallel and serial paths and the Metal solute case. Fail
rather than accept non-convergence.
