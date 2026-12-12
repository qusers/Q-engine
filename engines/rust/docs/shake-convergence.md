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

## Findings

### Two independent failures

The first O–H bond in the three-site trial starts at exactly the
target. On `1cd6e22` its relative squared-distance error after the
solve was 0.0030793. Strict per-molecule checks fix this example.

They **don't** fix every coupled system. In the split-chain test
the final group joins two previously solved groups. With only the
strict flag changed, an outer bond ended with relative squared-distance
error 0.10249. In the all-bond thrombin case, the two startup checks
still exceeded the bound. Here the second check reconstructs the
backward positions as `x − dt × v`; removing centre-of-mass velocity
only translates them.

| Implementation | Startup positions | Backward positions | Worst single step from Q trials |
|---|---:|---:|---:|
| Ready bits (`1cd6e22`) | 0.01602272 | 0.01149602 | 0.01660794 |
| Strict per molecule only | 0.00094520 | 0.00020845 | 0.00009999891 |
| Strict, coupled groups together | 0.00009999763 | 0.00009999061 | 0.00009999891 |

These rows use the same raw coordinates, velocities and gradients
from T5.2 for each individual step. Startup starts from the topology
instead. The middle row is a Rust control, not a measurement of Q
dev. The last column of the first row is also directly measurable
in unmodified Q main's SHAKE output: at step 1, atoms 4331–4332
had relative squared-distance error 0.0166079364. A separate check
using only the frozen topology, FEP file (no bond overrides) and
`solvated/thrombin_shake_kernel.f64` found 549 of 7,961 distances
out of tolerance at that step. This is not an inference from Rust
parity.

### Repair and validation

At setup, `Shake::with_owners` joins groups linked by shared atoms
before either backend sees them. The constraints within each connected
set retain their original order. Independent waters are still separate.
The existing CPU and Metal strict implementations recheck every bond
after a correction sweep. No change to a shader, input option, target,
mass, constraint count or force term is needed. The solver rejects
a singular projection. The synthetic centre-of-mass and threaded
identity checks passed.

For the Na⁺ sphere, the legacy keys alone and the same keys with
`constraint_rules dev` both gave byte-identical `run.en`, `run.dcd`
and `final.re` to the strict reference at both endpoints and the
midpoint. The three strict cases and the sphere fixtures matched
their frozen checksums. Historical tests use
`tests/support/q_main_shake.rs` to reconstruct Q main's original
partition and ready bits for its **unpatched** constraint oracles.
This isn't a production option. Those tests matched Q's initial
iteration counts, subsequent kernel steps and sphere driver files.
T5.3 positions and velocities agreed exactly. Only the recomputed
Python temperatures differed, by at most 3.76e-15 relative; the
separate test of Q's directly dumped temperatures matched bit for
bit. Serial and four-thread checks gave the same maxima in the
table above for the repaired solver. Format and Metal-feature
Clippy passed.

On the linear thrombin restart with solvent SHAKE, all 500 steps
met the absolute bound for every constraint on both backends. The
maximum was 9.99999193e-5 on CPU fast and 9.99999472e-5 on Metal.
These values are close to the tolerance, not zero. All 500 batches
ran on the GPU with no rollback. In the C1 isolated and integrated
single-step tests, including all solute bonds, the largest CPU–Metal
position difference was below 4.6e-13 Å. C1 batch invariance,
rollback, NVE and coverage passed. The old CPU-relative trajectory
diagnostic is still marked as failed and ignored; see
[the original record](metal-12x.md). The new test checks the
physical bound independently on each trajectory.

The CPU bonded and Q-pair oracles, fast small cases at one and
four threads and Metal C2/C3 passed. In both directions of the
2,000-step Gapsys and linear switches, every work increment matched
the f64 CPU calculation at GPU coordinates bit for bit. No batch
rolled back. **This doesn't establish restart continuity.** The
1,000 + 1,000 split changed linear work by 0.5318 kcal/mol on CPU
fast and 0.5735 on Metal. These differ from the
[pre-#51 values](metal-main-integration.md), as expected for
different SHAKE trajectories. The Gapsys differences were unchanged
at 3.933 and 3.038 kcal/mol respectively.

### Provenance and limits

A separate `qdyn_reference.py … thrombin` regeneration from archived
`ebb00769` reproduced every local non-relaxed solvated file. Every
binary64 dump and all topology and FEP inputs matched the frozen
manifest. Eight pre-existing JSON hashes differ: the six dynamics
records, `thrombin_shake_kernel.json` and `thrombin_lrf_switch.json`.
All eight frozen hashes were reproduced in memory by changing
**only Python diagnostics**: 32 shell-radius margins
(`frames[].rc_margin`), three `reference_checks.watpol` errors
and one `lrf_reference_errors.energy` at step 10. For the margins,
the unfused squared norm reproduces the local values and
`fma(z, z, fma(y, y, x*x))` reproduces the frozen values. The
historical NumPy backend isn't recorded. This isn't evidence for
changing the solver's arithmetic. No Q energies, iterations,
coordinates or other fields had to change. Keep the original hashes;
a raw whole-manifest comparison on this machine still won't pass.

The release CLI's linear-SHAKE trajectories are expected to differ
from Q main's. In particular, `fast_mode_check.py` and
`thrombin_dg.py` include historical identity criteria using Q main.
Don't use the old comparisons to certify the new build or use
the ready-bit solver to regenerate campaign data. A current
end-to-end comparison needs a strict reference and a fresh output
directory. This change doesn't alter the nonlinear input check:
use dev keys for nonlinear soft-core with constraints.
