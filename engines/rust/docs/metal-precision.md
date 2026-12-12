# Metal: closing the precision gap to the f64 CPU code

Requested by the user on 2026-12-12 after the comparison with QGPU's
SPFP mode ([metal-precision-vs-qgpu.md](metal-precision-vs-qgpu.md)).
Branch `perf/metal-precision` (worktree `.worktrees/metal-precision`),
from `perf/metal-12x` at `f4ff220`. Policy P1-P7 and Tier A / Tier B of
[metal-12x.md](metal-12x.md) apply. Written before any code.

Accuracy has priority over speed here (user, 2026-12-11). This is a
follow-up to the signed-off binary `rustfep_s4_e31fbb9`: it changes the
bits of every Metal run, so a kept result needs Tier B again before it
replaces that binary.

## Baseline (measured, head of `perf/metal-12x`)

Strict dense oracle (`metal_dense_oracle`: forces against the f64 CPU
code at the GPU's own coordinates, every step of two 33-step
stretches): worst relative RMS 2.26e-6 (G), 1.89e-6 (B), 2.17e-6 (L);
worst single component 5.8e-4, 5.3e-4, 3.8e-4 kcal/mol/Å. Speed: G
`m10` 0.256 ms/step, B 0.270, L 0.281.

## Stages, one variable each

- **P0, measurement only.** A diagnostic that splits the oracle's force
  error by term class on G, B and L: solute-solute, solute-water and
  water-water pairs; Q pairs; bonds; angles; torsions; impropers; LRF;
  restraints and water boundary. Per class: relative RMS against the
  f64 value of that class and the worst component. No kernel changes:
  every output byte-identical to `rustfep_s5_dfe5228`.
- **P1, bonds and angles in double-single** (displacements, lengths,
  the angle and the force, as the integrator already does), for solute
  and Q-atom bonds and angles and their Urey-Bradley and Morse forms.
- **P2, a finer fixed-point scale for the pair sums.** The 2^20 scale
  of the 32-bit tile sums replaced by a design in which the rounding of
  one pair contribution is at most 2^-28 kcal/mol/Å (the scale the
  64-bit accumulator already has), with an overflow guard that still
  routes an overflowing tile to the exact path.
- **P3, reciprocal square root.** `rsqrt` in the pair, Q-pair and LRF
  kernels replaced by a form whose error is bounded by the language
  (`1 / sqrt`, or `rsqrt` plus one Newton step).

Not in scope: minimisation on the CPU's forces (the user is undecided;
another session showed that the FIRE stall of issue #55 follows the
seed through `last_tfree` on both engines, so CPU forces alone do not
remove it).

## Criteria

- **PR-1, Tier A on every stage.** The whole `metal_gate` suite passes
  with no existing test or bound edited; fmt and `clippy -D warnings`
  with and without `--features metal`; CPU fast and exact outputs
  byte-identical to `rustfep_s4_e31fbb9` on G, B, L and the NEQ systems
  (`binary_identity.py`, 1,100 steps); `metal_check.py` and
  `metal_restart.py intervals` met; `unsafe` only in `metal.rs`.
- **PR-2, keep rule per stage (evaluator's run of the P0 diagnostic).**
  A stage is kept if the relative RMS error of the class it targets
  falls to at most half of its P0 value on each of G, B and L (P3: to
  at most three quarters, since the expected gain is small), and no
  other class and neither total figure of the dense oracle gets worse
  by more than 5 %. A stage that does not reach this is not kept, and
  its measurement is recorded.
- **PR-3, the dense oracle's totals** are reported after each kept
  stage. Goal, not a keep rule: worst relative RMS at most 5e-7 and
  worst single component at most 1e-4 kcal/mol/Å on G, B and L.
- **PR-4, speed (evaluator's timing, idle machine, 7 rounds, control
  binary).** Reported per kept stage. If G `m10` of the final binary is
  above 0.270 ms/step (the campaign's goal), the result goes to the
  user with the accuracy gained and the time lost for each stage; no
  stage is dropped for speed without that decision.
- **PR-5, before the binary replaces the one of record:** Tier B on G,
  B and L, and whatever the user asks of the thrombin campaign.

What this cannot deliver: a Metal replicate that follows the CPU
replicate of the same seed. Trajectories separate within picoseconds
from any rounding difference.

## Amendment after P0 (2026-12-12, before any kernel change)

P0 (the sub-agent's run; the evaluator's rerun is in progress and its
figures are the ones the keep rules use) shows something the plan did
not anticipate: on G the **Gapsys Q-pair kernels** have a relative RMS
error of 3.7e-5, against 2.8e-7 (Beutler) and 5.5e-7 (linear), and
carry G's worst single component (5.7e-4 kcal/mol/Å, on Q atoms). By
the sub-agent's reading of the source, `q_gapsys.metal` forms
displacements from the high parts of the positions only and sums at
2^17 / 2^18, where the Beutler and linear kernels use hi + lo
displacements and 2^35. These are the forces on the perturbed atoms.
The total-force bound of the gates (1e-5) was met because the class is
small next to the whole force.

New stage, run first:
- **PQ, Gapsys Q-pair kernels at the precision of the Beutler and
  linear ones** (hi + lo displacements, the same accumulation scale),
  equilibrium one-pass kernels and the NEQ two-pass ones. Keep rule:
  PR-1, and the class `Q pairs (all)` on G at most 1e-6 relative RMS
  (the level B and L already have, with margin) with its worst
  component at most 5e-5 kcal/mol/Å; no other class or total more than
  5 % worse.

Order: PQ, P1 (ordinary and water bonded terms first, Q-atom bonded
terms as small local edits: another branch has repaired those kernels),
P2, P3. Also noted from P0, no stage planned: torsions (3e-6),
water polarisation (8e-6 to 9e-6 relative on a small force), and the
GPU list builder deciding a pair at the cut-off in f32 (consistent
within a GPU run; differs from the CPU's list for a pair within
rounding of 10 Å).
