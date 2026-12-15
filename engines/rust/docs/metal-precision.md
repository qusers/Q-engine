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

## Stage PQ evaluated; stage PL added (2026-12-13, before any LRF change)

**PQ, evaluator's run** (`build/pq_p0_eval.log`, `build/pq_gate.log`;
patch `build/pq_candidate.patch`): `Q pairs (all)` on G 3.704e-5 →
2.807e-7 relative RMS, worst component 5.720e-4 → 1.006e-5 kcal/mol/Å
(rule: 1e-6 and 5e-5); G total 2.263e-6 → 1.908e-6 and 5.752e-4 →
4.663e-4; other classes on G at most +1.6 %; B and L unchanged in every
digit. CPU fast byte-identical to `rustfep_s4_e31fbb9` on five systems;
Metal B, L and `linear_neq` byte-identical to `rustfep_s5_dfe5228`.
**Not kept yet: PR-1 fails.** `metal_gate` 53 passed, 2 failed
(`metal_inc8_500_step_tier_a_oracle_and_nve`,
`metal_inc9_fast_kernels_and_fused_step_parity`), both on the LRF energy
at step 499: 1.086e-4 against the bound `1e-5 · (1 + |E|)` = 4.87e-5.

**The failure is a defect that was already there** (measured: the I8
test with 30 checkpoints instead of 8, LRF energy of the batch against
the CPU's, on the unmodified branch `73cf3ce` and on the PQ tree;
`build/lrfdiag_base_73cf3ce.log`, `build/lrfdiag_pq.log`). The
difference is 3e-6 to 1.8e-4 kcal/mol in both trees, whatever the size
of the energy, which swings between −98 and +32 as large terms cancel.
On the **unmodified** branch it exceeds the same bound at steps 124,
175 and 199 and reaches it at 125; the gate's eight checkpoints happened
to fall where the energy is large. On the PQ tree it exceeds it at 74,
175, 425, 449, 475 and 499, and 499 is one of the eight. So the existing
gate did not cover what its bound says. This energy is a non-Q term: it
is printed and enters `Upot`, not the Q energies or foreign works, which
are bit-identical to the CPU's.

New stage, before P1:
- **PL, the long-range-field build on the GPU** (`build_lrf_fields_fast`
  in `lrf_fast.metal`, and whatever feeds it): accumulate the field
  coefficients so that cancellation does not cost digits (compensated
  or fixed-point or double-single sums; design is the sub-agent's).
  Nothing else changes.
- **Keep rule.** (i) PR-1: the whole gate passes, no existing test or
  bound edited. (ii) A new permanent gate test: the 30-checkpoint
  comparison above on G, and the same on B and L, with
  `|E_gpu − E_cpu| ≤ 0.5 · 1e-5 · (1 + |E_cpu|)` at every checkpoint,
  that is the existing rule with a factor 2 of margin. It must fail on
  the tree without the PL change. (iii) P0 row `LRF (GPU-built)` on G
  and L at most half its present relative RMS (1.39e-6, 1.39e-6); B's
  row is dominated by a pair at the cut-off classified in f32 by the
  list builder and is reported only. (iv) No other class or total more
  than 5 % worse.
- PQ and PL are then judged together: PQ is kept if PR-1 holds on the
  combined tree.

### PL: scope note (2026-12-13, written before PL is evaluated)

My rule (ii) asks for all 30 checkpoints on B, while (iii) says B's
cut-off pair is "reported only". The two do not fit: by the sub-agent's
attribution (not yet checked by me), B cannot meet (ii) through the
field build alone. It reports three separate contributions and has
changed three places:
- **PL-a**, the field build (`lrf_fast.metal`), as specified;
- **PL-b**, the list builder's cut-off decision inside its guard band
  (`rebuild.metal`), now in double-single, so that a pair within
  rounding of the cut-off is classified as the CPU does. This changes
  which list such a pair is in, hence the bits of Metal runs on every
  system, not only an energy;
- **PL-c**, the LRF *energy* evaluation on observed steps
  (`full.metal`, energy path only; forces and unobserved steps
  untouched, as reported).
PL-b and PL-c are outside "the field build and what feeds it" as I
wrote it. They are accepted into the stage on these terms, with no
bound changed: each is reported with its own before/after measurement
(the 30-checkpoint counts per system and the P0 rows with a, then a+b,
then a+b+c); PL-b additionally needs the GPU-against-CPU list
comparison (`boundary_flips`) at every epoch of the 500-step tests to
be zero on G, B and L, and the determinism checks; PL-c must leave
`final.re` and the trajectory of a run byte-identical to the a+b
binary (energies only). The user is told that the stage is wider than
"narrow".

## PQ + PL evaluated: accuracy rules met, PR-1 not met (2026-12-13)

Evaluator's run on the combined tree (`build/pl_p0_eval.log`,
`build/pl_gate.log`, patch `build/pl_candidate.patch`; my build
reproduces `build/rustfep_pl_candidate` byte for byte).

- PL rule (ii): the new 30-checkpoint test passes 90 of 90 (worst
  ratio to its bound 0.064 G, 0.161 B, 0.031 L); GPU and CPU lists
  agree at all 60 rebuilds. (iii): `LRF (GPU-built)` 1.39e-6 → 9.5e-8
  (G), 1.39e-6 → 9.3e-8 (L), 7.7e-4 → 9.2e-8 (B). (iv): totals G
  1.896e-6 / 3.87e-4, B 1.911e-6 / 5.23e-4, L 2.166e-6 / 4.21e-4; B's
  total relative RMS is +1.1 % and L's worst component +12 % against
  P0 (3.76e-4 → 4.21e-4, a water–water pair on another atom and step:
  the trajectory differs after the list change). **(iv) is therefore
  not met on L's worst component as written** (5 %).
- PL-c leaves `final.re` and the trajectory byte-identical to the a+b
  binary on G, B, L (my run). CPU fast byte-identical to
  `rustfep_s4_e31fbb9` on five systems. The two tests that failed
  after PQ pass.
- **PR-1 not met:** `metal_c2_nve_500step` fails on `beutler_qb`: GPU
  `|dUtot(100..500)|` 270.59 against 1.2 × CPU's 218.14 (ratio 1.240).
  Measured on the unmodified branch `73cf3ce`
  (`build/c2nve_base_73cf3ce.log`): the same test passes at 1.186 on
  `beutler_qb` and 1.164 on `gapsys_qb`. It is one 500-step trajectory
  per engine with jumps of about 160 kcal/mol at list rebuilds; on G the
  four equivalent Metal paths of the gate read 258, 279, 291 and 291
  against the CPU's 258. The test was within 1.4 % of failing before
  this work and any change of trajectory can move it across.

Neither rule is changed and nothing is kept on this evidence. Run
before the user decides, reported beside PR-1 and not in its place:
the existing Tier B drift gate (`metal_p6_drift.py`: 8 fast and 3 Metal
seeds, 5,000 steps, rule unchanged) on `beutler_qb`, `gapsys_qb` and
`beutler` with the PL candidate binary for both engines. It tests the
same property with seeds instead of one trajectory.

### Seed-based drift on the PQ + PL candidate (2026-12-13)

`metal_p6_drift.py`, rule unchanged, `build/rustfep_pl_candidate` for
both engines (fast-mode slopes equal the recorded ones; CPU outputs are
byte-identical). Copies of the result files: `build/pl_drift_*.json`
(the tracked result files of the binary of record are left as they
were).

| System | Fast range, 8 seeds (kcal/mol/ps) | Allowed | Metal, 3 seeds | Result |
|---|---|---|---|---|
| `beutler_qb` | 419.0–491.3 | 346.7–563.6 | 437.4, 465.7, 439.6 | met |
| `gapsys_qb` | 422.1–484.4 | 359.8–546.7 | 480.1, 485.9, 485.2 | met |
| `beutler` | 413.9–490.9 | 336.9–567.9 | 458.2, 433.0, 455.3 | met |

Every Metal run: 5,000 of 5,000 steps GPU-resident, no rollback. On
`beutler_qb`, the system of the failing 500-step test, all three Metal
slopes lie inside the fast-mode range itself. This is reported beside
PR-1, which stays not met; whether the stages are kept is the user's
decision.

## Seed-based replacement of the 500-step NVE test (user decision 2026-12-13; written before any code or run)

The user approved replacing `metal_c2_nve_500step` (one trajectory per
engine, bound 1.2 × CPU; 1.186 on the unmodified branch, 1.240 on the
candidate) with a seed-based test. Correction to my earlier text: the
sub-agent's ablation has the old test failing identically with PL-a
alone, so the field build, not the list cut-off change (PL-b), moved
that trajectory; PL-b stays.

- **New gate test `metal_c2_nve_500step_seeds`.** Systems as the old
  test (`gapsys_qb`, `beutler_qb`, `linear_qb`, `linear_3s`). Quantity
  as the old test: `|dUtot(100..500)|` of a 500-step run without
  thermostat. Starts perturbed with the gate's `perturb(x, seed, 1e-6)`:
  CPU fast seeds 1–8, Metal seeds 0–2 (seed 0 unperturbed), as
  `metal_drift` does. Rule, that of `metal_drift` and the Tier B drift
  gate: with `[lo, hi]` the range of the 8 CPU values and `w = hi − lo`,
  every Metal value lies in `[lo − w, hi + w]`. Every Metal run must be
  fully GPU-resident with no rollback, as the old test requires.
- **The old test** keeps its body and bound and becomes
  `#[ignore = "diagnostic: single trajectory, superseded by
  metal_c2_nve_500step_seeds (docs/metal-precision.md)"]`. This is the
  one edit of an existing test in this branch, by the user's decision.
- **Checks of the new test itself:** it must pass on the unmodified
  branch (`73cf3ce`, scratch worktree) as well as on the candidate, and
  the printed values are recorded for both. Its power is stated with
  the result: it is laxer than a 20 % bound whenever the CPU range is
  wide; the Tier B drift gate remains the stronger check.
- PQ and PL are kept if the whole gate then passes on the candidate.
  PL rule (iv) stays recorded as not met on L's worst component
  (+12 %); that is reported to the user with the timing, not waived
  here.

## Timing plan for the report to the user (written 2026-12-13, before any timing)

Run once PQ, PL and P1 are settled. Idle machine, AC, both other
sessions and the sub-agent stopped, `metal_bench.py`, 7 interleaved
rounds, 500 → 5,500 steps, `--pause 20`, one discarded warm-up round.
The session counts only under the validity rule of `metal-12x.md`
(control `gapsys:m10` on `rustfep_inc9_33cc9e3` at most 0.568 ms/step).
Configurations, all `m10`, each binary built with
`cargo build --release -p rustfep-cli --features rustfep/metal`:
- control `gapsys@inc9`; baseline `rustfep_s4_e31fbb9` on G, B, L;
- every kept stage's binary on G, B, L (PQ changes G only, so B and L
  are timed for PL and P1 only);
- `gapsys_neq` on the baseline and the final binary.
At most 8 configurations per session; more sessions if needed, each
with the control and the G baseline. Reported: median and range per
configuration, the difference of each stage from the one before it,
and beside it the P0 table of that stage. No keep rule on speed: the
user decides (PR-4).

## PQ and PL kept (2026-12-13)

Evaluator's run on the combined tree (`build/pqpl_gate.log`, patch
`build/pqpl_final.patch`; the rebuild reproduces
`build/rustfep_pl_candidate`, sha256 `127d7c97…`): fmt clean; clippy
clean with and without `--features metal`; **`metal_gate` 56 passed, 0
failed, 8 ignored**. `unsafe` added in `metal.rs` only, each use with a
`SAFETY` comment.

Seed-based 500-step NVE test, `|dUtot(100..500)|` in kcal/mol (CPU fast
seeds 1–8 are the same on both trees, CPU outputs being byte-identical):

| System | CPU range | Allowed | Metal, unmodified `73cf3ce` | Metal, PQ + PL |
|---|---|---|---|---|
| `gapsys_qb` | 253.4–317.3 | 189.6–381.2 | 335.5, 308.5, 296.2 | 308.3, 294.3, 286.5 |
| `beutler_qb` | 228.2–276.2 | 180.3–324.1 | 258.7, 260.6, 242.2 | 270.6, 250.7, 220.3 |
| `linear_qb` | 174.9–192.5 | 157.3–210.1 | 187.2, 187.8, 193.1 | 185.5, 178.0, 178.8 |
| `linear_3s` | 185.7–208.6 | 162.8–231.5 | 198.0, 195.8, 205.3 | 198.9, 196.5, 202.4 |

The test passes on both trees, as required. Its power: the allowed
interval is ±23 % to ±38 % around the middle of the CPU range on the
nonlinear systems, laxer than the old 20 % bound; the CPU alone spans
±10 % across seeds, which is why one trajectory against one CPU sample
was not a usable gate. The Tier B drift gate stays the stronger check.

**Kept: PQ and PL (a, b, c).** Recorded with them:
- PL rule (iv) not met on L's worst single component (3.76e-4 →
  4.21e-4 kcal/mol/Å, +12 %; relative RMS unchanged). Reported to the
  user with the timing.
- The old `metal_c2_nve_500step` is an ignored diagnostic (user
  decision); body and bound unchanged. It reads 1.240 on `beutler_qb`.
- Untested limit: the list cut-off squared is an f32 constant, exact
  for the 10 Å and 99 Å used here, not for a cut-off such as 10.2 Å.
- The P0 diagnostic hooks are public library functions, not
  test-gated, like the earlier check hooks of this branch.
- Speed is not measured yet (sub-agent's screens only: Q-pair phase
  0.039 → 0.054 ms per call, list + field rebuild 0.53 → 1.59 ms).
- Tier B has not been rerun on this binary; that is part 3 of the goal.

### Rebase outlook (checked 2026-12-13, `git merge-tree`, nothing merged)

`main` is at `dbbc5dc` (#56, the Metal branch integrated); the fix
stack #57–#61 is open (`stack/02-centre` … `stack/06-lincs-restart`).
A trial merge of this branch at `37b6277`:
- onto `main`: one conflict, `docs/startup-handoff.md`;
- onto the top of the stack: that file and
  `crates/rustfep/tests/metal_gate.rs` (both sides append tests);
  `c3_neq.metal`, `metal.rs` and `md/mod.rs` merge without conflict.
A clean textual merge of the shaders is not evidence that the result
is right: every gate is rerun on the rebased tree (part 3 of the goal).
P1b will edit `c2_terms.metal` and `c3_neq.metal`, which the stack
also changes; this check is repeated after it.

### Part 3, the fresh T16 run: open design question (2026-12-13, nothing run)

The rerun cannot simply reuse T16's rule against the stored Fortran
values. After the fix stack, the engine differs from that Fortran build
by design: #57 changes the sequence-centre force used in every water
production window (the other session measured −0.42 ± 0.44 and
−0.45 ± 0.38 kcal/mol on two water legs, inconclusive), and #59–#61
change bonded terms, SHAKE and restart behaviour. A leg outside 3 SE
of the old Fortran values would then not separate "precision work
broke something" from "a repaired defect moved the result".

Draft, to be confirmed by the user before it is committed as the
criterion: (a) 140 of 140 complete; (e) every production window fully
GPU-resident with no rollback, counted from logs with 0 rollbacks;
(f) **gated against rustFEP CPU fast mode of the same rebased source**
on a subset that fits this machine (CPU is about 8 times slower: the
14 protein legs × 5 replicates cost about 40 h; a 4-edge subset about
12 h), rule (b)/(c) of T16; reported, not gated: against the stored
Fortran and T15 CPU values, against experiment, and the T16 Metal
values of the old kernels. Which subset, and whether the Fortran
comparison should gate at all, is the user's call.

### Correction to the PQ and PL records: rule "no other class more than 5 % worse" (2026-12-13)

Found while writing `scripts/bench/metal_p0_compare.py`, which applies
PR-2 mechanically to two diagnostic logs. I had checked that rule on
the relative RMS of each class and on the totals, and recorded one
miss (L's total worst component, +12 %). Applied to **both** figures
of every class, PQ + PL against the P0 baseline also shows the worst
single component of untouched classes up by more than 5 %: G `pp`
+16 %, G `pw` +33 %, G angles +16 %, G torsions +5.1 %, L `pp` +22 %,
L `ww` +13 %; and B `Q pairs` +6.5 % in relative RMS (2.84e-7 →
3.03e-7). Every relative RMS of an untouched class on G and L is
within 1.4 %.

Reading (inferred, not tested): these kernels were not edited; the
worst component is a maximum over 66 steps and all atoms, taken on a
trajectory that now differs, so it moves between runs by this much
(PQ alone, before any list change, already shows G `pw` +21 % and G
bonds +11 %). The 5 % limit is therefore too tight for worst
components, and I wrote it without measuring their run-to-run spread.
**The rule is not changed and the misses stand as recorded**; PQ and
PL were kept on the user-approved gate with the accuracy targets met,
and this is reported to the user with the timing. For P1 the script is
used as is, and its full output is recorded.

### Measurement planned: run-to-run spread of the P0 figures (2026-12-13, before running)

To know what the "5 % worse" rule can mean for worst components, the P0
diagnostic is run on the kept tree `37b6277` (scratch worktree
`.worktrees/metal-p0spread`, no kernel change) from four starts
perturbed with the gate's `perturb(x, seed, 1e-6)`, seeds 1–4, beside
the unperturbed run. Reported per class and system: the range of the
relative RMS and of the worst component over the five runs, as a ratio
to the unperturbed value. It is a measurement, not a gate, and changes
no rule; what to do with it for PR-2 is the user's decision.

### Spread of the P0 figures with no code change: result (2026-12-13)

Kept tree `37b6277`, five starts (unperturbed and `perturb(x, seed,
1e-6)`, seeds 1–4); logs `build/p0_spread/p0_seed{0..4}.log`. The
unperturbed run reproduces `build/pl_p0_eval.log` in every figure.
Ratio to the unperturbed run, range over the five:

- **Worst component:** moves by 10–25 % in most classes with nothing
  changed (G `pp` 0.93–1.21, L angles 1.00–1.26, L `pp` 1.00–1.24,
  G total 0.92–1.19, B total 0.72–1.00), and by far more where one
  event dominates (restraints + boundary 0.18–1.86; L Q pairs
  0.60–1.00).
- **Relative RMS:** within about 3 % for bonds, angles, torsions,
  impropers, LRF and the totals (total 0.99–1.01 on all three);
  up to 5 % for `pp` and `pw`; up to 10 % for Q pairs (G 0.97–1.10,
  L 0.85–1.09); B restraints + boundary 0.75–1.00.

So the misses recorded against "no other class more than 5 % worse"
for PQ and PL (worst components +5 % to +33 %; B Q pairs +6.5 % in
relative RMS) are inside what a 1e-6 Å perturbation of the start does
to an unchanged binary. **Measured, and the inference of the
correction above now rests on it.** The rule as written cannot
separate a regression from noise on worst components, nor on the
relative RMS of Q pairs and restraints. It is not changed here; for
P1 the script's verdict is recorded as written, with these ranges
beside it, and the stage's own targets (bonds and angles halved in
relative RMS, where the spread is 3 %) are unaffected. Whether to
restate the side rule (for example: relative RMS only, with a limit
above the measured spread) is put to the user.

## P1a kept: ordinary and water bonds and angles in double-single (2026-12-13)

Evaluator's run on a snapshot of the sub-agent's tree, built in a
separate worktree (`build/p1a_snapshot.patch`, `build/p1a_p0_eval.log`,
`build/p1a_gate.log`, full PR-2 output `build/p1a_pr2.txt`); the
sub-agent's tree was identical to the snapshot when the run ended.

| Class, relative RMS | G | B | L |
|---|---|---|---|
| bonds | 2.44e-6 → 7.8e-11 | 2.51e-6 → 7.8e-11 | 2.24e-6 → 8.1e-11 |
| angles | 1.20e-6 → 2.6e-10 | 1.21e-6 → 2.6e-10 | 1.22e-6 → 2.6e-10 |
| TOTAL | 1.896e-6 → 9.80e-7 | 1.911e-6 → 9.84e-7 | 2.166e-6 → 9.99e-7 |
| TOTAL, worst component (kcal/mol/Å) | 3.87e-4 → 4.85e-4 | 5.23e-4 → 5.71e-4 | 4.21e-4 → 4.20e-4 |

- Target (bonds and angles each at most half): met on G, B and L.
- PR-1: fmt clean; clippy clean with and without `--features metal`;
  `metal_gate` 56 passed, 0 failed, 8 ignored; CPU fast byte-identical
  to `rustfep_s4_e31fbb9` on five systems (1,100 steps).
- By reading the diff: bond and angle forces now go to the 64-bit
  accumulator at 2^28 instead of the 32-bit one at 2^17; no removed
  line touches torsions or impropers.
- **Side rule (no other class more than 5 % worse): not met as
  written.** Worst components of untouched classes up to +63 % (L
  restraints + boundary), inside the measured spread of an unchanged
  binary. Relative RMS: G `pp` +5.6 % (measured spread over five runs
  up to +4.8 %, so marginally outside it) and L restraints + boundary
  +5.6 % (spread up to +8 %). Rule unchanged; recorded.
- The total's worst component does not improve: it is now set by the
  ordinary pairs (water–water), the subject of P2.
- The sub-agent's `build/rustfep_p1a_candidate` and my build of the
  same source differ in bytes (sha256 `06290527…` against
  `f73d51db…`); neither holds its worktree path, and the cause is not
  known. Their outputs are byte-identical on G, B, L, `gapsys_neq`,
  `linear_neq` under Metal and G on the CPU (600 steps). Kept binary:
  my build, `build/rustfep_p1a_kept`.
- Speed not measured. Q-atom bonds and angles are P1b.

## P1b criterion (2026-12-13, before any P1b code is evaluated)

Q-atom bonds and angles (with Urey-Bradley and Morse forms) in
`q_bonded_bonds` / `q_bonded_rest` and their `_neq` twins, as small
local edits. The systems of the P0 diagnostic (G, B, L) have no Q-atom
bonded terms, so PR-2 as written cannot see this stage. The sub-agent
adds to the ignored diagnostic a per-class report for Q bonds and Q
angles on `gapsys_qb`, `beutler_qb` and `linear_qb`, run before and
after the change. Keep rule: PR-1 (whole gate, fmt, clippy, CPU byte
identity); Q bonds and Q angles each at most half their "before"
relative RMS on the three `_qb` systems, in the evaluator's run; the
G, B, L diagnostic is recorded with the side rule as written. Metal
outputs of G, B and L must be byte-identical to `build/rustfep_p1a_kept`
(those systems have no Q-bonded terms), which is a stronger check than
the side rule for them. If the "before" error of a Q-bonded class is
already below 1e-9 relative, the stage is not needed for that class and
that is recorded.

### `main` moved under P1b (2026-12-13)

`main` is at `f8a22ed`: #57 (sequence-centre force) and #58 (Q-atom
Urey-Bradley and Morse-coupled forces) are merged; #59–#61 are open. #58
changes the functions P1b edits (`q_bonded_bonds`, `q_bonded_rest`, the
`_neq` twins, `GpuQUrey`) and one hunk in `water_bonded_terms`, which
P1a edited. A trial merge of this branch at `426e25a` onto `main` still
conflicts only in `docs/startup-handoff.md`; that the shaders merge
textually says nothing about the result. The sub-agent has main's
versions as a read-only reference (`build/main_ref/`) and is told to
keep P1b's edits clear of #58's hunks or to give the equivalent edit
for main's lines. P1b is still evaluated here against this branch's
(unrepaired) CPU code; the combined kernels are gated after the rebase.

### P1a: determinism and output-interval checks, evaluator's run (2026-12-13)

Run after the keep, on the kept binary (`build/rustfep_p1a_kept`,
sha256 `f73d51db…`): `metal_check.py` (600 steps) and
`metal_restart.py intervals` (1,000 steps) are met on `gapsys`,
`beutler`, `linear`, `gapsys_neq` and `linear_neq`, ten of ten. PR-1 for
P1a is thereby checked in full by the evaluator; at the keep these two
rested on the sub-agent's report.

### Timing run brought forward (2026-12-13, before the run)

The timing of the plan above is run now, on `build/rustfep_pqpl_kept`
and `build/rustfep_p1a_kept`, while P1b is still in work. P1b may only
change the Q-atom bonded kernels and must leave the Metal outputs of G,
B and L byte-identical to `rustfep_p1a_kept`, so it cannot change these
figures (stated as an inference until P1b's identity check is run; the
`_qb` systems are not timed here and would need their own timing if P1b
is kept). Script `build/timing_precision.sh`: session G (control,
`s4`, PQ+PL, P1a on G; `gapsys_neq` on `s4` and P1a) and session B/L
(control, G `s4`, then `s4`, PQ+PL, P1a on B and on L); 7 rounds each,
one warm-up round discarded. Sub-agent interrupted, other sessions
asked to hold.

### P1b: who measures the "before" figures (2026-12-13)

The sub-agent was interrupted for the timing run after it had added
the Q-bonded rows to the diagnostic and had begun editing
`c2_terms.metal`; whether it captured its baseline first is not known.
The "before" figures of the P1b rule are therefore measured by the
evaluator: the diagnostic test with the sub-agent's added rows only
(`build/p1b_diag_test_only.patch`, no removed lines, no shader change)
on the kept tree, in the scratch worktree, after the timing run. The
sub-agent's partial shader edits are saved as
`build/p1b_partial_shader_wip.patch` and stay in its worktree.

### P1b deferred until after the rebase (2026-12-13, evaluator's decision on order)

Trial merges (`git merge-tree`, nothing merged) against `main`, which
now holds #57, #58 and #59 (`75de5cf`):
- the kept branch conflicts only in `docs/startup-handoff.md`;
- the sub-agent's partial P1b edits (`build/p1b_partial_shader_wip.patch`)
  conflict in `c2_terms.metal`, inside `q_bonded_bonds` and the
  Urey-Bradley branch of `q_bonded_rest`: exactly the lines #58
  rewrote (signed coupling index, `gamma`, the distance force that Q
  never applied).
P1b on this branch would therefore put double-single arithmetic on
kernel logic that `main` has already replaced, be validated against
this branch's unrepaired CPU code, and then be redone by hand at the
rebase. It is deferred: after the rebase, P1b is done once on the
repaired kernels and judged by its committed rule there. The partial
edits are kept as the patch, as a reference for that work, and are
taken out of the worktree's kernels. The diagnostic's Q-bonded rows
(`build/p1b_diag_test_only.patch`) are kept for the same purpose.
Part 2 of the goal (timing and per-term report) does not depend on
P1b: the timed systems have no Q-atom bonded terms.

## User decisions on rules and part 3 (2026-12-13)

- **PR-2 side rule restated:** untouched classes and totals are gated on
  relative RMS only — at most +10 % worse for ordinary classes and totals,
  at most +20 % worse for Q pairs and restraints (`restraints+boundary`).
  Worst single components continue to be logged for visibility, not gated
  on. `scripts/bench/metal_p0_compare.py` updated to match. Under the
  restated rule, both PQ + PL (worst untouched rel RMS shift: B `Q pairs`
  +6.5 % ≤ 20 %, ordinary max +1.4 % ≤ 10 %) and P1a (G `pp` +5.6 % ≤
  10 %, L `restraints+boundary` +5.6 % ≤ 20 %) pass PR-2 (`PR-2: met`).
- **P1b deferral confirmed:** keep Q-atom bonds and angles deferred until
  after the rebase onto `main`, then implement and validate once on top of
  the repaired #58 kernels.
- **Part 3 fresh T16 campaign design confirmed:** do not run or gate on
  Fortran (HPCs are out of order for security patches and the fix stack
  intentionally differs from the stored Fortran baseline). Run the full
  14-edge T16 campaign on Metal, and gate it against Rust CPU fast mode of
  the same rebased binary on a 4-edge subset (~12 h). Still report stored
  Fortran, T15 CPU, experiment, and previous Metal comparisons for
  reference, not as gates. (The full written criterion is committed after
  the rebase and before the campaign starts.)

## Part 2: idle-machine timing of record and per-term report (2026-12-13)

Measured with `build/timing_precision.sh` (`scripts/bench/metal_bench.py`,
7 interleaved rounds, 500 → 5,500 steps, `--pause 20`, 1 discarded warm-up
round per session, AC power, `lowpowermode=0`, `sleep_events=[]`,
`sleep_assertion_held=true`, no other project processes). Reproduced by
`python3 scripts/bench/metal_precision_report.py`.

### Session validity (control `gapsys:m10@inc9` ≤ 0.568 ms/step)

| Session | Record | Control `gapsys:m10@inc9` | Cross-check `gapsys:m10@s4` | Validity |
|---|---|---|---|---|
| G + `gapsys_neq` | `docs/results/bench_prec_g_record.json` | 0.541 ms/step (0.527–0.549) | 0.249 ms/step (0.236–0.263) | valid |
| B + L | `docs/results/bench_prec_bl_record.json` | 0.530 ms/step (0.522–0.548) | 0.250 ms/step (0.245–0.261) | valid |

### Per-stage wall time (median and range of 7 rounds, `m10`)

| System | `s4` (binary of record) | `+ PQ + PL` | `+ P1a` | Total vs `s4` |
|---|---|---|---|---|
| `gapsys` (G) | 0.249 (0.236–0.263) | 0.313 (0.307–0.320) (+25.8 %) | 0.327 (0.316–0.336) (+4.4 %) | +0.078 ms/step (+31.3 %) |
| `beutler` (B) | 0.268 (0.254–0.273) | 0.312 (0.300–0.315) (+16.5 %) | 0.315 (0.284–0.327) (+1.0 %) | +0.047 ms/step (+17.7 %) |
| `linear` (L) | 0.280 (0.277–0.298) | 0.326 (0.319–0.336) (+16.2 %) | 0.326 (0.322–0.359) (+0.2 %) | +0.046 ms/step (+16.4 %) |
| `gapsys_neq` | 0.544 (0.534–0.592) | — | 0.563 (0.545–0.610) (+3.5 %) | +0.019 ms/step (+3.5 %) |

### Per-term force errors across kept stages (relative RMS / worst component, kcal/mol/Å)

Evaluator logs: `build/p0_baseline_evaluator.log` (`s4`), `build/pl_p0_eval.log`
(`+ PQ + PL`), `build/p1a_p0_eval.log` (`+ P1a`).

| Class | G (`s4` → `PQ+PL` → `P1a`) | B (`s4` → `PQ+PL` → `P1a`) | L (`s4` → `PQ+PL` → `P1a`) |
|---|---|---|---|
| `pp (solute-solute)` | 2.20e-6 → 2.23e-6 → 2.35e-6 / 3.20e-4 | 2.18e-6 → 2.21e-6 → 2.15e-6 / 2.07e-4 | 2.15e-6 → 2.17e-6 → 2.15e-6 / 2.17e-4 |
| `pw (solute-water)` | 1.68e-6 → 1.68e-6 → 1.66e-6 / 2.17e-4 | 1.63e-6 → 1.65e-6 → 1.64e-6 / 3.01e-4 | 1.64e-6 → 1.62e-6 → 1.60e-6 / 1.85e-4 |
| `ww (water-water)` | 1.76e-6 → 1.76e-6 → 1.75e-6 / 4.90e-4 | 1.75e-6 → 1.75e-6 → 1.79e-6 / 5.76e-4 | 1.79e-6 → 1.79e-6 → 1.79e-6 / 4.03e-4 |
| `Q pairs (all)` | 3.70e-5 → 2.79e-7 → 2.66e-7 / 1.05e-5 | 2.84e-7 → 3.03e-7 → 2.92e-7 / 5.38e-6 | 5.52e-7 → 4.71e-7 → 4.34e-7 / 2.23e-5 |
| `bonds` | 2.48e-6 → 2.44e-6 → 7.82e-11 / 5.41e-9 | 2.47e-6 → 2.51e-6 → 7.81e-11 / 5.52e-9 | 2.24e-6 → 2.24e-6 → 8.11e-11 / 7.24e-9 |
| `angles` | 1.20e-6 → 1.20e-6 → 2.61e-10 / 1.98e-8 | 1.21e-6 → 1.21e-6 → 2.62e-10 / 2.09e-8 | 1.21e-6 → 1.22e-6 → 2.61e-10 / 2.00e-8 |
| `torsions` | 3.11e-6 → 3.11e-6 → 3.10e-6 / 6.53e-5 | 3.10e-6 → 3.09e-6 → 3.10e-6 / 6.53e-5 | 3.03e-6 → 3.02e-6 → 3.06e-6 / 6.41e-5 |
| `impropers` | 1.06e-6 → 1.07e-6 → 1.07e-6 / 2.65e-5 | 1.06e-6 → 1.06e-6 → 1.06e-6 / 2.67e-5 | 1.05e-6 → 1.04e-6 → 1.04e-6 / 3.05e-5 |
| `LRF (GPU-built)` | 1.46e-6 → 9.51e-8 → 9.38e-8 / 1.58e-6 | 7.65e-4 → 9.25e-8 → 9.29e-8 / 1.61e-6 | 1.39e-6 → 9.35e-8 → 9.33e-8 / 2.28e-6 |
| `restraints+boundary` | 5.94e-7 → 6.02e-7 → 5.91e-7 / 8.94e-5 | 7.74e-7 → 7.67e-7 → 5.81e-7 / 9.20e-5 | 6.48e-7 → 6.56e-7 → 6.93e-7 / 2.53e-4 |
| **`TOTAL (dense oracle)`** | **2.26e-6 → 1.90e-6 → 9.80e-7 / 4.85e-4** | **1.89e-6 → 1.91e-6 → 9.84e-7 / 5.71e-4** | **2.17e-6 → 2.17e-6 → 9.99e-7 / 4.20e-4** |

### Reading for the P2 / P3 and speed trade-off decision (PR-4)

- **Speed vs PR-4 threshold:** `gapsys:m10` is **0.327 ms/step** (above
  the 0.270 ms/step PR-4 trigger, +0.078 ms/step vs `s4`'s 0.249, still
  ~6.8× faster than `f10`'s ~2.24 ms/step). Nearly all of the time cost
  is **PQ + PL** (+0.064 ms/step on G; +0.044 on B; +0.045 on L — chiefly
  the double-single LRF field build and guard-band list cut-off). **P1a**
  added only +0.014 ms/step (+4.4 %) on G, +0.003 ms/step (+1.0 %) on B,
  and +0.001 ms/step (+0.2 %) on L.
- **Accuracy gained so far:** total force relative RMS is more than halved
  on every system (`2.26e-6 → 9.80e-7` G, `1.89e-6 → 9.84e-7` B,
  `2.17e-6 → 9.99e-7` L). `Q pairs` on G dropped 139× (`3.70e-5 → 2.66e-7`),
  `LRF (GPU-built)` dropped 15× on G/L and 8,200× on B (`~9.3e-8` across
  all three, 0 boundary flips at 60 rebuilds), and bonds/angles dropped by
  4 orders of magnitude (`~8e-11` / `~2.6e-10`).
- **What remains (why P2 is the next lever):** ordinary nonbonded pairs
  (`ww` 1.75–1.79e-6 / 4.0–5.8e-4, `pw` 1.60–1.66e-6, `pp` 2.15–2.35e-6)
  now dominate both the total relative RMS (~1e-6 vs 5e-7 report target)
  and the worst single component (4.2–5.7e-4 vs 1e-4 report target).
  Those kernels accumulate pair forces in 32-bit tiles at `2^20` (P2).
- **P3 (`rsqrt`):** not warranted on the current data. `Q pairs`
  (2.7e-7–4.3e-7) and `LRF (oracle)` (7.9e-8) already use `rsqrt` and are
  below 5e-7; skip P3 unless post-P2 diagnostics show `rsqrt` dominating.
- **Stopped here** per part 2 of the goal for the user's decision on P2
  and on keeping the current speed/accuracy trade-off.

## Decision on P2, P3, and merge sequencing (user, 2026-12-13)

After two independent read-only reviews (GPT-6.3 Astra `xhigh` and Gemini
4 Carbon `high`), the user decided:

- **Skip P2 (`2^-28` pair-sum scale):** both reviews independently showed
  from `pair_tile.metal` and `resident.metal` that `2^20` tile
  quantization (`rint`, unbiased round-to-nearest-even) is only ~4–10 %
  of ordinary-pair variance (so P2 would cut `ww`/`pw`/`pp` relative RMS
  by only ~2–7 %, failing PR-2's 50 % keep rule while shrinking a 32-bit
  accumulator from ±2,048 to ±8 kcal/mol/Å). The remaining ~1.7e-6 floor
  is set by `hi`-only `f32` coordinates and 24-bit `f32` LJ/Coulomb
  arithmetic, which is zero-mean micro-noise with `< 1e-4 kcal/mol`
  effect on `ΔΔG` (BAR energies and foreign works are computed in `f64`
  on CPU).
- **Skip P3 (`rsqrt`)** and ordinary torsions/impropers; keep CPU `f64`
  minimisation out of `#62` (track separately with `#55`).
- **Keep `PQ + PL + P1a` at `0.327 / 0.315 / 0.326 ms/step` (`G / B / L`,
  ~6.8× faster than `f10`).**
- **Sequence:** finish and merge **`#62`** (`perf/metal-precision`) onto
  `main` (`#56–#60`) first — do not wait for `#61` — then revised
  CPU-only **`#61`**, then **`#54`** (`fix/metal-restart-ds`).
- **Part 3 order on `#62`:** rebase onto `origin/main` (`#60`), establish
  post-rebase CPU (`origin/main`) and Metal (`rebased_p1a`) control
  binaries, implement and gate **`P1b`** once on top of `#58`'s repaired
  Q-bonded kernels, rerun Tier A and Tier B on `G`, `B`, `L` (and `_qb`),
  then commit the fresh T16 criterion (explicitly gating 0 production
  rollbacks) and run the 14-edge Metal T16 + 4-edge rebased CPU fast
  comparison.

## Rebase onto `main` (`29b10f9`, `#56`–`#60`) and P1b kept (2026-12-13)

Rebased `perf/metal-precision` onto `origin/main` at `29b10f9` (`#56`–`#60`;
only `docs/startup-handoff.md` conflicted; all shader and Rust edits merged
cleanly; backup ref `backup/metal-precision-pre-rebase`). Verified the
rebased pre-P1b tree (`build/rustfep_rebased_p1a`, sha256 `60e9de91…`):
fmt clean, CPU and Metal `clippy -D warnings` clean, `metal_gate` **63
passed, 0 failed, 8 ignored**. Built the clean `origin/main` (`29b10f9`)
control binary (`build/rustfep_main_29b10f9`, sha256 `fc2807d0…`) from
`git archive 29b10f9`.

**P1b implementation:** upgraded `q_bonded_bonds`, `q_bonded_rest`, and
their NEQ twins `q_bonded_bonds_neq`, `q_bonded_rest_neq` (in
`c2_terms.metal` and `c3_neq.metal`), directly on top of `#58`'s repaired
Urey-Bradley and Morse logic, to 47-bit double-single (`WbDs`) for Q-atom
bonds (harmonic + Morse via `wb_ds_exp_and_1mexp`), Q-atom angles,
Q-Urey-Bradley, and Morse-coupling factors (`GpuMorseState` `hi+lo`,
plus `hi+lo` Q-bond/angle/Urey-Bradley/lambda buffers in `metal.rs` and
`NeqStepParams`/`NeqStepSlot`). No new `unsafe` code added.

**P1b evaluator's run** (`build/rebased_p1a_p0_baseline.log` →
`build/p1b_p0_eval.log`, `build/p1b_gate.log`, kept binary
`build/rustfep_p1b_kept`, sha256 `8e4a8829…`):

| System | `Q bonds` rel RMS | `Q angles` rel RMS | `Q bonded (all)` rel RMS / worst comp (kcal/mol/Å) |
|---|---|---|---|
| `G_qb` (`gapsys_qb`) | `6.595e-6 → 4.966e-10` (13,280×) | `7.672e-6 → 1.510e-9` (5,080×) | `7.362e-6 → 1.404e-7` / `8.77e-5 → 1.74e-6` |
| `B_qb` (`beutler_qb`) | `7.506e-6 → 5.866e-10` (12,800×) | `6.186e-6 → 1.706e-9` (3,626×) | `6.204e-6 → 1.275e-7` / `8.35e-5 → 2.14e-6` |
| `L_qb` (`linear_qb`) | `1.130e-5 → 8.449e-10` (13,370×) | `4.031e-6 → 8.432e-10` (4,780×) | `5.651e-6 → 6.733e-8` / `1.09e-4 → 1.65e-6` |

- **P1b target (`Q bonds` and `Q angles` each ≤ 0.5× on all three `_qb`):**
  met by 3–4 orders of magnitude. `G`, `B`, `L` P0 rows unchanged in every
  digit; `metal_p0_compare.py` reports **`PR-2: met`**.
- **Tier A (`PR-1`):** `cargo fmt --check`, CPU and Metal `clippy -D warnings`
  clean; **`metal_gate` 63 passed, 0 failed, 8 ignored** (including all
  `#57`–`#60` Metal checks).
- **CPU fast byte-identity vs `origin/main` (`29b10f9`, 1,100 steps):**
  5 of 5 identical (`gapsys:f4`, `beutler:f4`, `linear:f4`, `gapsys_neq:f4`,
  `linear_neq:f4`).
- **Metal byte-identity vs `build/rustfep_rebased_p1a` (600 steps):**
  5 of 5 identical (`gapsys:m10`, `beutler:m10`, `linear:m10`,
  `gapsys_neq:m10`, `linear_neq:m10`), proving P1b alters zero non-Q-bonded
  bits and preserves the Part 2 idle timing on `G`, `B`, `L`, and
  `gapsys_neq`.
- **Determinism (`metal_check.py`, 600 steps):** 9 of 9 met (`gapsys`,
  `beutler`, `linear`, `gapsys_neq`, `linear_neq`, `gapsys_qb`,
  `beutler_qb`, `linear_qb`, `linear_3s`).
- **Output-interval invariance (`metal_restart.py intervals`, 1,000 steps):**
  5 of 5 met (`gapsys`, `beutler`, `linear`, `gapsys_neq`, `linear_neq`).
- **Kept: P1b.** Next: Tier B on `G`, `B`, `L` (and `_qb`), then commit
  the fresh T16 criterion and run the campaign.

## Tier B on the rebased kept binary (`3e9803e`, 2026-12-13)

All Tier B gates run on `build/rustfep_p1b_kept` (`3e9803e`, sha256
`8e4a8829…`) for **both** Metal and CPU fast arms (same-build comparison
required because `#57`–`#60` changed CPU physics, notably strict SHAKE
convergence on `linear` and repaired Q-bonded terms on `*_qb`). Result
files updated in `docs/results/`: `metal_p6_drift*.json`,
`metal_p6_dg*.json`, `thrombin_dg_metal_vs_fast.json`,
`thrombin_dg_metal.json`, `metal_nvt_ensemble_*.json`, and
`metal_neq_bar_*.json`.

### Energy drift (`metal_p6_drift.py`, 8 fast + 3 Metal seeds, 5,000 steps)

| System | Fast range (kcal/mol/ps) | Allowed | Metal (3 seeds) | Residence | Result |
|---|---|---|---|---|---|
| `gapsys` | 418.6–474.9 | 362.2–531.3 | 442.8, 424.6, 452.8 | 3/3 (5000/5000, 0 rb) | **met** |
| `beutler` | 435.4–485.6 | 385.2–535.8 | 434.4, 465.8, 427.7 | 3/3 (5000/5000, 0 rb) | **met** |
| `linear` | 456.1–559.7 | 352.5–663.3 | 517.6, 505.3, 486.8 | 3/3 (5000/5000, 0 rb) | **met** |
| `gapsys_qb` | 424.1–474.8 | 373.5–525.4 | 458.8, 453.5, 439.1 | 3/3 (5000/5000, 0 rb) | **met** |
| `beutler_qb` | 438.1–491.8 | 384.4–545.4 | 456.7, 479.8, 475.1 | 3/3 (5000/5000, 0 rb) | **met** |
| `linear_qb` | 440.4–552.4 | 328.5–664.3 | 440.8, 471.9, 470.7 | 3/3 (5000/5000, 0 rb) | **met** |

### 12-seed BAR and NVT ensemble (5 windows × 5,000 steps)

| System | BAR Metal (kcal/mol) | BAR Fast (kcal/mol) | `\|diff\| ≤ 3 SE` | SD ratio | NVT ensemble (run means) | Result |
|---|---|---|---|---|---|---|
| `gapsys` | `-1.149 ± 0.690` | `-0.858 ± 0.651` | `0.291 ≤ 0.822` | `1.06` | 8/8 met (max `\|z\| 1.48`) | **met** |
| `beutler` | `+1.319 ± 2.402` | `+0.809 ± 2.630` | `0.510 ≤ 3.085` | `0.91` | 8/8 met (max `\|z\| 1.29`) | **met** |
| `gapsys_qb` | `+9.683 ± 1.077` | `+9.656 ± 1.446` | `0.027 ≤ 1.561` | `0.74` | 8/8 met (max `\|z\| 1.71`) | **met** |
| `beutler_qb` | `+12.548 ± 2.808` | `+12.129 ± 3.619` | `0.419 ≤ 3.967` | `0.78` | 8/8 met (max `\|z\| 1.76`) | **met** |
| `linear` (same-build) | `-0.288 ± 0.833` | `-0.341 ± 0.649` | `0.053 ≤ 0.914` | `1.28` | 6/6 met (max `\|z\| 1.46`) | **met** |

- `linear` Zwanzig (same-build): Metal `-0.317 ± 1.041` vs fast `-0.443 ± 0.641`
  (`|diff| 0.126 ≤ 1.059`, SD ratio `1.62`, **met**). Historical `T10 (f)`
  comparison against stored Q and `804ec5a` fast_12 (informational only)
  also passed (`BAR vs Q |diff| 0.052 ≤ 1.420`, SD ratio `0.65`).
- GPU residence across all 5 BAR systems: **300 of 300** Metal windows
  logged `5000 of 5000; rollbacks: 0`.
- Per-window NVT excursions (reported, not gated): 0 of 40 beyond 3 SE on
  `gapsys`, `beutler`, `gapsys_qb`, `beutler_qb`; 1 of 30 on `linear`
  (`w0:Upolx`, `z = -3.01`).

### NEQ BAR (`metal_neq_bar.py`, 20 fwd + 20 rev switches, 2,000 eq + 2,000 switch steps)

| System | Metal `ΔG` (kcal/mol) | Fast `ΔG` (kcal/mol) | `ΔG_M − ΔG_F` | Bound (`3 SE`) | Residence | Result |
|---|---|---|---|---|---|---|
| `gapsys_neq` | `-0.820 ± 0.401` | `-0.355 ± 0.286` | `-0.465` | `1.478` | 80/80 (2000/2000, 0 rb) | **met** |
| `linear_neq` | `-0.110 ± 0.417` | `-0.501 ± 0.249` | `+0.391` | `1.459` | 80/80 (2000/2000, 0 rb) | **met** |

- **All Tier B gates met** (`18/18` drift + `300/300` BAR + `160/160` NEQ =
  **478/478** Metal runs 100% GPU-resident with **0 rollbacks**).
- Note on power: as in `metal-12x.md`, `beutler`, `gapsys_qb`,
  `beutler_qb`, and both NEQ BAR gates have wide bounds (1.5–4.0 kcal/mol)
  and exclude gross errors only; `linear_3s` has no Tier B.

## Criterion T16-P: post-rebase thrombin network (written 2026-12-13, before any run)

Fresh thrombin network campaign on the rebased `perf/metal-precision`
source (`PQ + PL + P1a + P1b` on top of `main` `29b10f9`, `#56`–`#60`),
evaluated by `scripts/bench/t16_prec_eval.py`.

**Inputs.** T15 soft-core thrombin inputs (`setup_sc2`, 14 edges × 2 legs
× 5 replicates = 140 replicates, 101 production windows × 5,000 steps per
replicate, `rustfep.foreign_bar` with skip 100, stride 1, 298 K).

**Why no Fortran gate.** HPC clusters are offline for maintenance and
`#57`–`#60` intentionally repair Q defects relative to the stored T15
Fortran baseline. The Metal arm runs locally on all 14 edges; the
same-source rebased Rust CPU fast arm runs on HPC once available (either
the 4-edge subset `FEP_1a_3b, FEP_6a_6e, FEP_6b_1b, FEP_6e_7a` or all 14
edges). Stored T15 Fortran, T15 CPU, prior T16 Metal (`s4`), and
experiment are reported for reference only, not gated.

**Gated criteria (all must pass once both arms are present):**
- **(a) Completion & provenance:** 140/140 Metal replicates with finite
  `ΔG`, 101 production windows, single `module_sha256`; and (for the CPU
  arm) all expected replicates of its edge set (4 or 14 edges) with finite
  `ΔG`, 101 production windows, matching source revision and
  `inputs_sha256` per `(leg, edge)`.
- **(e) GPU residence & zero production rollbacks:** every production
  window of every Metal replicate integrates 5,000 of 5,000 steps in
  GPU-resident batches (`production_steps == production_gpu_steps ==
  505,000`, `windows_not_resident == ""`, `windows == 101`) **and
  `production_rollbacks == 0`** across all 140 Metal replicates.
- **(f) Metal vs rebased Rust CPU fast mode** (4-edge subset or 14 edges):
  - **(f1)** Per leg: `|mean_metal − mean_cpu| ≤ 3 · sqrt(se_metal² + se_cpu²)`
    for every leg (`legs_beyond_3 == 0`).
  - **(f2)** Per edge `ΔΔG`: same 3 combined SE rule for every edge
    (`edges_beyond_3 == 0`).
  - **(f3)** Mean `ΔΔG` shift across the compared edges: within 3 combined
    SE (`|z| ≤ 3`).

**Reported, not gated:** Metal vs stored T15 Fortran (`legs[].q`), Metal
vs stored T15 CPU (`legs[].rustfep`), Metal vs prior T16 Metal (`s4`),
all 14-edge arms against experiment (RMSE, MUE, Kendall τ), equilibration
rollbacks and non-GPU eq steps, poor-overlap windows, wall times.

**Concurrency measurement on M4 (24 GiB, 4 P + 6 E cores, 2026-12-13).**
Steady-state production-window sweep (`FEP_1a_1c`, 6 windows × 5,000 steps
per worker, cached `eq5.re`, checking 100% GPU residence, 0 rollbacks, and
bit-identity across workers):
- `2.protein`: peaked at `N=2, thr=4` (`3,382 step/s`, `0.296 ms/rep-step`,
  +22.4% vs `N=1`'s `2,762`), `N=3, thr=3` (`3,288 step/s`, +19.0%),
  `N=4, thr=2` (`3,164 step/s`), dropping below `N=1` at `N=5` (`2,682`),
  `N=8` (`2,452`), `N=10` (`2,485`), `N=15` (`2,417`). RSS 213–386 MB/proc.
- `1.water`: `N=1, thr=4` (`2,726`), `N=2, thr=4` (`2,788`), peaked at
  `N=3, thr=3` (`2,928 step/s`, `0.342 ms/rep-step`), `N=4, thr=2`
  (`2,922 step/s`). RSS 212–253 MB/proc.
- Combined peak throughput: **`N=3, thr=3`** at **~2.21 production
  edges/hour** (~1.9–2.0 full edges/hour including equilibration; ~1.1 GB
  total RSS; ~7–8 h for all 14 edges).
- Simultaneous `N=5` startup exposed a macOS `AGXMetal`/`MTLCompilerService`
  deadlock inside `newComputePipelineStateWithDescriptor:`; fixed in
  `t16_metal_campaign.py` by serializing `rustfep.Engine(...)` creation
  across workers with `/tmp/rustfep_metal_init.lock`.

### T16-P Metal arm result (2026-12-14)

Run with `scripts/bench/t16_metal_campaign.py run --jobs 3 --threads 3` on
the rebased `rustfep-py` Metal wheel (`b7a0c7499889`, `module_sha256`
`bfd8b6d037d7…`, Rust source `3e9803e`). Total wall clock for all 14 edges
(140 replicates): **8 h 37 m 19 s** (**1.62 full edges/hour**, 20% faster
in wall clock than sequential `s4`'s 10 h 25 m). Tables:
`docs/results/thrombin_t16_prec_metal.csv`,
`docs/results/thrombin_t16_prec.json`.

**Gated criteria (`scripts/bench/t16_prec_eval.py`):**
- **(a_metal) Completion & provenance: met** — 140 of 140 Metal replicates
  finished with finite `ΔG` (101 production windows each, single build
  `b7a0c7499889` / `bfd8b6d037d7`).
- **(e_residence_zero_rb) GPU residence & zero production rollbacks: met**
  — 140 of 140 replicates integrated all `101 × 5,000 = 505,000`
  production steps in GPU-resident batches (`70,700,000` production steps)
  with **`production_rollbacks == 0`** (equilibration: 0 non-GPU steps, 9
  `eq1` FIRE-stall rollbacks, issue `#55`).
- **(f_vs_rebased_cpu): pending HPC CPU fast arm** — to be evaluated with
  `t16_prec_eval.py --cpu-table <hpc_csv>` once the cluster returns online.

**Reference comparisons (reported, not gated):**

| Comparison (14 edges, 28 legs) | Legs > 3 SE | Edges > 3 SE | Mean `ΔΔG` shift (kcal/mol) | RMS `ΔΔG` (kcal/mol) |
|---|---:|---:|---:|---:|
| Metal (precision) vs stored T15 Fortran (`q_t15`) | **0 / 28** | **0 / 14** | `+0.439 ± 0.231` (`z +1.90`) | `0.953` |
| Metal (precision) vs stored T15 CPU (`cpu_t15`) | 1 / 28 (`water/1a_5`, `z +3.31`) | **0 / 14** | **`-0.009 ± 0.235` (`z -0.04`)** | `0.886` |
| Metal (precision) vs old T16 Metal (`s4`) | **0 / 28** | **0 / 14** | `-0.147 ± 0.232` (`z -0.63`) | `0.937` |

*(Notably, `protein/6e_7a` — the leg that sat at `z +3.60` vs Fortran in
old T16 `s4` — is now `8.86 ± 0.49` vs Fortran `8.05 ± 0.45`, `z +1.22`.)*

**Against experiment (14 edges, reported, kcal/mol):**

| Engine | RMSE | MUE | Kendall τ |
|---|---:|---:|---:|
| **Metal (precision, T16-P)** | **1.36** | **1.11** | **0.32** |
| Old Metal (`s4`, T16) | 1.61 | 1.19 | 0.34 |
| T15 Fortran (`q_t15`) | 1.31 | 1.00 | 0.30 |
| T15 CPU (`cpu_t15`) | 1.28 | 0.99 | 0.36 |

Figures, in the style of the T11–T15 campaigns (QligFEP's
`create_ddG_plot`, bootstrap intervals; `scripts/hpc/thrombin_qligfep_plots.py t16p`):
[T15 Fortran vs experiment](results/thrombin_t16p_ddG_q_vs_exp.png),
[Metal T16-P vs experiment](results/thrombin_t16p_ddG_rustfep_vs_exp.png),
[Metal T16-P vs T15 Fortran](results/thrombin_t16p_ddG_rustfep_vs_q.png)
(RMS difference 0.95 kcal/mol, Kendall τ 0.58). The Fortran values are the
T15 replicates, not a same-source rerun.

- Poor-overlap windows per replicate: median `2.0`, range `0–3`.
- Wall time per replicate (3 concurrent workers): water median `10.0 min`
  (range `7.9–10.2`), protein median `12.2 min` (range `8.7–12.5`).
