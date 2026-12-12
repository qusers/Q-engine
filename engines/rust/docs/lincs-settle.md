# LINCS, SETTLE and strict SHAKE (Q `dev`)

Branch `feat/lincs-settle`. rustFEP gains every constraint option of Q `dev`:
LINCS (solute and/or solvent), SETTLE (rigid HOH solvent), their input keys
and combinations with SHAKE, and `dev`'s stricter SHAKE convergence rule.

## Reference

- Q `dev` at `74f4739c2acb502dab698df8d50c74b91452438d` (pinned in
  `scripts/reference/q_revision.py` as `DEV_REVISION`; `origin/dev` was at the
  pin on 2026-11-21). Relevant commits: `b9338c28` (SETTLE), `a73b42e2`
  (sparse LINCS), `2f6e1ca2` (adaptive LINCS refinement), `30c8714f`
  (optimised/MPI LINCS), `8fd45975` (complete SHAKE convergence); sources
  `lincs.f90`, `settle.f90`, `md.f90` (`init_constraints`, `init_lincs`,
  `init_settle`, `init_shake`, `apply_constraints`, `initial_shaking`,
  `shake`, `initialize`), `qdyn.f90`.
- Reference binaries are built from `git archive` of that commit into
  `build/` with the flags of the existing pipeline (serial qdyn, GNU Fortran,
  `-O2 -fno-fast-math -ffp-contract=off ...`):
  - **Q dev (patched)**: the pin with commit `1ba96fe8` ("adopt QGPU
    singularity handling for bonded forces") reverted in `md.f90`
    (`git diff 1ba96fe8^ 1ba96fe8 -- src/q6/md.f90`, applied with
    `patch -R`). That commit changes the rounding of every angle, torsion,
    improper and angle-restraint force; it is unrelated to constraints and
    no rustFEP branch implements it, so it is reverted to isolate the
    constraint code. Nothing else is changed.
  - **Q dev (unpatched)**: the pin as is. It is used where `1ba96fe8` cannot
    change results (a water-only system: no torsions or impropers, and water
    angles far from the 0.999 cosine clamp).
  - **Q main** `ebb00769` (existing pipeline) for the main-rule comparisons.

## Semantics in rustFEP

**Which rules apply.** rustFEP uses Q `main`'s key interpretation unless
an input asks for Q `dev`'s constraint rules. [#51](shake-convergence.md)
corrects SHAKE convergence under both interpretations:

- `[MD] constraint_rules dev|main` (rustFEP key; Q ignores it) selects them
  explicitly.
- Without that key, `dev` rules apply when the input uses any key that only
  Q `dev` knows: `constrain_solvent`, `constrain_solute`,
  `constrain_hydrogens` or `constraint_algorithm`. Otherwise `main` rules
  apply. `constraint_rules main` together with a `dev`-only key is an error.

Under main rules, `shake_*` keys or no constraint keys select SHAKE,
with solvent on by default. This no longer implies bit identity with
Q main: its ready bits can leave coupled bonds outside tolerance.
Use `constraint_algorithm LINCS SETTLE` for the production protocol.
The historical acceptance results below describe their original builds.

**Under `dev` rules** (all as in Q `dev`'s `initialize` and `init_constraints`):

- `constrain_*` keys, with `shake_*` accepted as aliases (both spellings of
  one key is an error); defaults solvent on, solute off, hydrogens off.
- `constraint_algorithm <solute> <solvent>`, case-insensitive; solute
  `SHAKE|LINCS`, solvent `SHAKE|SETTLE|LINCS`. Without it: `SHAKE SHAKE` if
  any legacy `shake_*` key was given, else `LINCS SETTLE`.
- LINCS claims its bonds first (expansion order 8, 2–8 nonlinear
  corrections, relative tolerance 1e-6, failure above 1e-4), with FEP
  `[shake_constraints]` overriding or appending (λ-weighted length); then
  SETTLE claims every solvent bond (all solvent `HOH`, sequential O-H1-H2,
  equal O-H lengths and H masses) and clears all solvent angles; then SHAKE
  takes the remaining requested bonds and uses the strict convergence rule.
- The initial LINCS projection (tightly converged, 1e-12) is applied to the
  starting coordinates, also when they come from a restart.
- Degrees of freedom as in `init_constraints` (separate scaling and detailed
  temperatures are decided from the SHAKE set alone, as in Q `dev`).
- `excluded_thermostat frozen` is rejected (Q `dev` removed it).
- Energy minimisation under `dev` rules: FIRE by default, steepest descent
  only when no constraint involves an atom it moves
  (docs/minimise-constraints.md; this branch rejected it at first).

**Threads.** Q's MPI-distributed LINCS (`lincs_mpi.f90`, overlapping graph
partitions) is replaced by a threaded path that performs exactly the serial
algorithm's floating-point operations: per-constraint and per-row loops are
independent, and the position update gathers, per atom, its constraints'
corrections in increasing constraint order (the serial order). SETTLE runs
per water and SHAKE per atom-disjoint group in parallel. All thread
counts use the same constraint arithmetic, in exact and fast mode.
If SHAKE groups share atoms, rustFEP solves them together. In that case
even Q `dev`'s per-molecule stopping decisions can differ.

## Acceptance criteria

Written and committed before evaluation. "Identical" means byte-identical
files. Fixtures: `scripts/reference/constraint_cases.py` writes
`reference/system/constraints/` (hashes in `reference/fixtures.sha256`).
Test system unless stated: Q test data `Na-benzene-water.top` (benzene, Na+,
1135 SPC `HOH` in a 20 Å sphere, geometric LJ) with the synthetic Na+
discharge FEP file and `[shake_constraints]` `1 2 1.39 1.45` (overrides the
C1–C2 bond) and `7 10 4.30 4.40` (adds an H–H constraint), the frozen fixture
`sphere/na_water_shake_constraints.{top,fep}`.

- **C1 Input.** Under `dev` rules rustFEP resolves the same switches,
  algorithms and solver constraint counts as Q `dev` for each input variant
  of the case set (Q's echo lines `Constrain ... = on/off`, `Constraint
  algorithms = X Y` and `Constraints by solver: LINCS = …, SETTLE = …,
  SHAKE = …, total = …` are stored in the fixture and compared), and rejects
  what Q `dev` rejects (both spellings of a key, a missing or unknown
  algorithm, a non-`HOH` solvent for SETTLE) with an error, not a panic
  (unit tests).
- **C2 Main unchanged.** With `main` rules (every existing input), the full
  default test suite passes and these Q `main` oracles stay identical:
  `shake_oracle`, `sphere_oracle --include-ignored`, `qdyn_oracle
  --include-ignored`, `dynamics_oracle --ignored`.
- **C3 Strict SHAKE.** `constraint_rules dev` with the legacy keys
  (`shake_solvent on`, `shake_solute on`; SHAKE/SHAKE): run.en, run.dcd and
  final.re identical to patched Q `dev` at λ = (1,0), (0.5,0.5), (0,1).
  Recorded alongside: whether Q `dev` and Q `main` differ on this input (if
  they do, `main` rules match `main` and `dev` rules match `dev`).
- **C4 SETTLE.** run.en, run.dcd, final.re identical to patched Q `dev` for
  `constraint_algorithm SHAKE SETTLE` with `constrain_solute on` (SHAKE
  solute including the FEP constraints, SETTLE water), at the three λ.
  Water-only (`water.top`, 1141 HOH, `constrain_solvent on`): identical to
  **unpatched** Q `dev` (and to patched).
- **C5 LINCS.** Identical to patched Q `dev` for: `constrain_hydrogens on`
  with no algorithm (dev default LINCS/SETTLE; LINCS takes the C–H bonds and
  appends both FEP constraints) at the three λ; `constraint_algorithm LINCS
  SETTLE` with `constrain_solute on` (all benzene bonds, C1–C2 overridden);
  `constraint_algorithm lincs lincs` with `constrain_hydrogens on` (LINCS
  water triangles, lower-case names); and a restart without new velocities
  from the last case's final.re (initial LINCS projection of restart
  coordinates).
- **C6 Large system and threads.** Solvated thrombin (arithmetic LJ, 104
  Q atoms, restraints; Q's `qdyn/thrombin_seed/final.re` as restart) with
  `constrain_hydrogens on`, `constraint_algorithm LINCS SETTLE`: identical to
  patched Q `dev` with `RUSTFEP_THREADS=1` and `=4` (exact mode); fast mode
  gives identical files on 1, 2, 3 and 4 threads
  (`scripts/bench/constraint_threads.py`, which also checks the Na+ LINCS
  water and default cases in exact mode against Q on 1, 2, 3, 4 threads).
  A unit test forces the threaded LINCS/SETTLE/SHAKE paths on small inputs
  and requires bit equality with the serial paths.
- **C7 Constraint satisfaction.** Over 500 steps of 1 fs (Na+ system, dev
  rules) after every step: every LINCS constraint within relative error 1e-6
  (Q's tolerance), every SETTLE distance within 1e-10 relative, every strict
  SHAKE constraint within `|d² − d0²| < 1e-4·d0²`; SETTLE keeps each water's
  centre of mass of the unconstrained update (unit test, 1e-12 Å).
- **C8 Energy conservation.** Na+ system, polarisation off, `bath_coupling`
  1e9 fs (effectively NVE), 99 Å cut-offs, 2000 steps of 1 fs from the same
  start, with three solver sets for the same constraint set (all C–H bonds
  and water): strict SHAKE/SHAKE, SHAKE(H)/SETTLE, LINCS(H)/SETTLE. For the
  linear-fit slope of total energy, |slope| ≤ 2·|slope_SHAKE| + 0.05
  kcal/mol/ps, and the detrended standard deviation ≤ 1.5× SHAKE's.
  Justification: identical constraint set; LINCS (1e-6) and SETTLE (exact)
  are at least as accurate as SHAKE (1e-4 on d²), so neither may degrade
  conservation materially; the factor and floor absorb the chaotic
  divergence of 2 ps samples.
- **C9 Analytic unit tests** ported from Q `dev`'s `test_settle.f90` and
  `test_lincs.f90`: SETTLE geometry and centre of mass, agreement with a
  converged SHAKE, selected-water list, impossible displacement reported;
  LINCS single constraint, pair and triple polynomials against the full
  expansion, coupled chain, initial projection, rotation-domain failure,
  adaptive refinement, non-finite candidate failure.
- **C10 Suite.** `cargo fmt --check`, `cargo clippy --workspace
  --all-targets -- -D warnings`, `cargo test --workspace` with
  `RUSTFEP_THREADS=1` and `=4` all pass.

## Results

Evaluated 2026-11-21 on the M4 laptop (Low Power Mode on; no timing claims
are made). Fixtures: `python3 scripts/reference/constraint_cases.py
/Users/davidararipe/projects/Q` (Q dev `74f4739c`, `1ba96fe8` reverted;
revision, revert-patch hash, compiler and flags in
`reference/system/constraints/cases.json`; 84 hashes added to
`reference/fixtures.sha256`, `verify_fixtures.py` passes).

| Criterion | Verdict | Evidence |
| --- | --- | --- |
| C1 Input | met | `constraints_oracle::echo_matches_q_dev` (switches, algorithms and per-solver counts equal Q dev's echo for all 14 cases); `tests/constraints_input.rs` (rule selection; both spellings, missing/unknown algorithm, bad logical, `constraint_rules main` with a dev key, `frozen`, minimisation, non-`HOH` solvent for SETTLE: all errors, no panic) |
| C2 Main unchanged | met | `shake_oracle`, `sphere_oracle --include-ignored`, `qdyn_oracle --include-ignored`, `dynamics_oracle --ignored` pass; full suite (C10) |
| C3 Strict SHAKE | met | `strict_shake_matches_q_dev`: run.en, run.dcd, final.re identical at λ = 1, 0.5, 0 |
| C4 SETTLE | met for the Na⁺ system; water-only **not met as written** | `settle_matches_q_dev` identical at the three λ. See deviation 1 |
| C5 LINCS | met, with the FEP set narrowed | `lincs_matches_q_dev`: default (LINCS/SETTLE) at three λ, LINCS solute, lower-case `lincs lincs`, restart: identical. See deviation 2 |
| C6 Threads | met | `thrombin_lincs_matches_q_dev` (2438 LINCS + 2988 SETTLE constraints) identical; `scripts/bench/constraint_threads.py`: exact mode identical to Q dev on 1–4 threads (lincs_water, default_h_l5, thrombin_lincs); fast mode identical across 1–4 threads; unit tests `lincs::tests::threaded_path_is_bit_identical`, `settle::tests::threaded_path_is_bit_identical`, `shake::tests::threaded_path_is_bit_identical` (Q main and strict rules) |
| C7 Satisfaction | met | `constraints_physics::constraints_hold_every_step`, 500 steps of 1 fs, worst over all steps: LINCS 8.5e-7 (LINCS/LINCS; ≤ 1e-6), SETTLE 4.0e-15 (≤ 1e-10), strict SHAKE `|d²−d0²|/d0²` 1.000e-4 rounded (strictly below 1e-4, as asserted); centre of mass: `settle::tests::geometry_and_center_of_mass` |
| C8 Conservation | met as written; weak evidence | see below |
| C9 Analytic | met | `lincs::tests` (13 tests: single, pair and triple polynomials, coupled chain, expansion order, orientation, rigid triangle, momentum, large chain, initial projection, rotation-domain failure, adaptive refinement, non-finite candidate) and `settle::tests` (geometry and COM, converged SHAKE, selected waters, impossible displacement) |
| C10 Suite | met | `cargo fmt --check` and `cargo clippy --workspace --all-targets -- -D warnings` clean; `cargo test --workspace` passes at `RUSTFEP_THREADS=1` and `=4` (101 tests each, 0 failed) |

**C3, Q dev against Q main.** With the same legacy-key input, Q dev's strict
SHAKE changes run.en, run.dcd and final.re relative to Q main
(`q_main_identical` false at all three λ in `cases.json`). So rustFEP's
`main` rules reproduce Q main `ebb00769` (C2) and its `dev` rules
reproduce Q dev `74f4739c` (C3); legacy inputs keep `main` rules unless
they say `constraint_rules dev`.

**C8.** 2000 steps of 1 fs, `bath_coupling` 1e9 fs: total-energy slope
134.0 (strict SHAKE), 180.3 (SHAKE(H)/SETTLE), 188.6 (LINCS(H)/SETTLE)
kcal/mol/ps; detrended SD 13.2, 14.6, 15.7 kcal/mol. Both bounds hold
(slope ≤ 2·134 + 0.05; SD ≤ 1.5·13.2). The SHAKE baseline itself is far from
conserving, so this shows only that LINCS and SETTLE are not worse than
SHAKE here. A follow-up run (1 ps per step size, not part of the criterion)
found a drift that does **not** shrink with the step size (SHAKE: 153, 169,
287 kcal/mol over 1 ps at 1, 0.5 and 0.25 fs; LINCS/SETTLE: 218, 137, 241).
It is therefore not integration error and not specific to a solver. It
comes from a term outside this feature (sphere restraints, the
excluded-atom thermostat or the temperature bookkeeping, unverified),
starting from unequilibrated topology coordinates. Open question below.

### Deviations from the criteria as written

1. **C4 water-only.** Q main and Q dev both crash (SIGSEGV when the step-5
   pair list is built) on the solute-free `water.top`, so there is no
   water-only reference. The unpatched Q dev build was instead run on
   `settle_shake_l5`: run.dcd is identical to the patched build, run.en and
   final.re are not (`1ba96fe8` changes the benzene's angle and torsion
   force rounding). So agreement with **unpatched** Q dev is not shown on
   any case; rustFEP matches the patched build only.
2. **C5 FEP constraints.** With both FEP `[shake_constraints]` appended
   to LINCS, Q dev itself stops in the initial velocity projection ("LINCS
   failed for constraint 4; maximum relative error = 2.1605E-04", on the
   synthetic 4.30–4.40 Å H7–H10 constraint). rustFEP
   stops with the same message (`lincs_failure_matches_q_dev`). The LINCS
   trajectory cases therefore use the C1–C2 FEP constraint only.

### Deviations from Q dev

- Q dev's rules apply only when the input asks for them (`constraint_rules
  dev`, or any dev-only key); without that, legacy inputs keep Q main's
  SHAKE (see Semantics).
- Minimisation under dev rules: see docs/minimise-constraints.md.
- Q's MPI LINCS (`lincs_mpi.f90`) is not ported as such; the threaded path
  is bit-identical to serial Q dev, which Q's MPI build is not required to
  be.
- Not reproduced: `1ba96fe8` (bonded singularity handling); reference
  builds revert it.

### Untested

- Periodic boxes with LINCS or SETTLE (code paths exist, as in Q; no
  fixture). The geometric-rule SPC system is covered (Na⁺), thrombin is
  arithmetic.
- Excluded atoms in SETTLE/LINCS degree-of-freedom accounting beyond what
  the sphere fixtures contain.
- The Metal path with dev constraint rules (constraints run on the CPU in
  every mode; not exercised with `RUSTFEP_METAL`).
- Long-run statistics (ΔG) with LINCS/SETTLE against Q dev replicas.

### Open question (answered)

- C8's baseline drift came from Q's water-polarisation restraint, which
  the C8 input left on by spelling the key `polarisation` (Q reads only
  `polarization`); Q main drifts identically. C8 is replaced by C8′ with
  the restraint off; see `docs/constraints-issues.md` (issue #11).

## Proposed goal.md rows

- [x] **Constraints (Q dev `74f4739c`)**: LINCS, SETTLE, strict SHAKE and
  their input keys; run.en/run.dcd/final.re bit-identical to Q dev
  (`1ba96fe8` reverted) on the Na⁺ sphere (three λ) and solvated thrombin,
  on 1–4 threads (`constraints_oracle`, `constraint_threads.py`).
- [x] Legacy inputs unchanged against Q main (`constraint_rules main` by
  default).
- [ ] Energy conservation with constraints on an equilibrated NVE start,
  with a Q reference (C8 baseline question).
