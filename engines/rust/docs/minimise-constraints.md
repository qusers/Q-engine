# Minimisers with LINCS/SETTLE; one strict SHAKE

Branch `fix/minimise-constraints`, from main `9064df9`. Task: the FIRE
minimiser (`md/fire.rs`) and steepest descent (`md/minimize.rs`) under Q
dev's constraint rules (LINCS, SETTLE, strict SHAKE; [specifications/lincs-settle.md](../../../specifications/lincs-settle.md)),
and the duplicate strict SHAKE of PRs #5 and #14.

## References

- Q `dev` `74f4739c2acb502dab698df8d50c74b91452438d` (`DEV_REVISION` =
  `FIRE_REVISION`), `src/q6/md.f90`. Line numbers below are of that file
  (`git show 74f4739c:src/q6/md.f90`).
- The FIRE oracle, as decided for the FIRE fix (issue #12): Q dev
  `74f4739c` +
  [`reference/q6/fire-constraint-projection.patch`](../reference/q6/fire-constraint-projection.patch)
  (local commit `3932ff16`, not upstream), `1ba96fe8` reverted, inert
  `Q_FIRE_DUMP` hook: `build/fire-fix/qfix_ref`, built from `git archive`
  by `python3 scripts/reference/fire_q_build.py <Q> fix`. The patch
  changes only FIRE routines and stores the LINCS pairs in `init_lincs`
  (no arithmetic outside FIRE), so the same binary is also the steepest
  descent and MD oracle for Q dev's rules.
- Q dev's own (uncorrected) FIRE, for item A only: `build/fire/qdev_ref`
  (`fire_q_build.py <Q> ref`: the pin, `1ba96fe8` reverted, dump hook).
- QGPU `feature/qgpu` `0d616a7c` (`QGPU_CONSTRAINTS_REVISION`) as second
  reference where the Fortran is ambiguous.

## A. What Q dev does when it minimises with LINCS/SETTLE

Setup order (`qdyn.f90` lines 97–106): `init_constraints` (LINCS claims
its bonds, then SETTLE every solvent bond, then `init_shake` the rest;
the initial LINCS projection of x, md.f90 2903–2963), `shrink_topology`,
then, with new velocities, `initial_shaking` (3268–3285). The
minimisation runs at the start of `md_run` (5478–5665), after all of that.

**Steepest descent** (`minimize_method SD`, 5482–5665). Two phases, at
most `max_minimize_steps` force calls each: bonded terms plus the SCAAS
`fix_shell` restraint (phase 1; `pot_energy` 16090–16095, commit
`e47d5f17`; Q main has no `fix_shell` in phase 1), then the full force
field with a ±1000 kcal/mol/Å force cap. Each step moves every **non-Q
solute atom** by `−step·winv·d`, capped at 0.1 Å per coordinate
(5537–5555, 5629–5647). Q-atoms and all solvent atoms never move. **No
constraint solver is called** (no `apply_constraints`, no projection), for
any solver. Consequences:
- constraints whose atoms are all solvent or Q-atoms (SETTLE waters,
  solvent SHAKE/LINCS, a Q–Q FEP constraint) stay exactly as they were:
  sound;
- a constraint with a mobile (non-Q solute) atom — LINCS or SHAKE on
  bonds to hydrogen (`constrain_hydrogens`), on all solute bonds
  (`constrain_solute`), or an FEP `[shake_constraints]` pair with a
  non-Q atom — is **not held**. Its bond term was removed from the force
  field when the solver claimed it, so the atom moves with no restoring
  force at all. The MD that follows then starts LINCS/SHAKE from a
  reference that violates its constraints (`apply_dynamics_constraints`
  3230–3265, `xx` = the minimised x). This is unsound (Q main has the
  same defect with SHAKE, I2 of the FIRE fix).

**FIRE** (`minimize_method FIRE`, Q dev's default; `fire_minimize`
5028–5108, `fire_descend` 5152–5371). Every atom moves. At the start of
each phase and after every step, `apply_constraints` (3176–3227) runs
LINCS (from the reference x of the previous step), then SETTLE, then
SHAKE (strict rule), exactly as in MD; velocities are then
`(x − x_old)/Δt`. Phase 2 adds, as one extra SHAKE group, every bond with
`cod > 0` that has no Q-atom and at least one light atom
(`fire_constrain_hydrogens` 4914–5000). LINCS and SETTLE set `cod = −1`
on the bonds they claim (`init_lincs` 3015, `init_settle` 3151), so the
extra group never duplicates them; it duplicates nothing SHAKE owns
either (`init_shake` sets `cod = −1` too, 2806). So **Q dev's FIRE does hold
LINCS and SETTLE constraints**, with the same solvers as MD. Its gradient
projection (`fire_project_gradient` 5112–5148) pushes a virtual step of
≤ 1e-4 Å through `apply_constraints` (LINCS, SETTLE and SHAKE); with
LINCS/SETTLE this is defect D1 of [specifications/fire-minimiser.md](../../../specifications/fire-minimiser.md) in a different form:
LINCS (relative tolerance 1e-6, failure above 1e-4) and SETTLE (exact)
do act on a tiny step, but LINCS's error and the rounding of SETTLE's
closed form, divided by a step of ~1e-7 Å, still put noise into the
"projected" gradient. Not reproduced (user decision: FIRE is corrected
only).

**Patched Q dev** (the oracle) replaces that projection by the exact one
over the rows of every active solver: LINCS pairs in LINCS order, three
rows per SETTLE water (O–H1, O–H2, H1–H2), then SHAKE in molecule order
(`fire_constraint_rows`), and adds the RATTLE velocity projection after
`apply_constraints`. With `minimize_freeze_qatoms`, a Q-atom in a LINCS
constraint or a SETTLE water stops the run ("minimize_freeze_qatoms: a
Q-atom is in a LINCS constraint (use SHAKE)" / "... in a SETTLE water
(use SHAKE)"): those solvers fix their masses at setup.

**QGPU.** Not needed as a tie-breaker: the Fortran is unambiguous on
every point above (which solver, in which order, at which call site).

**rustFEP before this branch.** Any `minimize on` under dev rules was
rejected (`input.rs`), so FIRE's SHAKE-only constraint handling was
never reached with LINCS/SETTLE; but nothing held LINCS/SETTLE in FIRE,
so lifting the refusal alone would have been wrong.

## Decisions (written before implementation)

1. **Minimisation under dev rules is allowed.** Without `minimize_method`
   it runs FIRE, Q dev's default (an input using dev-only keys means what
   it means to Q dev). Under main rules nothing changes (Q main's
   steepest descent unless `minimize_method FIRE`).
2. **FIRE** calls the system's `apply_constraints` order (LINCS, SETTLE,
   strict SHAKE over the MD set plus the phase-2 hydrogen group) and
   projects onto the rows of all three solvers, as patched Q dev. Frozen
   Q-atoms in a LINCS constraint or SETTLE water: error with patched Q
   dev's message.
3. **Steepest descent under dev rules** is Q dev's (phase-1 `fix_shell`),
   bit-identical to it, when every constraint has only immobile atoms
   (solvent or Q-atoms). Otherwise rustFEP **refuses** before the
   minimisation: `steepest descent does not hold constraints on moving
   solute atoms (<n> LINCS, <m> SHAKE); use minimize_method FIRE`.
   Reason: Q dev leaves those constraints unheld with their bond terms
   removed (above); holding them would be a new algorithm without an
   oracle, and FIRE already does it correctly. Q main's steepest descent
   (main rules) is unchanged, including its `shake_hydrogens` defect:
   existing oracles must stay bit-identical.
4. **One strict SHAKE.** `shake_q_dev` and `Shake::shake_molecule_strict`
   implement Q dev's `shake` (17226–17345) with the same arithmetic; they
   differ only in the error text, the iteration count returned, and a
   `winv(i)+winv(j) == 0` skip in the latter that no finite mass reaches.
   One per-molecule routine remains; FIRE and MD both call it.

## Acceptance criteria (written and committed before evaluation)

Fixtures: `scripts/reference/minconstr_cases.py` writes
`reference/system/minconstr/` from `qfix_ref` (revision, patch hashes,
compiler and flags in `cases.json`; hashes in `reference/fixtures.sha256`).
Constraint sets (dev keys, `constrain_solvent on`): `shake` = `SHAKE
SHAKE`, `lincs` = `LINCS SHAKE` (LINCS solute, SHAKE the rest), `settle`
= `SHAKE SETTLE`, `lincs_settle` = `LINCS SETTLE`; each with
`constrain_hydrogens off` and `on` (`_h`).

Systems: **Na** = the Na⁺–benzene–SPC sphere
(`sphere/na_water_shake_constraints.top`), λ = 0.5/0.5; FIRE cases use
its FEP file with the C1–C2 `[shake_constraints]` only (the H7–H10 one
makes Q dev's LINCS fail, [specifications/lincs-settle.md](../../../specifications/lincs-settle.md) deviation 2), SD cases
`sphere/na_water_minimize.fep` (no FEP constraints). **Thrombin** =
`solvated/thrombin.top` + `thrombin_mid.fep` from
`qdyn/thrombin_seed/final.re`, new velocities, as `thrombin_lincs` of
[specifications/lincs-settle.md](../../../specifications/lincs-settle.md).

- **M1 FIRE = patched Q dev, bit-identical.** Na: the 8 FIRE cases
  (200 steps per phase, then 30 MD steps of 0.5 fs): run.en and final.re
  byte-identical, FIRE log block identical. Thrombin: the 8 FIRE cases
  with 40 steps per phase and 10 MD steps: the same. Reason for
  bit-identity: the corrected FIRE is already bit-identical to patched Q
  dev with SHAKE (`fire_oracle`), and LINCS/SETTLE are bit-identical to Q
  dev in MD (`constraints_oracle`).
- **M2 Steepest descent under dev rules = Q dev, bit-identical.** Na
  (8 steps per phase, 30 MD steps; minimize_tolerance as
  `na_water_minimize_driver`) and thrombin (40 steps per phase, 10 MD
  steps), sets `shake`, `settle`, `lincs` with `LINCS LINCS` in place of
  `LINCS SHAKE` (solvent LINCS; `LINCS SHAKE` without hydrogens has no
  LINCS constraint) and `lincs_settle`, hydrogens off: run.en and
  final.re byte-identical.
- **M3 Steepest descent refusal.** Every `_h` set (and a solute-LINCS set)
  under SD is refused by rustFEP with the message of decision 3, before
  any output is written (test). For each refused Na case, Q dev's actual
  behaviour is recorded in `cases.json`: whether it terminates normally,
  the largest relative constraint violation of the minimised structure
  (from the `.post` dump) and the first MD temperature, as evidence for
  the refusal.
- **M4 Every constraint held during FIRE.** For every accepted FIRE step
  of the Na and thrombin `_h` cases (all solvers present), the largest
  violation after `apply_constraints`, per solver: LINCS relative length
  error ≤ 1e-6 (Q's LINCS tolerance; failure is 1e-4); SETTLE relative
  error ≤ 1e-10 (exact solver; as C7 of lincs-settle.md); strict SHAKE
  |d² − d0²| < 1e-4·d0² (its convergence rule). Also the minimised
  structure handed to MD satisfies the same bounds.
- **M5 Follow-on MD.** In every M1 case the MD after FIRE runs its steps
  without a constraint failure (implied by M1, and checked by rustFEP's
  own run in the test), and for Na `lincs_settle_h` 500 MD steps of 1 fs
  after FIRE complete with no constraint failure and every constraint
  within the M4 bounds after each step.
- **M6 Frozen Q-atoms.** `minimize_freeze_qatoms on` with a Q-atom in a
  LINCS constraint: rustFEP stops with patched Q dev's message (Q dev
  checked on the same input, message recorded). With SHAKE-only
  constraints the existing `fire_oracle` (`na_water_fire_shake`) still
  passes.
- **M7 Existing behaviour unchanged.** `fire_oracle`, `fire_fix`,
  `constraints_oracle`, `constraints_physics`, `shake_oracle`,
  `sphere_oracle`, `qdyn_oracle` and every other existing test pass with
  unchanged fixtures (the default suite and `--include-ignored`).
- **M8 One strict SHAKE (item D).** `shake_q_dev` is gone; FIRE and MD
  call one strict routine; M7 holds (both PRs' oracles bit-identical).
- **M9 Threads and restart (item E).** M1 and M2 hold with
  `RUSTFEP_THREADS=1` and `4` (exact mode). Restart: Na
  `fire_lincs_settle_h_restart` and thrombin `fire_lincs_settle_h_restart`
  start from the corresponding M1 case's final.re without new velocities
  and run FIRE again (as M1) then MD: byte-identical to patched Q dev at
  both thread counts.
- **M10 Suite.** `cargo fmt --all --check`, `cargo clippy --workspace
  --all-targets -- -D warnings`, `cargo test --workspace` at
  `RUSTFEP_THREADS=1` and `4`, `cargo test --workspace --release --
  --include-ignored`, `python3 scripts/reference/verify_fixtures.py`,
  `scripts/python/test.sh`.

### Amendment 1 (2026-11-22, after the first M4 evaluation, before the fix is evaluated)

The first run of `minconstr_oracle` (rustFEP then bit-identical to patched
Q dev in every case, including the two below) failed M4 on `na_fire_lincs`:
LINCS relative error 5.87e-5 in phase 2, above LINCS's tolerance 1e-6
(Q's fatal threshold is 1e-4, so Q continues silently). Cause, from the
Fortran: `apply_constraints` (3176–3227) runs LINCS, then SETTLE, then
SHAKE, each once. Under Q dev's rules the three sets never share an atom
in MD, but FIRE's phase-2 hydrogen group (`fire_constrain_hydrogens`) adds
every bond to hydrogen that LINCS did not claim. With `LINCS` owning
only the FEP C1–C2 constraint (`constrain_hydrogens off`), the group SHAKEs
C1–H and C2–H; SHAKE runs after LINCS and moves C1/C2 again, so C1–C2 is
left at SHAKE-level accuracy, not LINCS's. Affected fixtures:
`na_fire_lincs` and `na_fire_lincs_settle` (all other cases have no
shared atom: with `constrain_hydrogens on` LINCS owns the hydrogen bonds;
thrombin has no FEP constraint).

Fix (rustFEP only; Q dev and the local patch unchanged): after SHAKE, if
LINCS's largest relative error exceeds its tolerance (1e-6), LINCS and
then SHAKE are applied again (same reference positions), at most 100
rounds; if LINCS still exceeds its tolerance, FIRE stops with an error.
Without a shared atom LINCS's error is unchanged by SHAKE, so no extra
round runs and the arithmetic is Q's.

Criteria changed accordingly (M1, M4 otherwise unchanged):
- **M1′** bit-identical to patched Q dev for every FIRE case except
  `na_fire_lincs` and `na_fire_lincs_settle`. For those two (deliberate
  deviation): FIRE completes, the MD after it completes, M4 holds, and the
  phase-2 "Energy after minimization" is within 1 % of Q's. Justification
  for 1 %: the two programs run the same algorithm and differ by
  constraint corrections of order 1e-4 Å; FIRE's path (freezes, Δt) can
  amplify such differences, so only agreement of the reached energy is
  meaningful, and 200 unconverged steps leave a few-percent spread at most.
- **M9′** the Na restart case starts from rustFEP's own
  `na_fire_lincs_settle_h` output, which is not affected (no shared atom),
  so M9 is unchanged.

### Amendment 2 (2026-11-22, after the evaluation of amendment 1's fix, before the extended fix is evaluated)

With amendment 1's fix, `na_fire_lincs` and `na_fire_lincs_settle` met
M1′ and M4, but `na_fire_settle` (still bit-identical to patched Q dev)
failed M4: strict SHAKE |d² − d0²|/d0² = 1.75e-4 in phase 2. Same root
cause inside SHAKE: Q dev's `shake` (17226–17345) checks convergence per
group, and FIRE's hydrogen group is one extra group appended after the MD
groups. When an MD group (here the solute group holding the FEP C1–C2
constraint) shares atoms with it, SHAKE-ing the hydrogen group undoes the
MD group's convergence and nothing rechecks it. Q dev's comment in
`fire_constrain_hydrogens` ("SHAKE only uses the grouping to bound its
iteration") does not hold when groups share atoms. Affected: every FIRE
case where an FEP `[shake_constraints]` pair is not owned by LINCS
together with the bonds to hydrogen, i.e. `na_fire_shake` and
`na_fire_settle` in addition to amendment 1's two cases.

Extended fix: after `apply_constraints`, while LINCS exceeds its tolerance
**or any SHAKE constraint of FIRE's set violates |d² − d0²| < 1e-4·d0²**
(checked over all groups), LINCS (if active) and SHAKE are applied again,
at most 100 rounds, else FIRE stops with an error. Without shared atoms
the check passes at once and the arithmetic stays Q's.

M1′ is extended to these four cases (`na_fire_shake`, `na_fire_settle`,
`na_fire_lincs`, `na_fire_lincs_settle`) with the same tolerance
(minimised energy within 1 % of Q's, completion, M4); all other cases stay
bit-identical.

## Results

Evaluated 2026-11-22 on the shared M4 laptop (no timing claims). Fixtures:
`python3 scripts/bench/locked.py python3 scripts/reference/minconstr_cases.py`
(Q binaries from `fire_q_build.py <Q> fix` and `<Q> ref`; revision, patch
hash, binary hashes, compiler and flags in
`reference/system/minconstr/cases.json`; 99 hashes in
`reference/fixtures.sha256`). Test: `crates/rustfep/tests/minconstr_oracle.rs`.

| Criterion | Verdict | Evidence |
| --- | --- | --- |
| M1/M1′ FIRE = patched Q dev | met | `na_fire_matches_q`, `thrombin_matches_q`, `na_fire_lincs_settle_h_matches_q`: run.en, final.re and the FIRE log block byte-identical for `na_fire_{shake,lincs,settle,lincs_settle}_h`, the Na restart, and all 8 thrombin FIRE cases plus the thrombin restart. The four shared-atom cases (amendments 1–2) deviate on purpose; their minimised energies are within 1.1e-5–1.2e-5 relative of Q's (`na_fire_shake` equal to the printed digits), FIRE and the 30 MD steps complete, and M4 holds |
| M2 SD under dev rules = Q dev | met | `na_sd_matches_q` (4 Na cases), `thrombin_matches_q` (4 thrombin cases): run.en and final.re byte-identical |
| M3 SD refusal | met | `sd_refuses_unheld_constraints`: the four `_h` sets are refused (6 LINCS or 6 SHAKE constraints named), no output written. Q dev on the same inputs (records in `cases.json`): it finishes, but the minimised structure has bonds to hydrogen stretched by 35.7 % (largest relative error vs. bnd0, all four sets; computed from the steps-0 restart) and the MD that follows reaches T_tot 860.5 K, against 238–239 K after FIRE on the same system |
| M4 constraints held in FIRE | met (after amendments 1–2) | logged maxima per phase in every FIRE case: LINCS ≤ 9.97e-7, SETTLE ≤ 8.7e-15, strict SHAKE < 1e-4. Before the fix (= Q dev): LINCS 5.87e-5 (`na_fire_lincs`), SHAKE 1.75e-4 (`na_fire_settle`) |
| M5 follow-on MD | met | every M1 case runs its MD (30 or 10 steps) without a constraint failure; `md_after_fire_holds_constraints`: Na LINCS(H)/SETTLE, FIRE then 500 MD steps of 1 fs, worst LINCS 6.8e-9, SETTLE 3.8e-15, max T_tot 287.9 K |
| M6 frozen Q-atoms | met | `freeze_with_lincs_stops_as_q` (thrombin, LINCS on the ligand's bonds to hydrogen): same message as patched Q dev ("minimize_freeze_qatoms: a Q-atom is in a LINCS constraint (use SHAKE)"); `fire_oracle` (`na_water_fire_shake`) still passes |
| M7 existing behaviour | met | `fire_oracle`, `fire_fix`, `constraints_oracle`, `constraints_physics`, `shake_oracle` with `--include-ignored` pass on unchanged fixtures; full suites below |
| M8 one strict SHAKE (item D) | met | commit `c274a30`: `shake_q_dev` removed, `shake::strict_molecule` used by MD and FIRE; the oracles of PR #5 (`constraints_oracle`, `constraints_physics`) and PR #14 (`fire_oracle`, `fire_fix`, including the C6 thread digest) stay bit-identical |
| M9 threads and restart (item E) | met | `minconstr_oracle -- --include-ignored` passes at `RUSTFEP_THREADS=1` and `4`; the four shared-atom cases give byte-identical run.en/final.re at 1 and 4 threads (checked by `cmp`); restarts `na_fire_lincs_settle_h_restart`, `thr_fire_lincs_settle_h_restart` (FIRE again from the minimised and equilibrated restart, then MD) byte-identical to Q at both |
| M10 suite | met, with one note | `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings` clean; `cargo test --workspace` at 1 and 4 threads: 143 passed, 0 failed, 26 ignored each; `cargo test --workspace --release -- --include-ignored`: 169 passed, 0 failed; `scripts/python/test.sh`: 22 passed; `verify_fixtures.py`: all 7,297 listed fixtures match, but it exits non-zero on another agent's unlisted `softcore-constraints/` files in the shared fixture directory. After merging main `ee2f5f8` (PR #19): `scripts/check.sh` fmt and clippy (incl. rustfep-py) pass, `fixtures` stops only on those foreign files, and `scripts/check.sh debug release python` passes (169 tests × 3 passes, 0 failed; 22 Python tests); `scripts/ci/fixture_free.py` passes on a `git archive HEAD` export (50 passed, 119 failed with the missing-fixture panic, as listed) |

### Item A in brief

- Q dev's steepest descent holds no constraint at all. It is sound only because
  it never moves solvent or Q-atoms. With constraints on moving solute
  atoms it is unsound (M3 numbers above). rustFEP refuses those inputs.
- Q dev's FIRE (unpatched and patched) holds LINCS and SETTLE with the
  same solvers as MD. Its uncorrected projection is defect D1 of
  [specifications/fire-minimiser.md](../../../specifications/fire-minimiser.md); on Na with constraints on bonds to hydrogen, unpatched Q
  dev's FIRE completes but phase 2 ends at a "projected" RMS force of 18.3
  (SHAKE, LINCS solute) or 0.87 (SETTLE) kcal/mol/Å (records in
  `cases.json`). It is not reproduced.
- New, in both Q dev and patched Q dev: when FIRE's phase-2 hydrogen group
  shares atoms with a LINCS constraint or another SHAKE group, one pass of
  `apply_constraints` leaves the earlier constraints violated (LINCS
  5.9e-5 vs. its 1e-6 tolerance; SHAKE 1.75e-4 vs. 1e-4). This only
  happens with FEP `[shake_constraints]` that are not owned together with
  the bonds to hydrogen. rustFEP fixes it (amendments 1–2); the local Q
  patch is not changed (not in scope).

### Deviations from Q

- The four shared-atom FIRE cases (above).
- Steepest descent under dev rules is refused when it would leave
  constraints unheld (Q dev runs it).
- Without `minimize_method`, dev rules run FIRE (Q dev's default) and main
  rules keep Q main's steepest descent (unchanged).
- Q main's steepest descent under main rules keeps its `shake_hydrogens`
  defect (I2 of the FIRE fix): existing oracles stay bit-identical.

### Untested

- Periodic boxes with minimisation and LINCS/SETTLE (no fixture).
- Geometric vs. arithmetic LJ: Na is geometric, thrombin arithmetic; both
  covered, but only one system each.
- `minimize_freeze_qatoms` with a Q-atom in a SETTLE water: the check
  exists (patched Q dev's message) but no input exercises it.
- The Metal path with minimisation under dev rules.
- Free energies after minimisation with LINCS/SETTLE.

## Validation status

- [x] FIRE and steepest descent under Q dev's constraint rules (LINCS,
  SETTLE, strict SHAKE): bit-identical to Q dev `74f4739c` + the local FIRE
  patch on the Na⁺ sphere and solvated thrombin, 1 and 4 threads, restarts
  (`minconstr_oracle`); every constraint held after every FIRE step, also
  where Q dev's single constraint pass is not (docs/minimise-constraints.md).
- [x] Steepest descent that would leave LINCS/SHAKE constraints on moving
  atoms unheld is refused (Q dev runs it and the MD after it reaches 860 K
  on the Na⁺ test).
- [x] One strict SHAKE implementation for MD and FIRE.
