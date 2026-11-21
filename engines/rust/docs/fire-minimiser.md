# FIRE minimiser (Q dev) and the removal of `excluded_thermostat frozen`

Branch `feat/fire-minimiser`. Reference for this feature only: Q branch
`dev` at `74f4739c2acb502dab698df8d50c74b91452438d`
(`FIRE_REVISION` in `scripts/reference/q_revision.py`); everything else in
rustFEP stays on Q `main` `ebb00769`. Q binaries are built from
`git archive` by `scripts/reference/fire_q_build.py` (reference flags of
`qdyn_reference.py`; Q dev unmodified, plus a trace-only variant of Q dev
and of Q main that logs `E%potential` and the raw gradient RMS per
`pot_energy` call when `Q_TRACE` is set).

Relevant Q dev commits: `1cddd95c` (FIRE introduced as the default
minimiser), `1a392a18` (QligFEP: FIRE opt-in in the templates; qdyn's
default stays FIRE), `6e508556` (water-polarisation state preserved across
FIRE), `e47d5f17` (FIRE gradients projected onto the constraints; SCAAS
`fix_shell` active in the bonded-only phase, which also changes Q dev's
steepest descent), `344d17cc` (frozen option removed).

## Part 1: analysis criteria (written and committed before any measurement)

Inputs: the T11 thrombin 1a→1c QligFEP inputs (`setupFEP` output, see
docs/overnight-plan.md T11; copied read-only from the main checkout's
`build/audit/sample/setup/{1.water,2.protein}/FEP_1a_1c/inputfiles`),
eq1 as generated (25 Å sphere, `shake_solvent on`, `shake_hydrogens off`,
sequence and distance restraints, λ = 0.5/0.5, 1,000 iterations per
minimiser phase, tolerance 0.1, then 5,000 MD steps of 0.2 fs at 1 K),
`SEED_VAR` → 2924 (and 2925 for the unperturbed legs).

Minimisers compared (each followed by the same eq1 dynamics):

| Label | Program | Setting |
| --- | --- | --- |
| `none` | Q dev | `minimize off` |
| `sd_main` | Q main | `minimize on` (steepest descent; rustFEP's current minimiser, bit-identical to it) |
| `sd_main_reset` | rustFEP `main` (exact mode, 1 thread) | as `sd_main` plus `minimize_reset_polarisation on` (rustFEP's recommended setting) |
| `sd_dev` | Q dev | `minimize_method SD` |
| `fire` | Q dev | `minimize on` (FIRE is Q dev's default) |
| `fire_freeze` | Q dev | FIRE with `minimize_freeze_qatoms on` |

Cases: `water` and `protein` legs unperturbed (seeds 2924 and 2925);
`protein` with each of three stresses (seed 2924):
`noise` (Gaussian noise σ = 0.25 Å on every coordinate of every solute
atom, rng seed 7, starting restart written from the topology coordinates),
`clash` (the water whose oxygen is nearest to any Q-atom heavy atom is
translated rigidly so that its oxygen is 1.0 Å from that atom), and
`shake_h` (`shake_hydrogens on`, QligFEP dev's protocol with minimisation).

Criteria. "FIRE" below means `fire`; `fire_freeze` is reported.

- **A1 Correctness of the implementation.** Q dev's `fire_descend`,
  `fire_project_gradient`, `fire_constrain_hydrogens` and `fire_minimize`
  are reviewed line by line against Bitzek et al., PRL 97, 170201 (2006)
  and Guénolé et al., Comput. Mater. Sci. 175, 109584 (2020) (FIRE 2.0).
  Every deviation is listed and classified as *equivalent*, *documented
  design choice* or *defect* (gives wrong results, or a stopping rule that
  cannot be met). Met when the review is written; any defect is reported
  and, if FIRE is ported, ported faithfully and flagged.
- **A2 Energy reached per force evaluation.** From the traces: the full
  potential energy (Q's `E%potential`, step-0 energy summary of eq1 at the
  minimised coordinates) and the number of `pot_energy` calls each
  minimiser used, and the full-potential curve over phase 2 at 50, 100,
  250, 500 and 1,000 calls. FIRE is *more efficient* if, on both legs, its
  minimised energy is lower than `sd_main`'s with no more calls.
- **A3 Robustness.** In every case (including `noise`, `clash`,
  `shake_h`), FIRE completes the minimisation without a non-finite energy,
  a SHAKE failure or an abort, and ends with a finite potential lower than
  the starting one; the restraint energies (sequence, distance, shell) at
  step 0 are reported. FIRE is *at least as robust* if it completes every
  case that `sd_main` completes.
- **A4 Effect on the subsequent equilibration.** For each run: whether
  eq1 (5,000 steps) completes, SHAKE failures, the maximum `Ttot` printed
  over eq1 and over its first 500 steps, and the water-polarisation
  restraint energy at steps 95 and 100. FIRE is *not worse* if every eq1
  after FIRE completes and, case by case, its maximum `Ttot` does not
  exceed that of `sd_main_reset` by more than 10 % or 1 K, whichever is
  larger.

**Verdict rule.** Positive (port) if A1 finds no defect that makes the
minimised structure or the following MD wrong, FIRE is more efficient
(A2), at least as robust (A3) and not worse (A4). Otherwise negative (no
port). Mixed outcomes are stated as such; the conservative reading
(no port) applies to a criterion that is not met.

Command: `python3 scripts/reference/fire_analysis.py run` then
`python3 scripts/reference/fire_analysis.py report` (results in
`docs/results/fire-analysis.md`).

## Part 2a: removal of `excluded_thermostat frozen` (criteria, written before the change)

Q dev `344d17cc` drops the option: `initialize` prints
`>>> ERROR: excluded_thermostat must be separate, none or legacy.` and
stops, so an input that Q main accepted (`frozen`, any case) is now
rejected; `separate`, `none`, `legacy` and the default are unchanged, and
the frozen code paths (zero inverse mass, zeroed velocities, SHAKE skipping
pairs of two frozen atoms) are gone. This changes the input contract, so it
is ported.

- **F1** rustFEP rejects `excluded_thermostat frozen` (any case) with
  Q dev's message, checked against Q dev itself on the corpus input
  `synthetic_excluded_thermostat_frozen_upper` (Q dev `74f4739c2a` prints
  the message and terminates abnormally; verified 2026-11-21).
- **F2** The input oracle (`tests/input_oracle.rs`, Q main's corpus) passes
  with exactly one documented deviation from Q main: that corpus input,
  which Q main accepts and Q dev rejects. Every other input is unchanged.
- **F3** The full default suite passes and every existing oracle stays
  bit-identical (no fixture uses `frozen`; the SHAKE skip was reachable
  only with zero inverse masses).

## Part 2: port of FIRE (criteria, written before the port is evaluated)

Applies only if the Part 1 verdict is positive. rustFEP keeps Q main as
its reference everywhere else, so the port is opt-in: `minimize_method
FIRE` selects FIRE; without `minimize_method`, `minimize on` keeps Q main's
steepest descent (Q dev would run FIRE), and `minimize_method SD` also runs
Q main's steepest descent (Q dev's SD additionally keeps `fix_shell` in
phase 1, e47d5f17). Both are documented deviations: changing the default
would change every existing minimisation oracle. Keywords as Q dev:
`minimize_method` (`FIRE`, `SD`, `STEEPEST_DESCENT`, any case; anything
else is rejected), `minimize_freeze_qatoms`, `fire_dt_start`, `fire_dt_max`,
`fire_nmin`, `fire_maxmove`, `fire_list_skin` (read only with `minimize
on`, the FIRE settings only with FIRE), Q dev's defaults.

Fixtures (`reference/system/fire/`, generated by
`scripts/reference/fire_fixtures.py` from Q dev `74f4739c2a` built from
`git archive`): the Na⁺–benzene–SPC water sphere of the existing
`na_water_minimize` driver (3,418 atoms, 20 Å, λ = 0.5/0.5).

- **P1 Driver, bit-identical.** `minimize_method FIRE`, 200 steps per
  phase, then 30 MD steps without MD constraints (phase 2 still SHAKEs
  every water O–H/H–H bond, so `shake_q_dev` and the gradient projection
  run): rustFEP's energy file and final restart (exact mode) are
  byte-identical to unmodified Q dev's. Control: the same input with
  `minimize off` is byte-identical too, so the MD after the minimisation
  follows the same code path in both programs.
- **P2 Minimisation with MD constraints, bit-identical.** Same system with
  `shake_solvent on` and `minimize_freeze_qatoms on`: the coordinates right
  after `fire_minimize` (dumped at full precision by a trace build of Q dev
  that adds no arithmetic) are bit-identical to rustFEP's. The MD after it
  is not compared: Q dev's dynamics SHAKE differs from Q main's (that port
  belongs to `feat/lincs-settle`).
- **P3 Log.** rustFEP prints Q dev's FIRE block (from `Fast inertial…` to
  the last `Pair list rebuilds` line) identically to Q dev's stdout in P1
  and P2.
- **P4 Input.** `minimize_method` parsing and defaults as stated above,
  unit-tested; an unknown method is rejected with Q dev's wording.
- **P5 Threads and suite.** P1 and P2 hold with `RUSTFEP_THREADS=1` and
  `4` (exact mode); the full default suite passes at both thread counts;
  existing oracles stay bit-identical (the default minimiser is
  unchanged).
- **P6 Scope.** LINCS and SETTLE projection are not ported (no LINCS or
  SETTLE in rustFEP yet); `fire_apply_constraints` is the hook for
  `feat/lincs-settle`, which must run LINCS, SETTLE, then SHAKE as Q dev's
  `apply_constraints` does.
