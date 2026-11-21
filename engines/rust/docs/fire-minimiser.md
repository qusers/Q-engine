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
`git archive`, see the amendment below): the Na⁺–benzene–SPC water sphere of the existing
`na_water_minimize` driver (3,418 atoms, 20 Å, λ = 0.5/0.5).

**Amendment (2026-11-21, before any P1–P3 evaluation).** A scratch run
showed that even the `minimize off` control differs from Q dev in the last
bits after 30 MD steps, while rustFEP is byte-identical to Q main on it.
The cause is Q dev `1ba96fe8` (QGPU singularity handling in the angle and
improper forces), which rustFEP does not have and which is not part of
this feature. The reference for P1–P3 is therefore Q dev `74f4739c2a`
with `1ba96fe8` reverted (the reverse of `git show 1ba96fe8 --
src/q6/md.f90`, applied cleanly), built by `fire_q_build.py <Q> ref`, plus
an inert dump of x and v right before and of x right after
`fire_minimize`. In P2, Q dev's MD also constrains the starting x and v
with its own SHAKE (`8fd45975`, `feat/lincs-settle`'s scope), so P2 starts
rustFEP's FIRE from Q dev's dumped pre-FIRE x and v and compares the
dumped post-FIRE x and the FIRE log, with MD velocities unchanged.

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

## Part 1 results

### A1: Q dev's FIRE against Bitzek et al. (2006) and FIRE 2.0 (2020)

Reviewed: `fire_minimize`, `fire_descend`, `fire_project_gradient`,
`fire_constrain_hydrogens`/`fire_release_hydrogens` (md.f90 at
`74f4739c2a`). Q dev implements the *original* FIRE of Bitzek et al.,
not FIRE 2.0.

| # | Item | Q dev | Paper | Class |
| --- | --- | --- | --- | --- |
| 1 | Parameters | N_min 5, f_inc 1.1, f_dec 0.5, α_start 0.1, f_α 0.99, Δt_max = 10 Δt_start (1 fs / 0.1 fs) | Bitzek's recommended values | equivalent |
| 2 | Step order | P = F·v from the new force and the old velocity; P > 0: count, then (after N_min) grow Δt and shrink α, then mix v ← (1−α)v + α\|v\|F̂; P ≤ 0: v = 0, Δt·f_dec, α = α_start; then one MD step | Bitzek: MD step, then the same F1–F4 | equivalent (Q's `iter == 1` → P = 1 only avoids a freeze from v = 0) |
| 3 | MD integrator | semi-implicit (symplectic) Euler with the true masses | Bitzek: any MD integrator; FIRE 2.0 recommends semi-implicit Euler, mixing after the velocity kick, and unit masses | design choice (documented in Q: SHAKE needs the true masses). Mixing before the kick is Bitzek's order; with non-uniform masses, F̂ is not the steepest-descent direction of the mass-weighted dynamics, which is only a heuristic loss |
| 4 | FIRE 2.0 elements | no N_delay grace period, no x ← x − ½Δt v backtracking on P ≤ 0, no P_neg limit; a Δt floor of 1e-4 fs instead of Δt_min | FIRE 2.0 | design choice (original FIRE) |
| 5 | Step cap | per-atom \|Δx\| ≤ `fire_maxmove` (0.1 Å), velocity rescaled to match | not in the papers (common practice, e.g. ASE's `maxstep`) | design choice; per-atom capping changes the direction of the step |
| 6 | Pair lists | rebuilt when any atom moved more than `fire_list_skin` (0.1 Å) since the last rebuild; Q's lists have no buffer, so a rebuild is a small jump in E | – | design choice (needed: the MD interval is far too coarse for FIRE steps) |
| 7 | Constraints | SHAKE after each step, v = (x_new − x_old)/Δt; bonds to hydrogen (non-Q) constrained in phase 2 | not covered by the papers | design choice. **Defect D2** below |
| 8 | Gradient projection | `fire_project_gradient`: a virtual step of at most 1e-4 Å through SHAKE, gradient recovered by dividing by the step | exact tangent projection needed for a constrained stopping rule | **defect D1** below |
| 9 | Convergence | RMS of the "projected" gradient over all 3N coordinates < `minimize_tolerance` | Bitzek: \|F\| small | design choice, but see D1 and D3 |
| 10 | NaN guard | NaN gradient components set to 0 silently | – | design choice; can hide a broken force (E is still printed) |
| 11 | Final report | after an unconverged run, `Energy after minimization` is the energy of the last evaluated point, but x was moved once more after it | – | reporting only |
| 12 | Velocities and polarisation | MD velocities and the water-polarisation shell state restored after FIRE (6e508556) | – | correct; equivalent to rustFEP's `minimize_reset_polarisation on` for the averages and additionally keeps a restart's `theta_corr` |

Defects:

- **D1 The gradient projection does almost nothing, and is noisy when it
  acts.** The virtual step is `s·winv·d` with `s ≤ 1e-6`, i.e. about
  1e-7·|d| Å, while SHAKE treats a bond as converged within
  |r² − r0²| < 1e-4·r0² (≈ 5e-5 Å on 1 Å). For ordinary forces SHAKE
  therefore makes no correction and the "projected" gradient is the raw
  gradient; when it does correct, it removes the whole residual within
  tolerance, which, divided by the tiny step, adds large spurious
  components. `scripts/reference/fire_projection_check.py` (a literal port
  of Q dev's SHAKE and projection on rigid TIP3P waters vs. the exact
  mass-weighted tangent projection): Q dev leaves 100 % of gradients
  unprojected at RMS F 1 and 10 kcal/mol/Å per atom, 79 % at 50; the
  relative error is about 0.6–0.8 (median) and up to 70× when the
  constraints are satisfied only to within SHAKE's tolerance. Consequence:
  with constraints, the printed "projected RMS force" still contains the
  constraint reactions, so the stopping rule (default 0.1 kcal/mol/Å)
  cannot be met in phase 2 of a solvated system; FIRE always runs
  `max_minimize_steps` there, and the printed F_rms can grow while the
  energy falls (Na⁺–water fixture, 200 steps: F_rms 12.1 → 18.4 while
  E goes from −664 to −11,570 kcal/mol). The minimised structure itself
  satisfies the constraints and has a lower energy, so this defect does
  not make the structure or the following MD wrong; it makes the
  convergence test and the printed force meaningless.
- **D2 SHAKE tolerance noise in FIRE's velocities.** After SHAKE, FIRE sets
  v = (x_new − x_old)/Δt. A bond-length residual of up to tol·b0/2 that
  changes between steps contributes up to 2.3e-3 Å per internal time unit
  at Δt = 1 fs, comparable to a hydrogen's velocity gain under
  10 kcal/mol/Å at the starting Δt = 0.1 fs, and 10–10⁴× larger after
  repeated F4 cuts. This noise enters P = F·v and can trigger spurious
  freezes. It costs efficiency, not correctness.
- **D3 `minimize_freeze_qatoms` is not a clean freeze.** Frozen Q-atoms keep
  contributing their gradient to the RMS force (the stopping rule may be
  unreachable), their `xx` holds the projection's trial position rather
  than x, and a frozen Q-atom inside an MD constraint (e.g. `shake_hydrogens
  on`) is moved by SHAKE because its inverse mass is not zero. With
  QligFEP's default (`shake_hydrogens off`, Q-atoms not in the hydrogen
  group) only the first point applies.

If ported, D1–D3 are reproduced faithfully (bit-identity with Q dev) and
flagged in the code and the log documentation.
