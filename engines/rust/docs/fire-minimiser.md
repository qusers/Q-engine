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

### A2–A4: measurements

Full tables: [results/fire-analysis.md](results/fire-analysis.md)
(`FIRE_ANALYSIS_OUT=build/fire/analysis2 python3
scripts/reference/fire_analysis.py run --skip-done --no-lock --jobs 4`
under `scripts/bench/locked.py`, then `… report`; 42 runs, protocol as
committed). T is converted from the printed kinetic energy with the
`sd_main_reset` run's Temp/Ukin ratio (for `protein_clash` that run
failed, so the `protein_s2924` ratio is used, same system).

**A2 (energy per force call): met.** Full potential at step 0 after the
minimisation, and `pot_energy` calls (phase 1 + phase 2):

| Case | `sd_main` | `fire` |
| --- | --- | --- |
| water_s2924 | −730.56 (1000+1000) | −22,721.19 (54+1000) |
| water_s2925 | −730.56 (1000+1000) | −22,772.04 (54+1000) |
| protein_s2924 | −35.57 (1000+1000) | −14,090.43 (424+1000) |
| protein_s2925 | −35.23 (1000+1000) | −14,118.19 (424+1000) |

FIRE is lower on both legs with fewer calls, and already lower after 50
phase-2 calls (−7,660 vs. 672 on protein). Most of the gap is the
solvent: Q main's steepest descent freezes Q-atoms and solvent (on the
water leg it moves nothing at all), FIRE relaxes everything. FIRE's phase
2 never meets the 0.1 kcal/mol/Å tolerance (printed "projected" RMS force
8.6–13.4 at 1,000 steps), as D1 predicts.

**A3 (robustness of the minimisation): met.** FIRE finishes the
minimisation in all 7 cases with a finite energy below the start and no
SHAKE failure or abort; so does `sd_main`. In `protein_clash`, FIRE
resolves the 1.0 Å water–ligand clash (−14,065.66) where every steepest
descent stays at about +723,900 kcal/mol. In `protein_shake_h`, FIRE
"finishes" but leaves a structure with a residual max force of 1.1e6
kcal/mol/Å (phase 2 starts at 1.26e10 kcal/mol after the bonded-only
phase), see A4.

**A4 (equilibration after the minimisation): not met.** Max T (K, eq1,
5,000 steps at 1 K):

| Case | `none` | `sd_main` | `sd_main_reset` | `fire` | eq1 after FIRE |
| --- | --- | --- | --- | --- | --- |
| water_s2924 / s2925 | 2.12 / 2.11 | 18.45 / 18.31 | 2.12 / 2.11 | 1.11 / 1.10 | completes |
| protein_s2924 / s2925 | 1.96 / 1.96 | 6.92 / 6.98 | 1.24 / 1.24 | 1.08 / 1.08 | completes |
| protein_noise | 98.03 | 6.89 | 2.82 | 1.08 | completes |
| protein_clash | SHAKE failure | SHAKE failure | SHAKE failure | 1.08 | completes |
| protein_shake_h | 1.87 | SHAKE failure | SHAKE failure | **SHAKE failure** | **fails at step 0** |

Wherever eq1 runs, FIRE's max T is the lowest of all variants (within
the 10 %/1 K margin of `sd_main_reset` in every case). The water-
polarisation energy at step 100 is normal after FIRE (20–39 kcal/mol;
6e508556 works), whereas `sd_main`/`sd_dev` show Q's 1.36–1.79e6 kcal/mol
spike that `minimize_reset_polarisation` removes. But A4 requires every
eq1 after FIRE to complete, and in `protein_shake_h` (QligFEP dev's
protocol with `shake_hydrogens on`) it stops at step 0: Q dev's MD SHAKE
finds a constrained O–H at 30.2 Å (target 0.96 Å) in the FIRE output.
Every steepest-descent variant (Q main, Q dev, rustFEP) also fails there,
and `minimize off` runs. So no minimiser in Q handles that protocol;
FIRE is not worse than the baseline there, but the criterion is not met.

`fire_freeze` (reported only): eq1 fails with a SHAKE error in
`protein_s2924`, and phase 2 energies are not monotonic (e.g. −163,093
then +401 kcal/mol): D3 in practice.

### Verdict: negative (mixed), no port

Under the predeclared rule: A1 finds defects (D1 meaningless stopping
rule and printed force with constraints, D2 velocity noise, D3 unclean
freeze) but none that by itself makes the minimised structure wrong; A2
and A3 are met, FIRE is far more efficient and rescues the clash case; A4
is **not met** (`protein_shake_h`). An unmet criterion means no port.

In plain terms: on QligFEP-style sphere inputs, Q dev's FIRE is a large
improvement over Q main's steepest descent (lower energies with fewer
force calls, a gentler start to the equilibration, clash removal, no
polarisation spike). But it fails in the same `shake_hydrogens` protocol
where steepest descent fails too, its convergence test cannot work with
constraints (D1), and its Q-atom freeze is unreliable. It is
not ported. If FIRE is wanted anyway, the port on branch
`feat/fire-port` meets P1–P4 (below) and can be merged as an opt-in
(`minimize_method FIRE`). Fixing D1 (an exact tangent projection) and
diagnosing the `shake_hydrogens` failure in Q dev first would be the
better path.

**Open question for the user:** merge the opt-in port (`feat/fire-port`)
despite the A4 failure, given that steepest descent fails the same case?
Not merging is the conservative choice taken here.

## Part 2: status

*Update (branch `fix/fire`, issue #12):* the port is present again on
`fix/fire`, with the corrected FIRE (`fire_corrected on`) that fixes D1–D3
and meets A1–A4; root cause of the A4 failure and the evidence are in
[fire-fix.md](fire-fix.md). The text below describes `feat/fire-minimiser`.

Not applied on this branch (verdict negative). The port was implemented
and evaluated before the verdict was known; it is kept on
`feat/fire-port` (commit `1456c9e`), reverted here (`f6af3a4`).
Results against the amended reference (Q dev `74f4739c2a` with `1ba96fe8`
reverted, fixtures `reference/system/fire/`, hashes on `feat/fire-port`):

- P1 met: `na_water_fire` (200 + 200 FIRE steps, 30 MD steps) energy file,
  restart and FIRE log byte-identical; control `na_water_fire_off`
  byte-identical (`cargo test --release -p rustfep --test fire_oracle`
  on `feat/fire-port`; also by `cmp` with the CLI, exact mode, 1 thread).
- P2 met: `na_water_fire_shake` coordinates after FIRE bit-identical (0 of
  10,254 differ), FIRE log identical, MD velocities restored (debug test
  run, 158 s).
- P3 met (with P1 and P2). P4 met (`minimize_method_keywords`).
- P5 not evaluated on `feat/fire-port` (the full suite ran on this
  branch, without the port). P6: `fire_apply_constraints` is the
  LINCS/SETTLE hook.

## Part 2a: status (removal of `excluded_thermostat frozen`)

Committed in `238a0b2`. F1 met: Q dev `74f4739c2a` itself rejects
`synthetic_excluded_thermostat_frozen_upper` ("ABNORMAL TERMINATION …
Invalid data in input file", `build/fire/frozen/q.log`), and rustFEP
rejects it with Q dev's message. F2 met: `input_oracle` passes with that
single documented deviation. F3 met: the full default suite passes (below)
and `shake_oracle` stays bit-identical.

## Suite (this branch, commit `ab72231`)

`cargo test --release --workspace` with `RUSTFEP_THREADS=1` and `=4`
(exact mode, the library default): 75 passed, 0 failed, 15 ignored at
both thread counts (`build/fire/suite/`, run through
`scripts/bench/locked.py`); `cargo fmt --all --check` and `cargo clippy
--workspace --all-targets -- -D warnings` clean.

## Proposed rows for docs/goal.md

- [x] FIRE (Q dev `74f4739c2a`) assessed against Q main's steepest
  descent on QligFEP thrombin sphere inputs (docs/fire-minimiser.md):
  verdict negative (A4: eq1 fails after FIRE with `shake_hydrogens on`);
  not ported; opt-in port bit-identical to Q dev on `feat/fire-port`.
- [x] `excluded_thermostat frozen` rejected as Q dev `344d17cc` does.
