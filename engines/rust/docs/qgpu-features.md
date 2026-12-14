# QGPU features in rustFEP (contract)

Requested by the user on 2026-12-09: port the features merged into Q's
`feature/qgpu` and `feature/qgpu_fep_workflow` branches through PRs #158,
#153, #146, #145, #144 and #139. Each feature is built on its own branch,
merged into `feat/qgpu-features`, and the result goes to `main` in one pull
request. Claude Fable 5.2 then reviews it feature by feature for repetition
and maintainability.

This file is the acceptance contract. The criteria are committed before
they are evaluated. Results are recorded under each item.

## References

All the code lives in the clone at `/root/projects/Q-qfep-csv-fix` (remote
`qusers/Q`). The QGPU core is in `src/core`, and its Python package is in
`src/core/python/src/qgpu`.

| PR | Merge commit | Branch | What it adds |
| --- | --- | --- | --- |
| #158 | `cd32f09f` | `feature/qgpu_fep_workflow` | Langevin thermostat (`thermostat langevin`, `langevin-friction`, `langevin-seed`); FEP heating stays Berendsen |
| #153 | `91d53516` | `feature/qgpu_fep_workflow` | HMR in hybrid topologies. It builds on HMR itself, from #126 (`82458cee`, already in QGPU's pinned base `7ba77fd5`). |
| #146 | `eb55e4d7` | `feature/qgpu` | FEP `[shake_constraints]` and the improper form chosen by `FF_TYPE` (QGPU brought into line with Q6) |
| #145 | `b69ade12` | `feature/qgpu` | CUDA speed: energies accumulated only on energy steps; f32 1-4 pairs and impropers |
| #144 | `a0e8eb98` | `feature/qgpu` | Gapsys soft-core and foreign work (rustFEP already has both), REST2 scaling, HREX driver (`hrex.py`, `run_hrex.py`) |
| #139 | `88b776a5` | `feature/qgpu` | Python API: `Engine`, `Config`, typed errors, `RunResult`. Later: `Engine.load_restart` (`03daf0a4`) |

The numerical reference for everything that already exists stays Q
`main` (`ebb00769`). Inputs that do not request a new feature must give
**byte-identical** outputs to `main` (`2febe31`) in exact mode and in fast
mode. This criterion is called **N0** below, and every item must meet it.

Every item also meets the **standing rules** (`AGENTS.md`): compute in
f64, keep exact mode bitwise identical, keep fast mode independent of the
thread count, repair Q or QGPU defects in the default and document them, and
write no new sidecar files.

The user amended `docs/goal.md` on 2026-12-09: HMR is now in scope.

## Items and acceptance criteria

### G1 Langevin thermostat (#158)

Input keys `thermostat` (`berendsen` is the default, `langevin` is new),
`langevin-friction` and `langevin-seed`, in the `[MD]` section. The
friction is in 1/ps and defaults to `1000 / bath_coupling`. The seed
defaults to `random-seed`, or to 1 when that is absent. The update is
QGPU's: after the force kick, `v = c1 v + c2 sqrt(1/m) N(0,1)`, where
`c1 = exp(-γ dt)` and `c2 = sqrt(kT(1 - c1²))`. The noise is QGPU's
counter-based stream (splitmix64 and Box-Muller over the seed, the step
counter and the atom). The Python `Engine.update_config` accepts the same
keys.

- **L1.** The noise is identical, bit for bit, to QGPU's
  `langevin_normals` and `next_langevin_step`. A unit test checks values
  hard-coded from the C++ code, which is compiled on Hábrók and recorded
  in the test.
- **L2.** A free-particle check with no forces (an analytic
  Ornstein–Uhlenbeck process): ⟨v²⟩ is kT/m within 3 SE, and the velocity
  autocorrelation follows exp(−γt) within 3 SE at t = 1/γ.
- **L3.** In a water-sphere fixture, 20 ps at 300 K with SHAKE, the mean
  kinetic temperature is within 3 SE of the target (blocked SE), for the
  whole system and for the solute and the solvent separately.
- **L4.** A fast-mode trajectory is bitwise identical at 1 and 8 threads.
  Two runs with the same seed are identical, and two runs with different
  seeds differ.
- **L5.** The Python engine keeps its step counter between runs, as QGPU
  does, so a second `run()` does not repeat the noise. A test checks this.
  The behaviour of a restart from the CLI is documented.
- **N0** holds.

**Amendment 1 (2026-12-09, before re-evaluation).** The first L3 run
(job 35647385, T14 water edge 1a_1c, 2 fs, γ = 10/ps) measured 301.3 K
for the whole system and 310.8 K for the solute, against a 298 K target.
L3 as written assumed that the reported kinetic temperature equals the
bath temperature. For a leap-frog integrator that holds only as dt → 0.
Q reports the half-step kinetic energy, which overestimates kT by about
(ωdt/2)² for stiff unconstrained modes; Berendsen hides this by forcing
the reported value onto the target. L3 stays recorded as failed. Two
criteria replace it:

- **L3a.** The excess ΔT = T − T0 scales as dt². Runs at 2, 1 and
  0.5 fs from the same equilibrated state each give ΔT and its blocked
  SE. The fitted exponent p in ΔT ∝ dt^p has 1.5 ≤ p ≤ 2.5, and the
  0.5 fs run has |ΔT| ≤ max(3 SE, 0.5 K) for all, solute and solvent.
  A real error in the noise or in the constraint handling would not
  vanish as dt².
- **L3b.** The same runs with Berendsen give |ΔT| ≤ 3 SE at every dt.
  This is the control.

L5 as first tested (job 35647386) required two `run(100)` calls to
equal one `run(200)` bitwise. That does not hold for any thermostat,
because each `run()` restarts per-run state (docs/python-api.md). It is
replaced by **L5a**. After two runs the counter is at the sum of their
steps. A second run from the same state with the counter continued
differs from one with the counter reset. The split-versus-whole
difference with Langevin is of the same order as with Berendsen
(within a factor of 10).

**Amendment 2 (2026-12-10, user approved; before implementation).**
QGPU's Langevin update (noise added to the leap-frog half-step velocity)
heats stiff modes: the configurational temperature of a harmonic mode is
7–43 % too high at ωdt = 0.5–0.8 (`scripts/qgpu/langevin_harmonic.py`), and
HMR at 4 fs ran 22–38 K hot (job 35704607). rustFEP replaces it with a
splitting that samples configurations correctly, such as BAOAB or its
leap-frog form, with the constraints applied as RATTLE or as in GROMACS'
`sd` integrator. The choice is researched and documented in
`docs/langevin-integrator.md`. This is a repaired QGPU defect: it is the
default for `thermostat langevin`, with no switch back. The keys, the
noise stream (L1) and the counter (L5a) stay. The criteria:

- **B1.** A fixture-free test integrates a harmonic oscillator (and one
  bond under the same constraint code path) with the new update. ⟨ω²x²⟩/kT
  is 1 within 3 SE and within 2 % at ωdt = 0.5 and 0.8, γdt = 0.004 and 0.4.
  An exact (stdlib) analysis of the new update in
  `scripts/qgpu/langevin_harmonic.py` shows the same.
- **B2.** L1, L2, L4, L5a and N0 still pass: Berendsen is byte-identical.
- **B3.** On the T14 water edge at 2 fs (L3 setup), Langevin (10/ps)
  against Berendsen (10 fs, the Q-identical control): Tfree for all,
  solute and solvent, and the mean potential energy agree within
  max(3 combined SE, 0.5 K) and 3 combined SE. This replaces L3a/L3b.
- **H3''.** HMR, Langevin 10/ps, LINCS SETTLE, 4 fs, starting from the HMR
  state: two seeds × 400 ps on the T14 protein edge 1a_1c with no crash,
  no hot atoms after 5 ps, Tfree within ±3 K of 298 K, and mean Upot
  within 3 combined SE of the stable 4 fs Berendsen-100 fs HMR run on
  the same start.

### G2 Hydrogen mass repartitioning (#126 and #153)

Input keys `hmr` (`off` by default) and `hmr-target-mass` (3.024 by
default). Each solute hydrogen bonded to a heavy atom takes the target
mass, and its parent atom gives up that mass. In hybrid topologies, the
rule of #153 applies: an atom that exists in one state only gives up mass
for that state's hydrogens, and an atom that exists in both states keeps
its heavier per-state mass. The masses feed the integrator, the
constraints, SETTLE, the temperature and the degrees of freedom exactly as
the unmodified masses do now.

- **H1.** Unit tests reproduce QGPU's masses on a non-FEP topology and on
  a hybrid topology with the CH3 ↔ C≡N case from #153. A hydrogen bonded
  to two heavy atoms is an error.
- **H2.** Total solute mass is conserved without FEP. With FEP, it is
  conserved in each state's real atoms; the test documents any exception.
- **H3.** A thrombin edge with a linear group (T14 protein leg, 4 fs,
  SHAKE on hydrogen bonds) runs 100 ps on Hábrók with no crash, no
  hot-atom warning storm and a bounded temperature. A 2 fs run without HMR
  is the control.
- **N0** holds (`hmr off`).

**Amendment 2 (2026-12-10, user; before the run that evaluates it).**
H3 is restated as **H3'**: with `hmr on`, `thermostat langevin`,
`constraint_algorithm LINCS SETTLE` on hydrogen bonds and a 4 fs step,
starting from a state equilibrated with HMR on (as QGPU's workflow does),
a T14 protein leg runs 400 ps with no crash, no hot-atom warnings after
the first 5 ps, and Tfree within ±30 K of the target. It must hold for
two seeds. The friction and the pair-list interval are chosen by the
single-variable experiment of [hmr-4fs.md](hmr-4fs.md) (job to come),
stated here before the confirmation run. Berendsen at 4 fs is not
required.

**Amendment 1 (2026-12-09).** The first H3 run (job 35647166) crashed
at 4 fs with HMR (LINCS failure at step 11310 of 25000). The 2 fs control
passed. H3 stays open until the cause is known: which constraint failed,
whether HMR masses reached that atom, and whether SHAKE or more LINCS
iterations change the outcome. A fix needs its own criterion.

*Design note (G2).* Input keys in `[MD]`: `hmr` (`off` by default; accepts
`on`/`off`/`1`/`0`/`true`/`false`/`yes`/`no`, case-insensitive) and
`hmr_target_mass` or `hmr-target-mass` (3.024 amu by default; specifying
both is an error, as is a non-finite or non-positive value). Atomic masses
are computed once in `rustfep::hmr::atom_masses` (`crates/rustfep/src/hmr.rs`)
in `f64` from the topology's atom-type masses and passed to every consumer:
`System::mass` (temperature, Maxwell initial velocities, centre-of-mass
velocity removal), `Shake::winv` (leap-frog integrator, SHAKE, steepest
descent, FIRE and its constraint projector), `Constraints` (LINCS and
SETTLE), `InputRestraints` (sequence restraints), `SphereRestraints` and
periodic-box `mol_mass` (`put_back_in_box` / `MC_volume`). HMR applies to
solute atoms only (solvent / SETTLE water is untouched) and uses the
topology's `heavy` flag (`mass >= 4.0`) computed from the raw masses. In
two-state hybrid topologies with `[softcore]`, QGPU #153's rule applies: a
one-state atom (`|alpha| > 1e-6` in one state only) gives mass for its own
state's hydrogens, and a two-state heavy atom gives `min(given_1, given_2)`.
Total mass conservation holds without FEP, for one-state groups, and for
each state whose two-state heavy atoms have `given_s <= given_other`; a
two-state heavy atom with `given_1 != given_2` makes the state with more
one-state hydrogens heavier by `|given_1 - given_2|` by design of #153.
Run-log lines (`HMR: atom ...` and `HMR enabled! ...`) are emitted only
when `hmr on` (preserving N0). Python `Engine.update_config(hmr=...,
hmr_target_mass=...)` is supported (rebuilding masses on each `run()` and
validating immediately in `set_input`). Deviations from QGPU: (1) a target
mass that leaves any solute heavy atom with mass `<= 0` is rejected with an
error (QGPU does not check this); (2) `watpol`'s 100-step polarisation
averaging window is not halved by `hmr on`, because QGPU #126 hard-coded
`itdis_update / 2` regardless of `stepsize`.

### G3 FEP SHAKE constraints and improper forms (#146)

rustFEP follows Q6, which QGPU's #146 copies. This item is an audit.

- **S1.** A written comparison of each bullet of #146 with rustFEP's code,
  with file and line references, is in this doc.
- **S2.** Every gap is fixed with a test. In particular, when the Python
  `update_config(lambdas=...)` changes λ, the FEP constraint lengths
  `Σ λ_s d_s` are rebuilt, and a test checks this.

#### S1 audit against PR #146 (`eb55e4d7`) and Q6 (`ebb00769`)

| PR #146 bullet | Q6 reference | rustFEP implementation | Status |
| --- | --- | --- | --- |
| Parser of `[shake_constraints]` | `qatom.f90:1559-1574` (new format: `iqshake, jqshake, qshake_dist(1:nstates)` with `offset` added to both atoms), `qatom.f90:869-878` (legacy format) | `crates/rustfep/src/fep.rs:829-838` (new format: `pair_line(&mut prm, nstates)` reads `2 + nstates` values, applies `offset` to both atoms, enforces `<= MAX_QAT`, stores in `Fep::shake`), `fep.rs:1210-1222` (legacy format) | Parity (Q6) |
| Skipping topology bonds redefined in `[change_bonds]` | `md.f90:1807-1816` (`get_fep` zeroes `bnd(i)%cod`); `md.f90:2676, 2719` (`init_shake` skips `cod == 0`) | `crates/rustfep/src/shake.rs:98-112` (`fep_bond_codes` sets `cod[k] = 0` matching `f.bonds` in either order); `shake.rs:139, 159` and `constraints.rs:106, 178, 280, 307` (LINCS/SETTLE) skip `cod <= 0` | Parity (Q6) |
| FEP constraint length `Σ λ_s d_s` | `md.f90:2757-2758` (`dot_product(EQ(1:nstates)%lambda, qshake_dist(b, 1:nstates))**2`) | `crates/rustfep/src/shake.rs:185-189` (`lambdas.iter().zip(dist).map(\|(l, d)\| l * d).sum()`, `dist2: d * d`); LINCS (`Q dev` rules): `constraints.rs:211` | Parity (Q6) |
| Adding to the molecule of `atom_i` | `md.f90:2691-2698, 2735-2741` (walks `istart_mol` until `ia < istart_mol(mol+1)`) | `crates/rustfep/src/shake.rs:135-136, 180-184, 191, 201` (`start` holds `istart_mol` + sentinel `nat_pro + 1`; assigns to `molecules[m]` for `atom_i`) | Parity (Q6) |
| Overwriting an existing constraint | `md.f90:2742-2759` (searches molecule list for `(ia, ja)` in either order; updates in place without duplicating) | `crates/rustfep/src/shake.rs:192-197` (`Some(p) => list[p] = c`, `None => list.push(c)`); LINCS: `constraints.rs:212-215` | Parity (Q6) |
| Contiguity per molecule | `md.f90:2659-2781` (each molecule owns `shake_mol(mol)%bond(1:nconstraints)`; empty molecules compacted out at `2766-2781`) | `crates/rustfep/src/shake.rs:150, 201, 209-210` (`Vec<Vec<Constraint>>`, empty molecules filtered out) | Parity (Q6) |
| Bond energy kept for FEP-only constraints | `md.f90:2728-2730` sets `bnd(b)%cod = -1` only for auto-constrained bonds, never in the `nqshake` loop (`2735-2760`); `shrink_topology` (`16308-16324`) deletes only `cod <= 0`; `qbond` (`15777-15830`) keeps all Q-bonds. Angles spanning any constraint are cleared (`2808-2821`) | `crates/rustfep/src/shake.rs:175` and `constraints.rs:206` push to `removed_bonds` only for automatic constraints, never in the `f.shake` loops (`shake.rs:178-199`, `constraints.rs:208-228`); `md/mod.rs:522-534` and `bonded.rs:284-286, 305` remove only `removed_bonds`; `qbonded.rs:142-176` keeps all Q-bonds. Angles spanning any constraint are cleared (`shake.rs:211-220`, `constraints.rs:229-237`) | Parity (Q6) |
| Rebuilding constraints when λ changes | Q6 runs one λ per process (`init_shake` runs per process) | `crates/rustfep/src/qdyn.rs:474` calls `System::try_new` -> `md/mod.rs:519` -> `Constraints::build` (`constraints.rs:89, 129, 211`, `shake.rs:185`) on every `run_loaded`. In Python (`crates/rustfep-py`), `Engine.update_config(lambdas=...)` (`engine.py`) rewrites `[lambdas]` and calls `_native.set_input` (`crates/rustfep-py/src/lib.rs:187-204`); every `Engine.run()` (`lib.rs:352`) calls `qdyn::run_loaded` and rebuilds `System` and constraints from the new `lambdas` | Parity (verified by S2 tests) |
| Improper form chosen by `FF_TYPE` (GROMOS/CHARMM harmonic, AMBER periodic, Q-impropers harmonic) | `md.f90:15182-15215` (`pot_energy_bonds`): `FF_GROMOS` (`15192-15193`) & `FF_CHARMM` (`15212-15213`) -> `improper` (harmonic, `1952-2061`); `FF_AMBER` (`15201-15202`) -> `improper2` (periodic, `2064-2172`); Q-impropers always `qimproper` (harmonic, `15072, 15834-15975`) | `crates/rustfep/src/bonded.rs:24-26, 532-565` (`let periodic = self.ff_type == FF_AMBER;` at `538`; periodic `545-553`, harmonic `554-561`), called from `md/forces.rs:849-850` (exact), `md/forces.rs:970-972` (fast), `bonded.rs:578` (`energies`); Q-impropers `crates/rustfep/src/qbonded.rs:319-340` (always harmonic) | Parity (Q6) |
| Harmonic improper limit near `sin φ = 0` | Q main (`md.f90:2018-2020`, `2127-2129`, `15913-15915`) clamps `\|sin φ\| < 1e-12` to `1e-12` (no L'Hôpital limit) | Default (`qgpu_singularity = false`) follows Q main (`bonded.rs:742-752`, `qbonded.rs:343-349, 416-418`, tested in `bonded/trig_tests.rs:113-163`). Under nonlinear soft-core (`qgpu_singularity = true`, `md/mod.rs:535, 546-549`, Q branch `1ba96fe8`), only torsions (`bonded.rs:515-518`, `qbonded.rs:301-310`) and periodic AMBER impropers (`bonded.rs:549-552`) use `apply_limit`; harmonic impropers (`bonded.rs:554-562`) and Q-impropers (`qbonded.rs:319-340`) keep Q main's `1e-12` clamp | Deliberate Q main parity (unchanged) |

No functional gaps were found in rustFEP's implementation. Two minor notes:
(1) unlike QGPU #146, which rejects out-of-range/cross-molecule/non-positive
`[shake_constraints]` distances with `InputError`, rustFEP follows Q6's
parser; (2) the NEQ refusal message in `qdyn.rs:588-590` says
`([change_bonds])` when checking `f.shake` (`[shake_constraints]`). S2 is
covered by fixture-free tests in `crates/rustfep/tests/qgpu_audit.rs` (SHAKE
and LINCS `[shake_constraints]` offset/overwrite/bond-energy/λ-rebuild and
improper `FF_TYPE` + Q-improper checks) and
`crates/rustfep-py/tests/test_qgpu_parity.py::test_g3_s2_fep_shake_rebuilt_on_update_config_lambdas`
(verifying `Engine.update_config(lambdas=...)` moves the constrained bond
length from `d(λ₁)` to `d(λ₂)` for both SHAKE and LINCS).

### G4 GPU speed changes of #145

- **P1.** A written assessment for the CPU fast path and the Metal path:
  whether energies are still accumulated on steps that do not need them,
  and whether off-diagonal (EVB) terms are evaluated only on energy steps.
- **P2.** An energy-skip change is made only if it is missing, and it is
  kept only if the standing speed rule holds: the 95 % CI upper bound of
  the paired ratio is below 0.99. The f32 change for 1-4 pairs and
  impropers is **not** ported: mixed precision needs the user's approval.

#### P1 assessment (`b69ade12` vs rustFEP)

The driver (`crates/rustfep/src/qdyn.rs:664-678`) already distinguishes
observed steps (`log_block || sample || volume` -> `sys.step`) from
unobserved steps (`sys.step_unobserved` -> `md/mod.rs:863-870` ->
`step_impl(..., observed=false)`).

1. **Exact path (`RUSTFEP_FAST=0`)**:
   - On threaded sphere runs without NEQ or foreign targets
     (`crates/rustfep/src/md/mod.rs:891-901`), unobserved steps already call
     `pot_energy_at_with::<false>` -> `nonbonded_forces::<false>`
     (`md/forces.rs:819`) -> `threaded_kernel::<false>` (`md/forces.rs:573-638`),
     which skips recording `buf.terms` and replaying deferred energy sums for
     `pp` (`nonbonded.rs:647-686`), `pw`/`ww` (`solvent.rs:985-1014`), `qp`
     (`qnonbonded.rs:1006-1062`), and `qw` (`solvent.rs:1834-1874`).
   - **Gaps remaining in exact mode**: `self.foreign.is_none()` at
     `md/mod.rs:896` disables `RECORD=false` on **all** steps of a
     foreign-work run even on non-energy steps where `foreign_row` will not
     run (`!(istep > 0 && istep.is_multiple_of(fw.iene_cycle))`). Serial
     exact (`threads == 1`), PBC, nonlinear `qp_energy_parallel`
     (`md/forces.rs:601-616`), `step_qw` (`md/forces.rs:487-491`), bonded
     (`md/forces.rs:837-850`), LRF (`md/forces.rs:497-499`, `lrf.rs:1017-1067`),
     restraints, Q–Q and Q-bonded still accumulate energies in locals.
2. **CPU fast path (`RUSTFEP_FAST=1`, default, sphere)**:
   - `md/mod.rs:893` (`!self.par.fast`) and `md/forces.rs:811-815`
     (`self.fast_terms(...)` ignores `RECORD`): **accumulates all energies on
     every step** (`nonbonded.rs:872-1112`, `solvent.rs:1092-1594, 1882-2150`,
     `qnonbonded.rs:641-862`, bonded `md/forces.rs:955-973`, LRF
     `md/forces.rs:974-976`, restraints/Q `md/forces.rs:924-944`, block
     reduction `md/forces.rs:1071-1115`).
   - Unlike CUDA (where #145 eliminated global atomic contention and warp
     reductions), CPU fast pair kernels accumulate in thread-local registers
     with no atomics and already need `vel`/`va`/`vb` to compute `dv`, so
     omitting pair energy adds has negligible benefit.
   - **One genuine CPU fast-path waste**: `Lrf::energy_range`
     (`crates/rustfep/src/lrf.rs:1022-1067`) computes `row2` (`0..3`) and
     `vij` (`1038-1049`) solely for the energy `e`, unused by the force `df`
     (`1050-1064`).
3. **Metal GPU path (`crates/rustfep/src/metal.rs`, macOS)**:
   - `MetalPairs::submit` (`metal.rs:600-665`), the `pair_forces` shader
     (`metal.rs:99-169`), and `MetalPairs::finish` (`metal.rs:674-730`) have
     **no `energy_step` flag**: every step runs compensated two-sum `sum2`
     (`metal.rs:90-95, 111, 139, 148, 159`) inside the inner pair loop, holds
     4 extra `float2` accumulators (`130-131`), writes 8 extra `f32`s per
     atom (`r[6..14]`, `166-167`), and sums them on the CPU in `finish`
     (`693-729`). There are no GPU atomics (one thread per atom), but
     inner-loop `sum2` work, output bandwidth and CPU readback are real work
     performed on unobserved steps.
4. **Off-diagonal (EVB) terms, `grms`, and foreign work**:
   - **Off-diagonal EVB terms run on every step**: `crates/rustfep/src/md/mod.rs:918`
     calls `e.offd = self.offdiag(x);` unconditionally even when `!observed`,
     although `e.offd` is only consumed on energy steps (`sample == true`,
     `qdyn.rs:714-718`) and never enters forces (`md/mod.rs:926-943`).
   - **`grms` runs on every step**: `crates/rustfep/src/md/mod.rs:919` calls
     `self.last_grms = grms(&d);` (`md/mod.rs:399-405`), scanning all
     `3 * natom` gradient components on every step even when `force_rms` is
     off (the default) and on `!observed` steps (`qdyn.rs:699-701` only reads
     it when `log_block && inp.force_rms`).
   - **Foreign work**: already skipped on non-energy steps
     (`md/mod.rs:903-910`: guarded by `istep.is_multiple_of(fw.iene_cycle) && istep > 0`).
   - **CUDA-only / not ported**: #145's temperature warp reduction is
     CUDA-specific (`md/mod.rs:741-844` is serial CPU); #145's f32 1-4 pairs,
     impropers and LRF forces are **not** ported (P2).

#### P2 proposals (for coordinator speed screen; not implemented here)

1. Guard `e.offd = self.offdiag(x)` (`md/mod.rs:918`) with `if observed` (or
   only on `sample` steps) and `self.last_grms = grms(&d)` (`md/mod.rs:919`)
   with `if observed && self.force_rms` (trivial, zero risk to N0, saves a
   full `3 * natom` memory scan every step).
2. Relax `self.foreign.is_none()` at `md/mod.rs:896` to
   `self.foreign.as_ref().is_none_or(|fw| !(istep > 0 && istep.is_multiple_of(fw.iene_cycle)))`
   so exact-mode foreign-work runs also skip deferred energy replay on
   non-energy steps.
3. Add an `observed: bool` fast path to `Lrf::energy_range`
   (`lrf.rs:1038-1049`) to skip `row2`/`vij` on unobserved steps.
4. On Metal (macOS screen), specialize `pair_forces` with a function constant
   (force-only pipeline for `!observed` steps) to drop inner-loop `sum2`,
   `r[6..14]` writes and CPU energy reduction in `MetalPairs::finish`.

### G5 REST2 and Hamiltonian replica exchange (#144)

The engine side is a REST2 scale s of the Q atoms. Q–Q pairs and Q
torsions are multiplied by s, and Q–protein and Q–water pairs by √s, as in
QGPU's `rest_scale.h`. The scale is set per run (`rest_scale`), and
`foreign_rest` gives one scale per foreign λ, so the foreign work includes
the change of scale. The Python side ports `hrex.py` and `run_hrex.py`
from #144 (at `a0e8eb98`) to the `rustfep` package, using the in-memory
`Engine` and writing results to the energy table or one summary file.

- **R1.** s = 1 meets **N0**.
- **R2.** At s ≠ 1, each scaled energy component equals s or √s times the
  unscaled one, to 1e-12 relative. Forces pass a finite-difference check,
  and the foreign work at a foreign scale equals the energy difference of
  two evaluations, to 1e-8 kcal/mol.
- **R3.** Unit tests cover the swap acceptance (QGPU's formula), detailed
  balance on a two-window toy, `rest_ladder`, and the BAR on neighbour
  work.
- **R4.** On Hábrók, an HREX run of one T14 water leg (12 windows, 8
  threads) completes, with swap acceptance above 0.1 for every pair. Its
  ΔG lies within 3 combined SE of the equilibrium rustFEP result for that
  leg (`fep_two_pr` table).

**Amendment 1 (2026-12-10, before the re-run).** R4 did not fix the
window placement. The first run used 12 evenly spaced windows and found
no overlap next to the end states (job 35704902). The re-run takes its 12
windows from the λ schedule of the equilibrium campaign it is compared
with: QligFEP's 101-window sigmoidal schedule for T14 (the `order` of the
rendered `manifest.json`), indices round(k·100/11) for k = 0…11, which is
denser at the ends. Everything else in R4 is unchanged: acceptance above
0.1 for every pair, and ΔG within 3 combined SE of the `fep_two_pr`
result for that leg.

**Amendment 2 (2026-12-10, before the screen).** Two causes may limit
acceptance: the window spacing and the REST2 scale step between neighbours
(the whole ligand is Q, so s changes all ligand–water energies). A screen
on the same edge and seed separates them: (A) 12 campaign windows, REST2
off (rest_min 1); (B) 20 campaign windows (indices round(k·100/19)),
rest_min 0.6; (C) 20 campaign windows, REST2 off. R4 is then evaluated by
one confirmation run with a new seed (54321), using the window count and
rest_min of the best screen arm that meets R4. If only REST2-off arms meet
it, R4 is met for the HREX driver, and REST2 across the λ ladder is
reported as not useful on this leg (QGPU's later workflow, b539828c, puts
REST2 on a separate branch at the end states instead). The criteria are
unchanged.

**Amendment 3 (2026-12-10, before the run).** All four R4 runs agree with
the equilibrium ΔG (|z| ≤ 1.9) but fail acceptance at the same pairs,
with or without REST2 and with 12 or 20 windows (screen arms A–C). The T14
water leg has linear λ and no soft-core, so the windows at the crossover
and next to the end states hold disjoint configurations. QGPU's HREX
(#144) was written for soft-core FEP files. R4 is therefore evaluated on
the soft-core T15 water leg of FEP_6e_1b (Gapsys, rendered by
`scripts/neq/render_t15.py`), with 20 windows evenly spaced in λ (the
nonlinear soft-core path) and REST2 off and on (rest_min 0.6). The
criteria are unchanged: acceptance > 0.1 for every pair, and ΔG within
3 combined SE of the rustFEP T15 equilibrium result for that leg
(`thrombin_qligfep/campaign_t15_result.json`, 5 replicates). The T14
runs stay recorded as failed for acceptance.

### G6 Python API parity (#139 and its follow-ups)

- **A1.** A table in `docs/python-api.md` lists every public name and
  behaviour of `qgpu` at `88b776a5` and of `Engine.load_restart` at
  `03daf0a4`, with its rustFEP equivalent or the reason it is absent.
- **A2.** Every gap that a QGPU workflow needs is implemented with a test.
  Examples are the `foreign_lambdas` and `final_foreign_work` fields, the
  typed errors and the new G1/G2/G5 keys in `update_config`. Deliberate
  differences are documented.

#### G6 design note (A1–A2)

- **A1 comparison table**: added to `docs/python-api.md` ("QGPU parity
  (`88b776a5`, `03daf0a4`)"), covering every public symbol, `Config`/`FIXED`,
  `Engine` methods/properties/kwargs, `RunResult` fields, exceptions,
  restraint classes, `fep`/`run_walk` helpers, and PR #139 input defaults.
  G1/G2/G5 keys (`thermostat`, `langevin_friction`, `langevin_seed`, `hmr`,
  `hmr_target_mass`, `rest_scale`, `foreign_rest`) are listed as "added by
  G1/G2/G5" and left to those items.
- **Typed exceptions** (`rustfep/errors.py`, exported from `rustfep`):
  `QgpuError(RuntimeError)`, `InputError(QgpuError, ValueError)`,
  `ConstraintError(QgpuError)` (raised on SHAKE/LINCS/SETTLE failures; state
  remains unchanged), `CudaError(QgpuError)` (defined for compatibility,
  never raised). `InputError` also subclasses `ValueError` so existing
  callers catching `ValueError` keep working, and `QfepError` subclasses
  `QgpuError`.
- **`Config`, `FIXED`, and restraint dataclasses** (`rustfep/config.py`,
  `rustfep/restraints.py`): frozen `Config` with `Config.from_inp(path, **overrides)`
  backed by rustFEP's own parser (`_native.parse_inp`), `Coord`,
  `SeqRestraint`, `PosRestraint`, `DistRestraint`, `AngRestraint`,
  `WallRestraint`. `Engine` now accepts `Config` (as well as path/text),
  `device=0` (ignored on CPU/Metal), `precision="double"` (any other value
  raises `InputError`), and exposes `engine.config` and `engine.precision`.
  When rendering `.inp` text from `Config` or `Engine.update_config`, `[files]`
  paths under `workdir` are written relative to `workdir` (avoiding silent
  truncation at Q's 80-character `prmfile` limit), and any path that still
  exceeds 80 characters raises `InputError` naming the limit; existing
  path/text inputs (`Engine(path)`, `Engine.from_inp`) are untouched (**N0**).
- **`Engine.update_config`**: added QGPU's non-G1/G2/G5 keys
  (`constrain_solvent`, `constrain_solute`, `constrain_hydrogens`,
  `separate_scaling`, `shell_force`, `foreign_lambdas`, `trajectory_atoms`,
  `seq_restraints`, `dist_restraints`, `ang_restraints`, `wall_restraints`,
  `pos_restraints`). Setting `constrain_*` removes any conflicting `shake_*`
  key and vice versa; passing both in one call raises `InputError`.
- **`RunResult.final_foreign_work`**: computed in `crates/rustfep-py/src/lib.rs`
  via `System::foreign_work` (`crates/rustfep/src/md/nonlinear.rs`) from the
  post-run `pot_energy` state, leaving CLI `qdyn::run_loaded` untouched
  (**N0**). `foreign_lambdas`, `foreign_work` (shape `(n_frames, M)`,
  including `(0, M)` when `n_frames == 0`), and `final_foreign_work` (shape
  `(M,)`) are populated whenever `[foreign_lambdas]` is active, and `None`
  for linear runs (preserving F6).
- **Deliberate differences**: `polarisation`/`polarisation_force` on `Config`
  serialize to Q6's American spelling `polarization`/`polarization_force` in
  `.inp`; `Config` allows `energy > 0` with `energy_file=""` (rustFEP records
  energies in memory without writing `.en`); `Engine.get_state()["theta_corr"]`
  stays `None` (not `np.empty(0)`) without water shells, while `set_state`
  accepts empty `[]` on 0-shell systems; `Engine` keeps Q's per-run
  continuation semantics rather than QGPU's persistent thermostat/list state.
- **Tests**: fixture-free tests in
  `crates/rustfep-py/tests/test_qgpu_parity.py` (runnable with `pytest` or
  `python -B crates/rustfep-py/tests/test_qgpu_parity.py`).

### G7 Interchangeability with QGPU (user, 2026-12-10)

QGPU and rustFEP are to be interchangeable engines for a perturbation:
QGPU on a GPU, rustFEP on CPUs, with the same inputs, the same Python
workflow and statistically equivalent results. This governs G1–G6 too:
a rustFEP-only convention that QGPU does not share is a defect unless it
repairs a QGPU defect and the deviation is documented (as BAOAB does,
G1 amendment 2; it should be reported upstream).

- **I1. Inputs.** Every `.inp` that QGPU's `Config` writes, and every key
  and section QGPU's parser accepts for the features of G1–G6 (both the
  underscore and the hyphen spelling), is accepted by rustFEP with the
  same meaning. A fixture-free test feeds rustFEP the inputs that QGPU's
  `Config.to_inp` produces for the T14/T15 templates (recorded from QGPU
  at `cd32f09f`).
- **I2. Python API.** Every name and argument that QGPU's `fep` package
  (`cd32f09f`, `python/src/fep/`) uses from `qgpu` exists in `rustfep`
  with the same semantics: `Config` fields (including `thermostat`,
  `langevin_friction`, `langevin_seed`, `hmr`, `hmr_target_mass`,
  `rest_scale`, `foreign_rest`), `Engine` methods (`run`,
  `update_config`, `get_state`, `set_state`, `load_restart`, `close`,
  `coordinates`, `log`, `n_atoms`) and `RunResult` fields. A test checks
  the list mechanically against QGPU's source.
- **I3. Workflow.** QGPU's replica-exchange workflow (`fep.run_hrex` at
  `cd32f09f`, unmodified) runs with rustFEP as its engine through a
  documented one-line switch, on the T15 Gapsys water leg of FEP_6e_1b,
  with QGPU's REST2 layout (a REST2 branch at each end state,
  `chain_with_rest`; `rest_ladder` unchanged). Acceptance > 0.1 for every
  pair, and ΔG within 3 combined SE of the rustFEP T15 equilibrium result.
  This replaces the REST2-on part of R4; HREX and REST2 are judged on
  soft-core inputs only (user, 2026-12-10).
- **I4. Numbers.** On the same coordinates, rustFEP (exact mode) and
  QGPU's CPU build at `cd32f09f` (built from `git archive` as
  `scripts/reference/qgpu_cases.py` does) agree on the potential energy
  terms with `rest_scale` < 1 and HMR on, and on the foreign work to
  each `[foreign_lambdas]` target with `[foreign_rest]`, within 1e-6
  kcal/mol relative. Langevin trajectories are not compared (BAOAB is a
  documented deviation); Berendsen dynamics are, as in T7.8.

## Process

- **Workspace.** Each item has its own worktree, `/root/tp-wt/<item>`, on
  branch `feat/qgpu-<item>` from `feat/qgpu-features`. Neon (Antigravity,
  `gemini-4-neon-high`) implements it from a brief in
  `/root/tp-wt/briefs/qgpu/`.
- **Builds.** Nothing is built or tested on the VPS. The coordinator builds
  and tests on Hábrók with `scripts/hpc/qgpu_check_job.sh`: fmt, clippy,
  the fixture-free roster, named tests and Python checks. It sends the
  errors back.
- **Merge.** An item is merged into `feat/qgpu-features` when its criteria
  pass. The pull request to `main` opens when G1–G6 are done. Fable 5.2
  then reviews each item.

## Results

(Recorded per item as it is evaluated: job IDs, commits and numbers.)

- **Baseline** `90cf501` (contract only, code as `main`), job 35646152
  (`gate`): fmt, clippy and the fixture-free roster pass (91 tests pass;
  every other test fails only on its missing Q fixture).
- **G2 4 fs experiment** (job 35704607, `4e9b440`, T14 protein edge
  1a_1c, LINCS SETTLE, non_bond 12 unless stated; [hmr-4fs.md](hmr-4fs.md)):
  | Arm (4 fs, HMR) | Result | mean Tfree | mean Upot (kcal/mol) |
  | --- | --- | --- | --- |
  | A: start without HMR, Berendsen 10 fs | crash 11 ps | | |
  | A + velocities rescaled to HMR masses | crash 7 ps | | |
  | B: start with HMR, Berendsen 10 fs | crash 8 ps | | |
  | B, Berendsen 10 fs, non_bond 25 / 6 | crash 8 ps / 8 ps | | |
  | B, SHAKE instead of LINCS | crash 7 ps | | |
  | B, Berendsen **100 fs** | **100 ps, no hot atoms** | 299.7 K | −10070 |
  | B, Langevin 1 / ps | 100 ps | 335.8 K | −9127 |
  | B, Langevin 10 / ps | **400 ps, no hot atoms** | 327.8 K (max block 329.6) | −9200 |
  | B, Langevin 100 / ps | 100 ps | 320.1 K | −7738 |
  | control: 2 fs, no HMR, Berendsen 10 fs | 100 ps | 298.3 K | −10115 |

  Findings: every crash is in a Phe/Tyr/Trp ring (CA–HA), mostly of
  excluded-shell atoms; the start state and the pair-list interval do not
  matter. The 10 fs Berendsen coupling is what fails: with 100 fs the run
  is stable at 4 fs. Langevin is stable too, but the system is 22–38 K
  too hot and its potential energy is 900–2400 kcal/mol higher, so this is
  real heating, not a measurement artefact; it grows as the friction
  falls. QGPU's integrator (`cpu_integrator.cpp:15-57`) applies the same
  update as rustFEP. This is the same problem as the failed L3a (warm
  water at 2 fs), much larger here. H3' is not met: a 30 K error is not
  acceptable for FEP even where it stays inside ±30 K.
- **Cause of the Langevin heating (analysis, no job).** For a harmonic mode
  the stationary temperatures of QGPU's scheme (`v' = c1(v − dt F/m) +
  c2 ξ`, `x' = x + dt v'`) can be computed exactly
  (`scripts/qgpu/langevin_harmonic.py`). Its configurational temperature is
  too high by a factor that grows with ωdt and with γdt: at ωdt = 0.8,
  +19 % (γdt = 0.004) to +43 % (γdt = 0.4); at ωdt = 0.5, +7 % to +31 %.
  HMR at 4 fs pushes the fastest unconstrained modes (aromatic ring
  bends, lightened carbons) to ωdt ≈ 0.5–1, which explains +22 to +38 K and
  the higher potential energy. BAOAB (Leimkuhler–Matthews) gives exactly
  the right configurational temperature for every ωdt and γdt. This is a
  defect of QGPU's integrator, ported as is.
- **G5 R4, first run** (job 35704902, `9137a86`, T14 water edge 6a_6e,
  12 evenly spaced windows, REST2 ladder 1 → 0.6 → 1, 80 cycles × 500
  steps, 8 threads, fast mode, 1005 s): ΔG = −0.96 ± 0.37 kcal/mol versus
  −1.11 ± 0.26 from the equilibrium rustFEP campaign (`fep_two_pr`,
  z = +0.34): the ΔG part passes. The acceptance part **fails**: pairs
  0–1 and 10–11 accept 0.000 (inner pairs 0.22–0.70), and their BAR steps
  are +7.5 and −7.9 kcal/mol. Evenly spaced linear-λ windows leave no
  overlap next to the end states; no round trips. See amendment 1 of G5.
- **G2 H3'' with leap-frog BAOAB** (job 35712882, `098b523`, T14 protein
  edge 1a_1c, HMR equilibrated with HMR on, 4 fs, LINCS SETTLE,
  non_bond 12): **met.**
  | Run | Tfree (after 5 ps) | Upot (kcal/mol) | hot atoms after 5 ps | speed |
  | --- | --- | --- | --- | --- |
  | Berendsen 100 fs (reference) | 299.57 ± 0.06 K | −10085.1 ± 3.6 | 0 | 109 ns/day |
  | Langevin 10/ps, seed 2924 | 298.69 ± 0.09 K | −10094.5 ± 4.0 (\|z\| 1.76) | 0 | 90 ns/day |
  | Langevin 10/ps, seed 2925 | 298.65 ± 0.08 K | −10080.5 ± 3.7 (\|z\| 0.90) | 0 | 90 ns/day |

  Both seeds ran 400 ps without a crash, within ±3 K of 298 K, and with
  Upot within 3 combined SE of the reference. The old QGPU scheme ran
  22–38 K hot in the same setup (job 35704607). The 2 fs control without
  HMR ran at 60 ns/day (job 35682083): HMR at 4 fs is 1.5× faster with
  Langevin.
- **G1 B1, B2 gate with leap-frog BAOAB** (job 35713235,
  `feat/qgpu-baoab-hmr` `c986ec1`): fmt, clippy and the fixture-free
  roster pass (112 tests); langevin 6/6, including
  `b1_harmonic_and_constrained_bond_equipartition` (B1: harmonic modes and
  LINCS/SHAKE-constrained bonds at ωdt 0.5, 0.8 and γdt 0.004, 0.4, within
  3 SE and 2 %); hmr 5/5. The exact table (`langevin_harmonic.py`) gives
  T_conf = T_kin = 1.000000 for the new scheme. **B1 and B2 are met.**
- **G1 B3, first run with leap-frog BAOAB** (job 35712881, `098b523`, T14
  water edge 1a_1c, 2 fs, 22 ps per arm): **fails** on the solvent.
  Langevin 10/ps against Berendsen 10 fs: Tfree all 299.42 ± 0.23 vs
  298.27 ± 0.05 K (+1.15 K, |z| 5.0); solvent 299.44 vs 298.28 K
  (+1.17 K, |z| 5.1); solute 298.46 vs 297.94 K (passes); Upot −19436 ±
  10 vs −19452 ± 10 kcal/mol (passes). The old QGPU scheme gave +3.15 K
  in the solvent at 2 fs, so BAOAB removes about two thirds of it. The
  rest is in the rigid (SETTLE) water.
- **G1 L4, L5a, N0 with leap-frog BAOAB** (job 35712880, `098b523`):
  **pass**; the split-versus-whole difference is 0.03–0.23 times the
  Berendsen one.
- **G5 R4 screen arm A** (job 35711873, 12 campaign windows, REST2 off):
  ΔG −1.37 ± 0.31 (z −0.65); acceptance 0.025 and 0.050 at the end pairs
  and 0.000 in the middle, as with REST2 on. REST2 is not the cause; the
  window spacing is.
- **G5 R4 on T15, REST2 on** (job 35715567, rest_min 0.6, otherwise as
  above, 2503 s): acceptance **fails** at the end pairs (0.000 at λ2 0 →
  0.053, 0.075 and 0.100 at the last two pairs; inner pairs 0.13–0.63).
  ΔG 12.88 ± 0.27 (z −1.68) still agrees. Next to the end states the REST2
  scale changes (1 → 0.945) in the same step as the steepest part of the
  soft-core λ path, which removes overlap that REST2 off still has.
  Per amendment 2, R4 is met for the HREX driver by the REST2-off run;
  REST2 across the whole λ ladder is not useful on this leg. QGPU's later
  workflow (b539828c) puts REST2 on a separate branch at each end state,
  which is not part of #144.
- **G5 R4 on T15, REST2 off** (job 35715566, `feat/qgpu-integration`
  `5ab0c04`, FEP_6e_1b water leg, Gapsys soft-core, 20 even windows,
  80 cycles × 500 steps, 8 threads, 1729 s): **met.** Acceptance 0.125–0.750
  for every pair (minimum 0.125 at the last pair); ΔG = 13.19 ± 0.46
  against 13.48 ± 0.24 kcal/mol from the rustFEP T15 equilibrium campaign
  (z = −0.56). No round trip completed in 80 cycles; R4 does not ask for
  one.
- **G5 R4 screen arm C** (job 35711875, 20 campaign windows, REST2 off):
  ΔG −1.74 ± 0.21 (z −1.88, passes); acceptance 0.28–0.83 except **0.000
  at the middle pair** and 0.075 at the last pair. With arms A and B this
  shows the zero-acceptance pairs do not depend on REST2 or on the window
  count: the linear-λ crossover of a hard-core (no soft-core) FEP file.
- **G5 R4 screen arm B** (job 35711874, 20 campaign windows, REST2 0.6):
  ΔG −1.41 ± 0.13 (z −1.03, passes). Acceptance 0.55–0.75 for 16 of 19
  pairs, but 0.075 and 0.050 at the end pairs (λ2 0 → 0.005 and 0.995 →
  1) and **0.000 at the middle pair** (λ2 0.294 → 0.706), whose BAR step
  is small (−0.31 kcal/mol). A small ΔG with zero acceptance means the
  two windows hold different configurations: at linear λ with no
  soft-core the end windows are catastrophe-prone (a vanishing atom's LJ
  core collapses), and the middle pair is the linear-λ crossover. QGPU's
  HREX is meant for soft-core (Gapsys) FEP files.
- **Combined branch gate** (job 35711386, `feat/qgpu-integration`
  `a9a5ee5` = G1 + G2 + G5 + G6): fmt, clippy (`-D warnings`, workspace
  and rustfep-py) and the fixture-free roster pass (117 tests pass; every
  other test fails only on its missing Q fixture). Integration tests:
  rest_scale 6/6 (R1 bitwise at s = 1; R2 components, finite-difference
  forces in all six mode/rule cases, foreign work to 1e-8, fast = exact),
  qgpu_audit 2/2 (S2), hmr 5/5 (H1, H2, N0), langevin 5/5 (L1, L2, L4,
  L5, N0). Python (job 35709160, `c7c866f`): 16/16 (R3, S2, A2, H1).
- **G5 R4, second run** (job 35709161, campaign schedule, 12 windows,
  REST2 1 → 0.6 → 1): ΔG = −1.63 ± 0.26 against −1.11 ± 0.26 (z = −1.39,
  passes). Acceptance fails again: 0.025 and 0.050 at the end pairs
  (Δλ = 0.01, REST scale 1 → 0.903) and **0.000 in the middle** (λ2 0.225 →
  0.775: 12 samples of a sigmoidal schedule leave a large middle gap).
- **G2 H3 diagnosis** (job 35682083, `4f5e1db`, T14 protein edge
  1a_1c, from one state equilibrated at 2 fs without HMR, 100 ps per arm):
  **H3 still fails at 4 fs.**
  - (a) 4 fs, HMR, LINCS SETTLE: crash at step 11310 (45 ps), LINCS
    constraint 1064 = Tyr135 CA–HA (protein, not ligand; masses 9.99 and
    3.02). No relative-error value is printed, so LINCS diverged
    geometrically; it did not merely miss its 1e-6 tolerance.
  - (b) 4 fs, HMR, SHAKE SETTLE: crash at step 7283 (29 ps), SHAKE on
    Trp264 CA–HA, an atom in the excluded shell. Both solvers fail, so the
    cause is not LINCS-specific.
  - (d) 3 fs, HMR, LINCS: **passes**, 100 ps, Tfree 297.9 K, no hot atoms.
  - (e) 4 fs without HMR: crash at step 104 (relative error 2.8e-5). HMR
    therefore extends the stable step, as intended.
  - (ctrl) 2 fs without HMR: passes (298.4 K).
  - Not yet tested: velocities carried unchanged from the non-HMR state
    (hydrogen kinetic energy triples at the switch; review G2 point 2), the
    48 fs pair-list interval at 4 fs, and whether QGPU's own HMR survives
    4 fs on this input.
- **G1 L4, L5a, N0** (job 35682082, `dc9575d`, T14 water edge 1a_1c,
  8 threads): **pass.** 1 vs 8 threads bitwise identical; same seed
  identical, different seeds differ; after 100 + 100 steps the counter is
  200, a reset counter diverges (|dx| ≈ 2.6 Å), and the split-versus-whole
  difference with Langevin is 0.6–3.8 times the Berendsen one (limit 10).
- **G1 L3a/L3b** (job 35682081, `9e66b6e`+`dc9575d` scripts, T14 water
  edge 1a_1c, 20 ps per arm, 20 blocks): **both fail.**
  - Langevin (γ = 10/ps) excess ΔT for (2, 1, 0.5 fs): all +3.35, +1.76,
    +1.15 K (p = 0.77); solvent +3.15, +1.81, +1.16 K (p = 0.72); solute
    +12.79, −0.49, +0.42 K (p = 2.46). The solute excess vanishes as dt²
    (stiff unconstrained modes); the solvent excess does not. It fits
    ΔT ≈ 0.47 K + 1.34 K·(dt/fs), a first-order term. The leap-frog
    dt² hypothesis of amendment 1 is refuted for the solvent.
  - Berendsen control: a constant +0.25 to +0.30 K in the solvent at every
    dt (SE 0.05 K, |z| 5–6); solute within 1 SE. This is the unchanged
    Q-identical Berendsen path, so L3b's assumption was also wrong.
  - Open: whether the first-order solvent term comes from QGPU's scheme
    itself (noise added to the half-step velocity, then SETTLE and
    v = Δx/dt) or from the port. Next: run QGPU's CPU path at `cd32f09f`
    on the same input, and a pure-water box, before any change.
