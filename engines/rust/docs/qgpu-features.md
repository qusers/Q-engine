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
