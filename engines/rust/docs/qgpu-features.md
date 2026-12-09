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

### G4 GPU speed changes of #145

- **P1.** A written assessment for the CPU fast path and the Metal path:
  whether energies are still accumulated on steps that do not need them,
  and whether off-diagonal (EVB) terms are evaluated only on energy steps.
- **P2.** An energy-skip change is made only if it is missing, and it is
  kept only if the standing speed rule holds: the 95 % CI upper bound of
  the paired ratio is below 0.99. The f32 change for 1-4 pairs and
  impropers is **not** ported: mixed precision needs the user's approval.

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
