# Features for parity with QGPU

QGPU is the C++/CUDA engine of Q, which now lives in this repository under
[`engines/qgpu/`](../../qgpu/). The features on this page were added to the
Rust engine so that QGPU and rustFEP are interchangeable for a
perturbation: QGPU runs on a GPU and rustFEP on CPUs, with the same inputs,
the same Python workflow and statistically equivalent results. They follow
QGPU features merged in the public Q repository through pull requests
qusers/Q#126, #139, #144, #145, #146, #153 and #158.

Two rules apply to every feature:

- A rustFEP convention that QGPU does not share counts as a defect, unless
  it repairs a QGPU defect and the deviation is documented here.
- **N0.** An input that does not request a new feature gives byte-identical
  outputs to the engine without the feature, in exact and in fast mode.

The sections below are labelled G1 to G7, as the code and tests cite them.

## G1 Langevin thermostat (not on main)

The `[MD]` keys `thermostat`, `langevin_friction` (`langevin-friction`,
1/ps, default `1000 / bath_coupling`) and `langevin_seed`
(`langevin-seed`, default `random_seed`, or 1 when absent) are parsed, so
QGPU inputs are accepted. Only `thermostat berendsen` runs.
`thermostat langevin` is refused with an input error; the message refers
to "PR #40", the pull request of the original repository that holds the
Langevin work. Running Langevin dynamics is not supported yet.

The planned rustFEP integrator differs from QGPU on purpose. QGPU adds
the noise to the leap-frog half-step velocity, which overheats stiff modes
(see [Measured results](#measured-results)). rustFEP is to use a splitting
that samples configurations correctly (BAOAB in leap-frog form), with
QGPU's keys and noise stream.

## G2 Hydrogen mass repartitioning (HMR; qusers/Q#126, #153)

HMR makes solute hydrogens heavier and their bonded heavy atoms lighter by
the same amount. The total mass stays the same, and the fastest bond
vibrations slow down, which allows a longer time step.

| `[MD]` key | Default | Meaning |
| --- | --- | --- |
| `hmr` | `off` | `on`/`off`/`1`/`0`/`true`/`false`/`yes`/`no`, case-insensitive. |
| `hmr_target_mass` or `hmr-target-mass` | `3.024` | Hydrogen mass in amu. Giving both spellings is an error, and so is a non-finite or non-positive value. |

- Each solute hydrogen bonded to a heavy atom (mass ≥ 4.0) takes the
  target mass, and its heavy atom gives up the difference. Solvent atoms
  are untouched. A hydrogen bonded to two heavy atoms is an error.
- Hybrid topologies with `[softcore]` follow qusers/Q#153. An atom whose
  soft-core flags differ between the states belongs to one state only, and
  gives up mass only for that state's hydrogens. A heavy atom present in
  both states gives up the smaller of the two per-state amounts, so it
  keeps its heavier per-state mass. When the two amounts differ, the state
  with more one-state hydrogens is heavier by that difference. This
  follows from #153's rule.
- Masses are computed once, in f64 (`rustfep::hmr::atom_masses`). Every
  consumer uses them: the integrator, SHAKE, LINCS, SETTLE, temperature
  and degrees of freedom, initial velocities, sequence restraints,
  periodic-box centres of mass and the minimisers.
- The run log reports HMR only when `hmr on`, which preserves N0.
- Python: `Engine.update_config(hmr=..., hmr_target_mass=...)`.
- The Metal path refuses HMR.

Deviation from QGPU: a target mass that would leave a heavy atom with a
mass ≤ 0 is an error. QGPU does not check this.

## G3 FEP constraints and improper forms (qusers/Q#146)

QGPU #146 brought QGPU into line with Q6, which rustFEP already follows.
This item was an audit (**S1**). It covered the following:

- the FEP `[shake_constraints]` reader (new and legacy formats, offset
  applied to both atoms);
- skipping topology bonds redefined in `[change_bonds]`;
- the constraint length `Σ λ_s d_s`;
- overwriting an existing constraint;
- keeping the bond energy of an FEP-only constraint;
- the improper form: periodic for AMBER, harmonic for GROMOS and CHARMM,
  and always harmonic for Q impropers.

The audit found parity, with two intentional corrections: coupled
constraint groups converge together
([shake-convergence.md](shake-convergence.md)), and the harmonic Q
improper is differentiated exactly at the plane
([q-planar-derivatives.md](q-planar-derivatives.md)).

**S2** adds input checks and a rebuild when λ changes:

- Both atoms of an FEP constraint must be distinct and in the same molecule.
- Each state's distance must be finite and positive, and so must the
  weighted length and its square. QGPU checks only `dist <= 0`.
- `Engine.update_config(lambdas=...)` rebuilds the FEP constraint lengths.
- NEQ refuses state-dependent lengths ([neq.md](neq.md)).

## G4 Energy-only work on non-energy steps (qusers/Q#145)

QGPU #145 accumulates energies only on energy steps and moves 1-4 pairs
and impropers to f32 on CUDA. The f32 change is not ported, because mixed
precision is opt-in under the engine's precision policy
([AGENTS.md](../AGENTS.md)). The energy-skip part was assessed for the CPU
fast path and the Metal path. No speed change was made.

## G5 REST2 and Hamiltonian replica exchange (qusers/Q#144)

REST2 (replica exchange with solute tempering) scales the Q-atom
interactions by a factor s in (0, 1], as QGPU's `rest_scale.h` does:

- s for Q–Q nonbonded pairs, Q torsions (including Morse-coupled ones) and
  topology torsions whose four atoms are all Q atoms;
- √s for Q–protein and Q–water nonbonded pairs;
- 1 for everything else.

| Input | Default | Meaning |
| --- | --- | --- |
| `[MD] rest_scale` (`rest-scale`) | 1.0 | Scale s of the run. |
| `[foreign_rest]` (`foreign-rest`) | all 1.0 | One scale per `[foreign_lambdas]` target, so the foreign work includes the change of scale. |

REST2 is refused with NEQ (`[lambda_scaling]`), EVB `[off_diagonals]` and
the Metal path. At s = 1 the unscaled kernels and summation orders run
unchanged. Foreign work with REST2 works for Gapsys, Beutler and linear
FEP. `RunResult.final_foreign_work` gives the foreign work at the final
coordinates, which HREX swaps use. See also
[qgpu-rest-output.md](qgpu-rest-output.md).

Hamiltonian replica exchange (HREX) is in the `rustfep.hrex` module, with
the command `python -m rustfep.run_hrex`. It ports QGPU's `hrex.py` and
`run_hrex.py`. It runs one in-memory `Engine` per window
(`Engine.copy()`), uses QGPU's swap acceptance, and computes BAR on
neighbour works in log space with unequal sample counts. It writes no
per-window `.en` or `.fhe` files, only one summary TSV
(`write_summary_tsv`).

HREX is meant for soft-core (Gapsys) FEP inputs. With linear λ and no
soft-core, neighbouring windows at the end states and at the crossover can
show zero swap acceptance.

## G6 Python API (qusers/Q#139)

The `rustfep` package offers the names QGPU's `qgpu` package provides. The
comparison table is in [python-api.md](python-api.md) (**A1**). Added
(**A2**):

- Typed errors (`rustfep/errors.py`): `QgpuError(RuntimeError)`,
  `InputError(QgpuError, ValueError)`, `ConstraintError(QgpuError)` (raised
  on SHAKE, LINCS or SETTLE failure; the engine state is unchanged), and
  `CudaError(QgpuError)` (defined for compatibility, never raised).
- `Config`, `FIXED`, `Config.from_inp(path, **overrides)` (parsed by
  rustFEP's own reader), and the restraint dataclasses `Coord`,
  `SeqRestraint`, `PosRestraint`, `DistRestraint`, `AngRestraint` and
  `WallRestraint`.
- `Engine(config_or_path, workdir, device=0, precision="double")`. `device`
  is ignored, and any precision other than `"double"` raises `InputError`.
- `Engine.update_config` with QGPU's changeable keys, plus `log`,
  `coordinates()`, `close()`, context-manager use and `load_restart`.
- `RunResult.foreign_lambdas`, `foreign_work` (shape `(n_frames, M)`) and
  `final_foreign_work` (shape `(M,)`). They are `None` for runs without
  `[foreign_lambdas]`.
- `[files]` paths under `workdir` are written relative to it. A path still
  longer than Q's 80-character limit raises `InputError`.
- Typed restraint records are validated before the engine changes.

Deliberate differences: `polarisation` fields are written as Q6's
`polarization` keys. `Config` allows `energy > 0` with no energy file,
because energies are kept in memory. `Engine` keeps Q's per-run
continuation semantics instead of QGPU's persistent thermostat and list
state ([python-api.md](python-api.md)).

## G7 Interchangeability with QGPU

- **I1 Inputs.** rustFEP accepts the `.inp` files that QGPU's `Config`
  writes, including hyphen and underscore spellings of keys and sections,
  multi-token `[foreign_lambdas]` and `[foreign_rest]`, and
  `[foreign_lambdas]` with `energy = 0`.
- **I2 Python API.** `Config` has all of QGPU's fixed and changeable
  fields, and `Engine` has every method QGPU's `fep` package uses. A test
  checks this against the source of the vendored `fep` package.
- **I3 Workflow.** QGPU's unmodified `fep` package, vendored in
  [`scripts/qgpu/qgpu_fep/`](../scripts/qgpu/qgpu_fep/README.md), runs on
  rustFEP after one line:

  ```python
  import rustfep.qgpu_compat; rustfep.qgpu_compat.install()
  ```

  `install()` aliases `qgpu` to `rustfep` and replaces
  `fep.async_engine.AsyncEngine` with an in-process engine, without
  editing any `fep` source. `scripts/qgpu/run_qgpu_hrex_t15.py` runs
  QGPU's replica-exchange workflow this way.

## Criteria referenced from the code

| Label | Definition | Enforced by |
| --- | --- | --- |
| N0 | Inputs without a new feature give byte-identical outputs. | `hmr::n0_hmr_off_is_byte_identical_and_silent`, `test_hmr.py::test_hmr_off_n0_matches_no_hmr_key`, `rest_scale::r1_scale_one_matches_no_rest_bitwise` |
| H1 | HMR reproduces QGPU's masses on a non-FEP topology and on #153's hybrid case. A hydrogen bonded to two heavy atoms is an error. | unit tests in `src/hmr.rs`, `hmr::input_parsing_and_rejections`, `hmr::consumers_all_use_hmr_masses` |
| H2 | Solute mass is conserved without FEP, and per state with FEP, apart from #153's documented exception. | unit tests in `src/hmr.rs` |
| S2 | FEP constraint targets are checked, and rebuilt when λ changes. | `qgpu_audit::fep_shake_rejects_invalid_targets_at_build_time`, `qgpu_audit::fep_shake_constraints_parsing_offset_and_overwrite`, `test_qgpu_parity.py::test_g3_s2_fep_shake_rebuilt_on_update_config_lambdas` |
| R1 | REST2 with s = 1 meets N0. | `rest_scale::r1_scale_one_matches_no_rest_bitwise` |
| R2 | At s ≠ 1, each scaled component equals s or √s times the unscaled one (1e-12 relative). Forces pass a central finite-difference check, and foreign work equals the difference of two energy evaluations. | `rest_scale::r2_scaled_components_match_s_and_sqrt_s`, `r2_forces_match_central_finite_differences`, `r2_foreign_work_matches_energy_difference`, `r2_fast_mode_matches_exact` |
| R3 | HREX unit tests: swap acceptance (QGPU's formula), detailed balance on a two-window toy, `rest_ladder`, and BAR on neighbour works. | `test_hrex.py`, `test_hrex_engine.py` |
| R4 | An HREX run of one soft-core (Gapsys) water leg completes with swap acceptance above 0.1 for every pair, and its ΔG lies within 3 combined SE of equilibrium rustFEP for that leg. | `scripts/qgpu/hrex_t15.py` (needs campaign inputs; see [Measured results](#measured-results)) |
| A1 | [python-api.md](python-api.md) lists every public `qgpu` name with its rustFEP equivalent or the reason it is absent. | documentation |
| A2 | The API gaps QGPU workflows need are implemented and tested. | `test_qgpu_parity.py::test_g6_*` |
| I1 | QGPU-written inputs and key spellings are accepted with the same meaning. | `qgpu_interop_inputs.rs`, `test_qgpu_surface.py::test_qgpu_literal_inp_and_energy_zero_foreign` |
| I2 | The Python surface matches QGPU's `fep` package usage. | `test_qgpu_surface.py::test_recorded_qgpu_api_surface`, `test_ast_surface_matches_vendored_qgpu_fep` |
| I3 | QGPU's unmodified `fep.run_hrex` runs on rustFEP through `qgpu_compat.install()`, with acceptance above 0.1 for every pair and ΔG within 3 combined SE of equilibrium. | `test_qgpu_surface.py::test_qgpu_compat_install_and_unmodified_fep_smoke`, `test_qgpu_i3.py`, `scripts/qgpu/run_qgpu_hrex_t15.py` |

Rust tests are in `crates/rustfep/tests/` and Python tests in
`crates/rustfep-py/tests/`.

## Measured results

These are historical measurements on the original development hardware.
The validation runs used thrombin campaign inputs that are not part of
this tree.

- **R4.** On a Gapsys water leg (20 evenly spaced windows, REST2 off),
  swap acceptance was 0.125 to 0.750 for every pair. ΔG was
  13.19 ± 0.46 kcal/mol, against 13.48 ± 0.24 from equilibrium FEP
  (z = −0.56). With REST2 across the whole λ ladder (rest_min 0.6), the end
  pairs fell below 0.1. REST2 across the ladder was not useful on this leg.
- **I3.** QGPU's unmodified workflow on rustFEP, on the same leg (16 λ
  windows plus a REST2 branch, 20 windows, Berendsen, fast mode): mean
  acceptance was 0.30 and the minimum 0.16. ΔG was
  13.67 ± 0.23 kcal/mol, against 13.48 ± 0.24 from equilibrium FEP
  (z = +0.59).
- **HMR at 4 fs.** On a protein leg with HMR, LINCS and SETTLE, Berendsen
  coupling with a 10 fs time constant crashed within about 10 ps, in
  aromatic CA–HA constraints. A 100 fs time constant ran stably. QGPU's
  Langevin update ran 22–38 K too hot in the same setup. An exact analysis
  of that update for a harmonic mode gives a configurational temperature
  7–43 % too high at ωdt = 0.5–0.8. A leap-frog BAOAB prototype held
  298.7 K over 400 ps for two seeds.
