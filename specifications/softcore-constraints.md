# Nonlinear soft-core with Q dev constraint rules

> **2026-11-24:** rustFEP no longer writes `.en` or `.fhe` files for nonlinear
> soft-core runs; the energy table holds both ([foreign-work-table.md](foreign-work-table.md)).
> The byte comparisons with Q's `run.en`/`run.en.fhe` below are now made on
> the table (`tests/support/foreign_table.rs`), and the foreign-work BAR is
> `rustfep bar`. Results below are as recorded at the time.

Branch `test/softcore-constraints`. PR #8 ported Gapsys/Beutler soft-core
and foreign work from Q `feature/softcore-charge-changing`
(`SOFTCORE_REVISION`, [softcore-nonlinear.md](softcore-nonlinear.md)). PR #5 ported LINCS, SETTLE
and strict SHAKE from Q `dev` (`DEV_REVISION`, [lincs-settle.md](lincs-settle.md)). Each was
validated alone. This document covers the two together, including the merge
points that were resolved by hand in `md/mod.rs` and `qdyn.rs`.

## Reference (task A)

After `git fetch` (2026-11-22), Q `dev` `74f4739c` is an **ancestor** of
the soft-core pin `998f7498` (`git merge-base --is-ancestor`). The soft-core
branch is dev plus 20 commits (`git log 74f4739c..998f7498`). None of them
touches `lincs.f90`, `lincs_mpi.f90` or `settle.f90`. The subroutines
`apply_constraints`, `shake`, `init_lincs` and `init_settle` in `md.f90` are
textually identical at both pins. So `SOFTCORE_REVISION` already contains both
features. It is the reference: an upstream revision, not a constructed merge,
and no merge patch is needed. No newer branch carries both: after the fetch,
`feature/softcore-charge-changing` is still at the pin, and the only branches
committed more recently (`feature/qgpu_support_python_api`, and
`feature/persistent-qdyn` on the same day) do not contain it.

The same build as the soft-core fixtures is used: `git archive` of
`SOFTCORE_REVISION` plus `reference/q6/qdyn-softcore.patch` (the
full-precision dump). The pin also contains `1ba96fe8` (bonded singularity
handling). rustFEP applies it whenever the soft-core method is nonlinear,
so it is **not** reverted here, unlike the Q dev constraint fixtures (which
use STANDARD soft-core and revert it).

## Fixtures

`python3 scripts/bench/locked.py python3 scripts/reference/softcore_constraint_cases.py $Q`
builds the reference in `build/qdyn-softcons` and writes
`reference/system/softcore-constraints/`. System: the soft-core fixtures'
Na⁺/benzene/SPC water sphere, arithmetic rule unless stated. The FEP is the
**charge-changing** perturbation of `softcore_cases.py`: C1, C4, H7 and H10
go to DUM, and the two carbons go to −0.5 e in state 2 (net −1 e), with the
per-state Born term (`perstate_born_correction on`, `charge_correction off`,
`polarization_adaptation off`, `polarization_zero_offsets on`). Runs are 50
steps of 1 fs with pair lists, trajectory and dumps every 25 steps
(`non_bond 25`, so dumped frames fall on list updates), energy every 5,
`[foreign_lambdas]` 0, 0.25, 0.5, 0.75 and 1, and the default
correction-only foreign mode unless stated. Constraint sets, all written with
Q dev keys:

| Set | Keys |
| --- | --- |
| `shake` | `constrain_solvent on`, `constrain_solute on`, `constraint_algorithm SHAKE SHAKE` (strict SHAKE) |
| `lincs` | `constrain_solvent on`, `constrain_solute on`, `constraint_algorithm LINCS LINCS` |
| `settle` | `constrain_solvent on`, `constrain_solute off`, `constraint_algorithm SHAKE SETTLE` |
| `lincs_settle` | `constrain_hydrogens on`, `constraint_algorithm LINCS SETTLE` |

Cases:

- `{gapsys,beutler}_{set}_l{000,025,050,075,100}`: 40 window runs. Windows
  0, 0.5 and 1 are also dumped (x and total gradient at steps 0 and 25,
  with v and per-state energies).
- `{gapsys,beutler}_geometric_lincs_settle_l050`: the geometric rule, dumped.
- `gapsys_lincs_settle_validate_l050`, `beutler_shake_direct_l050`: the other
  two foreign modes.
- Restarts. `rst_seed` is Gapsys `lincs_settle` at 0.5 with **adaptive**
  polarisation, run for 100 steps (Q adapts the offsets every
  `itdis_update` = 100 steps), so its `final.re` carries nonzero offsets. Starting from that
  file with no new velocities: `rst_adaptive` (adaptive, so the offsets are
  read) and `rst_zero` (the Born settings, so `polarization_zero_offsets`
  discards them).
- Rule selection: `gapsys_legacy_keys_l050` (`shake_solvent on`,
  `shake_solute on`, no Q dev key) and `gapsys_no_keys_l050` (no constraint
  key at all).

Every case keeps `run.inp`, `system.fep`, `run.en`, `run.en.fhe`, `run.dcd`,
`final.re`, Q's constraint echo lines and the case metadata in `cases.json`
(revision, patch hash, compiler, flags).

## Acceptance criteria (written before evaluation)

"Identical" means equal bytes for files and equal binary64 values otherwise.
rustFEP runs in its library default (exact mode).

- **SC1 Reference.** The ancestry and the unchanged constraint sources above
  are recorded by the fixture script in `cases.json` (checked at build time;
  the script stops if they fail).
- **SC2 Echo.** For every case, rustFEP resolves the same switches,
  algorithms and per-solver constraint counts as Q's echo.
- **SC3 Static terms.** On every dumped frame (x from Q), these are identical
  to Q: per-state `EQ` (total including Born, qq/qp/qw el and vdW),
  `E%potential` and the total gradient `d`.
- **SC4 Files.** For every window, geometric, foreign-mode and restart case,
  rustFEP writes `run.en`, `run.en.fhe`, `run.dcd` and `final.re`
  identical to Q's.
- **SC5 Finite differences.** For each method × constraint set at state-2
  weights 0, 0.25, 0.5, 0.75 and 1, on Q's dumped step-25 frame of the
  nearest dumped window, with LRF off for this check: the analytic total
  gradient on every solute atom (benzene and Na⁺) matches a central
  difference (h = 1e-5 Å) of the sum of the energy terms a solute atom can
  change (solute–solute, solute–water, bonded, solute restraints, λ-weighted
  Q energies including Born), within |Δ| ≤ 1e-6·max(1, |g|). The bonded terms
  are the ones the constraint set leaves. Justification as in
  softcore-nonlinear C5: the water–water terms, which cannot change, are left
  out of the sum, so the rounding of the difference is set by sums of
  magnitude ≲ 1e3 kcal/mol (≲ 1e-8 after division by 2h). Truncation is
  O(h²V''') ≲ 1e-7.
- **SC6 Restart.** `rst_adaptive` and `rst_zero` meet SC4. The offsets
  `rst_seed` writes are nonzero (otherwise the check would not
  discriminate). The same two runs started from a `Start::State` holding the
  seed's nonzero offsets (the Python engine's path) also write Q's files.
- **SC7 Threads.** SC3, SC4 and SC6 hold with `RUSTFEP_THREADS=1` and `=4`.
  In fast mode (CLI default), every window case writes identical `run.en`
  and `run.en.fhe` on 1 and 4 threads.
- **SC8 BAR.** QligFEP's `analyze_fhe` (`src/QligFEP/analyze_fhe.py` at
  `SOFTCORE_REVISION`, `skip=0`) gives a result dict (ΔG per adjacent pair,
  total ΔG, overlap diagnostics) equal to Q's for every method × constraint
  set, when fed rustFEP's five window sidecars (exact mode). In fast mode the
  totals agree within 1e-6 kcal/mol (reported, not gated).
- **SC9 Rule selection.** For `gapsys_legacy_keys_l050` and
  `gapsys_no_keys_l050`, rustFEP either writes Q's four files (SC4), or
  refuses the input with an error that names the cause. Running silently
  with constraint rules different from the branch's is a failure.
- **SC10 Merge points (task C).** Each hand-resolved merge point has a test
  that fails when the resolution is undone, shown by a mutation check
  (break, see the failure, restore):
  1. `.fhe` named from `Outputs::energy` (not the input's energy file name;
     since 2026-11-24 no `.fhe` is written and the test is
     `sc10_library_outputs_of_a_nonlinear_run`);
  2. `polarization_zero_offsets` in `Start::RestartFile`;
  3. `polarization_zero_offsets` in `Start::State`;
  4. bonds and angles removed by LINCS/SETTLE (`constraints.removed_bonds`,
     `cleared_angles`) excluded from the bonded terms alongside SHAKE's;
  5. `qgpu_singularity` set for nonlinear inputs whatever the constraint set.
- **SC11 Unchanged.** All existing oracles pass unchanged, plus the common
  checks (fmt, clippy, tests at 1 and 4 threads, release with ignored tests,
  fixture verification, the Python tests).

## Results (2026-11-22, Apple M4, shared machine)

Commands:
- `cargo test --release -p rustfep --test softcore_constraints -- --include-ignored`,
  at `RUSTFEP_THREADS=1` and `=4`.
- `python3 scripts/bench/locked.py uv run --no-project --with numpy --with scipy python scripts/reference/softcore_constraint_threads.py $Q`,
  run after `cargo build --release -p rustfep-cli`.

| Criterion | Status | Evidence |
| --- | --- | --- |
| SC1 reference | met | `cases.json` `reference_checks`: dev is an ancestor; 20 commits after dev; no change to `lincs.f90`, `lincs_mpi.f90` or `settle.f90`; `apply_constraints`, `shake`, `init_lincs` and `init_settle` identical; only `feature/softcore-charge-changing` contains the pin. Not a constructed merge |
| SC2 echo | met | `sc2_constraint_echo_matches_q`: all 52 cases (the two SC9 cases with `constraint_rules dev`) |
| SC3 static terms | met | `sc3_static_terms_match_q`: 26 cases × 3 frames (steps 0, 25, 50): per-state EQ, E%potential, every nonbonded, bonded and restraint energy, the total gradient and the nbqp/nbqw sizes, all bit-identical |
| SC4 files | met | `sc4_all_cases_match_q` (44 cases: 40 windows, 2 geometric, validate, direct) and `sc4_one_window_per_constraint_set_matches_q` (default suite): `run.en`, `run.en.fhe`, `run.dcd`, `final.re` identical |
| SC5 finite differences | met | `sc5_forces_match_finite_differences`: 1560 components (2 methods × 4 sets × 5 weights × 13 solute atoms × 3) within 1e-6·max(1,\|g\|) |
| SC6 restart | met | `sc6_restarts_match_q`: the seed's offsets are nonzero, and `rst_seed`, `rst_adaptive` and `rst_zero` are identical to Q; `sc6_restarts_from_state_match_q`: the same through `Start::State` |
| SC7 threads | met | everything above passes at 1 and 4 threads; fast mode: all 40 windows write identical `run.en`/`run.en.fhe` on 1 and 4 threads |
| SC8 BAR | met | `analyze_fhe` result dicts equal Q's for all 8 method × set series (total ΔG, for example, Gapsys/SHAKE −79.50664429743223 kcal/mol on both); fast mode is within 8e-13 kcal/mol |
| SC9 rule selection | **defect found, fixed by refusal** | see below; `sc9_rule_selection_matches_the_branch` |
| SC10 merge points | met | mutation checks below |
| SC11 unchanged | met | fmt, clippy, `cargo test --workspace` (1 and 4 threads), release `--include-ignored` and `scripts/python/test.sh` all pass. `verify_fixtures.py` matches all listed files but exits 1 only on unlisted files of other agents' branches (`minconstr/`, `qfep-dev/`) in the shared directory |

**SC9 defect.** The soft-core branch is Q dev plus soft-core. So for an input
with the legacy keys (`shake_solvent on`, `shake_solute on`) it runs dev's
strict SHAKE, and for an input with no constraint key it runs dev's default
(SETTLE water). rustFEP reads such inputs with Q main's rules, so it ran
Q main's SHAKE: `run.en` differed from the branch, and with no keys it
constrained the water by SHAKE instead of SETTLE. Fix (`md/nonlinear.rs`,
`check`): a nonlinear soft-core input read with Q main rules is
refused when any constraint is on or `excluded_thermostat frozen` is set.
The message names `constraint_rules dev`. With that key both inputs
reproduce the branch's four files. Refusing was chosen over switching the
rules automatically. `input::parse` decides the rules before the FEP file is
read, so switching would need the input re-read inside `System`. The refusal
is local, and rustFEP never runs silently with rules that differ from the
branch. Inputs with every constraint off (all existing soft-core fixtures)
are unaffected.

**SC10 mutation checks.** Each resolution was undone in turn and
`cargo test --release --test softcore_constraints` was run. The listed tests
failed each time, and the file was then restored:

| Merge point (file) | Mutation | Failing tests |
| --- | --- | --- |
| `.fhe` from `Outputs::energy` (`qdyn.rs`) | name from `inp.ene_file` | `sc10_fhe_named_from_energy_output` |
| zero offsets, `Start::RestartFile` (`qdyn.rs`) | condition dropped | `sc6_restarts_match_q` (`rst_zero/run.en`) |
| zero offsets, `Start::State` (`qdyn.rs`) | condition dropped | `sc6_restarts_from_state_match_q` (`rst_zero/run.en`) |
| `constraints.removed_bonds` (`md/mod.rs`) | chain dropped | SC3, SC4, SC6, SC9, SC10 |
| `constraints.cleared_angles` (`md/mod.rs`) | chain dropped | SC3, SC4, SC6, SC9, SC10 |
| `bonded.qgpu_singularity` (`md/mod.rs`) | set to false | SC3 (8 gradient components at step 25), SC4, SC6, SC9, SC10 |

**Fixture design changes made during evaluation** (to the fixture inputs,
not to the criteria). Pair lists every 25 steps instead of 10, so dumped
frames fall on list updates. Velocities added to the dumps: the radial
restraint uses the current temperature, and the first SC3 run failed only on
`r_solvent_radial` without them. The restart seed was lengthened to 100
steps after the first SC6 run found zero offsets at 50 steps.

**Untested.** Nonlinear soft-core with minimisation: the branch carries
`7d2342bc`, which keeps minimisation out of the polarisation statistics;
it was not ported and is not refused. Periodic boxes (refused for the
nonlinear methods). The Metal path. Q-state bonded terms and LINCS failures
under soft-core. Long-run ΔG statistics against independent Q replicas: the
50-step windows check reproducibility only, not convergence.

## Validation status

| Area | Status |
| --- | --- |
| Nonlinear soft-core with Q dev constraints (strict SHAKE, LINCS, SETTLE, LINCS+SETTLE), Q 998f7498 (contains dev 74f4739c) | done: energies, forces, `.en`/`.fhe`/`.dcd`/`.re` and BAR bit-identical, restarts with polarisation offsets, 1/4 threads; this document |
| Nonlinear soft-core input read with Q main constraint rules | refused when constraints are active (needs `constraint_rules dev`); [#51](../engines/rust/docs/shake-convergence.md) changes convergence, not this solver-selection requirement |
