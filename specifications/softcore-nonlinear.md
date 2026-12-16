# Nonlinear soft-core (Gapsys, Beutler), per-state Born term, foreign work

> **2026-11-24:** rustFEP no longer writes `.en` or `.fhe` files for nonlinear
> soft-core runs; the energy table holds both ([foreign-work-table.md](foreign-work-table.md)).
> The byte comparisons with Q's `run.en`/`run.en.fhe` below are now made on
> the table (`tests/support/foreign_table.rs`), and the foreign-work BAR is
> `rustfep bar`. Results below are as recorded at the time.

Port of Q branch `feature/softcore-charge-changing` at `998f7498a4`
(`SOFTCORE_REVISION` in `scripts/reference/q_revision.py`; the branch has
not moved past the pin as of 2026-11-21). The user lifted the earlier
"STANDARD only" restriction for this work. Everything else in rustFEP keeps
Q `main` `ebb00769` as its reference.

## Scope (what the branch adds, and what rustFEP takes)

Taken (commits `ebb00769..998f7498`, `src/q6`):

- `qsoftcore.f90`: Gapsys (JCTC 2012) and Beutler (1994, s=6, p=2)
  LJ and Coulomb pair potentials, their radii and the energy differences
  used for foreign work.
- FEP file: `softcore_method STANDARD | BEUTLER | GAPSYS` (the branch
  renames Q main's `BEUTLER_COUL` to `BEUTLER`), `gapsys_scale_linpoint_lj`,
  `gapsys_scale_linpoint_q`, `gapsys_sigma_q`, `beutler_alpha_lj`,
  `beutler_alpha_c`, with the branch's validation; `[softcore]` values are
  per-state activation flags for the nonlinear methods (magnitude ignored,
  `|alpha| > 1e-6`), with the stricter `[softcore]` line checks.
- `get_fep` checks (fail closed): two states, λ in [0,1] summing to one,
  `[change_atoms]` required, sphere only, no NEQ, no EVB off-diagonals, no
  library charges, activation flags consistent with DUM atoms and with
  atoms whose LJ wall vanishes in the other state (`ca62da3d`),
  charge-changing perturbations need `perstate_born_correction on` and
  `charge_correction off`, energy output needs `[foreign_lambdas]` that
  include the source state-2 weight.
- Kernels (sphere): `nonbon2_qq` nonlinear branch (Q–Q and Q–solute
  entries of the Q–Q list), `nonbon2_qp_nonlinear`, `nonbon2_qw_softcore`
  (SPC and three-atom solvent), for both combination rules
  (`softcore_lj_pair`, geometric fallback sigma 3 Å, `368736a0`), with the
  table path (LJ code 1, radii fixed at start-up) and the general path
  (LJ code 3 and foreign direct evaluation), each with its own rounding.
- Legacy offset fix (`26befc72`): Q–solute entries of the Q–Q list read
  `sc_lookup` at the partner's atom type instead of column `natyps`
  (arithmetic `nonbon2_qq` and `nonbon2_qq_lib_charges` only; the
  geometric kernels are unchanged on the branch).
- `[solvent] perstate_born_correction`, `born_dielectric` (`81beb8cc`):
  `E_Born(s) = -C (Q_env + Q_s)^2`, `C = 332.0637 (1 - 1/eps)/(2 rwat)`,
  added to `EQ(s)%total` and λ-weighted to `E%potential`; the changed
  summation order of `crgQtot` when it is on.
- `[solvent] polarization_adaptation`, `polarization_zero_offsets`
  (`8d569722`).
- `[MD] foreign_hamiltonian_mode correction | direct | validate` and
  `[foreign_lambdas]`; the `<energy file>.fhe` sidecar
  (`Q_FOREIGN_WORKS_V2`) written at energy steps, before the update.
- qfep: refuses an energy file with a `.fhe` sidecar (`d632d38e`).
- Bonded singularity handling (`1ba96fe8`, QGPU's): angle cosines clamped
  at ±0.999 for the energy, and torsions, periodic impropers and Q
  torsions with |sin φ| < 1e-6 use the analytic limit of −dU/dφ / sin φ.
  Found during evaluation: the fixtures' frame 0 has an exactly planar
  benzene ring, so its torsions take the limit path and Q main's
  `-1/sin φ` gradient differs (by up to 1e-6 kcal/mol/Å). rustFEP applies
  it **only with the nonlinear methods** (`BondedTerms::qgpu_singularity`,
  `QBonded::qgpu_singularity`) in this historical comparison.
  **Later correction:** [#49](../engines/rust/docs/q-planar-derivatives.md) uses regular
  Cartesian derivatives for planar Q torsions and impropers in both
  modes. The ordinary terms and angle clamps aren't part of that change.

Not taken (other ports, or outside `src/q6` physics):

- LINCS, SETTLE, stricter SHAKE convergence, FIRE (and `7d2342bc`, which
  keeps FIRE out of the polarisation statistics), `frozen` removal, qfep
  `energies.csv` and BAR iteration cap: other agents' branches. The
  fixtures use no constraints, no minimisation and no frozen atoms, so
  these do not enter the comparison.
- Foreign-work BAR analysis (`analyze_fhe.py`, `qligfep_fhe_analyze`,
  qresfep integration): **decision (2026-11-21) — stays in Python tooling;
  superseded 2026-11-24: ported to `rustfep bar` on the energy table,
  [foreign-work-table.md](foreign-work-table.md).** It is a
  QligFEP analysis of the `.fhe` sidecar, not part of qfep; rustFEP writes
  the sidecar byte-identical to Q (criterion C6), so QligFEP's analysis
  reads rustFEP output unchanged, which is the interchangeability goal.
  rustFEP's qfep refuses such files exactly as the branch's qfep does.
  No estimator is implemented in Rust, so there is no estimator output to
  reproduce; C10 records that QligFEP's reader accepts rustFEP's sidecar.

## Legacy behaviour and the offset fix

The branch changes STANDARD results only through `26befc72` (arithmetic
rule, Q–solute pairs of the Q–Q list, nonzero soft-core alphas). rustFEP
keeps Q `main` as the default, so every existing oracle stays
bit-identical. The branch's indexing is selected per FEP file with a
rustFEP key in `[FEP]`:

    softcore_qsolute_offset atom_type   # Q 998f7498 (branch)
    softcore_qsolute_offset last_type   # Q main ebb00769 (default)

Q ignores unknown `[FEP]` keys, so the file stays readable by both. The
nonlinear methods do not use `sc_lookup` and are unaffected.
**Question for the coordinator/user:** switch the default to the fixed
indexing when Q `main` takes the branch.

## Fixtures

`python3 scripts/reference/softcore_cases.py $Q` (under
`scripts/bench/locked.py`) builds the patched branch qdyn and qfep in
`build/qdyn-softcore` and writes `reference/system/softcore/`. The patch
`reference/q6/qdyn-softcore.patch` is the BENDFEP_DUMP of
`reference/q6/qdyn.patch` ported to the branch (dispatch as the branch's
`pot_energy`, per-state DQW added, no dump during foreign evaluation, no
SHAKE record; the signal handlers declared as subroutines so the branch
builds with gfortran 15). System and cases are listed in the script's
docstring: Na+ and benzene in a 20 Å SPC water sphere (`Na-benzene-water.top`;
Na+ gives Q–ordinary pairs outside the Q–Q list) with the branch's own
engine-test perturbation (4 benzene atoms annihilated, plus a 0 → −1 e
charge-changing variant with the Born solvent settings), {Gapsys,
Beutler} × {arithmetic, geometric} × state-2 weight {0, 0.5, 1},
charge-changing at 0.5, a three-atom-solvent variant (water H with LJ) at
0.5, 20 steps dumped every 10; six 50-step driver runs (energy every 5
steps, foreign targets 0, 1e-4, 0.5, 0.9999, 1) covering the three
foreign modes and both charge-changing rules; a STANDARD arithmetic case
with maximum-potential alphas (and Q hydrogens with LJ, so a Q-solute
pair's lookup column changes the energy) from both the branch and Q main;
and a grid of the `qsoftcore` functions
(`scripts/reference/softcore_grid.f90`). Hashes are in
`reference/fixtures.sha256`.

## Acceptance criteria (written before evaluation)

Bit-identical means equal binary64 values (or equal bytes for files).

- **C1 Pair functions.** Every `qsoftcore` evaluation on the grid
  (`softcore_grid.txt`: both methods, LJ and Coulomb, energies, dV/dr/r,
  overlap flags, radii, energy differences; r² = 0, inside and outside the
  soft radius, zero parameters, negative decoupling) is bit-identical.
- **C2 Inputs.** The new FEP and qdyn keys are read as the branch reads
  them, and every branch refusal listed under Scope is a rustFEP error
  (one unit test per refusal; the message names the same condition).
  `softcore_method BEUTLER_COUL` (Q main's name) is refused as in the branch.
- **C3 Static terms.** On every dumped frame of every `softcore/*` case
  (x from Q): per-state `EQ` energies (`qq`, `qp`, `qw` el/vdW, `total`
  including Born), the per-state unit-weight gradients DQQ, DQP, DQW and
  their energies, and the total gradient `d` are bit-identical to Q.
  Pair-list sizes equal Q's.
- **C4 Trajectories.** Each 20-step case run from Q's frame-0 x and v
  reproduces Q's x, v at steps 10 and 20 bit-identically (exact mode).
- **C5 Finite differences.** For each method × rule and state-2 weight
  {0, 0.25, 0.5, 0.75, 1}, on a fixture frame with Q atoms moved into the
  soft region of their neighbours (Q–Q, Q–solute, Q–water oxygen and
  hydrogen pairs inside the LJ and Coulomb soft radii) and on the
  unmodified frame: the analytic gradient of the λ-weighted Q nonbonded
  energy (Q–Q + Q–ordinary + Q–water) matches a central difference
  (h = 1e-5 Å) on every Q atom and its soft-region partners within
  |Δ| ≤ 1e-6 · max(1, |g|). Justification: truncation O(h²·V''') and
  rounding O(ε·|E|/h) are both below 1e-7 for these magnitudes.
- **C6 Driver output.** `rustfep qdyn` on each driver input writes
  `run.en` and `run.en.fhe` byte-identical to Q's (exact mode, threads 1
  and 4); in `validate` mode the correction and direct works agree within
  Q's tolerance (rustFEP applies the same check).
- **C7 Charge-changing.** The charge-changing static cases and drivers
  meet C3 and C6 with the Born term and zero, frozen offsets.
- **C8 Legacy.** The full default test suite and existing oracles pass
  unchanged. On `standard_offset.json`, rustFEP's default reproduces the
  Q main frame-0 per-state energies and DQ gradients bit-identically and
  `softcore_qsolute_offset atom_type` reproduces the branch's.
- **C9 qfep.** `rustfep qfep` exits non-zero with the branch's message
  when an energy file has a `.fhe` sidecar, before reading it.
- **C10 Analysis.** QligFEP's `read_fhe` (branch `analyze_fhe.py`) reads
  rustFEP's sidecar from a driver run without error (if the Python
  dependencies are available; otherwise reported as not run).
- **C11 Threads.** C3/C4/C6 hold with `RUSTFEP_THREADS=1` and `=4` in
  exact mode; in fast mode the driver output is identical for 1 and 4
  threads.

## Results (2026-11-21, Apple M4)

Commands: `cargo test --release -p rustfep --test softcore_oracle --test
softcore_inputs --test softcore_fd` (each `RUSTFEP_THREADS=1` and `=4`,
library default exact mode), and for the fast mode
`python3 scripts/bench/locked.py uv run --no-project --with numpy --with
scipy python scripts/reference/softcore_threads.py $Q` after
`cargo build --release -p rustfep-cli`.

| Criterion | Status | Evidence |
| --- | --- | --- |
| C1 pair functions | met | `c1_pair_functions_match_q_grid`: all 1100 grid evaluations (both methods, LJ/Coulomb, energies, dV/dr/r, overlap flags, radii, differences) bit-identical |
| C2 inputs | met (one refusal untested) | `softcore_inputs.rs`: parameters and defaults; every FEP, `get_fep` and qdyn-input refusal of the branch has a test with the branch's wording, except "per-state Born requires explicit solvent" (implemented, no vacuum fixture) |
| C3 static terms | met | `c3_c7_static_terms_match_q`: 18 cases × 3 frames: per-state `EQ` (total incl. Born, qq/qp/qw el and vdW), `E%potential`, total gradient, unit-weight DQQ/DQP/DQW gradients and energies, nbqq/nbqp/nbqw sizes bit-identical |
| C4 trajectories | met | `c4_trajectories_match_q`: x and v at steps 10 and 20 bit-identical for all 18 cases |
| C5 finite differences | met | `softcore_fd.rs`: 17,640 components (2 methods × 2 rules × λ₂ ∈ {0, .25, .5, .75, 1} × {fixture frame, frame with water O at 2.0 Å, water H at 1.6 Å and Na⁺ at 2.4 Å from the Q atoms} × {λ-weighted energy, each state alone}) within 1e-6·max(1,\|g\|) |
| C6 driver output | met | `c6_c7_drivers_write_q_energy_and_fhe_files`: `run.en` and `run.en.fhe` byte-identical for the six drivers (correction, direct, validate) |
| C7 charge-changing | met | the two charge-changing cases per method in C3/C4 and two charge-changing drivers (Born term, frozen zero offsets) in C6 |
| C8 legacy | met | full default suite green at 1 and 4 threads; `c8_standard_offset_indexing_matches_both_q_revisions`: default = Q main, `softcore_qsolute_offset atom_type` = branch (frame-0 EQ and unit-weight DQ energies; the DQ gradient vectors of this case are not stored, so the criterion's "DQ gradients" are checked through their energies only; the case discriminates: qp_vdw 4.14551 vs 4.14367) |
| C9 qfep | met | `c9_qfep_refuses_energy_files_with_foreign_work`: error with the branch's message before reading the file; analysed normally without the sidecar |
| C10 analysis | met | QligFEP's `read_fhe` (`src/QligFEP/analyze_fhe.py` at `998f7498a4`, numpy/scipy via uv) reads all six rustFEP sidecars, exact and fast mode (format V2, method metadata, source→source work 0) |
| C11 threads | met | oracle tests (C3/C4/C6) pass at `RUSTFEP_THREADS=1` and `=4`; fast mode: the six drivers write identical `run.en`/`run.en.fhe` on 1 and 4 threads (validate mode passes there too) |

Found and fixed on the way:

- **Bonded singularity handling** (see Scope): needed for bit-identity
  with the branch at planar geometries; nonlinear inputs only.
- **Fast mode dropped Q–solute energies** (pre-existing, `md/forces.rs`
  `fast_terms`): the Q–Q kernel adds its Q–solute entries to `EQ%qp`, and
  the fast mode kept only its `qq` part. Forces were unaffected; the
  reported `EQ%qp` (energy file, log) of any fast-mode run whose Q–Q list
  has Q–solute entries was too small. With nonlinear soft-core it broke
  the validate check. Regression test: `c11_fast_mode_keeps_q_solute_energies`.

Deviations from Q (deliberate):

- rustFEP refuses `perstate_born_correction` in a periodic box (Q would
  use an unallocated array) and panics with Q's message on an exact
  overlap in an active nonlinear pair (Q dies).
- The nonlinear kernels run serially (no thread rows); the default exact
  mode stays bit-identical on any thread count. Performance of the
  nonlinear kernels was not optimised or timed (timing deferred; the
  machine is shared).
- Foreign-work BAR estimation stays in QligFEP (decision above).

Untested limitations: Q-atom LJ code 3 table/general split is exercised
only through 1-4 pairs inside benzene; Q torsions/angles of the bonded
singularity mode (`QBonded::qgpu_singularity`) have no fixture (the FEP
files define no Q bonded terms); CHARMM Urey–Bradley with nonlinear
soft-core untested; the "explicit solvent" Born refusal has no test.

## Validation status

| Area | Status |
| --- | --- |
| Q branch `feature/softcore-charge-changing` (`998f7498a4`): Gapsys/Beutler soft-core (sphere, both rules, SPC and three-atom solvent), per-state Born term, zero/frozen polarisation offsets, foreign-work `.fhe` (correction/direct/validate) | done: bit-identical to the branch's patched qdyn (static terms, trajectories, energy and `.fhe` files); FD-checked; this document |
| STANDARD soft-core Q-solute offset indexing (`26befc72`) | both revisions: Q main default, `softcore_qsolute_offset atom_type` for the branch |
| Foreign-work BAR analysis | in Python tooling (QligFEP), by decision |
| Nonlinear soft-core in a periodic box, EVB, library charges; Beutler with NEQ | refused, as in the branch (Gapsys NEQ: rustFEP extension, docs/neq.md "Gapsys NEQ") |
