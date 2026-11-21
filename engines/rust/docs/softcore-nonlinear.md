# Nonlinear soft-core (Gapsys, Beutler), per-state Born term, foreign work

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
  `QBonded::qgpu_singularity`), so nonlinear inputs follow the branch
  throughout and every STANDARD input keeps Q main's bonded forces.

Not taken (other ports, or outside `src/q6` physics):

- LINCS, SETTLE, stricter SHAKE convergence, FIRE (and `7d2342bc`, which
  keeps FIRE out of the polarisation statistics), `frozen` removal, qfep
  `energies.csv` and BAR iteration cap: other agents' branches. The
  fixtures use no constraints, no minimisation and no frozen atoms, so
  these do not enter the comparison.
- Foreign-work BAR analysis (`analyze_fhe.py`, `qligfep_fhe_analyze`,
  qresfep integration): **decision — stays in Python tooling.** It is a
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

## Results

(Filled in after evaluation.)

## Proposed goal.md rows

| Area | Status |
| --- | --- |
| Q branch `feature/softcore-charge-changing`: Gapsys/Beutler soft-core (sphere, both rules), per-state Born term, zero/frozen polarisation offsets, foreign-work `.fhe` | see docs/softcore-nonlinear.md |
| Foreign-work BAR analysis | in Python tooling (QligFEP), by decision |
