# Water-polarisation averages and the minimiser

Criterion T12.3 in [overnight-plan.md](overnight-plan.md). Q reference
`ebb00769`. Found by the audit of the T11 campaign
([results/audit_thrombin_campaign.md](results/audit_thrombin_campaign.md), finding A1).

## What happens in Q

`watpol` (the water-polarisation restraint of the sphere, `md.f90`) keeps,
per water shell, running sums of the mean water angle and of the number of
waters (`wshell%avtheta`, `%avn_insh`). It adds to them at **every call**.
At every 100th MD step (`itdis_update`) it divides the sums by 100, moves
the shell's correction angle `theta_corr` by the difference between that
average and the target, and clears the sums.

`[MD] minimize on` runs a steepest descent before the dynamics. Its second
phase calls `pot_energy`, and with it `watpol`, once per iteration, all at
step 0. Those calls add to the sums and nothing clears them. With the
default 1,000 iterations the first "average" at MD step 100 is the sum of
about 1,100 values divided by 100: shell angles near 1000° and about
eleven times each shell's real number of waters. `theta_corr` is set from that, and the
restraint energy jumps (thrombin 1a→1c water leg: 37.94 kcal/mol at step
95, 1,786,893.59 at step 100). `theta_corr` is written to the restart
file, so the next stage inherits it. Water positions are frozen during the
minimisation, so the calls carry no information about the dynamics.

rustFEP reproduces this bit for bit (it ports Q's bookkeeping), and Q MPI
does the same (`watpol` runs on the master).

## The fix

rustFEP clears the two sums of every shell after the minimisation, so the
first average covers exactly the 100 MD steps. `theta_corr` is not touched
(the minimiser never changes it). The log prints `Water polarisation
averages reset after the minimization.` This is the **default since
2026-11-23** (last section); `[MD] minimize_reset_polarisation off`
reproduces Q's defect, says so in the log, and exists only for comparisons
with unpatched Q. Until then the key was opt-in (default off).

- rustFEP: `SphereRestraints::reset_polarisation_history`, called in
  `qdyn.rs` after `System::minimize`.
- Q: [`reference/q6/minimize-reset-polarisation.patch`](../reference/q6/minimize-reset-polarisation.patch)
  (same key, same log line; 18 added lines in `md.f90`). **Unpatched Q
  ignores the key silently and keeps its old behaviour without any
  message, so an input with the key is only safe with a patched Q.**

With `minimize off` the key is read and does nothing, in both programs.
Library callers of `System::minimize` must call
`reset_polarisation_history` themselves; `qdyn::run` does it, and
`tests/watpol_minimize.rs` checks that path end to end.

## Evidence

`cargo test --release --test watpol_minimize` (Na⁺–benzene–water fixture,
300 minimiser iterations): before step 100 the two settings are the same
trajectory; at step 100 the energy is 90,911.52 kcal/mol with Q's
bookkeeping and 14.55 with the reset (14.64 at step 99).

`scripts/reference/watpol_minimize_check.py` on the T11 inputs of edge
1a→1c (eq1 with its 1,000-iteration minimisation and 200 MD steps, then
eq2 for 200 steps; serial Q `ebb00769`, Q with the patch
(`scripts/reference/watpol_q_patch.py`), rustFEP exact mode, 1 thread):

| Leg | Setting | Upol at step 95 | step 100 | step 195 | eq2 (200 steps) |
| --- | --- | ---: | ---: | ---: | --- |
| Water | Q's bookkeeping | 37.94 | 1,786,893.59 | 1,701,601.62 | SHAKE failure at once |
| Water | reset | 37.94 | 128.65 | 103.14 | runs |
| Protein | Q's bookkeeping | 12.85 | 1,356,699.01 | 1,322,741.78 | SHAKE failure at once |
| Protein | reset | 12.85 | 20.46 | 20.30 | runs |

Energies in kcal/mol; all three programs print the same values in each
row. Restart files: with Q's bookkeeping, rustFEP's `eq1.re` equals Q's
and the patched Q's byte for byte; with the reset, rustFEP's `eq1.re` and
`eq2.re` equal the patched Q's byte for byte.

## What is not known

- The effect on free energies. In the T11 campaign eq1 ran 5,000 steps,
  not 200, and both engines completed every replicate, so the transient is
  survivable at full length; whether it biases the equilibrated state or
  ΔG has not been measured. That needs replicated campaigns with the key
  on and off.
- Whether QligFEP should set the key by default is a protocol decision
  for Q, not made here.

## The reset becomes the default (user, 2026-11-23; written before the change)

Decision: a defect found in Q is repaired in rustFEP's default, not kept
behind an opt-in key (AGENTS.md, "Implementation and validation"). Reason
here: every campaign so far ran both engines with the polluted average,
and the one Q dev failure of T13 (docs/fe-new-features.md) is tied to it
(docs/t13-kernel-check.md, F).

Change: `minimize_reset_polarisation` defaults to **on**. `off` stays only
so the oracles against unpatched Q can still be compared bit for bit; the
tests set it, no documentation recommends it, and the log says so when it
is used. FIRE is unaffected (it restores the shell state itself).

Criteria:

- **R1** An input with `minimize on` and no key resets (parsed value, log
  line "Water polarisation averages reset after the minimization.", and
  `watpol_minimize`'s energy at the first update below the unreset one by
  the factor it already tests).
- **R2** With `minimize_reset_polarisation off` every existing oracle with
  a steepest-descent minimisation stays bit-identical to its Q fixture
  (Q main and Q dev); only tests name the key. No fixture file changes
  (`verify_fixtures.py` hashes unchanged).
- **R3** With the default, rustFEP exact mode equals the *patched* Q on
  the T11 1a→1c inputs as before (`watpol_minimize_check.py`, rows
  "reset"); not rerun if the code path is unchanged apart from the default
  (stated in the results).
- **R4** `scripts/check.sh fmt clippy debug release python` passes.

Not covered: Q itself is unchanged, so QligFEP runs with Fortran Q keep
the defect until the patch (`reference/q6/minimize-reset-polarisation.patch`)
is in Q; rustFEP and unpatched Q then differ in eq1 by design.

### Results (2026-11-23)

- **R1 met:** `watpol_minimize` (`key_is_on_by_default_and_checked`,
  `qdyn_applies_the_reset_after_the_minimisation`, and the library-level
  test) with the default and with `off`.
- **R2 met, and weaker than it sounds:** with the default flipped and no
  test naming the key, every other oracle passed unchanged (175 of 178
  tests; the three failures were `watpol_minimize`'s own, which asserted
  the old default). No oracle with a steepest descent runs to MD step 100,
  where the first shell update would show the difference, and the restart
  file does not hold the sums. So only `watpol_minimize` and
  `scripts/reference/watpol_minimize_check.py` use `off`. No fixture file
  changed.
- **R3 not rerun:** the reset code path is unchanged; only the parsed
  default changed. `watpol_minimize_check.py` now writes the key
  explicitly in both settings.
- **R4:** see the commit message.

## The singular force near the radial direction (user, 2026-11-23; written before the change)

Found by docs/t13-kernel-check.md (F). `watpol` (`md.f90` 18091–18097, Q
main and dev) computes the force as `-dv/sin θ` times vectors of length
`sin θ` (`rcu − rmu·cos θ` and `rmu − rcu·cos θ`), with
`sin θ = sin(acos(cos θ))` clamped below at 1e-12. Near θ = 0 or π the
arc cosine loses the angle (relative error about 1e-16/θ²: 1e-8 at
θ = 1e-4, of order one at 1e-8) while the vectors keep it, so the quotient
is wrong and, when the cosine rounds to ±1, inflated by up to about 1e4.
One such force makes SETTLE (or SHAKE) fail. The true force is bounded:
`dv/rm` and `dv/rc` along unit vectors.

Repair (rustFEP default; deviation from Q; no input key): when the length
of `rcu − rmu·cos θ` is below 1e-4, each of the two vectors is divided by
its own length instead of by the sine from the arc cosine; a vector of
length zero gives no force. At or above 1e-4 Q's expression is kept, so
results there stay bit-identical to Q (its error is at most 1e-8 relative
at the switch, which is also the size of the step in the force there).

Criteria:

- **S1 Bounded.** Thrombin restraint fixture, frame 0: one shell water is
  turned rigidly about its oxygen so that its dipole makes an angle α with
  the radial direction. For α in 1e-5, 1e-6, 1e-7, 3e-8, 2e-8, 1e-8, 3e-9,
  1e-9, 1e-10, 1e-12: the norm of the polarisation gradient on that
  water's first hydrogen is within 1 % of its value at α = 1e-3 (`dv`
  changes by α only; the water stays first in its shell's ranking). At
  α = 0 it is within 1 % or zero. The test fails before the change.
- **S2 Unchanged elsewhere.** Every existing oracle stays bit-identical
  (`scripts/check.sh fmt clippy debug release python`), including
  `restraints_oracle` on unmodified frames.
- **S3 Fortran.** The same repair, and the polarisation reset after
  steepest descent as the default, on the local Q branch in
  `/Users/davidararipe/projects/Q-firefix` (user: no PR to qusers/Q). With
  both, rustFEP exact mode and that Q are compared bit for bit on a
  turned-water case and on a minimisation run; the outcome is reported.

Not covered: θ near π takes the same branch but only θ near 0 is tested.

**Amendment to S1 (2026-11-23, before the repair was evaluated).** The
reference angle is 1e-5, not 1e-3: on the first run (unrepaired code) the
ratio at 1e-5 against 1e-3 was 1.011, because `dv` itself changes by
about 1 % over 1e-3 rad for that water. That is not the defect. Angles
tested: 1e-6 down to 1e-12 and 0, against the value at 1e-5 (where Q's
expression is accurate to about 1e-6).

### Results for the singular force (2026-11-23)

- **S1 met:** `restraints_oracle::watpol_force_is_bounded_near_the_radial_direction`.
  Before the repair the gradient norm, relative to its value at 1e-5 rad,
  was 0.99 at 1e-7, 0.67 at 1e-8, 3000 at 3e-9, 1000 at 1e-9 and 0.007 at
  1e-10; after it, 1.0001 at every angle down to 0.
- **S2 met:** `scripts/check.sh fmt clippy debug release python`, all ok;
  no oracle changed (none has a shell water within 1e-4 rad of radial).
- **S3 met:** both repairs are in the local Q checkout
  `/Users/davidararipe/projects/Q-firefix` (commit `4568cb49` on
  `fix/fire-constraint-projection`, not pushed; exported as
  `reference/q6/watpol-repairs.patch`, which applies on top of the FIRE
  patch). In Fortran the reset after steepest descent is unconditional (no
  key). `python3 scripts/reference/watpol_q_fix.py <Q-firefix> 4568cb49
  ../rustFEP-t13diag/build/t13diag` (serial, `1ba96fe8` reverted, rustFEP
  exact mode, 1 thread): for a shell water turned to 1e-12, 1e-9, 3e-9,
  1e-8, 3e-8, 1e-7, 1e-5, 9e-5, 2e-4 and 1e-3 rad from radial (5 steps),
  and for eq1 of edge 6e→1b with its steepest descent and 300 MD steps,
  rustFEP's restart, energy file and trajectory are byte-identical to the
  repaired Q's. Unrepaired Q dev stops with "SETTLE failed for HOH oxygen
  atom 108" at 3e-9 and 1e-8 rad; both repaired programs complete.
  The repaired and unrepaired Q differ in every case, also at 2e-4 and
  1e-3 rad where the turned water is outside the switch; presumably other
  shell waters of that start state (the end of an eq1 with the polluted
  history) are inside it, which was not checked.
  The repaired Q was not built or run under MPI.
