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

`[MD] minimize_reset_polarisation on` clears the two sums of every shell
after the minimisation, so the first average covers exactly the 100 MD
steps. `theta_corr` is not touched (the minimiser never changes it).
**Default off**: Q's behaviour and every existing fixture are unchanged.
The log prints `Water polarisation averages reset after the minimization.`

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
