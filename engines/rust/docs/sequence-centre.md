# Sequence restraint gradients (#48)

Keep the input, spring constant, atom selection and energy of Q main
`ebb00769` (`src/q6/md.f90`, `p_restrain`). Correct the force, not the
energy. One spring restrains one centre. For the selected atoms, let
`w_i = 1/N` for the geometric centre (mode 1), or `m_i / Σm` for the
mass centre (mode 2). Then

- `Δ = Σ w_i (x_i − x_ref,i)`
- `U = k |Δ|² / 2`
- `∂U/∂x_i = k w_i Δ`. The MD force is the negative of this gradient.

Q instead uses `m_i / 12.010` and `1` for the last weight. With unequal
masses these gradients can even violate equality of cross derivatives.
Matching Q or matching the CPU on Metal alone cannot detect this defect.
See the [thrombin audit, item 2](results/audit_thrombin_campaign.md).
This is a correction to both CPU modes and Metal, not a speed change.
Mode 0 remains one spring per selected atom.

## Acceptance criteria

Written before evaluation on branch `fix/sequence-centre-gradient`,
based on `perf/metal-12x` at `c85f155`.

1. **Independent check.** With unequal masses, check both centre modes
   with and without hydrogens, including nonuniform displacements.
   Compare each CPU gradient component to a central difference of the
   energy (step 1e-5 Å, absolute error ≤1e-8 kcal/mol/Å; the potential
   is quadratic and the remaining error is round-off). Check energy
   and summed gradient against the analytic values within 1e-12 in Q
   units. Excluded atoms get zero. An empty selection adds nothing.
   Reproduce the 54-atom, 1 Å, unit-spring audit case synthetically:
   the gradient along the shift must be 1/54 per selected atom, not
   proportional to mass. The tests must run without Q fixtures.
2. **Reference.** For T6.2 only, apply a local two-formula repair to
   the archived Fortran reference, recording the patch and fixture
   hashes. No legacy force switch in rustFEP. Retain the bitwise
   energy and gradient checks, trajectory bounds and driver comparisons
   in `restraint_cases_oracle`, including the long test. Include both
   centres in the five-point finite differences without changing the
   bounds. Born binary fixtures must keep their hashes. Also run the
   original thrombin mode-0 check in `restraints_oracle` against Q
   without the repair.
3. **Metal.** Keep the C2 bounds in [metal-12x.md](metal-12x.md).
   The isolated centre terms in both modes and the full gradient must
   each have relative L2 error ≤1e-5 against CPU on the same positions.
   Run `metal_gate`'s `metal_c2_*` checks, including the 500-step
   comparison and batch-size invariance. Exercise the unit spring on
   the ligand with a known displacement too: on Metal require absolute
   error ≤1e-7 kcal/mol/Å per component (f32 arithmetic and a 2⁻²⁸
   accumulation quantum). Require actual GPU execution.

## Evidence boundary

The ongoing T16 run must keep its pinned module and inputs. It compares
implementations that share the inherited formula. It cannot establish
the effect of this repair on sampled free energies. Before making a
claim about that effect, predeclare a separate replicated water-leg
comparison with only this change, including the uncertainty of the
difference. Do not mix results across builds or adjust the spring
constant to recover the old trajectories.
