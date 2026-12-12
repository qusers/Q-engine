# Q-atom dihedrals at planar geometries (#49)

This gate covers Q-atom torsions and harmonic impropers in linear
and nonlinear runs. It doesn't change ordinary bonded terms, angle
clamps, or degenerate geometries with an undefined plane normal.
Keep #46 and #47 separate. Sources: Q main `ebb00769` and merged
dev `baf32470`, `src/q6/md.f90:qtorsion,qimproper`.

## Physical criterion before evaluation

The signed angle φ is regular at 0 and ±π when both normals are
nonzero. Differentiating `acos(cos φ)` divides two vanishing quantities.
Q dev's `1ba96fe8` replaces that quotient for a torsion near a
plane, but its finite limit assumes the angular energy derivative
vanishes there. For `U = K (1 + cos(nφ − δ))` this needn't be true.
Use a signed angle and Cartesian derivatives that do not divide by
sin φ. Use this rule in both bonded modes, including nonzero δ.
Keep Q's parameter conversion, state weights, coupling and term order.

For a harmonic improper use the shortest signed angular displacement
from the stored equilibrium angle. A full turn of the geometric angle
is 2π in working precision, not twice the single-precision input
constant. At the exact antipode of equilibrium the energy has a
corner. Check each side separately. Use a deterministic bounded
tie, not a purported unique derivative. Likewise, don't infer
smoothness across ±π for noninteger torsion multiplicity.

## Checks

1. Show the previous CPU fails isolated analytic tests. For j at
   the origin, k on +x, i on +y, l = (1, cos φ, sin φ), the last
   atom has `∇φ = (0, −sin φ, cos φ)`. Compare unweighted energy
   and λ-weighted gradient to the analytic values for torsions
   (including a shifted phase) and impropers (including zero and
   nonzero offsets). Exercise 0 and ±π from both sides with offsets
   1e-4, 1e-8 and 1e-13 rad, plus planar points. For smooth cases
   require absolute error ≤ `1e-7 (1 + |expected|)`, enough for
   roundoff where the legacy and regular formulas meet. At a cusp
   require the one-sided limits and finite bounded exact-plane force.
   Test both values of `qgpu_singularity`.
2. Independently differentiate the λ-weighted energy along every
   Cartesian axis for smooth cases at and near both planes, including
   a non-axis-aligned central bond. Use five-point differences with
   h = 1e-4 Å and T2.2's tolerance `1e-6 (1 + |gradient|)` in
   kcal/mol/Å. Check net gradient < 1e-10 kcal/mol/Å.
3. On Metal, use the same direct angular derivative in the C2 and
   NEQ kernels. Compare to the validated CPU on isolated nonzero
   gradients near both planes (both torsion modes, displaced
   impropers and both sides of the zero-offset improper near ±π).
   C2 relative L2 ≤ 1e-5, net gradient < 1e-5 kcal/mol/Å. Restore the
   previously bypassed `torsion_180_1e-8` zero-offset improper in
   `metal_gate`. Exercise scheduled λ in C3. Keep all existing C2
   and C3 bounds.
4. Run #46/#47 CPU and oracle checks, fast-mode small cases, formatting
   and Clippy. Preserve bitwise Q comparisons for unaffected terms.
   If a Q fixture exercises the defect, isolate the historical comparison
   to the oracle, with no simulation workflow depending on the defect,
   and independently verify the corrected default. Record which
   comparisons needed isolation. No trajectory, free energy or
   performance claim from analytic tests.
