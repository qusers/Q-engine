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

## Why the CPU and Metal formulas change

On the CPU before the repair (`dc8ea26`), at φ = 1e-8 rad, δ = 0.4,
K = 6, n = −2 and λ = 0.375, the first atom's z gradient should
be +1.7523826 kcal/mol/Å. The linear branch gave +17523.8255.
The nonlinear branch gave +8.29e-8. The displaced harmonic improper
gave +9000.0000 instead of +0.9000. At zero, a five-point derivative
of the shifted torsion gave +1.75238 while the linear gradient was zero.

Let u = i − j, v = k − j, w = l − k and let the normals be
a = u × v and b = w × v. Compute the signed angle with
`atan2(v · (a × b) / |v|, a · b)`, normalizing both arguments by
`|a| |b|`. For an angular slope D including λ and the coupling factor,
the four gradients are:

- i: `A = D |v| a / |a|²`
- l: `B = −D |v| b / |b|²`
- j: `H − A`, with `H = ((u · v) A + (w · v) B) / |v|²`
- k: `−H − B`.

This is the Blondel–Karplus form already used by the Metal accumulator.
It doesn't divide by sin φ. The CPU uses it for
`1 − |cos φ| ≤ 1e-8`: relative roundoff in the old gradient scales
like `ε / sin² φ`, about 1e-8 at this boundary. Farther away, preserve
the original Q operation grouping for each mode.

Metal now passes D directly, without rescaling it near either plane.
To keep the side of the harmonic cusp even when φ would round to
±π in f32, rotate by the negative equilibrium angle **before**
`atan2`. The two trigonometric components of the equilibrium angle
are computed in f64 on upload and stored in f32. An exact tie uses
−π. This doesn't guarantee the correct side when rounding the
Cartesian displacements has already lost the sign.

## Reference impact

Wrapping a geometric angle by twice f32 π adds an artificial
1.75e-7 rad jump at the signed angle cut. Retain the f32-derived
degree conversion of the **input** but use a full f64 turn for
wrapping. This changes some energies even away from the narrow
planar band. On the first geometric benzene T2.2 frame, the
state-1 improper energy changed from 6.53286651e-6 to
6.53220367e-6 kcal/mol. Against the sign-only T7.2 reference the
first endpoint trajectory's largest relative energy discrepancy
was 1.3181e-9, beyond 1e-9. The original bound remains in force.

A check independent of both implementations used the raw scalar
triple product for φ and the IEEE remainder for the displacement.
For atoms 6–7–1–2 on that first frame, φ = −3.1381463024 rad.
Subtracting the stored equilibrium and wrapping by twice f32 π
gives 0.00344643861 rad. Wrapping by f64 2π instead gives
0.00344626377 rad. Substitution in ½ × 1.1 × displacement²
reproduces each value above to within 1.1e-16 kcal/mol.

The [reference builds](../reference/PROVENANCE.md#planar-q-atom-oracle-acceptance-49)
apply the same repair only to the two bonded benzene FEP families,
Morse benzene and EVB. T7.2 still uses the separate sign patch.
The signed angle and gradient branch is rare in the regenerated
frames: counting the four Q torsions and one improper per geometry
across the three weights gives one torsion and four improper hits
in total. The synthetic analytic tests cover both sides explicitly.

## Corrected reference results

T2.2 passed unchanged in scope and tolerances. The Q pair
comparisons on both LJ rules passed. T7.2 gradients and Q bonded
energies matched corrected Q bit for bit at both endpoints and
the midpoint. The EVB driver wrote identical energy files and
the EVB dynamics check found zero position, velocity and energy
differences. The non-ignored vacuum and FEP trajectory checks
also passed. These checks use the default force law, not a
compatibility switch.

## Analytic and Metal results

The corrected CPU passed the analytic and Cartesian checks in both
modes. The analytic suite also checks ±2e-4 rad, outside the
conditioning band. Both #46 and #47 regressions still pass.

On the M4, the isolated planar Metal relative L2 errors were at
most 1.03e-7 for shifted torsions, 1.46e-7 for displaced impropers
and 5.72e-9 for zero-offset impropers at and on both sides of
the antipode. All net gradients met the bound. The original C2
case at 1e-8 from 180° now runs with the zero-offset improper
enabled: relative error 3.48e-8 and net gradient zero in both modes.
Full NEQ gradients on planar benzene at steps 25 and 75 differed
by at most 3.26e-6. All C2 and C3 checks passed. C3's four
2,000-step switches retained bit-identical work at GPU coordinates
and had no rollbacks. This doesn't establish restart continuity.

On the #49-only CPU, the extra four-thread fast-mode test still
fails at gradient component 8 of library-charge benzene (7.0222e-15
versus 6.5406e-15). This is the identical pre-#46 failure. The
ordinary AMBER rounding repair at `bc6eaa2` is separate. Its joint
check with #49 is defined at `8900644:docs/metal-main-integration.md`.

## Reproduce

Use the [README](../README.md) commands for the vacuum, FEP, bonded,
EVB, Q-pair, soft-core, solvated and benzene fixtures. Run from a
private checkout, under `python3 scripts/bench/locked.py` for each
heavy command.

```sh
cargo test --locked -p rustfep --test qbonded_planar --test qbonded_gradients \
  --test qbonded_oracle --test evb_oracle --test dynamics_oracle -- --nocapture
cargo test --locked -p rustfep --test qnonbonded_oracle q_pairs_match_q_bit_for_bit
cargo test --locked -p rustfep --features metal --test metal_gate -- \
  metal_c2_ metal_c3_ --test-threads=1 --nocapture
RUSTFEP_THREADS=4 cargo test --locked -p rustfep --test fast_mode_coverage \
  small_cases_fast_against_exact -- --nocapture
cargo fmt --all -- --check
cargo clippy --locked -p rustfep --features metal --lib --tests -- -D warnings
```
