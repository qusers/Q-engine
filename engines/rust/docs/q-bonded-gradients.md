# Q bonded energy derivatives (#46 and #47)

Base: `74341f3`. Q main `ebb00769` and merged dev `baf32470` have
the same issues in `src/q6/md.f90`. These checks apply to Q atoms,
not ordinary CHARMM angles.

**Reference versions:** the results here describe commits `dc8ea26`
(#46) and `55abc3f` (#47). To reproduce those original T2.2 and
sign-only T7.2 comparisons, use the respective checkout and fixture
manifest. The [later #49 correction](q-planar-derivatives.md) also
changes dihedral geometry and improper wrapping in the bonded benzene
references. Don't reuse earlier fixtures with the newer engine.

## Decisions before evaluation

- **#46.** For the Urey–Bradley distance `r = |x_k − x_i|` add
  `λ γ 2 K (r − r₀) (x_k − x_i) / r` to gradient k and its negative
  to i. Q computes this coefficient but doesn't apply it. Keep the
  existing derivative of γ and unweighted state energy `γ K (r − r₀)²`.
  Include uncoupled terms (γ = 1) on Metal. Keep Q's first/last
  coupling selection and the CHARMM condition.
- **#47.** For a Morse bond, let `g = 2 exp(−a Δ) − exp(−2a Δ)` on
  extension, 1 on compression. For term energy `U`, the gradient of
  `λ γ U` is `λ γ ∇U + λ U ∇γ`. The improper flag 1 selects `γ = 1 − g`:
  negate the second contribution relative to flag 0. A missing bond
  (type code 0) means dissociated: g and its derivative are zero, so
  flag 0 switches off and flag 1 switches on. This is the dissociation
  limit and matches fresh zero-initialized scratch. Q's
  `qatom.f90:bond_harmonic_in_any_state` and the Rust reader allow
  missing bonds; both reject coupled harmonic bonds. No value from a
  previous state, step, or λ may enter this Hamiltonian.

## Acceptance criteria

1. **CPU, each increment.** Demonstrate the defects on the prior code
   before accepting the fixes. Check all Cartesian components of the
   λ-weighted energy with five-point differences, step 1e-4 Å, absolute
   error ≤ `1e-6 (1 + |gradient|)` in kcal/mol/Å (T2.2 bound). Use
   nonsingular synthetic geometries, λ = 0, an interior weight and 1.
   Include stretched and compressed Morse bonds. For #46 test with and
   without coupling, and check the analytic unweighted spring energy
   and opposite endpoint gradients when isolated. For #47 cover both
   flags. With an absent bond, check energies and gradients against
   the explicit inactive or uncoupled limit, starting from both fresh
   scratch and a different active state. Exercise angle, Urey–Bradley,
   torsion and improper consumers. No external fixtures for these tests.
2. **Reference.** Keep T2.2 (`qbonded_oracle`, including both LJ rules)
   unchanged. Keep T7.2 (`evb_oracle`) against original Q for #46.
   Its flag-1 improper exercises #47, so for #47 only regenerate T7.2
   from the archived reference with a local, recorded sign correction.
   Retain its bitwise energies and gradients, trajectory checks and
   byte-identical driver energy files at both endpoints and midpoint.
   Verify the fixture hashes. Never patch the Q checkout.
3. **Metal.** Correct equilibrium and switching kernels. On the M4
   compare isolated Q bonded gradients to the validated CPU at the
   same coordinates, including uncoupled and coupled Urey–Bradley,
   flag 1 and absent-bond cases. Require C2 relative L2 ≤ 1e-5 for
   nonzero gradients and net internal gradient < 1e-5 kcal/mol/Å;
   an isolated inactive term must give zero. Exercise the NEQ code
   with the changed terms at a nontrivial λ. Run the existing
   `metal_c2_` and `metal_c3_` suites without changing their bounds.
   No performance, restart-continuity or sampled ΔG claim.
4. Format and Clippy must pass. Commit #46 and #47 separately. No
   switch to emulate the faulty derivatives.

## Reproduce the checks

Use a private checkout with the fixture families in the README,
including `bonded_cases.py` before `evb_md_cases.py`. The Metal tests
require a Mac with Metal and the solvated, soft-core and benzene
fixtures. Run each heavy command through `python3 scripts/bench/locked.py`.

```sh
cargo fmt --all -- --check
cargo clippy --locked -p rustfep --features metal --lib --tests -- -D warnings
cargo test --locked -p rustfep --test qbonded_gradients --test qbonded_oracle \
  --test evb_oracle -- --nocapture
cargo test --locked -p rustfep --features metal --test metal_gate -- \
  metal_c2_ metal_c3_ --test-threads=1 --nocapture
(cd reference/system && grep -E '  (bonded|evb)/' ../fixtures.sha256 | shasum -a 256 -c -)
```

## #46: distance derivative

The original CPU returned zero for component 0 of the uncoupled
spring at λ = 0.25. The five-point derivative was −1.05 kcal/mol/Å,
the analytic value. On Metal, the upload omitted uncoupled springs
entirely. Coupled springs contributed only the derivative of γ.
The repair uploads both kinds. The equilibrium kernel reads the state
weight and the NEQ kernel reads the weight for the current step.

The corrected CPU passed the analytic and five-point tests. T2.2
and the original T7.2 passed unchanged. On the M4, relative L2
gradient errors were 3.08e-8 (isolated uncoupled), 2.56e-7 (coupled)
and at most 2.15e-6 (full NEQ force at steps 25 and 75 of the linear
schedule). Both isolated net gradients were zero. C2 and C3 passed.

## #47: flag 1 and absent bonds

On `dc8ea26`, the stretched flag-1 case at λ = 0.25 gave a CPU
gradient of +0.228822 kcal/mol/Å on the first Morse atom's z coordinate.
The energy derivative was −0.809424 kcal/mol/Å. Separately, a missing
bond in state 2 gave zero flag-0 energies with fresh scratch, but
1.704898 (angle and spring), 0.502801 (torsion) and 2.505566 (improper)
kcal/mol after evaluating state 1. This demonstrates a history-dependent
energy, not just a gradient error.

The [T7.2 build](../reference/PROVENANCE.md#evb-oracle-t72) changes
only the sign of the Morse contribution in `qimproper`. Both coupled
bonds exist in both states of that fixture. The missing-bond limit is
therefore checked separately, not inferred from agreement with Q.
The original Q input, force-field parameters, λ schedule and test
bounds are unchanged.

The product-rule and missing-state tests passed, including compression,
extension and a change of both coordinates and λ between calls.
T2.2 matched original Q. The T7.2 energies and gradients were bitwise
identical to corrected Q on every frame. Position, velocity and
energy differences in the trajectory check were zero. All three
driver energy files were byte-identical. The scoped checksums passed.
Only the T7.2 JSON and energy digests change. Against the unmodified
T7.2 files, the first differences are gradients on atoms 1 and 7 only
(step 7 at midpoint, step 8 at each endpoint). Coordinates and all
energies at those steps are identical.

On the M4, C2 relative L2 errors for the isolated Q bonded terms
were 7.89e-8 (flag 0), 1.00e-7 (flag 1) and 9.91e-8 (absent,
flag 1). Net gradients were zero. Both CPU and Metal returned
exactly zero for the inactive flag-0 case. The dissociating NEQ
force checks at steps 25 and 75 were within 2.15e-6. The existing
C2 and C3 checks passed without changing bounds.

**Extra fast-mode check, not a pass.** With four threads,
`cargo test --locked -p rustfep --test fast_mode_coverage
small_cases_fast_against_exact` fails the static bound on library-charge
benzene. Gradient component 8 differs by 7.0222e-15, above 6.5406e-15.
The identical failure occurs on the clean pre-#46 control `74341f3`.
Selecting only the EVB case also fails at component 8 (6.9666e-15
versus 5.5550e-15). This is separate from the exact-mode Q oracles.
Keep the fast-mode bounds unchanged and investigate separately.
