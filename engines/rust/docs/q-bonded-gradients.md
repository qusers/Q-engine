# Q bonded energy derivatives (#46 and #47)

Base: `74341f3`. Q main `ebb00769` and merged dev `baf32470` have
the same issues in `src/q6/md.f90`. These checks apply to Q atoms,
not ordinary CHARMM angles. They don't address torsion limits (#49).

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
