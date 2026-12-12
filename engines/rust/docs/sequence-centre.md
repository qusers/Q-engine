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

## Reproduce the checks

Set `Q` to the Q checkout and use the Python environment described
in the README. Generate the revised T6.2 fixtures in a private
`reference/system`. Do not replace another build's fixture set. The
Metal checks also need the solvated and benzene fixtures.

```sh
python3 scripts/bench/locked.py python3 scripts/reference/restraint_cases.py "$Q"
(cd reference/system && grep '  restraints/' ../fixtures.sha256 | shasum -a 256 -c -)
python3 scripts/bench/locked.py cargo test --locked -p rustfep --lib prestrain::tests
python3 scripts/bench/locked.py cargo test --locked -p rustfep --features metal \
  --test restraints_oracle --test restraint_cases_oracle -- --include-ignored --nocapture
python3 scripts/bench/locked.py cargo test --locked -p rustfep --features metal \
  --test metal_gate metal_c2_ -- --nocapture --test-threads=1
```

### Numerical results on the M4

The independent gradient and 54-atom spring checks passed. The T6.2
energies and gradients matched repaired Q bit for bit. The displaced
frames gave a maximum `|FD − g|/(1 + |g|)` of 1.37e-8 (bound 1e-6).
The trajectories and driver checks passed, as did the mode-0
thrombin test against Q without the repair.

Metal's isolated relative gradient errors were 5.63e-8 (geometric)
and 1.96e-7 (mass), with full-gradient errors of 2.14e-6. The unit
spring check and the C2 suite passed. These are term and short-run
checks, not a water-leg free-energy measurement.

The Born case keeps all its numerical data. Its JSON matches the
previous hash after excluding the two patch hashes. For the case
with centre restraints, the reference trajectory, energies and
restart change. The Q source checkout is not modified.

## Evidence boundary

T16 compared implementations that share the inherited formula.
It cannot establish the effect of this repair on sampled free energies.
The separate comparison below changes only the centre gradient. It
doesn't adjust the spring constant to recover the old trajectories.

### Water-leg comparison (predeclared at `7103da1`)

I checked the regenerated T16 stage lists and input sections, not their
results. All 14 water legs use mode 1 with a unit spring and heavy atoms
only at eq5 and every production window. None does so at eq1–eq4 or
on the protein leg. The term cancels from the instantaneous work at
fixed coordinates because it is state-independent. It still changes
the configurations sampled. No protein rerun is needed to isolate this
change: the shift in binding ΔΔG is minus the water-leg ΔG shift for
fixed protein results.

After T16, compare water 1a→1c (the 104-atom selection) and 6a→6e (the
T15 discrepancy), five replicates each. This is a diagnostic, not a
network equivalence test. Use the unchanged T16 protocol, seed list,
inputs, Metal settings and in-memory BAR. Reuse the T16 control only
after checking the input digests, seeds, build provenance and identical
engine sources except for the repair. Otherwise run the control on
`c85f155`. Use the isolated correction branch for the other arm, not a
build including a restart or kernel change. Use a separate table per
arm; never append to T16.

Require complete finite results and GPU-resident production as in T16
(a) and (e); report poor overlap, rollbacks and every failure. No
outlier exclusion or replacement. For each leg report all values,
the corrected minus original mean and the combined standard error
`sqrt(s²_new/5 + s²_old/5)`, treating diverging trajectories as
independent. Flag a shift above three combined standard errors in
absolute value. A smaller difference is inconclusive, not proof that
the change is harmless. Neither result justifies reverting to a
nonconservative force.

### Control provenance and analysis checks

Use the original T16 CSV from `2ae13a6` as the control, not the
integrated engine or a newer Metal build. The archived T16 module
hash matches all selected rows. The engine sources at `e358e1c`
and `c85f155` match. From there, only `prestrain.rs` and `metal.rs`
change in the engine at `7103da1`. The bindings, lockfiles, campaign
script and build options are unchanged. The stage inputs and seeds
of each private water copy match all five corresponding T16 records.
The control table SHA-256 is
`97dbd18cbfdc20ba5da40563917d6a2d50d0390c113f8aa336daf17c248d04a2`.

For the comparison script, check an analytic example with a known
combined SE, including shifts at and above the threshold in both
directions. Refuse duplicate or missing replicates, mixed builds,
mismatched seeds or inputs, nonfinite results and incomplete GPU
production before reporting a difference. Rollbacks and poor overlap
are reported, not exclusions. T16 counts all steps in a batch even
if the CPU replayed that batch. The step count establishes GPU-only
production only if the production rollback count is also zero.

To reproduce the corrected arm, use a separate checkout at `7103da1`
and a private Metal Python build as in `scripts/bench/t16_setup.sh`.
Use the original `build/t15/setup_sc2/1.water` inputs (including the
stage scripts) in that checkout. Start with a new table. Each
invocation holds the machine lock for one replica.

```sh
export RUSTFEP_METAL=1 RUSTFEP_THREADS=4 RUSTFEP_FAST=1
for rep in 1 2 3 4 5; do
  for edge in FEP_1a_1c FEP_6a_6e; do
    python3 scripts/bench/locked.py build/t15/venv/bin/python \
      scripts/bench/t16_metal_campaign.py run --table build/t15/centre_water.csv \
      --only 1.water "$edge" "$rep"
  done
done
```

### Water-leg results

Neither shift exceeded three combined standard errors. The comparison
is **inconclusive** about the size of the sampling effect. It doesn't
establish equivalence and doesn't change the force decision.

Values are in kcal/mol, mean ± SE for five replicas per arm. The
difference uses unrounded values and the combined SE specified above.

| Water leg | Original T16 | Corrected | Corrected − original | Difference / SE |
|---|---:|---:|---:|---:|
| 1a→1c | 1.082 ± 0.352 | 0.658 ± 0.266 | −0.424 ± 0.441 | −0.96 |
| 6a→6e | −1.122 ± 0.253 | −1.576 ± 0.283 | −0.454 ± 0.380 | −1.20 |

Holding the protein legs fixed gives binding shifts of +0.424 and
+0.454 kcal/mol, respectively, with the same uncertainties. These
are two selected edges, not an estimate for the network. The repair
doesn't explain the T16 **protein** 6e→7a discrepancy.

All selected replicas in both arms yielded finite results. Every
production window ran 5,000 of 5,000 steps in GPU batches. Neither
equilibration nor production had rollbacks. Each replica had one or
two poor-overlap windows. None was omitted or replaced. The corrected
[table](results/sequence_centre_water.csv) records the inputs and
module digest per replica. Its module came from `7103da1`, not the
later integration candidate.

To reproduce the analysis from the integration checkout, read the
control from `2ae13a6` on the Metal branch. The command prints every
replica, overlap count and rollback count in both arms.

```sh
python3 -m unittest scripts.bench.test_sequence_centre_eval
mkdir -p build
git show 2ae13a6:docs/results/thrombin_t16_metal.csv > build/centre_control.csv
python3 scripts/bench/sequence_centre_eval.py \
  build/centre_control.csv docs/results/sequence_centre_water.csv
```
