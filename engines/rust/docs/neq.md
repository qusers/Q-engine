# Non-equilibrium (NEQ) switching

Non-equilibrium switching drives a two-state FEP system from one end state
to the other during a single MD run. The engine accumulates the work done on
the system along the way. Many forward (state 1 → 2) and reverse (2 → 1)
switches give work distributions. You can combine those distributions with
the Bennett acceptance ratio (BAR), which uses the Crooks fluctuation
theorem, to get the free-energy difference. This is the alternative to
equilibrium FEP, which samples a ladder of fixed λ windows.

rustFEP implements Q main's `[lambda_scaling]` section, and repairs Q's
work integral (see [Repairs of Q's NEQ](#repairs-of-qs-neq)). It also supports NEQ
with Gapsys soft-core, which Q does not.

## Input

Add a `[lambda_scaling]` section to an ordinary qdyn MD input that has two
FEP states. The `[lambdas]` section gives the starting end state, for
example `1 0` for a forward switch or `0 1` for a reverse switch. The switch
runs for the whole run, `[MD] steps`.

| Key | Default | Meaning |
| --- | --- | --- |
| `scaling_parameter` | `sigmoidal` | `sigmoidal` gives a sigmoidal schedule. Any other value gives a linear schedule, as in Q. |
| `L_sigmoid` | `8.0` | Steepness L of the sigmoidal schedule. |
| `q_compat` | off | rustFEP key. `on`, `yes`, `true` or `1` restores Q's work window and single-precision schedule. Use it only to compare with unpatched Q bit for bit. |

At step *i* of *n*, state 1 has weight
`λ₁(i) = λ₁(0)·(1 − r) + (1 − λ₁(0))·r`, with `r = i/n` (linear) or the
sigmoidal rescaling of `i/n`. State 2 has `1 − λ₁`. The schedule
(`Neq::schedule` in `crates/rustfep/src/md/mod.rs`) sets λ for each force
call and restores the input λ afterwards.

NEQ is refused with:

- a number of FEP states other than two;
- energy minimisation in the same run (as in Q);
- `[foreign_lambdas]` (the source λ moves every step) and REST2
  (`rest_scale`);
- Beutler soft-core (Gapsys only);
- a `[shake_constraints]` entry whose length differs between the states;
- the water-polarisation charge correction on an edge whose net charge
  changes by more than 0.01 e (`NEQ_CHARGE_ROUNDING` in `qdyn.rs`).

The last two refusals are explained under [Repairs of Q's NEQ](#repairs-of-qs-neq).

## Output

The work is printed in the run log, in Q's
`At step S, work accumulated was … and dU and dlambda were …` line.

### Work item 1: work out of the engine

The work is also available without the log:

- **Energy table** (`--energy-table`): NEQ runs add three columns after all
  others: `neq_lambda` (switched λ of state 1 at the step), `neq_dUdl`
  (dU/dλ of that step's force call, kcal/mol) and `neq_work` (work
  accumulated after that step, kcal/mol). The `lambda_k` columns keep the
  input λ. A table cannot mix NEQ and non-NEQ runs: the run is refused
  before it starts. See
  [`specifications/energy-table.md`](../../../specifications/energy-table.md).
- **Python**: `RunResult.neq_work` (the run's final work) and the per-frame
  arrays `RunResult.neq_lambda`, `neq_dudl` and `neq_work_frames`. The
  arrays have shape `(n_frames,)`, and are `None` without NEQ.
  `rustfep.table_columns(..., neq=True)` gives the column names.
  `Engine.update_config` does not cover `[lambda_scaling]`. Pass a whole
  qdyn input with `Engine.set_input` instead.

When a constraint fails during a switch, the error names the step and the
switched λ (`at_step` in `qdyn.rs`).

## Repairs of Q's NEQ

The code cites this section as "docs/neq.md, repairs". These are
deliberate deviations from Q.

1. **Work window.** Q sums `dU/dλ·Δλ` over steps 2 to n − 2 only. Its own
   comment marks this as unresolved. Because of that, Σ Δλ is not the
   whole path. rustFEP sums every step 0 to n − 1:
   `W = Σ dU/dλ(λ_i, x_i)·(λ_{i+1} − λ_i)`. The increments telescope from
   the start λ to the other end state, as the Crooks work definition
   requires. For Q's linear Hamiltonian this sum is exact.
2. **Schedule precision.** Q computes `step/nsteps` and the sigmoid in
   single precision, so each Δλ carries about 1e-7 relative rounding. Q
   also reaches the end states only to single precision. rustFEP computes
   the schedule in binary64.
3. **Quantities fixed at the input λ.** Some quantities are built once, at
   the input λ. During a switch they would be wrong unless the engine also
   added their contribution to the work. rustFEP therefore refuses two
   cases rather than silently keeping the starting value:
   - FEP `[shake_constraints]` whose target length differs between the
     states. This applies to SHAKE and LINCS. `[change_bonds]` is not
     checked, because it changes bond types, not constraint lengths.
   - The water-polarisation charge correction with a net charge change.
     Library charges are rounded, so charge-conserving edges can differ by
     a few 1e-3 e. An edge with |ΔQ| ≤ 0.01 e therefore counts as
     charge-conserving. For those edges the correction is held at the
     input λ, as Q's NEQ and equilibrium FEP treat it.

`[lambda_scaling] q_compat on` restores items 1 and 2. It exists only for
the Q bit-identity oracle.

## Gapsys NEQ

`[lambda_scaling]` is allowed with `softcore_method GAPSYS` (two states),
which is a rustFEP extension. Beutler stays refused. NEQ also waives the
nonlinear soft-core rule that energy output needs `[foreign_lambdas]`.

**Work as an exact increment.** The Gapsys Hamiltonian H is not linear in
λ: the soft-core radii scale as (1 − λ_s)^{1/6}. Q's linear dU/dλ is
therefore not its derivative. Each NEQ force call instead adds
`ΔW_i = H(λ_{i+1}, x_i) − H(λ_i, x_i)`, using the same work window as
linear NEQ. This is exact for any Hamiltonian, so the Crooks and Jarzynski
relations hold by construction. The increment is computed by the
foreign-work machinery (`Nonlinear::correction_work`), which scans only the
Q pairs inside a soft radius. It needs no second energy evaluation.

The reported `du_dlambda` is the slope `ΔW_i/Δλ`. `du_dlambda_linear` keeps
Q's linear form. Linear (STANDARD) NEQ still adds `dU/dλ·Δλ`, so its
results are unchanged.

**λ-dependent tables.** Under NEQ, `neq_tables` and
`Nonlinear::set_lambdas` move the soft-core radius tables to each call's λ,
in exact and in fast mode. Equilibrium runs never call them, so their
results are unchanged. The per-state Born energies are constant per state
and are exact in the increment. Constraint lengths and the charge
correction stay at the input λ, as in linear NEQ.

`System::hamiltonian_at(istep, x, λ₂)` evaluates H directly and is the
validation entry point.

## Metal

The Metal path supports NEQ. Q energies, restraints and work increments
are evaluated in f64 on the CPU from per-step snapshots
(`eval_neq_batch_snapshots` in `md/forces.rs`). The `metal_c3_neq_*` tests
in `crates/rustfep/tests/metal_gate.rs` cover it. See
[metal.md](metal.md).

## Tests

| What is enforced | Test |
| --- | --- |
| Bit identity with Q main's NEQ (`q_compat on`). It holds only on the platform that generated the fixtures (macOS ARM); on Linux x86 the last bit differs. | `sphere_oracle::sphere_neq_matches_q` |
| Every frame's work and dU/dλ equal the log's NEQ line at that step, and λ equals the schedule. Runs without NEQ carry no NEQ values. | `sphere_oracle::sphere_neq_work_reported` |
| The default work sums every step, so Σ Δλ is the whole path. | `sphere_oracle::sphere_neq_default_work_is_the_full_integral` |
| The default schedule is binary64; `q_compat` reproduces Q's single-precision ratio and window. | `sphere_oracle::neq_schedule_default_is_binary64_and_q_compat_is_q` |
| NEQ columns in the energy table: header, rows, refusal in both directions. | `energy_table::tests::neq_columns` |
| Gapsys: the increment equals the direct H difference within 1e-7·(1 + \|W\|). Its slope equals a central difference of H (h = 1e-4) within 1e-4·max(1, \|dH/dλ\|). Both combination rules are checked. | `softcore_neq::gapsys_neq_increment_matches_finite_difference` |
| Gapsys: over a 1000-step switch, the summed increments equal the integral of dH/dλ within 1e-4·(1 + Σ\|ΔW\|). | `softcore_neq::gapsys_neq_switch_reproduces_integral` |
| Gapsys with zero soft-core lengths (linear H): every increment equals Q's dU/dλ·Δλ within rounding. | `softcore_neq::gapsys_neq_linear_limit_equals_linear_path` |
| Beutler and `[foreign_lambdas]` are refused with NEQ. | `softcore_neq::nonlinear_neq_refusals` |
| The refusal of state-dependent constraint lengths names `[shake_constraints]`. | `qgpu_audit::neq_refusal_names_shake_constraints` |
| Python arrays equal the log; the CLI table is byte-identical to the Python table; NEQ and plain runs do not mix. | `crates/rustfep-py/tests/test_neq.py` |

## Protocols

This tree has no driver for a complete NEQ protocol (equilibration,
end-state relaxation, many switches, BAR). Build one from the Python
`Engine`, or use QligFEP's NEQ tools.

One finding matters for any such protocol. Starting a switch from an
exact end state (λ = 0 or 1) can fail in the first few steps with a
LINCS or SETTLE error. At the exact end state, the vanished state has zero
weight. Its ligand then collapses onto itself, because its intra-Q van der
Waals energy is not capped by `softcore_use_max_potential`. The first small
weight then produces huge forces. Equilibrium FEP never leaves an exact
end state, so it does not see this. Two remedies were used:

- running the end-state chains and the switches from λ = ε (for example
  1e-4), and adding the end pieces exactly by exponential averaging over
  the ε chain;
- using Gapsys soft-core, which keeps the vanished state intact.

## Measured results

These are historical measurements on the original development hardware,
made with a protocol driver that is not part of this tree. The engine ran
in fast mode, with the QligFEP NEQ protocol: 5 × (forward + reverse)
50 000-step sigmoidal (L = 8) switches per replicate, ε = 1e-4 end states,
5 replicates per leg.

- **Thrombin, 14 edges (linear FEP, Q's work window).** 0 of 1400 switches
  were lost. All 14 edges agreed with equilibrium rustFEP (largest |z| 2.23).
  The median per-edge efficiency ratio, 1/(core-hours × SE²) for NEQ over
  equilibrium, was 2.31, with a 95 % bootstrap CI of 0.72 to 3.25 over
  edges. MAE against experiment was 1.05 kcal/mol for NEQ and 1.00 for
  equilibrium. Kendall τ was 0.41 and 0.36.
- **Thrombin, one Gapsys edge.** 0 of 100 switches were lost. The ε end
  corrections were below 0.005 kcal/mol. ΔΔG was −1.24 ± 0.41 kcal/mol,
  against −0.76 ± 0.52 from equilibrium Gapsys FEP (z = −0.72).
- **Protocol variants.** Shorter or more switches, L = 4, a linear
  schedule, several threads per switch and a shorter relaxation did not
  improve efficiency. Most of the variance was between replicates, not
  between switches. Running switches side by side on one thread each was
  faster than threading each switch.
