# REST2 energy output and analysis safety

A window is identified by its λ vector **and** its REST2 scale. Use the
single energy table to keep the Hamiltonian of each work value identifiable.
An analysis that groups only by λ must not combine scaled windows.

## Reference and scope

Q `ebb00769` defines the ordinary energy records. In QGPU `cd32f09f`,
`src/core/common/include/rest_scale.h` and `src/core/common/src/energy.cpp`
define the factors, the λ-weighted potential and the work. QGPU keeps raw
per-state terms for recombination at different scales. rustFEP must also
keep these internal terms raw, but report **source-scaled**, λ-unweighted
terms so that weighting the output recovers the simulation Hamiltonian.
The topology torsions of four Q atoms belong in the system torsion energy,
not again in each state's Q torsion. QGPU's `native_out.cpp` records the
source and target scales in `.fhe` only when scaling is active. Here the
scales belong in the table, not a sidecar.

See [G5 and N0](qgpu-features.md) and [Foreign work in the energy table](../../../specifications/foreign-work-table.md).

## Using the outputs

If the source or any target has a scale other than one, `rustfep qdyn`
writes energy samples to `--energy-table FILE` (default: `energy_table.csv`),
not to the `.en` name in the input. That name still supplies the default
run label. The Rust `qdyn::run_input` interface returns the table in
`Summary.energy_table` when you don't supply a writer. The Python engine
keeps it in `RunResult`; use `result.append_csv(path, run)` to save it.

- The table records the source's `rest_scale`. Target `k` has state-2 weight
  `foreign_lambda_k`, scale `foreign_rest_k`, and work `rest_W_k` in kcal/mol.
  An omitted target scale defaults to **one**, not the source scale.
- The first scaled run promotes an ordinary table. Existing rows get unit
  scales for the source and each populated target. Unused target, scale
  and work cells stay empty. The table keeps this layout on later appends,
  including unit-scale runs. The usual restrictions on state counts and
  mixing runs with and without foreign work still apply.
- In Python, `result.rest_scale` and `result.foreign_rest` describe the
  Hamiltonians in both the sampled and final work arrays. With no targets,
  `foreign_rest` is `None`. `Engine.compute()` exposes the same scales.
- For REST2 or foreign work on a constant-pressure volume step, all energy
  terms and works come from the force calculation before integration.
  Unlike Q's ordinary output, the row never mixes these contributions
  with post-move terms. The move and the integrator are unchanged.

Use the scale-aware in-memory HREX analysis for replica exchange. The
λ-only BAR reader refuses the entire promoted table. Python qfep and
`RunResult.write_energy_file` refuse scaled results. The binary records
from `energy_file_bytes()` are for inspection only on these runs: they
hold scaled energies but **cannot identify the scales**. Don't pass
these bytes to qfep. Likewise, don't reuse experimental REST2 tables
that lack scale columns. They cannot be distinguished from unit-scale
data.

## Acceptance criteria

- **O1 — State energies.** For a nonunit source scale `s`, Q torsion and
  Q–Q terms scale by `s`, Q–P and Q–W by `sqrt(s)`. Other state terms,
  including restraints and Born energies, keep their values. Check the
  components, Q–X sums and state totals against independent arithmetic,
  and the λ-weighted terms against `Energies::totals`, within
  `1e-12 * (1 + |expected|)` kcal/mol for binary64 roundoff. Check the
  energy record, table and log (six decimals, with QGPU's zero-λ display
  convention). For REST2 or foreign work on a volume step, report energies
  and works from the same force call. Do not change the dynamics.
- **O2 — Inputs and sampling.** System construction rejects nonunit REST2
  without a FEP system, nonfinite or out-of-range programmatic targets and
  invalid scale lists. Disabled energy intervals produce no intermediate
  foreign rows. Explicit final evaluation for replica exchange still works.
  A linear foreign-work run must not claim to use nonlinear soft-core.
- **O3 — Table and analysis.** If the source or any target scale differs
  from one, write no automatic `.en` or `.fhe`. Record `rest_scale` and
  one `foreign_rest_k` for every `foreign_lambda_k`, including implicit
  unit scales. Use `rest_W_k` for works so older λ-only BAR readers cannot
  consume the table. Preserve labels, parts, scale/target/work alignment,
  padding and exact round trips when widening a table, including an
  ordinary table that gains scaled runs. Reject REST2 tables explicitly
  in the λ-only BAR reader. Do not infer scales from λ or zero work.
- **O4 — Python.** Expose source and target scales alongside `RunResult`
  and `FrameEnergies` energies, including final-only results. Check table
  columns, rows, in-memory Q records and λ-weighted terms. The Python BAR
  and qfep interfaces must refuse REST2 tables and scaled run results,
  respectively. Keep the in-memory work arrays used by HREX.
- **O5 — Compatibility.** With no scaling, including explicit unit scales,
  keep the ordinary record and CSV layouts, values and summation order.
  Exercise unit-scale equivalence in exact and fast modes and the existing
  ordinary energy, foreign-work and BAR tests. Check formatting and lint
  for the changed code.
