# Q numerical conventions and validation method

Q behaviour that changes results, and the validation method used against
it. The reference pipeline itself (patched qdyn, fixtures, oracles) is
described in [reference/PROVENANCE.md](../reference/PROVENANCE.md).

The reference dump patch and some oracles were first written for an
earlier, abandoned port of Q (bendFEP). Its traces remain only as names
(`BENDFEP_DUMP*` environment variables and `bendfep_dump` in
`reference/q6/*.patch`, "bendFEP synthetic perturbation" comments in
generated FEP files). These names are frozen because the fixture hashes
depend on them. Everything needed lives in this repository; no other
checkout is required.

## Q numerical conventions that change results

- Charges are default `REAL` (f32), scaled in place by sqrt(Coulomb
  constant). `crg(i)*crg(j)` is formed in single precision.
- `pi = 4.0*atan(1.0)` is evaluated in default `REAL`; torsion and improper
  library fields are default `REAL`. The time unit is the f32 literal
  `0.020462` per fs, and `boltz` is the f32 `0.001986`. Some tolerances are
  f32 literals (e.g. SHAKE `0.0001`).
- `pot_energy_nonbonds` (dump `DNB`) excludes Q–Q interactions.
- Berendsen scaling uses Tfree over non-excluded atoms
  (`Ndegfree = 3 natom − 3 nexats`); separate solute/solvent scaling is on
  in every QligFEP input. The radial restraint radius uses the previous
  step's Tfree.
- Restraint centre forces are non-conservative; Q's dual-flag energy
  bookkeeping for them is reproduced.
- Water polarisation keeps shell/rank state and running averages; the
  patched dump must not re-call `watpol` (that advances the averages).
  rustFEP repairs two polarisation defects by default
  ([watpol-minimize.md](watpol-minimize.md)).
- Q lists must be all-covering for Q atoms; cutoffs use inclusive
  comparisons (`r² ≤ Rc²`); LRF freezes group fields at each list build.
- Coinciding dual-topology atoms can sit closer than 6e-4 Å. In f32 the
  r⁻¹² term overflows; guard that case.
- Q's own SHAKE fails on the unrelaxed thrombin test structure at 1 fs, so
  dynamics tests use 0.1 fs there or the relaxed restart.

## Validation method

- Write the criterion first and commit it, then evaluate. Static gates
  compare energies and gradients per term on Q-dumped frames. Dynamics gates
  compare short trajectories from Q's own start (positions within about
  1e-6 Å over 40–120 steps).
- Long runs are a statistical test, not a trajectory match. Over 5,000
  relaxed thrombin steps, 250-step block means of potential, FEP gap,
  temperatures, LRF and polarisation energies and shell populations must
  lie within the spread of 17 Q runs started with 1e-6 velocity
  perturbations (`crates/rustfep/tests/relaxed_gate.rs`, criterion T5.4 in
  [overnight-plan.md](overnight-plan.md)).
- Free energies: compare qfep-equivalent estimates from sampled windows
  with the spread of Q replicas ([fe-new-features.md](fe-new-features.md)).

## Performance notes

- Memory layout dominates: flat arrays and per-owner grouping give the
  largest gains. Static data is laid out once; neighbour lists are rebuilt
  every `NB_update` (25) steps.
- Serial stages (bonded terms, list rows, integration) cap thread scaling.
- Apple GPUs lack f64; the Metal path uses the mixed-precision policy in
  [metal.md](metal.md).
- Measured speed against Q: [results/campaign-runtimes.md](results/campaign-runtimes.md)
  and the perf docs it references.
