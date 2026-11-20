# Metal GPU path for the nonbonded pair forces (T10)

Written 2026-11-19 on branch `metal`, **before any kernel code**. It holds
the design, the precision scheme and the acceptance policy of goal.md item 3
("Metal"). Results and the handoff are appended at the end after evaluation;
the policy is not edited afterwards (a later change would be listed under
"Deviations" with its reason). Q reference: `ebb00769`.

## Scope

Opt-in: `RUSTFEP_METAL=1` on a binary built with the cargo feature `metal`
on macOS. Without the feature (the default build, and every Linux build)
no Metal code or dependency is compiled, and a set `RUSTFEP_METAL=1` is
refused with an error instead of silently running on the CPU. The CPU
exact and fast modes are not changed.

The Metal mode is the CPU fast mode (T9.4, `System::fast_terms`) with three
pair kernels moved to the GPU. Sphere runs only; a periodic box runs the
CPU kernels as the fast mode does.

| Term | Where | Why |
| --- | --- | --- |
| Solute–solute pairs (`nonbond_pp`, `nonbon2_pp`) | GPU | largest list (about 1.06 M pairs on thrombin) |
| Solute–water pairs (`nonbond_pw`, `nonbon2_pw`) | GPU | |
| Water–water pairs (`nonbon2_ww`, `nonbond_ww_spc`, `nonbond_3atomsolvent`) | GPU | |
| Q–Q, Q–solute, Q–water pairs (soft-core, per state) | CPU, f64 | they define the FEP energies; small lists |
| Bonded terms, LRF energy, restraints, Q bonded terms | CPU, f64 | small; LRF fields need f64 expansions |
| Pair lists, LRF fields, SHAKE, integration, thermostat | CPU, f64 | unchanged |

Consequence: **every energy that enters the energy file and the free
energy (Q's `EQ`: Q–Q, Q–solute, Q–water, Q bonded, restraints) is computed
on the CPU in f64 with Q's arithmetic.** The GPU changes them only through
the trajectory. The GPU energies (`E%pp`, `E%pw`, `E%ww`) appear in the log
and in the total potential only.

More terms move to the GPU only if a measurement shows the CPU remainder
limits the step time.

## Design

- **Lists.** The CPU builds Q's lists as now (every `non_bond` steps). They
  are converted to a per-atom neighbour table (each pair stored under both
  of its atoms) in a buffer shared with the GPU: per atom one segment of
  solute partners and one of water partners. Solute–solute and solute–water
  entries are atoms with their LJ code (1, 2, or 3 for 1-4 pairs); a water
  atom's water partners are stored per molecule (its three atoms are
  visited in the kernel). No cut-off is applied on the GPU: as in Q, every
  listed pair is evaluated.
- **Kernel.** One GPU thread sums the listed interactions of one atom
  (a gather; no atomics, so the order of every sum is fixed). Each pair is
  therefore evaluated twice, once from each side. Both evaluations are
  exact negatives of each other in IEEE arithmetic (`x_j − x_i`, a
  commutative charge product, a symmetric LJ table), so Newton's third law
  holds to the accuracy of the sums.
- **Per step.** Positions are uploaded, the kernel is committed, the CPU
  runs its remaining terms on the thread pool meanwhile, then waits for the
  GPU and adds the GPU gradient as one more buffer at a fixed place in the
  fast mode's reduction. Energies are computed at every step, as on the CPU.
- **Shader build.** Metal Shading Language source compiled at start-up
  (`newLibraryWithSource`), with fast math **disabled** (`MTLMathModeSafe`):
  the compensated sums below need IEEE semantics, and results must not
  depend on value-unsafe rewrites.

### Precision scheme (what is f32)

Apple GPUs have no f64.

| Quantity | Representation |
| --- | --- |
| Positions | f64 on the CPU. For the GPU each coordinate is made relative to a local origin (the sphere centre) in f64 and split into two f32 words, `hi = f32(x)`, `lo = f32(x − hi)`; `hi + lo` carries about 48 bits |
| Pair vector | f32: `dx = (hi_j − hi_i) + (lo_j − lo_i)`. The first difference is exact for close atoms (Sterbenz) and the sum is rounded once, so `dx` has full f32 relative precision at any distance from the origin (a plain f32 coordinate would lose up to 1e-6 Å, a relative error of 1e-6 at contact) |
| Charges | f32, as in Q (default `REAL`, scaled by `sqrt(coulomb_constant)`); the product `q_i·q_j` is the same f32 product Q forms |
| LJ parameters | Q's f64 per-type-pair coefficients (the fast kernels' tables) rounded to f32 |
| Pair arithmetic | f32: `r²`, `1/r²`, `1/r`, `r⁻⁶`, `r⁻¹²`, `V_el`, `V_a`, `V_b`, `dv`, `dv·dx` |
| Per-thread sums | compensated f32 pairs (two-sum: `hi`, `lo`) for the three gradient components and the electrostatic and LJ energies; about 40 bits or better |
| Everything after | f64 on the CPU: `hi + lo` per thread, the sums over atoms of the energies, the reduction with the CPU terms, integration, SHAKE, thermostat |

So the only f32-level error is the rounding **inside each pair term**
(relative to that term); the accumulation is done in extended precision.

### A priori error bound

`u = 2⁻²⁴` is the f32 unit round-off. Counting the operations of a pair
term with generous allowances for division and square root (up to 5u and
6u instead of u, since the Metal specification does not promise correct
rounding): `dx` 2u; `r²` 7u; `1/r²` 12u; `1/r` 12u; `r⁻⁶` 38u; `r⁻¹²`
77u; `V_el` 15u (including a rounded 1-4 scale); `V_a` 79u; `V_b` 40u;
`dv = r⁻²·(−V_el − 12V_a + 6V_b)` at most 30u·|V_el| + 95u·12|V_a| +
56u·6|V_b| (times r⁻²); times `dx` 3u more. Hence for every pair term of a
gradient component

    |error| ≤ 100·u·t,   t = (|V_el| + 12|V_a| + 6|V_b|)·r⁻²·|dx_c|

and for the energies `|error| ≤ 16·u·|V_el|` and
`≤ 80·u·(|V_a| + |V_b|)` per pair. The compensated sums add at most
2⁻⁴⁰ relative to the same absolute sums, and the CPU fast mode is itself
within policy A (about 1e-13) of Q; both are covered by the slack in the
constants.

## Acceptance policy (written before evaluation)

Reference: the CPU fast mode (T9.4/T9.5; within policy A of the exact mode,
which is bit-identical to Q `ebb00769`). Systems: relaxed thrombin
(arithmetic rule, 7,897 atoms, LRF, SHAKE; `thrombin_relaxed.re`) and the
geometric-rule water fixture (`na_water_geometric_cut`, SPC kernels).
`S_k = Σ t` over all GPU pair terms of gradient component `k`, computed in
f64 by the CPU kernels on the same lists.

**(a) Static, first force call, both systems** (test `metal_gate`, default
suite of the feature build):

1. every gradient component: `|g_metal − g_fast| ≤ 100·u·S_k + 1e-9`
   kcal/mol/Å (the floor covers f64 summation-order differences of the CPU
   terms, which are below 1e-10);
2. independence of the pair errors (no systematic bias):
   `‖g_metal − g_fast‖₂ ≤ 100·u·sqrt(Σ_pairs Σ_c 2·t²) + 1e-9·sqrt(3N)`;
3. each of the six energies `E_pp`, `E_pw`, `E_ww` (el, vdW):
   `|ΔE| ≤ 16·u·Σ|V_el|`, respectively `≤ 80·u·Σ(|V_a| + |V_b|)`, plus
   `1e-9·(1 + |E|)`;
4. Newton's third law: each Cartesian component of the summed GPU gradient
   is below 1e-6 kcal/mol/Å in magnitude (uncompensated or asymmetric f32
   sums would give about 1e-3);
5. every energy the GPU does not compute (bonded, LRF, restraints, Q–Q,
   Q–solute, Q–water, Q bonded) is bit-identical to the fast mode's at the
   same positions.

Reported, not gated: the largest `|Δg|`, the relative RMS error
`‖Δg‖₂/‖g‖₂` of the total gradient and the energy differences.

**(b) Along a trajectory** (same test): 60 Metal steps of thrombin from
the relaxed restart (list rebuilds at steps 0, 25 and 50). At steps 0, 1,
24, 25, 26, 50 and 59 the GPU gradient and energies of the current
positions and lists satisfy (a) 1–4 against the CPU kernels (f64, Q's
arithmetic) evaluated on the same positions and lists. This catches stale
positions or lists, which the statistics below would not localise.

**(c) Determinism on this machine.** (1) Two force calls on the same state
are bit-identical (test). (2) `scripts/bench/metal_check.py`: the benchmark
input with `energy 5`, 600 steps: `final.re`, `run.en` and the log (timing
lines removed) are byte-identical between two Metal runs on 4 threads and
between 1 and 4 CPU threads. No claim is made across machines, GPUs or OS
versions (the shader is compiled by the system at start-up).

**(d) Energy drift against the CPU run-to-run spread** (ignored test
`metal_drift`). Relaxed thrombin input with the thermostat made
ineffective (`bath_coupling 1e9`), 5,000 steps of 1 fs. Drift = the
least-squares slope of `E_pot + E_kin` over the run (kcal/mol/ps). Q's
abrupt group cut-offs and 25-step lists do not conserve energy, so the
CPU's own drift is the yardstick: 8 CPU fast-mode runs whose start
positions are perturbed by uniform noise of ±1e-6 Å (the fixture's
perturbation size; seeds 1–8), and 3 Metal runs (unperturbed, seeds 1 and
2). Trajectories decorrelate within about 1–2 ps either way. Criterion:
each Metal slope lies in `[lo − w, hi + w]`, where `[lo, hi]` is the range
of the CPU slopes and `w = hi − lo` (the exchangeability rule of
`relaxed_gate`). Reported: the mean temperature change of each run. A
priori, random force errors of 1e-5 kcal/mol/Å heat the system by about
1e-7 kcal/mol/ps, far below the CPU spread, so a failure means an
inconsistency between forces and energies, not rounding.

**(e) Relaxed-run statistics** (the gate the CPU modes passed):
`RUSTFEP_METAL=1 RUSTFEP_THREADS=4 cargo test --release --features metal
--test relaxed_gate -- --ignored` passes unchanged: 5,000 steps, 250-step
block means and run means of potential, FEP gap, temperatures, LRF and
polarisation energies and shell populations inside the 17 Q runs' range
with the fixture's margin. The test prints the active mode.

**(f) Free energy** (`scripts/reference/thrombin_dg.py metal`,
`metal-report`; T7.6 protocol: 5 windows × 5,000 steps, qfep with kT 0.592,
100 frames skipped). Engine `rustfep_metal` on 4 threads, 12 replicas,
seeds 2001–2012. For BAR and Zwanzig each, against (1) the 10 recorded Q
replicas (`docs/results/thrombin_dg.json`) and (2) the 12 recorded CPU
fast-mode replicas of the same seeds (`thrombin_dg_fast_12.json`):
`|mean_metal − mean_ref| ≤ 3·sqrt(s_m²/n_m + s_ref²/n_ref)` and
`s_metal/s_ref` within [1/3, 3] (the T7.6/T9.4 (d) rule, unchanged).
Twelve replicas resolve a mean shift of about 1 kcal/mol; the T9.5 lesson
is that spreads from 6–12 replicas are noisy. **Extended gate, same
bounds as T9.5, run only on mains power if machine time allows:** seeds
3001–3040 against the 40 exact and 40 fast replicas of
`thrombin_dg_hpc.json` (mean difference ≤ 3 combined SE; SD ratio within
[0.63, 1.59]). If it is not run, that is reported as an untested
limitation.

**(g) CPU modes untouched.** Default build: `cargo test --release` with
`RUSTFEP_THREADS=1` and `=4`, and `python3 scripts/bench/fast_mode_check.py`
prints "met". The feature build without `RUSTFEP_METAL`: the same check
prints "met" (same bits from the binary that contains the Metal code).
Linux: the feature is declared only for `cfg(target_os = "macos")`
dependencies and code.

**(h) Speed** (`scripts/bench/thrombin_bench.py`, new configuration
`rustfep_mN`: Metal with N CPU threads). At least 7 interleaved rounds of
`rustfep_f4` and `rustfep_m4` (also reported: `rustfep_f1`, `rustfep_m1`,
`q_mpi4`), same binary. **Met if median(`rustfep_m4`) <
median(`rustfep_f4`)**; "clearly" only if the ranges do not overlap. The
power state is recorded; a run on battery in Low Power Mode is reported as
such and repeated on mains power when possible. Whatever the outcome, the
breakdown is reported from `RUSTFEP_PROFILE=1`: GPU kernel time
(`GPUStartTime`/`GPUEndTime`), wait and transfer, list conversion and
upload per rebuild, CPU remainder. If Metal is not faster, the criterion
stays not met and the break-even system size is estimated from that
breakdown.

Implementation details (thread layout, chunking of long lists, buffer
formats) may change during development. The table of offloaded terms may
grow only as stated above. The precision scheme and (a)–(h) may not.

## Crate choice

`objc2-metal` 0.3 (with `objc2`, `objc2-foundation`), not `metal`
(`metal-rs` 0.33): the `metal` crate's README declares it deprecated
("the `objc` ecosystem … unmaintained … please use `objc2` and
`objc2-metal`"), and `objc2-metal` is generated from the current SDK
(it has `MTLMathMode`). Versions are pinned in `Cargo.lock`. Most of its
methods are safe; the few unsafe calls (binding a buffer by index, reading
and writing the contents of shared buffers) are confined to one module
with a local `#[allow(unsafe_code)]` and a justification per block.

## Performance changes (each criterion written before its control)

- **P1, neighbour table built with the lists** (2026-11-19). First
  profile of commit `f443509` (thrombin, 4 threads, battery): the
  conversion of Q's lists to the neighbour table took about 14 ms per
  rebuild on the main thread, after the list and LRF build. Change: the
  table is built inside the list task, which runs beside the LRF field
  build (`crate::neighbours`, plain Rust), and only copied to the GPU
  buffer afterwards. Criterion: `thrombin_bench.py`, ≥ 7 interleaved rounds
  of `rustfep_m4@metal_v1` (the binary of `f443509`) and `rustfep_m4`:
  kept if the median improves; `final.re` and `run.en` of
  `metal_check.py`'s run identical between the two binaries (the table
  holds the same entries in the same order).
  **Result: not met, placement reverted.** `bench_ctl_metal_table.json`
  (7 rounds, battery, Low Power Mode): previous binary 7.70 ms/step
  (6.44–7.98), table inside the list task 7.72 (7.11–8.11); `final.re`
  identical. The list task shares the saturated thread pool with the LRF
  build, so the work is moved, not hidden. Kept from the change: the
  table builder as its own module with a unit test in the default suite
  (`neighbours.rs`), called after the lists as before.
- **P2, neighbour table built on the thread pool** (2026-11-19, written
  before the change was measured). Profile of `606b776` (4 threads,
  battery, Low Power Mode): the table build and upload take 16.4 ms per
  rebuild on one thread while the pool is idle, 0.66 of 7.8 ms/step.
  Change: counts per list chunk in parallel; the fill by destination-atom
  ranges, one task per range writing its own part of the table (safe
  Rust, no atomics; every segment keeps list order, so the table is the
  same). Criterion: `thrombin_bench.py`, ≥ 7 interleaved rounds of
  `rustfep_m4` (binary of `606b776`) and `rustfep_m4@metal_p2`: kept if
  the median improves and the profile's table time per rebuild falls;
  the unit test of `neighbours.rs` passes on 1 and 4 threads, and
  `final.re`/`run.en` of `metal_check.py`'s run are identical to the
  `606b776` binary's (which also carries the ΔG replicas of (f), run with
  that binary, over to the new one).
  **Result: met as written, but the wall-clock gain is within noise.**
  `bench_ctl_metal_table_par.json` (9 rounds, battery, Low Power Mode):
  previous binary 7.91 ms/step (7.59–8.48), parallel build 7.84
  (7.25–8.13); the ranges overlap. The profile is clear: table build and
  upload 16.4 → 7.4 ms per rebuild, "pair lists and LRF fields" 2.90 →
  2.48 ms/step. Results identical: `final.re` and `run.en` of the
  600-step run on 4 threads and `final.re` on 1 thread equal the `606b776`
  binary's byte for byte; the unit test builds the table in 1, 2, 3, 4,
  7, 64 and 1000 pieces and requires equality.

## Supplementary analyses (each written before its run)

- **S1, relaxed gate with replicas** (2026-11-19 23:05, written after the
  prescribed run of criterion (e) on the final kernel failed and before
  any further relaxed run). Finding: with the kernel of `db238da` the
  gate reports 1 of 210 intervals outside (block 9, `tfree_solute`
  298.439 K against Q's 297.931–298.157 with a margin of 0.235, i.e.
  0.047 K beyond it); the earlier kernel (`606b776`) passed with a
  largest excursion of 0.32. **(e) is therefore not met as written for
  the final kernel, whatever follows.** A leave-one-out of the fixture
  (each of Q's 17 runs against the other 16, same rule) gives 0 failing
  runs and a largest excursion of 0.86, so the rule rarely rejects Q's
  own runs. Q's range in block 9 is the narrowest of the decorrelated
  blocks (0.23 K; the others 0.37–0.79), and the Metal value lies 0.07 K
  above the highest block mean of any Q run in any block (298.370).
  Question: a real shift of the Metal path, or one unlucky block?
  Analysis (ignored test `metal_relaxed_replicas` in `metal_gate`): 8
  perturbed starts (uniform ±1e-6 Å, seeds 1–8, as in (d)) of the CPU
  fast mode and 8 of the Metal path, 5,000 steps each with the fixture's
  input, each evaluated by the gate's rule against Q's 17 runs.
  Reported per run: intervals outside and the largest excursion; per mode
  the mean and SD over runs of every observable's run mean. Rule, fixed
  now: the Metal path shows **no systematic shift** if for each of the 10
  observables `|mean_metal − mean_fast| ≤ 3·sqrt(s_m²/8 + s_f²/8)` (the
  T7.6 mean rule on run means), and its number of runs with an interval
  outside does not exceed the fast mode's by more than 2. If the rule
  holds, the failure of (e) is attributed to chance with that evidence
  stated; if not, the Metal path has a statistical defect and is
  reported as failing.
  **Result: the rule holds** (`RUSTFEP_THREADS=4 cargo test --release
  --features metal -p rustfep --test metal_gate metal_relaxed_replicas --
  --ignored --nocapture`, 13 min). Runs with an interval outside: fast
  mode 1 of 8 (seed 6: block 0 `shell_2`, excursion 1.45, and block 2
  `gap`, 2.83; both in the early blocks where Q's runs have not yet
  separated), Metal 1 of 8 (seed 2: block 9 `tfree_solute`, 1.25); the
  other 14 runs have largest excursions of 0.39–0.85. Run means, fast /
  Metal / Q's 17 runs, with the difference against its bound:
  potential −2290.7 ± 14.6 / −2286.5 ± 12.7 / −2283.9 (4.2 ≤ 20.5); gap
  −0.91 ± 0.36 / −0.94 ± 0.76 / −0.81 (0.04 ≤ 0.89); `tfree` 298.271 ±
  0.008 / 298.268 ± 0.014 / 298.267 (0.003 ≤ 0.017); `tfree_solute`
  298.004 ± 0.012 / 297.994 ± 0.005 / 298.002 (0.010 ≤ 0.013);
  `tfree_solvent` 298.702 ± 0.029 / 298.713 ± 0.037 / 298.697 (0.010 ≤
  0.050); LRF −2.1 ± 16.0 / −7.9 ± 14.0 / 0.7 (5.8 ≤ 22.6); water
  polarisation 75.3 ± 1.6 / 76.3 ± 1.7 / 76.1 (1.0 ≤ 2.5); shells 103.7 /
  102.8, 154.4 / 155.7, 181.3 / 181.0 (0.9 ≤ 2.8, 1.2 ≤ 2.9, 0.4 ≤ 4.0).
  By the rule fixed beforehand the failure of (e) is attributed to
  chance. **What the rule does not cover, stated plainly:** the Metal
  replica that fails does so in the very interval of the prescribed run
  (block 9, `tfree_solute`, again on the high side), and no fast-mode run
  fails there. Two exceedances of one interval in nine Metal runs are
  unlikely if the runs are independent there, although the solute
  temperature's run mean is not higher on Metal (297.994 against
  298.004, the closest of the ten comparisons at 77% of its bound).
  Hence S2.
- **S2, the interval that failed** (2026-11-20, written before its run).
  The S1 runs again (deterministic, same seeds), recording
  `tfree_solute` per block. Reported: each run's block-9 mean, and per
  block the mean and SD over the 8 runs of each mode. A block shows a
  shift if `|mean_metal − mean_fast| > 3·sqrt(s_m²/8 + s_f²/8)`. Rule:
  the Metal path is reported as having a block-level shift of the solute
  temperature if block 9 shows one, or if more than 1 of the 17
  decorrelated blocks (3–19) does. Block 9 was chosen after seeing it
  fail (and seed 2 is one of the 8 runs), so a pass removes the
  suspicion only in part; a fail would confirm it.
