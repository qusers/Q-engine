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
  fast mode's reduction. The six pair energies are summed only on steps
  whose energies something reads (a log block, an energy sample, a
  foreign-energy row, any NEQ run); on the other steps a second build of
  the same shader source without the energy sums gives the same gradient
  in bits (`System::needs_energies`, docs/metal-12x.md increment 2).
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
  **Result: no block-level shift** (same command as S1, 15 min;
  `build/s2.log`). Block 9, `tfree_solute` (K), seeds 1–8: fast mode
  297.962, 298.114, 297.960, 298.155, 297.868, 297.813, 298.065, 297.939
  (mean 297.984 ± 0.119); Metal 297.933, 298.450, 297.859, 298.177,
  298.101, 297.920, 297.834, 298.227 (mean 298.063 ± 0.214); Q's 17 runs
  average 298.051. Difference 0.078 against a bound of 0.260. No block
  of the 20 exceeds its bound (largest: block 19, 0.185 against 0.274).
  Both modes reach below Q's lowest block-9 value (297.931), so Q's
  range in that block is narrow for either; Metal's eight values are
  more spread there than the fast mode's (SD 0.21 against 0.12), which
  other blocks show in both directions (block 4: 0.05 against 0.15).
  What remains is one high value among Metal's nine runs in a block
  whose reference range is narrow.

## Re-evaluation after the review and the rebase (written 2026-11-20, before its runs)

Two reviews of the branch (`docs/results/review_metal_branch.md` and
`review_metal_verification.md` on `main`) confirmed ten findings. The fixes
(commits `e17f1b3`, `1dec7b8`) are listed under "Corrections and
deviations". The branch was then rebased onto `main` `7be2619` (kernel
tables, SHAKE and integration, parallel lists). **The rebased binary's
CPU fast mode and Metal path both differ in bits from the pre-rebase
binary** (600-step `metal_check.py` input: `final.re` and `run.en` differ
in both modes), so every result above is for the old base, and every
gate is evaluated again on the rebased code, with the criteria (a)–(h)
unchanged:

- (a)–(d), (g): the commands of "Results"; (b) with the strengthened
  trajectory test (below).
- **(e): the prescribed command is run once on the rebased code, and its
  outcome stands.** If it passes, (e) is met for the rebased code and the
  report says that the pre-rebase kernel failed it once (block 9,
  0.047 K) and that one run is one draw. If it fails, (e) is not met and
  accepting the shortfall is the user's decision (goal.md); S3 is the
  evidence offered for that decision. It is not run again to obtain a
  pass.
- (f): the 12 replicas (seeds 2001–2012) again with the rebased binary
  (provenance recorded by `thrombin_dg.py`), and **the extended gate
  (seeds 3001–3040 against `thrombin_dg_hpc.json`)**, both by the rules of
  (f).
- (h): on mains power without Low Power Mode, the command of (h) with
  label `metal_mains`; the battery result stays on record.

- **S3, Q's own starts** (supplementary; rule fixed now). The reviewers
  noted that S1/S2 perturb positions while Q's reference runs perturb
  velocities, and reused S1's eight starts. S3 uses the 16 perturbed
  starts of Q's reference runs (`build/qdyn/runs/relaxed_starts/
  run1..16.re`, relative normal velocity noise 1e-6, made by
  `qdyn_reference.py`), each run by the CPU fast mode and the Metal path
  (order alternating by start), 5,000 steps, through the gate's rule
  (`metal_gate metal_relaxed_matched_starts`). Paired by start: (i) Metal
  runs with an interval outside ≤ fast-mode runs with one + 2; (ii) for
  each of the 10 observables the mean paired difference of run means
  `|d̄| ≤ 3·s_d/√16`; (iii) `tfree_solute` per block with the same paired
  rule, a shift in block 9 or in more than 1 of blocks 3–19 being a
  block-level shift. All three hold: no shift of the Metal path against
  the CPU fast mode is detected on Q's starts. Any fails: the Metal path
  is reported as shifted. Note: Q's 17 runs define the reference range
  and 16 of them start from these files, so exceedance counts against
  that range are descriptive; the paired Metal–fast comparison is the
  test.

## Results of the re-evaluation, and the user's decision (2026-11-20)

Code: `510e886` (rebased on `main` `7be2619`, review fixes), then merged
with `main` `6856b56` (PR #1: one kernel per pair type, `md/` split) as
`93bb0bd`. Apple M4, macOS 26.7; (e), S3 and (h) on AC power without Low
Power Mode. Figure: [metal_assessment.png](results/metal_assessment.png)
(`scripts/reference/metal_figure/`).

**Correction of the plan's premise.** The plan above says the rebased
binary's results differ in bits from the pre-rebase binary. That
comparison was faulty: the pre-rebase runs had not executed (a wrong path
to `locked.py`). Repeated correctly (pre-rebase binary built from `git
archive` of `bf47528`): `final.re` and `run.en` of the 600-step
`metal_check.py` input are **byte-identical** between the two binaries in
the CPU fast mode and in the Metal path. After the merge of PR #1 the
same holds again: every output of `fast_mode_check.py` and
`metal_check.py` (exact, fast on 1/2/4/10 threads, Metal on 1 and 4
threads) is byte-equal to `510e886`'s, and the `metal_gate` ratios are
unchanged. So every result below holds for `93bb0bd`. The plan's rules
were applied unchanged.

| Criterion | Rebased and merged code |
| --- | --- |
| (a) static | met: largest ratios 0.071, 0.032, 0.019; type-2 pairs 0.120 |
| (b) trajectory | met (0.104), independent oracle |
| (c) determinism | met |
| (d) drift | met: 464.7, 466.1, 479.1 kcal/mol/ps within 366.1–554.3 |
| (e) relaxed statistics | **not met as written; shortfall accepted by the user** (below) |
| S1, S2 | identical to before; no shift |
| S3 (Q's 16 starts, paired) | all three rules hold: no shift detected |
| (f) 12 replicas | met (BAR −0.341 ± 0.841); 120 output files byte-identical to the pre-rebase replicas |
| (f) extended, 40 seeds | **not met as written** (one SD ratio 0.62 against 0.63); **shortfall accepted by the user** |
| (g) CPU modes | met: suites on 1 and 4 threads, default and feature build; `fast_mode_check.py` met with both binaries |
| (h) speed, AC power | met: 4.83 (4.66–6.38) against 6.26 (5.37–9.54) ms/step; ranges overlap |

**(e).** `relaxed_gate` with `RUSTFEP_METAL=1` gives the pre-rebase
result to the last bit: 1 of 210 intervals outside, block 9
`tfree_solute` 298.4386710657543 K, 0.047 K above the allowed 298.391.
**S3** (`metal_gate metal_relaxed_matched_starts`, 16 starts per mode):
runs with an interval outside, fast 1 (start 8: **block 9 `tfree_solute`,
excursion 1.09, the interval Metal failed**) and Metal 1 (start 14, block
16 `gap`, 1.19); paired run-mean
differences, Metal − fast, all within 3 SE (largest fraction of the bound:
gap 0.56, `tfree_solute` 0.43); `tfree_solute` per block: no shift in
any block (block 9: +0.012 K against a bound of 0.114).

**(f) extended** (`thrombin_dg.py metal --seeds 3001-3040`,
`metal-hpc-report`, exit 1; `thrombin_dg_metal_hpc.json`, 40 replicas,
provenance: `2d66280`, one executable). Metal BAR −0.416 ± 0.557,
Zwanzig −0.537 ± 0.650 kcal/mol. All four mean comparisons pass (largest
difference 0.256 against a bound of 0.497). Seven of the eight SD ratios
pass (0.64–0.81); BAR against the exact mode is **0.62**, below the lower
limit 0.63: Metal's spread is *narrower* than the reference's. Reported,
not gated (chosen after the result): the later 40-replica fast-mode set
on `main` (`thrombin_dg_hpc2.json`, BAR SD 0.73) gives 0.77.

**(h).** `bench_metal_mains.json`, 7 rounds: Metal on 4 threads 4.83,
CPU fast on 4 threads 6.26, Q MPI-4 7.18, Metal on 1 thread 9.78, CPU
fast on 1 thread 15.80 ms/step (medians). Metal needs 23% less time per
step than the fast mode, 33% less than Q MPI-4. The fast mode's range is
wide (one slow round at 9.54); the medians separate, the ranges touch.

**Decision (user, 2026-11-20).** After the figure above, the user
accepted both shortfalls, (e) and the extended (f) SD ratio, as the
goal's shortfall clause requires: the free energies agree with Q and the
CPU code, no shift of the Metal path against the CPU fast mode was found,
and both misses are marginal (0.047 K beyond a narrow reference range;
an SD ratio 0.01 below its limit on the narrow side). The Metal path is
merged into `main` on that basis.

## Results (2026-11-19 and 20)

*First evaluation, on the branch's original base. The numbers hold
unchanged for the merged code except the timings (battery); see the
re-evaluation above.*

Machine: Apple M4 (10-core GPU, Metal 4), macOS 26.7, **on battery in Low
Power Mode for every timing** (the user was away; see Limitations). All
numbers are for the final kernel (`db238da`, no FMA contraction; see
Corrections) unless marked "earlier kernel" (`606b776`). Q reference
`ebb00769`. No criterion was changed after it was written.

| Criterion | Outcome on the final kernel |
| --- | --- |
| (a) static bounds | met (largest ratio to any bound 0.07) |
| (b) bounds along a trajectory | met (largest ratio 0.10) |
| (c) determinism | met (this machine) |
| (d) drift against the CPU spread | met |
| (e) relaxed-run statistics | **not met as written**: 1 of 210 intervals outside; replica analyses S1 and S2 find no systematic shift |
| (f) ΔG, 12 replicas | met (BAR −0.34 ± 0.84 against Q −0.34 ± 1.29) |
| (f) extended, 40 seeds | **not run** (battery; untested limitation) |
| (g) CPU modes untouched | met |
| (h) speed against `rustfep_f4` | met: 7.89 against 11.80 ms/step, ranges apart |

**(a) Static** (`cargo test --release --features metal -p rustfep --test
metal_gate -- --nocapture`), Metal against the fast mode at the first force
call:

| System | pp / pw / ww pair terms | Largest ratio to a bound | Largest \|Δg\| (kcal/mol/Å) | ‖Δg‖₂/‖g‖₂ |
| --- | --- | ---: | ---: | ---: |
| thrombin (arithmetic rule) | 1,055,236 / 465,933 / 335,421 | 0.071 | 4.0e-5 | 2.3e-7 |
| `na_water_geometric_cut` (SPC kernels) | 36 / 4,788 / 529,740 | 0.032 | 3.3e-5 | 4.5e-7 |
| `na_water_3atom` (extra, three-atom solvent) | 36 / 40,860 / 5,791,905 | 0.019 | 3.3e-5 | 5.9e-7 |

Thrombin energies, Metal − fast (kcal/mol): `E_pp` el +1.7e-5, vdW
−7.2e-7; `E_pw` el −2.0e-4, vdW +4.1e-5; `E_ww` el −4.8e-4, vdW +7.6e-5
(energies of 150 to 8,700 with sums of absolute terms up to 5.3e6). The
summed GPU gradient is 7e-12, 0 and 2e-11 kcal/mol/Å on the three systems
(bound 1e-6), every CPU-computed energy is bit-identical to the fast
mode's, and the f64 evaluation of the neighbour table equals Q's kernels
on the lists. Two observations, both inside the bounds:

- The geometric fixtures' `E_ww` electrostatic energy differs by 1.6e-3
  (SPC) and 7.7e-3 (three-atom) at Q's frame 0; the earlier kernel gave
  2.2e-2 and 2.4e-2, 0.3% of the bound but more than independent rounding
  predicts (about 1e-3). Cause: that frame's coordinates are the
  topology's, rounded to 3 decimals, so f32 rounding errors repeat across
  pairs while the sum cancels from 8e6 (3.5e7) to about 100 kcal/mol.
  After 10 steps of dynamics the difference was 1e-4 to 1e-3 (earlier
  kernel, scratch test, not kept). Thrombin's relaxed coordinates do not
  show it.
- The LJ energies carry an offset of order 1e-4 kcal/mol with the same
  sign at every step: the f32 rounding of the per-type-pair coefficients
  (at most 6e-8 relative), correlated across pairs as the error analysis
  anticipated. It is constant, so it does not act on the forces beyond
  bound 2.

Earlier kernel: largest ratios 0.070, 0.031 and 0.029; relative RMS
errors 2.1e-7, 6.2e-7 and 8.0e-7.

**(b) Trajectory** (same test): steps 0, 1, 24, 25, 26, 50 and 59 of a
60-step Metal run within (a) 1–4 against Q's kernels on the same positions
and lists (largest ratio 0.104, largest |Δg| 6.0e-5), and the step's own
GPU energies are bit-identical to the checked call's.

**(c) Determinism:** repeated calls and a second system give the same
bits (test). `python3 scripts/bench/metal_check.py`: 600 steps, `final.re`,
`run.en` and the log byte-identical between two runs on 4 threads and a
run on 1 thread; "met".

**(d) Drift** (`metal_gate metal_drift -- --ignored`, 5,000 steps without
thermostat; slope of `E_pot + E_kin`, kcal/mol/ps). CPU fast mode, seeds
1–8: 491.6, 488.4, 483.1, 465.9, 444.1, 469.6, 428.8, 464.7 (range
428.8–491.6; allowed 366.1–554.3). Metal: 464.7 (unperturbed), 466.1 and
479.1 (seeds 1 and 2), all inside even the unwidened CPU range (earlier
kernel: 439.5, 439.6, 482.6). Every run heats from 300 to 341–349 K in
5 ps: that is Q's truncation scheme without a thermostat, the same on
both paths.

**(e) Relaxed statistics: not met as written.**
`RUSTFEP_METAL=1 RUSTFEP_THREADS=4 cargo test --release --features metal
-p rustfep --test relaxed_gate -- --ignored --nocapture` prints "mode:
Metal GPU path" and fails: 210 intervals, **1 outside**. Block 9 (steps
2,250–2,499), `tfree_solute`: 298.439 K against Q's 297.931–298.157 with
a margin of 0.235, i.e. 0.047 K beyond the allowed interval (excursion
1.20 of the margin). The earlier kernel passed (0 outside, largest
excursion 0.32). The criterion is not relaxed. Evidence on what the
failure means (details under "Supplementary analyses"):

- Q's own 17 runs never fail the rule against each other (leave-one-out:
  0 of 17, largest excursion 0.86).
- S1, 8 perturbed runs per mode through the same rule: 1 of 8 fast-mode
  runs and 1 of 8 Metal runs have an interval outside; the run means of
  all ten observables agree between the modes within 3 combined standard
  errors. By the rule fixed beforehand: no systematic shift.
- The failing Metal replica (seed 2) fails in the same interval as the
  prescribed run, again on the high side (excursion 1.25); no fast-mode
  run fails there.
- S2, the solute temperature block by block over the same runs: no
  block differs between the modes by more than 3 combined standard
  errors; in block 9 Metal averages 298.063 ± 0.214, the fast mode
  297.984 ± 0.119 and Q 298.051. Both modes also fall below Q's range
  there: the 17 Q runs happen to be close together in that block.

Reading: the evidence points to an unlucky block rather than a shift,
but the criterion as written is failed, and nine Metal runs cannot
exclude a small effect on the spread.

**(f) Free energy: met** (`python3 scripts/reference/thrombin_dg.py
metal`, then `metal-report`; `docs/results/thrombin_dg_metal.json`, which
names commit `c302581`: same code and binary as `db238da`). Twelve Metal
replicas on 4 CPU threads, seeds 2001–2012, about 3.3–4.2 min each;
kcal/mol, mean ± SD:

| Estimator | Metal (12) | Q (10 recorded) | \|diff\| ≤ bound | SD ratio | CPU fast (12 recorded) | \|diff\| ≤ bound | SD ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BAR | −0.341 ± 0.841 | −0.340 ± 1.290 | 0.001 ≤ 1.424 | 0.65 | −0.018 ± 0.494 | 0.324 ≤ 0.845 | 1.70 |
| Zwanzig | −0.568 ± 0.844 | −0.403 ± 1.300 | 0.166 ≤ 1.433 | 0.65 | −0.356 ± 0.613 | 0.212 ≤ 0.904 | 1.38 |
| TI (reported) | 0.254 ± 1.488 | −0.116 ± 2.411 | 0.369 ≤ 2.625 | 0.62 | 0.644 ± 1.195 | 0.391 ≤ 1.653 | 1.24 |
| Overlap sampling (reported) | −0.362 ± 0.840 | −0.351 ± 1.303 | 0.011 ≤ 1.435 | 0.64 | −0.074 ± 0.529 | 0.288 ≤ 0.860 | 1.59 |

All SD ratios are inside [1/3, 3]. Metal's spread (0.84) is the one the 40
habrok replicas gave for the CPU modes (0.78–0.89, T9.5); the recorded 10
Q and 12 fast-mode sets are wider and narrower than that by chance, as
T9.5 found. Supplementary, not gated: the run with the earlier kernel was
stopped after 4 replicas (seeds 2001–2004, `build/t76_k0`): BAR −0.627,
−1.286, 0.068, −0.213 (mean −0.51); Zwanzig −0.984, −1.055, −0.173,
0.084 (mean −0.53). **The extended gate (seeds 3001–3040 against the
habrok replicas) was not run:** the machine stayed on battery.

**(g) CPU modes untouched.** Default build of the final code: `cargo test
--release` passes with `RUSTFEP_THREADS=1` and `=4`;
`python3 scripts/bench/fast_mode_check.py` prints "met" (fast mode
identical on 1, 2, 4, 10 threads; exact mode identical to Q), also with
the feature binary; the default binary refuses `RUSTFEP_METAL=1` with
exit code 1. As a smoke test the whole suite was also run with
`RUSTFEP_METAL=1` on the feature build (earlier kernel): no crash or GPU
error in any system (vacuum, FEP, EVB, restraints, Q-atom options); the
exact-identity oracles fail there at their comparisons, as mixed
precision must. Peak memory of a 2,100-step run: 935 MB with Metal against
880 MB for the fast mode, not growing with the number of steps.

**(h) Speed** (`python3 scripts/bench/thrombin_bench.py --rounds 7
--configs rustfep_f4,rustfep_m4,rustfep_f1,rustfep_m1,q_mpi4 --label
metal`; `docs/results/bench_metal.json`; ms/step, median and range):

| Configuration | Final kernel | Earlier kernel (`bench_metal_k0.json`) |
| --- | ---: | ---: |
| CPU fast mode, 4 threads (`rustfep_f4`) | 11.80 (11.58–12.37) | 12.25 (11.73–12.85) |
| **Metal, 4 CPU threads (`rustfep_m4`)** | **7.89 (7.82–8.11)** | 8.05 (7.90–8.19) |
| CPU fast mode, 1 thread | 31.36 (30.94–31.93) | 31.25 (30.34–32.39) |
| Metal, 1 CPU thread | 19.71 (19.34–19.78) | 19.85 (19.35–20.54) |
| Q MPI, 4 processes | 14.87 (14.71–15.90) | 15.92 (15.76–17.22) |

Metal on 4 threads needs 33% less time per step than the CPU fast mode
(1.50× the speed), with ranges far apart; criterion (h) is met. In this
power state every program is slower than on mains power (the fast mode
measured 7.0–7.5 ms/step there, T9.4), and the ratio between CPU and GPU
may differ on mains; that measurement is still owed.

Breakdown (`RUSTFEP_PROFILE=1`, 600 steps, 4 threads, ms/step; one run
per column):

| Phase | CPU fast | Metal |
| --- | ---: | ---: |
| pair lists and LRF fields | 2.14 | 2.47 |
| – of which neighbour table (7.2 ms per rebuild) | – | 0.29 |
| force region (wall) | 9.04 | 4.83 |
| – GPU kernel (`GPUEndTime − GPUStartTime`) | – | 1.88 |
| – upload and commit; read-back | – | 0.06; 0.03 |
| – blocked waiting for the GPU | – | 0.00 |
| integration, SHAKE, temperature | 0.39 | 0.36 |

The GPU evaluates 3.04 M atom entries and 75,000 water entries (0.68 M
atom pairs) per step, 3.7 M pair terms in 1.9 ms, and is idle for more
than half of each step: **the step is bounded by what stays on the CPU.**
An instrumented run (earlier kernel, not committed) gave the CPU time of
the fast mode's terms on one thread, in CPU-ms per step: solute–solute
6.5, solute–water and water–water 5.1 (these 11.6 are what the GPU took
over), **Q–solute 6.2 and Q–water 3.4**, bonded terms 2.2, LRF energy 0.1,
restraints and Q–Q 0.3. This FEP file has 104 Q atoms with `q_atom`
cut-off 99 Å, so the Q-atom pair kernels (two states, soft-core) are 45%
of all pair work, and they define the FEP energies. On 4 threads the
remaining 12.2 CPU-ms take about 4.6 ms of wall time, after which the
list and LRF build (2.1–2.5) is the next largest part.

What would make it faster (none done; these are estimates from the
numbers above, and each would need its own criteria):

1. Q–water pairs on the GPU: the CPU remainder would fall to about
   8.8 CPU-ms (about 3.3 ms of wall time) and the GPU kernel would grow to
   about 2.6 ms, so the force region would shrink by a good millisecond,
   roughly 15% of the step. Moving Q–solute pairs as well would make the
   GPU the limit (about 3.6 ms) unless its kernel is restructured. Either
   puts FEP energies into f32 pair arithmetic (errors of order 1e-4
   kcal/mol per energy by the analysis above), which changes what the
   energy file contains. That is a scientific decision for the user, so
   it was not taken here.
2. The LRF field build (2.1 ms/step) is the largest remaining single
   item; its multipole sums were left in f64 on the CPU.
3. System size: the GPU kernel uses 1.9 ms of a 4.8 ms force region, so
   it could take roughly twice the present number of ordinary pairs
   before it, rather than the CPU, bounds the step. A system with fewer Q
   atoms per ordinary atom gains more than this one.

## Corrections and deviations

The criteria (a)–(h) and the precision scheme were not changed. A
read-only review (codex, 2026-11-19, after the first evaluation) found no
memory-safety defect and no defect in the table build, but three
statements of the design and analysis above needed correcting:

1. **Kernel without FMA contraction.** `MTLMathModeSafe` forbids
   reassociation but lets the compiler fuse a multiply and an add. The
   first validated kernel (`606b776`) was contracting: adding
   `#pragma clang fp contract(off)` changes the result bits. Its two
   evaluations of every pair still rounded alike (summed GPU gradient
   3e-12), but only by the compiler's choice. The final kernel
   (`db238da`) disables contraction, so every f32 operation rounds once
   and the antisymmetry holds by construction. This was decided before
   any ΔG value was read; every criterion was evaluated again on the
   final kernel, and the earlier kernel's results are listed beside it.
2. **Absolute term in the pair vector.** The split `hi + lo` represents a
   coordinate to `2⁻⁴⁸·|x|` (2e-13 Å within 64 Å of the origin), so the
   error of `dx_c` is `2u·|dx_c|` plus that absolute term, and a pair
   with a very small component has no relative bound in that component.
   The term adds about `15·Σ|dv|·2e-13`, of order 1e-10 kcal/mol/Å, to a
   gradient component here. That is inside the 1e-9 floor of (a) 1, which
   was written for another reason. It grows with the distance from the
   origin: a sphere of several hundred Å would need a larger floor or a
   finer split.
3. **Low word of the compensated sums.** It is a plain f32 sum of the
   exact rounding errors, so its own error is about `N·2⁻⁴⁸` relative to
   the largest partial sum (2⁻³⁸ for a thousand terms), not 2⁻⁴⁰. Still
   six orders of magnitude below `100·u`.

Also after the review: a neighbour table can only be produced by
`NeighbourTable::build`, which checks every index, and `set_lists`
accepts it only for its own system (the GPU kernel reads it unchecked).

Additions beyond the policy: a third static system (`na_water_3atom`,
same bounds), the portable `neighbours.rs` module with unit tests, the
smoke run of the whole suite under `RUSTFEP_METAL=1`, and analysis S1.

Corrections after the two reviews (2026-11-20):

4. **Low-word error bound (review finding 6).** Correction 3's `N·2⁻⁴⁸` is an
   estimate, not a bound: the reviewers built a row of 1,000 terms whose
   reconstructed error is 125 times larger (4.4e-10 against 3.6e-12; GPU and
   scalar arithmetic agree). A worst-case bound: each two-sum residual
   satisfies `|e_k| ≤ u·|s_k|` (s_k the running high word), and the low word
   is an f32 sum of n residuals, so its error is at most
   `γ_n·Σ|e_k| ≤ γ_n·u·Σ_k|s_k| ≤ n·γ_n·u·Σ|t|`, where `Σ|t|` is the row's
   sum of absolute terms and `γ_n = nu/(1−nu)`. Relative to the policy's
   per-component bound `100·u·S_k` (with `S_k ≥ Σ|t|` for that component)
   this is `n²u/100` at most: 0.7% for the longest row of the fixtures
   (3,402 water–water terms) and 100% at about 41,000 terms per atom row.
   The kernel does not bound row length, so systems with rows beyond some
   10,000 terms (very long cut-offs) would need a renormalised or blocked
   reduction before the policy's bound can be claimed for them. The
   measured fixture errors are unchanged and within their bounds.
5. **"Independence" (a) 2 is an error screen.** The norm bound limits the
   magnitude of the error vector; a small common bias of many pairs also
   passes it. It is not a test for bias. Bias was examined by the signed
   statistics of (d), (e), S1–S3 and, in the verification review, by the
   signed work of the force differences along block 9.
6. **The LJ offset is not constant.** The f32 rounding of a per-type-pair
   coefficient is shared by every pair of those types, so it gives a small
   systematic, distance-dependent perturbation of energy and force
   (relative 6e-8 at most). "Constant, so it does not act on the forces"
   above is wrong; its force effect is inside the static bounds.
7. **What "CPU modes untouched" means.** Without the feature no Objective-C
   or Metal code or dependency is compiled. The portable `neighbours`
   module, the `gpu_table` field of the CPU parallel state and the reading
   of `RUSTFEP_METAL` are compiled in every build; the CPU kernels and their
   order of summation are unchanged ((g) checks the bits).
8. **Review fixes** (`e17f1b3`, `1dec7b8`; findings of
   `docs/results/review_metal_branch.md` and `review_metal_verification.md`):
   - Table invariants (1): `NeighbourTable::validate` checks endpoint roles,
     LJ codes 1–3 and water owners before the table changes; a failed build
     leaves the previous table. `MetalPairs` checks every type index against
     its table width.
   - Enabling between rebuilds, stale parameters (2): `set_metal` uploads the
     current lists first; charges, types, LJ tables and the 1-4 scale are
     recomputed from `sp`/`sv` before every force call and written to the GPU
     when they change.
   - Close contacts (4): `finish` reports a nonfinite gradient or energy
     (the gradient alone on steps without energy sums); the
     step then evaluates the three terms with Q's serial f64 kernels on the
     same lists and positions, and the profile counts such calls. The f32
     range limitation below no longer yields wrong forces; it costs speed.
   - Tests (5): the trajectory oracle is a separate system (production is not
     touched between steps); with scheduled rebuilds disabled the test now
     fails at step 25 (control run, not kept), where it passed before. New:
     type-2 pairs (63,667 listed, distinct coefficients, energy change 4,684
     kcal/mol against a bound of 0.07), enabling between rebuilds, a changed
     1-4 scale, a 0.0005 Å contact, a short gradient buffer.
   - macOS before 15 (7): a clear initialisation error.
   - Threading (8): `MetalPairs` is `Send` (justified in the code; the
     command buffer is used only through `&mut self`), so `System` is `Send`
     in every build (`tests/send.rs`). `System` was not `Sync` before.
   - ΔG provenance (9): `done.json` records the executable's digest and
     source revision, protocol and input hashes and output hashes; resume and
     the Metal reports check them, the report names the replicas' producer,
     and a failed criterion exits 1.
   - `finish` checks the gradient length (10).
   - From the verification: qdyn reports a GPU set-up error as an error
     (`System::try_new`) instead of panicking; `relaxed_gate` and S1–S3 count
     a nonfinite observable as outside; the log's exact-repeat hint names
     `RUSTFEP_METAL=0` when Metal is active.

## Limitations (untested or known)

- (h) was repeated on AC power (above); the P1/P2 controls were measured on
  battery only.
- Determinism is established for this machine, GPU and OS build only;
  the shader is compiled by the system at start-up.
- Sphere runs only; a periodic box runs the CPU kernels (as the fast
  mode) and the log says so. No fixture with a solvent other than
  three-site water exists.
- `E_pp`, `E_pw`, `E_ww` in the log are accurate to about 1e-4 kcal/mol
  (f32 terms), not to Q's last digits; the FEP energies are f64 as before.
- f32 range: a contact closer than about 0.002 Å overflows on the GPU; the
  step then uses the f64 CPU kernels for these terms (counted in the
  `RUSTFEP_PROFILE` report).
- Row length: the precision bound of (a) is shown for rows up to some
  10,000 terms per atom (correction 4).
- One Metal run at a time was measured. Several replicas sharing the one
  GPU of a laptop were not; the CPU fast mode is the choice for the HPC
  (Linux builds contain no Metal code).
- Outside this task, seen in passing and not investigated: peak memory
  is 221 MB for a 100-step Metal run but 0.84–0.94 GB for runs of 1,100
  and 2,100 steps in every mode (exact, fast and Metal), without further
  growth.

## Handoff (2026-11-20, at the merge)

*Later speed work on this path (2026-11-26): [perf-metal.md](perf-metal.md).
Since then eight GPU threads share an atom's rows and a second kernel
combines their compensated sums, so the bits differ from the results
above; the gates were evaluated again there. Correction 4's row limit
applies per thread, i.e. to rows eight times longer.*

Merged into `main` with the review fixes, the merge of PR #1, the
re-evaluation and the user's acceptance of the (e) and extended-(f)
shortfalls (above). Every result holds for the merged code (byte-identical
outputs). Open, not started:

- Q-atom pairs on the GPU (the next speed limit: the CPU remainder bounds
  the step); this puts FEP energies into f32 pair arithmetic and is the
  user's scientific decision.
- A blocked or renormalised low-word reduction if systems with very long
  rows are targeted (correction 4).
- Several replicas sharing one GPU; determinism across GPUs or OS versions.
