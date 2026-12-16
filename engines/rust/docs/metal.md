# Metal GPU path

The Metal path runs the molecular-dynamics step of a sphere simulation on an
Apple GPU in mixed precision. It is opt-in, macOS-only, and is a variant of
the CPU fast mode: the same inputs, the same output files, and every energy
that enters a free energy is evaluated in f64 on the CPU at the output steps.
Its precision model and accuracy gates are described in
[metal-precision.md](metal-precision.md); this page covers what the path is,
how to use it, and the original acceptance criteria that code still cites.

Use it to run sphere FEP and NEQ simulations faster on a Mac. Use the CPU
(exact or fast mode) for periodic boxes, for features the GPU path refuses
(below), when results must be bit-identical to Q, and on Linux, where the
Metal code is not compiled.

## How to use it

| Control | Where | Effect |
| --- | --- | --- |
| Cargo feature `metal` | `rustfep`, `rustfep-cli`, `rustfep-py` | Compiles the Metal code and its `objc2`/`objc2-metal` dependencies, on macOS only. The default build and Linux builds contain none of it. |
| `RUSTFEP_METAL` | environment | Any value other than empty or `0` requests the Metal path (`rustfep::par::metal`). It implies the fast mode. |
| `RUSTFEP_THREADS` | environment | CPU threads for the work that stays on the CPU. |
| `RUSTFEP_PROFILE` | environment | Prints phase times, including the GPU name and the Metal path's per-call timings (`System::metal_report`). |
| `rustfep.METAL_AVAILABLE` | Python (`rustfep::METAL_AVAILABLE` in Rust) | `True` if the build contains the Metal path. |

```sh
cargo build --release --features metal -p rustfep-cli
RUSTFEP_METAL=1 RUSTFEP_THREADS=4 rustfep qdyn run.inp
```

The Python bindings have no Metal-specific API: build the extension with the
`metal` feature and set `RUSTFEP_METAL=1` in the environment before creating
an engine.

The request never falls back silently:

- A build without the feature refuses `RUSTFEP_METAL=1`: `rustfep qdyn`
  exits with an error, and `System::try_new` returns one.
- `System::try_new` also fails if no GPU can be set up (no device, or a macOS
  release older than the path supports).
- The log states the mode: a `Metal mode:` line when the path is active, and
  `Metal mode not used: RUSTFEP_METAL is set, but a periodic box runs the CPU
  kernels` for a periodic system.
- At the end of a run the log reports
  `Metal GPU-resident steps: N of M; rollbacks: R`. Every step ran on the GPU
  only when N equals M and R is 0 (see "Fallbacks" below).

In the library, `System::set_metal(true)` switches a sphere system to the
GPU and `set_metal(false)` back to the CPU fast mode. Further switches exist
for validation and benchmarking; each is on by default:
`set_metal_bonded`, `set_metal_q`, `set_metal_full_forces`,
`set_metal_gpu_resident`, `set_metal_gpu_lists`,
`set_metal_gpu_fast_kernels`, and `set_metal_max_batch` (0 means no cap).

## What runs where

The path grew in stages from the original design (criteria T10, below), in
which only the solute–solute, solute–water and water–water pair kernels ran
on the GPU. Today, when a system is covered (`System::can_gpu_batch`), the
step runs in GPU-resident batches of up to 500 steps
(`metal::MAX_BATCH_STEPS`): ordinary pair forces, Q-atom pair forces
(Gapsys, Beutler and linear soft-core), solute and Q-atom bonded terms,
restraints and the water boundary, the long-range field (LRF) expansion,
leap-frog integration, SHAKE or LINCS with SETTLE, and the thermostat. Pair
lists, neighbour tables and LRF fields are rebuilt on the GPU inside a batch
(`System::can_gpu_rebuild`). NEQ switching is covered for two-state Gapsys
and linear systems.

On observed steps (log blocks, energy samples, foreign-energy rows, NEQ
work) the CPU evaluates the Q-atom energies and foreign works in f64 at the
GPU's positions, so the GPU changes free energies only through the
trajectory. On the step-by-step path,
`metal_observed_energies_match_fast_in_bits` requires every CPU-computed
energy and foreign work to equal the CPU fast mode's at the same positions
bit for bit; the GPU-resident tests (`metal_inc7_500_step_tier_a_oracle_and_nve`
and its successors) check the f64 Q energies and foreign works at their
checkpoints. There, the other energy terms (ordinary pair, bonded, LRF,
restraint and polarisation energies, and the total potential) must stay
within `1e-5·(1 + |E|)` kcal/mol of the CPU fast mode's value
(`assert_non_q_energies_close` in `tests/metal_gate.rs`).

Systems that `can_gpu_batch` does not cover run step by step: the ordinary
pair kernels run on the GPU, and everything else uses the CPU fast mode.

### Refusals and coverage limits

`System::set_metal` refuses, with an error:

- periodic boxes;
- hydrogen mass repartitioning (HMR);
- REST2 scaling.

Linear FEP foreign work is supported: it is the algebraic recombination of
the f64 state energies of each observed step, and
`linear_foreign_work_on_metal_matches_cpu` (`tests/rest_scale.rs`) checks it
against the CPU.

`can_gpu_batch` leaves a system on the step-by-step path when, among other
conditions, the force field type is not GROMOS, AMBER or CHARMM; a soft-core
system has more than two states or general soft-core; Q–Q pairs use LJ
code 2 under soft-core; NEQ is combined with Beutler soft-core; or
water-polarisation restraints have no shells or more than 16. The tests
`metal_c1_coverage_and_refusals` and `metal_c2_coverage_and_refusals` check
that each refused case runs its CPU path cleanly.

### Fallbacks

A batch that hits a nonfinite force (for example a contact closer than f32
can represent), an overheated atom or a constraint failure is rolled back
and replayed on the CPU; such steps are counted in the `rollbacks` figure.
Outside batches, a nonfinite GPU result makes the step use the f64 CPU
kernels on the same lists and positions. Tests: `metal_close_contact_falls_back_to_f64`,
`metal_unobserved_close_contact_falls_back_to_f64`,
`metal_inc7_mid_batch_rollback`, `metal_c1_mid_batch_rollback`,
`metal_r3b_error_first_raised_mid_batch`.

## Design decisions

- **Gather, no atomics.** For the per-step pair kernels, each pair is stored
  under both of its atoms, and a fixed set of GPU threads sums the
  interactions of one atom in a fixed order. Each pair is therefore evaluated
  twice, and the two evaluations are exact negatives of each other, so
  Newton's third law holds to the accuracy of the sums and no sum depends on
  scheduling.
- **Fixed-order results.** A run is reproducible on one machine. The batch
  size, the output intervals and the number of CPU threads do not change the
  result bits (`metal_inc7_batch_size_invariance`,
  `metal_inc8_multi_epoch_batch_invariance`, `metal_c1_batch_size_invariance`,
  `metal_output_interval_invariance`). Restart continuity is checked by
  `metal_restart_lincs_reprojection_and_ds_floor`.
- **Shader compilation at start-up** (`newLibraryWithSource`), with
  `MTLMathMode::Safe`. No claim is made about identical bits across GPUs or
  macOS versions, because the system compiles the shaders.
- **Bindings.** The path uses `objc2-metal` rather than the deprecated
  `metal` crate. `unsafe` is confined to `metal.rs`, with a justification at
  each use.
- **`Send`.** The GPU state is `Send`, so `System` is `Send` in every build
  (`tests/send.rs`).

## Known limitations

- Sphere runs only.
- The non-Q energy terms in the log are accurate to the bound above, not to
  Q's last digit. Q-atom energies and foreign works are f64.
- Determinism is established per machine, GPU and OS build only.
- CI checks that the feature builds but runs no Metal tests; run
  `cargo test --release --features metal -p rustfep --test metal_gate` on a
  Mac before changing Metal or shared kernel code.

## Criteria referenced from the code

The original acceptance policy (labelled T10 in the code) compared the
per-step pair kernels with the CPU fast mode on relaxed thrombin and on the
geometric-rule water fixture. `u = 2⁻²⁴` is the f32 unit round-off and
`S_k` the sum over all GPU pair terms of `|V_el| + 12|V_a| + 6|V_b|`
times `r⁻²·|dx_k|` for gradient component `k`, computed in f64.

- **T10 (a), static bounds** (`metal_static_terms_within_the_policy`,
  `metal_three_atom_solvent_within_the_policy`,
  `metal_type2_pairs_within_the_policy`): (1) each gradient component within
  `100·u·S_k + 1e-9` kcal/mol/Å; (2) the error vector's norm within the
  corresponding root-sum-square bound (an error-magnitude screen, not a bias
  test); (3) each pair energy within `16·u·Σ|V_el|` (electrostatic) or
  `80·u·Σ(|V_a| + |V_b|)` (van der Waals); (4) every component of the summed
  GPU gradient below 1e-6 kcal/mol/Å; (5) every CPU-computed energy
  bit-identical to the fast mode's.
- **T10 (b), along a trajectory** (`metal_terms_along_a_trajectory_within_the_policy`):
  (a) 1–4 at steps 0, 1, 24, 25, 26, 50 and 59 of a 60-step run, on the
  positions and lists of that step.
- **T10 (c), determinism.** (c1) Two force calls on the same state give the
  same bits (in the static tests). (c2) `scripts/bench/metal_check.py`:
  `final.re`, the energy file and the log are byte-identical between two
  Metal runs on 4 threads and a run on 1 thread.
- **T10 (d), energy drift** (`metal_drift`, ignored by default): the slope
  of `E_pot + E_kin` without a thermostat for each Metal run lies within
  `[lo − w, hi + w]`, where `[lo, hi]` is the range over 8 perturbed CPU
  fast-mode runs and `w = hi − lo`.
- **T10 (e), relaxed-run statistics:** `tests/relaxed_gate.rs` run with
  `RUSTFEP_METAL=1` (ignored by default). It compares block and run means of
  potential, FEP gap, temperatures, LRF and polarisation energies and shell
  populations with the range of Q's 17 reference runs.
- **T10 (f), free energy:** `scripts/reference/thrombin_dg.py metal` and
  `metal-report`: 12 Metal replicas against the recorded Q and CPU replicas.
  Mean difference within 3 combined standard errors and SD ratio within
  [1/3, 3], for BAR and Zwanzig.
- **T10 (g), CPU modes untouched:** the default build's tests and
  `scripts/bench/fast_mode_check.py` give the same results with and without
  the Metal code compiled in.
- **T10 (h), speed:** `scripts/bench/thrombin_bench.py` configuration
  `rustfep_mN` (Metal with N CPU threads) against `rustfep_fN`.
- **S1** (`metal_relaxed_replicas`, ignored): the rule of (e) applied to 8
  perturbed starts of each mode. For each of the 10 observables, the run
  means of Metal and fast mode differ by at most 3 combined standard errors,
  and Metal has at most 2 more runs with an interval outside the reference
  range than the fast mode.
- **S2** (same test): the solute temperature block by block over the S1
  runs. A difference above 3 combined standard errors in block 9, or in more
  than one of the decorrelated blocks 3–19, counts as a block-level shift.
- **S3** (`metal_relaxed_matched_starts`, ignored): the 16 perturbed starts
  of Q's reference runs, paired by start. Rules (i)–(iii) are stated in the
  test's documentation comment.
- **P1** (cited in `md/forces.rs`): building the neighbour table inside the
  pair-list task, beside the LRF build, was measured and was not faster, so
  the table is built after the lists.

## Measured results

Historical measurements of the original per-step design on the development
hardware (an Apple M4 laptop), before the GPU-resident path existed:

- Static bounds: largest ratio of any error to its bound 0.07; relative RMS
  gradient error 2e-7 to 6e-7.
- Speed on relaxed thrombin, 4 CPU threads, mains power: 4.83 ms/step with
  Metal against 6.26 ms/step in the CPU fast mode (medians of 7 rounds).
- Free energy, 12 replicas: BAR −0.34 ± 0.84 kcal/mol (Metal) against
  −0.34 ± 1.29 kcal/mol (10 Q replicas).
- Criterion (e) was not met as written: 1 of 210 intervals (block 9, solute
  temperature) lay 0.047 K outside the allowed range. Analyses S1–S3 found no
  shift against the CPU fast mode, and the shortfall was accepted.

Later measurements of the GPU-resident path and its precision work are in
[metal-precision.md](metal-precision.md).
