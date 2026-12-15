# Metal path: precision model and accuracy gates

Apple GPUs have no f64 arithmetic. This page describes how the
[Metal GPU path](metal.md) represents numbers so that its forces stay close
to the f64 CPU code, which accuracy gates the tests enforce, and which
deviations from the CPU result are known and accepted. For how to enable
the path, what it covers and how it falls back to the CPU, see
[metal.md](metal.md).

The policy (from `engines/rust/AGENTS.md`): the CPU computes in f64; the
Metal path may use reduced or mixed precision only under accuracy gates
written before the evaluation. The Q-atom energies and foreign works that
enter free energies are evaluated in f64 on the CPU at the output steps.

## Precision model

| Quantity | Representation on the GPU |
| --- | --- |
| Positions | Relative to a local origin (the sphere centre) in f64, then split into two f32 words, `hi = f32(x)` and `lo = f32(x − hi)` (about 48 bits). |
| Pair vectors | `(hi_j − hi_i) + (lo_j − lo_i)`: full f32 relative precision at any distance from the origin. |
| Charges and LJ parameters | Q's f32 charges; Q's f64 per-type-pair LJ coefficients rounded to f32. |
| Pair arithmetic | f32. |
| Ordinary pair force sums | Fixed point: 32-bit tile sums at scale 2^20 (1 LSB is about 9.5e-7 kcal/mol/Å), combined in a 64-bit per-atom accumulator at scale 2^28. Integer sums do not depend on order. |
| Q-atom pair force sums | 64-bit fixed point at scale 2^35, with spill into the 2^28 accumulator. A force too large for the accumulator, or an exact overlap, sets a flag and the step falls back to the f64 CPU kernels. |
| Bonds and angles (solute, water, Q-atom; Urey-Bradley and Morse forms) | Double-single (`Ds`, a pair of f32 words, about 48 bits). |
| Integration, LINCS, SETTLE, SHAKE, thermostat | Double-single. |
| LRF field build and list cut-off decision | Compensated (double-single) sums; a pair inside a guard band around the cut-off is classified with the full `hi + lo` coordinates. |
| Per-step pair kernels (step-by-step path) | Compensated f32 two-sum per atom, converted to f64 on the CPU. |

Compilation: every shader library is built with `MTLMathMode::Safe`. The
reference pair kernel, the integrator and constraint kernels, the bonded
kernels and the list builder also disable fused multiply-add
(`#pragma clang fp contract(off)`), so every f32 operation there rounds
once. The tile pair kernels, the Q-pair kernels and the fast kernels (on by
default, switchable with `System::set_metal_gpu_fast_kernels`) allow fused
multiply-add and use the hardware `rsqrt`; the same tests gate them.

### Error bound of the per-step pair kernels

With `u = 2⁻²⁴` (the f32 unit round-off), the original analysis bounds the
error of every pair term of gradient component `c` by `100·u·t`, where
`t = (|V_el| + 12|V_a| + 6|V_b|)·r⁻²·|dx_c|`, and the energies by
`16·u·|V_el|` (electrostatic) and `80·u·(|V_a| + |V_b|)` (van der Waals).
These bounds are the gate of criterion T10 (a) in [metal.md](metal.md).
Two caveats remain:

- The `hi + lo` split represents a coordinate to about `2⁻⁴⁸·|x|`, so the
  pair vector also carries an absolute error that grows with the distance
  from the origin. Within 64 Å it is far below the `1e-9` floor of the
  bound; a sphere of several hundred Å would need a larger floor.
- The low word of a compensated sum is a plain f32 sum. Its worst-case error
  relative to the bound grows as `n²·u/100` for `n` terms summed by one GPU
  thread, so the bound is not claimed for
  rows of tens of thousands of terms (very long cut-offs).

### Remaining error floor

After the precision work, the ordinary pair classes set the total error.
Their floor comes from f32 pair arithmetic and f32 parameters, not from the
2^20 tile scale. The decision recorded at the time was that a finer tile
scale would remove only a few percent of the variance while shrinking the
32-bit accumulator's range, so it was not done. Rounding the LJ coefficients
to f32 gives a small systematic, distance-dependent perturbation (at most
6e-8 relative), shared by all pairs of the same atom types.

## Accuracy gates enforced by tests

All tests are in `crates/rustfep/tests/metal_gate.rs` and need
`--features metal` on macOS:

```sh
cargo test --release --features metal -p rustfep --test metal_gate
```

| Gate | Test | Bound |
| --- | --- | --- |
| Dense force oracle | `metal_dense_oracle` | At every step of 26–58 and 100–132 on systems G, B and L: total force relative RMS error `‖F_gpu − F_cpu‖₂ / ‖F_cpu‖₂ ≤ 1e-5`, and no Cartesian component off by more than 5e-3 kcal/mol/Å. |
| Dense stretch on Q-bonded systems | `metal_c2_500step_oracle_and_dense_stretch` | The same bounds over steps 26–58, plus checkpoints of a 500-step resident run. |
| Long-range field energy | `metal_pl_lrf_30_checkpoint_energy_parity` | At 30 checkpoints of 500-step runs on G, B and L: `|E_gpu − E_cpu| ≤ 0.5·1e-5·(1 + |E_cpu|)`, and the GPU and CPU pair lists agree at every rebuild. |
| Q-pair overflow guard | `metal_pq_gapsys_q_overflow_guard` | Forces in the spill band match the f64 CPU (relative RMS below 5e-6, zero net force); forces above the accumulator range, or an exact overlap, fall back to the f64 CPU result. |
| Non-Q energies at checkpoints | resident 500-step tests (`metal_inc8_500_step_tier_a_oracle_and_nve`, `metal_inc9_fast_kernels_and_fused_step_parity`, `metal_c1_500step_oracle_beutler_linear_and_solute_shake`) | Each energy term within `1e-5·(1 + |E|)` of the CPU fast mode. |
| Energy conservation | `metal_c2_nve_500step_seeds` | `|dUtot(100..500)|` of each Metal run (seeds 0–2) within `[lo − w, hi + w]` of eight perturbed CPU fast-mode runs (`w = hi − lo`); every Metal run fully GPU-resident with no rollback. |
| Constraints | `metal_inc7_single_step_integrator_parity` and others | LINCS and SETTLE maximum relative error at most 1e-6. |
| Reproducibility | batch-size and output-interval tests listed in [metal.md](metal.md) | Byte-identical outputs. |

G, B and L are the relaxed thrombin sphere with Gapsys, Beutler and linear
soft-core (`scripts/bench/metal_systems.py`); the `_qb` variants add Q-atom
bonded terms.

## Criteria referenced from the code

- **P0, per-term diagnostic** (`metal_p0_term_force_diagnostic`, ignored;
  `System::metal_term_force_breakdown`): evaluates each term class (`pp`,
  `pw`, `ww`, Q pairs, bonds, angles, torsions, impropers, LRF,
  restraints and boundary) on the production GPU kernels against the f64
  CPU code at the 66 steps of `metal_dense_oracle`. Reports the relative RMS
  error and the worst component per class. It is a measurement, not a gate.
- **PQ:** the Gapsys Q-pair kernels use `hi + lo` pair vectors and the same
  accumulation scale as the Beutler and linear kernels. Before this change
  their relative RMS error was about a hundred times larger.
- **PL:** compensated accumulation in the GPU LRF field build (PL-a),
  double-single cut-off decisions in the list builder's guard band (PL-b), and
  compensated evaluation of the LRF energy on observed steps (PL-c). Enforced
  by `metal_pl_lrf_30_checkpoint_energy_parity`.
- **P1a and P1b:** ordinary and water bonds and angles (P1a), then Q-atom
  bonds, angles, Urey-Bradley and Morse terms (P1b), in double-single.
- **Keep rule for a precision stage:** the targeted class's relative RMS
  error falls to at most half its P0 value on each of G, B and L, the whole
  `metal_gate` suite passes with no test or bound edited, and no other class
  or total gets worse in relative RMS by more than 10 % (20 % for Q pairs and
  for restraints and boundary). Worst single components are reported but not
  gated: with no code change they move by 10–25 % between runs perturbed by
  1e-6 Å.
- **Tier A:** the whole `metal_gate` suite, `cargo fmt` and
  `clippy -D warnings` with and without `--features metal`, the CPU outputs
  unchanged, and the determinism check `scripts/bench/metal_check.py`.
- **Tier B:** statistical comparisons with the CPU fast mode of the same
  build: energy drift over seeds (rule of T10 (d)), 12-seed BAR free
  energies, NVT ensemble averages and NEQ BAR. Mean differences must lie
  within 3 combined standard errors. In this tree only the linear BAR
  comparison has a script:
  `scripts/reference/thrombin_dg.py metal-vs-fast-report` (12 seeds, mean
  within 3 combined standard errors and SD ratio within [1/3, 3] for BAR
  and Zwanzig).
- **`metal_c2_nve_500step`** (ignored diagnostic): the earlier single-trajectory
  NVE check (Metal within 20 % of one CPU run). It was replaced by
  `metal_c2_nve_500step_seeds` because the CPU alone varies by about ±10 %
  across seeds, so one trajectory against one CPU sample was not a usable
  gate.

## Measured results

Historical measurements on the original development hardware (an Apple M4
laptop) from the precision work (stages PQ, PL, P1a and P1b), relative to
the binary before it:

| System | Total force relative RMS error, before → after | Worst component after (kcal/mol/Å) | Time per step, before → after (ms, 10 CPU threads) |
| --- | --- | --- | --- |
| G (Gapsys) | 2.26e-6 → 9.8e-7 | 4.9e-4 | 0.249 → 0.327 |
| B (Beutler) | 1.89e-6 → 9.8e-7 | 5.7e-4 | 0.268 → 0.315 |
| L (linear) | 2.17e-6 → 1.0e-6 | 4.2e-4 | 0.280 → 0.326 |

- Gapsys Q-pair relative RMS error: 3.7e-5 → 2.7e-7.
- Bonds and angles: 1.2e-6 to 2.5e-6 → below 3e-10. LRF built on the GPU:
  about 1.4e-6 → 9e-8.
- Q-atom bonds and angles: 4e-6 to 1.1e-5 → below 2e-9.
- On the same build, the Tier B comparisons (drift on six systems, 12-seed
  BAR on five, NEQ BAR on two) all met their criteria, and every Metal run
  in them stayed fully GPU-resident with no rollback.
- A 14-edge thrombin relative-binding campaign on the Metal path agreed
  with earlier CPU results: no edge differed by more than 3 combined
  standard errors, and the mean ΔΔG shift was −0.01 ± 0.24 kcal/mol.
