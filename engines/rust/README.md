# rustFEP

A Rust implementation of Q's free energy perturbation (FEP) molecular
dynamics. It is validated against the reference Q (the Fortran in Q `main`, `ebb00769`) and aims
for Q-level speed on macOS, including a Metal GPU path.

**Status:** Q `main`'s qdyn/qfep features are implemented and validated
against Q, plus selected features of newer Q branches (LINCS, SETTLE,
FIRE, nonlinear soft-core, non-equilibrium switching), a Python API and
an opt-in Metal path. The acceptance contract is [docs/goal.md](docs/goal.md); the current state and
next action are in [docs/startup-handoff.md](docs/startup-handoff.md).

## Working with agents

Development is agent-driven; see [AGENTS.md](AGENTS.md). Typing "continue"
resumes from the handoff's next action. Larger objectives can be set as
long-running goals that refer to `docs/goal.md`.

## Setup and verification

Rust is pinned in `rust-toolchain.toml` and managed by Homebrew's keg-only
`rustup` (`brew install rustup`), so put it on PATH first:

```sh
export PATH=/opt/homebrew/opt/rustup/bin:$PATH
```

The standard verification is one command (details and the decisions
behind it in [docs/test-infra.md](docs/test-infra.md)):

```sh
scripts/check.sh                  # fmt, clippy (workspace + rustfep-py), fixtures, debug pass (RUSTFEP_THREADS=1, 4), release pass, Python suite
scripts/check.sh fmt clippy       # or chosen steps: fmt clippy fixtures debug release python
```

Both test passes run `-- --include-ignored`: the debug pass (optimised test
profile with debug assertions and overflow checks, docs/test-profile.md)
and the release pass (the profile users run). Tests need the regenerated
fixtures below; without them they fail naming the missing fixture. CI
(`.github/workflows/ci.yml`, macOS arm64) runs only fmt, clippy and the
fixture-free tests (`scripts/check.sh fixture-free`). Single oracles:

```sh
cargo test --release --test dynamics_oracle -- --ignored   # solvated thrombin dynamics (~2 min)
cargo test --release --test shake_oracle                  # Q main control and strict SHAKE at the same trials
cargo test --release --test constraints_oracle strict_shake_matches_q_dev -- --ignored   # strict driver parity for both input dialects
cargo test --release --test energy_file_oracle            # 35 FEP windows, energy files vs Q
cargo test --release --test geometric_solvent_oracle -- --include-ignored  # geometric water, SPC and 3-atom
cargo test --release --test restraint_cases_oracle -- --include-ignored   # all restraint sections, Born correction
cargo test --release --test qatom_oracle -- --include-ignored             # q_atom cut-off, list variants, library LJ, polar pairs
cargo test --release --test evb_oracle                    # EVB couplings and off-diagonals
cargo test --release --test pbc_oracle -- --include-ignored              # periodic box (NVT, no LRF)
cargo test --release --test trajectory_oracle -- --include-ignored  # DCD trajectories vs Q
cargo test --release --test qfep_oracle                   # qfep reports vs Q (byte for byte)
cargo test --release --test qfep_dev_oracle               # qfep energies.csv vs Q dev
cargo test --release --test energy_table                 # appendable energy table (specifications/energy-table.md)
cargo test --release --test qdyn_oracle -- --include-ignored  # qdyn driver + qdyn→qfep pipeline (~3 min)
cargo test --release --test qgpu_log_oracle -- --include-ignored  # QGPU-format log vs QGPU
cargo run --release -p rustfep-cli -- qdyn run.inp           # qdyn drop-in (Q's files, QGPU-format log)
cargo run --release -p rustfep-cli -- qfep < run.qfep.inp   # qfep drop-in (Q dev: also writes energies.csv)
# add --no-energies-csv for Q main's qfep output exactly
cargo run --release -p rustfep-cli -- qdyn md.inp --energy-table all.csv [--run LABEL] [--continue-run|--replace-run]  # stream every energy frame to one CSV (label: energy file stem)
# nonlinear soft-core runs ([foreign_lambdas]) write no .en/.fhe: energies and foreign works go to the
# energy table (default energy_table.csv); BAR on the foreign works (QligFEP's analyze_fhe, specifications/foreign-work-table.md):
cargo run --release -p rustfep-cli -- bar energy_table.csv -T 298 [--skip 100] [--stride 1] [-o foreign_bar]
```

### Modes: exact, fast, Metal

| Mode | Selected by | What it is for |
| --- | --- | --- |
| exact | `RUSTFEP_FAST=0` (the library and test default) | Uses serial Q's summation order on any thread count. The validation reference includes deliberate repairs to Q (see below). |
| fast | the default of `rustfep qdyn` | The CPU production mode: block-ordered sums and vectorised kernels, the same result on any thread count, differing from exact mode in rounding only. |
| Metal | `RUSTFEP_METAL=1` on a build with `--features metal` (macOS) | Fast mode with the MD step on the GPU in mixed precision (f32 pair terms, fixed-point and double-single sums); energies that enter the free energy are evaluated in f64 on the CPU at the output steps. Not for periodic boxes or minimisation, which run on the CPU. |

A change to a kernel is validated in that order: exact mode against Q's
fixtures byte for byte, fast mode against exact mode at the same positions,
Metal against the f64 CPU kernels on the same positions and lists within a
bound written beforehand ([docs/metal.md](docs/metal.md),
[docs/metal-12x.md](docs/metal-12x.md)).

Threads and modes (environment variables of `rustfep qdyn`):

```sh
RUSTFEP_THREADS=4 rustfep qdyn run.inp                  # fast mode (the command's default): same result on any thread count; rounding differs from serial Q, as Q MPI's does
RUSTFEP_THREADS=4 RUSTFEP_FAST=0 rustfep qdyn run.inp   # exact mode: serial Q summation order (the library and test default)
cargo test --release --test fast_mode                   # fast mode vs default mode (static terms, short trajectories)
python3 scripts/bench/fast_mode_check.py                # historical: thread checks plus Q main identity (expected to fail after #51)
python3 scripts/bench/thrombin_bench.py                 # speed benchmark (rustfep_tN default, rustfep_fN fast mode; run on mains power)
python3 scripts/reference/thrombin_dg.py fast && python3 scripts/reference/thrombin_dg.py fast-report  # fast-mode ΔG replicas vs Q (~25 min)
```

For `[sequence_restraints]` to the geometric or mass centre (last field
`1` or `2`), rustFEP applies one spring to the centre. All modes distribute
its force by atom count or mass fraction, unlike Q `ebb00769`. The energy
at fixed coordinates is unchanged, but trajectories can change. Don't
pool affected windows from before and after the
[centre force correction](docs/sequence-centre.md). Mode `0` is unchanged.

For CHARMM Q angles with Urey–Bradley parameters, rustFEP applies
the end-to-end spring force that Q omits. The energy at the same
positions is unchanged. For Q improper coupling flag `1`, rustFEP
differentiates the complement of the Morse factor. A coupled bond
with type code `0` is dissociated, so its contribution no longer
depends on the preceding state. See
[Q bonded derivatives](docs/q-bonded-gradients.md).

For Q torsions and impropers near 0° or 180°, rustFEP computes the
signed angle and its gradient without dividing by the sine of the
angle. Q impropers wrap by a full turn in working precision. Input
parameter conversions are unchanged. See [planar Q dihedrals](docs/q-planar-derivatives.md).
Before testing, regenerate the affected benzene fixtures in order:
`qdyn_reference.py`, `bonded_cases.py`, then `evb_md_cases.py` (see
the reference commands below).

Legacy `shake_*` keys still select SHAKE, as does implicit solvent
SHAKE under Q main rules. On CPU and Metal, rustFEP now rechecks
all coupled bonds, including those that share atoms across molecule
boundaries. This changes trajectories relative to Q main, even in
exact mode. No input switch restores the old convergence defect.
For production, use `constraint_algorithm LINCS SETTLE`. See
[SHAKE convergence and validation](docs/shake-convergence.md).

After a steepest-descent minimisation rustFEP clears the water-polarisation
averages, which Q `ebb00769` does not (a Q defect; deliberate deviation).
`[MD] minimize_reset_polarisation off` restores Q's behaviour for
comparisons with unpatched Q only: see [docs/watpol-minimize.md](docs/watpol-minimize.md).

`RUSTFEP_PROFILE=1` prints phase times; `RUSTFEP_SPIN=1` keeps idle
workers polling (experimental). See [docs/4-thread-gap.md](docs/4-thread-gap.md).

Metal GPU path (opt-in, macOS, mixed precision; design and policy in
[docs/metal.md](docs/metal.md), the GPU-resident step, its gates, results
and limitations in [docs/metal-12x.md](docs/metal-12x.md)). It needs the
cargo feature `metal`; the default build contains none of it. On a sphere
run the whole step stays on the GPU for Gapsys, Beutler and linear
soft-core, with SHAKE or LINCS + SETTLE, Q-atom bonded terms, restraints
and NEQ switching (Gapsys and linear). The log line
`Metal GPU-resident steps: N of M; rollbacks: R` counts the steps of batches handed to that path; a rolled-back batch is replayed on the CPU and still counted, so every step ran on the GPU only when N = M and R = 0.
Known limits: no periodic boxes ([docs/metal-c4-pbc-assessment.md](docs/metal-c4-pbc-assessment.md)),
a restarted Metal run is not bit-identical to an uninterrupted one, and
CI does not build the feature:

```sh
cargo build --release --features metal -p rustfep-cli
RUSTFEP_METAL=1 RUSTFEP_THREADS=4 rustfep qdyn run.inp   # pair forces of sphere runs on the GPU (the log says "Metal mode")
cargo test --release --features metal -p rustfep --test metal_gate   # static and trajectory bounds, repeatability
RUSTFEP_THREADS=4 cargo test --release --features metal -p rustfep --test metal_gate -- --ignored --nocapture   # drift vs CPU spread, relaxed-gate replicas (~25 min)
RUSTFEP_METAL=1 RUSTFEP_THREADS=4 cargo test --release --features metal -p rustfep --test relaxed_gate -- --ignored --nocapture
python3 scripts/bench/metal_check.py                     # run-to-run and thread-count identity (feature build)
python3 scripts/bench/metal_bench.py --label x --rounds 7 --short 500 --long 5500 --pause 20 --configs gapsys:m10,gapsys:f10   # ms/step, interleaved (takes the machine lock itself)
python3 scripts/bench/metal_restart.py intervals --system gapsys --steps 1000 --binary target/release/rustfep   # trajectory independent of the output interval; `restart` for continuity
python3 scripts/bench/metal_p6_drift.py run --engine metal && python3 scripts/bench/metal_p6_drift.py report   # NVE drift against fast mode ([--system beutler])
python3 scripts/bench/metal_p6_dg.py run --engine metal && python3 scripts/bench/metal_p6_dg.py report         # 12-seed BAR against fast mode ([--system beutler])
scripts/bench/t16_setup.sh && RUSTFEP_METAL=1 RUSTFEP_THREADS=4 build/t15/venv/bin/python scripts/bench/t16_metal_campaign.py run && python3 scripts/bench/t16_eval.py   # thrombin network on Metal against Q (docs/fe-new-features.md, T16; ~12 h)
python3 scripts/bench/thrombin_bench.py --save base && python3 scripts/bench/metal_identity.py base   # a later build against a saved one, byte for byte (docs/perf-metal.md, C1)
python3 scripts/bench/thrombin_bench.py --rounds 7 --configs rustfep_f4,rustfep_m4 --label metal   # feature build
python3 scripts/reference/thrombin_dg.py metal && python3 scripts/reference/thrombin_dg.py metal-report   # ΔG replicas
python3 scripts/reference/thrombin_dg.py metal --seeds 3001-3040 && python3 scripts/reference/thrombin_dg.py metal-hpc-report   # 40 replicas vs the habrok CPU replicas (~2.5 h); exits 1 if not met
RUSTFEP_THREADS=4 cargo test --release --features metal -p rustfep --test metal_gate metal_relaxed_matched_starts -- --ignored --nocapture   # S3: Q's 16 starts, Metal vs fast (~15 min)
```

Q reference fixtures (needs GNU Fortran, Python 3 with NumPy, and the Q
checkout; provenance in [reference/PROVENANCE.md](reference/PROVENANCE.md)):

```sh
Q="${Q_REPO:-<path-to-Q>}"
python3 scripts/reference/qdyn_reference.py $Q            # vacuum, FEP, windows (~20 s)
python3 scripts/reference/qdyn_reference.py $Q thrombin   # solvated thrombin (~4 min)
python3 scripts/reference/qdyn_reference.py $Q relaxed    # relaxed runs (~16 min; run twice on a fresh tree)
python3 scripts/reference/reader_corpus.py $Q             # reader oracle (~1 min, ~160 MB)
python3 scripts/reference/input_corpus.py $Q              # qdyn input oracle (~2 min)
python3 scripts/reference/restart_corpus.py                # restart files (after the runs above)
python3 scripts/reference/bonded_cases.py $Q              # GROMOS/CHARMM bonded fixtures
python3 scripts/reference/qpair_cases.py $Q               # Q pair extras fixtures
python3 scripts/reference/trajectory_cases.py $Q          # trajectory fixtures (~30 s)
python3 scripts/reference/format_cases.py                # gfortran F/I edit oracle
python3 scripts/reference/qfep_cases.py $Q                # extra qfep cases (EVB, alpha)
python3 scripts/reference/qfep_csv_cases.py $Q            # Q dev qfep energies.csv (after the two above)
python3 scripts/reference/qdyn_cases.py $Q                # qdyn driver cases (~3 min)
python3 scripts/reference/qgpu_cases.py $Q                # QGPU CPU build + reference logs (~1 min)
python3 scripts/reference/solvent_cases.py $Q             # geometric water fixtures (~30 s)
python3 scripts/reference/restraint_cases.py $Q           # T6.2: local centre gradient repair and Born control
python3 scripts/reference/qatom_cases.py $Q               # Q-atom option fixtures (~20 s)
python3 scripts/reference/evb_md_cases.py $Q              # EVB fixtures (~5 s)
python3 scripts/reference/pbc_cases.py $Q                 # periodic-box fixtures via Q's qprep, NPT/control_box (~1 min)
python3 scripts/reference/sphere_cases.py $Q              # sphere fixtures for T8 (~25 s)
python3 scripts/reference/constraint_cases.py $Q          # Q dev solvers (after qdyn_cases and sphere_cases)
python3 scripts/reference/verify_fixtures.py
```

## Python API

The `rustfep` Python package (`crates/rustfep-py`, PyO3 + maturin, abi3)
drives qdyn in-process: the system is read once, runs continue in memory,
lambdas change between runs, energies come back as numpy arrays, and qfep
runs on energies in memory. Each `run()` equals `rustfep qdyn` on
`engine.input_text` from the engine's state. Details, the API and the
validation are in [docs/python-api.md](docs/python-api.md).

```sh
uv venv .venv && uv pip install -p .venv/bin/python maturin==1.16.0 numpy pytest
(cd crates/rustfep-py && VIRTUAL_ENV=../../.venv ../../.venv/bin/maturin develop --release)
.venv/bin/python crates/rustfep-py/examples/fep_windows.py      # notebook-style example
python3 scripts/bench/locked.py scripts/python/test.sh           # Python suite (-m slow: thrombin)
scripts/python/cli_identity.sh                                    # CLI byte-identical to 82738c6
```

```python
import rustfep
engine = rustfep.Engine("md_0500_0500.inp")
r = engine.run()                           # r.q_energy: (n_frames, n_states)
engine.update_config(lambdas=(0.6, 0.4), energy_file="")
r2 = engine.run()                          # continues from r's end state
r2.append_csv("energy_table.csv", run="md_0600_0400")   # = rustfep qdyn --energy-table
print(rustfep.qfep("qfep.inp", {"md_0500_0500.en": r, "md_0600_0400.en": r2}))
```

## License

LGPL-2.1-or-later (see [LICENSE](LICENSE)).

## Related

- Q: `$Q_REPO` (upstream `qusers/Q`, reference: `main` `ebb00769`; see `scripts/reference/q_revision.py`).
- Q's numerical conventions and the validation method:
  [specifications/q-conventions.md](../../specifications/q-conventions.md).
