# Rust engine (`q-engine-rust`)

A Rust implementation of Q's free energy perturbation (FEP) molecular
dynamics, with a CPU engine and an opt-in macOS Metal GPU path. It was
developed as a separate project under the name rustFEP; the crates, the
`rustfep` command and the `rustfep` Python module keep that name. It is
validated against the reference Q (the Fortran in Q `main`, `ebb00769`).

The engine is one backend of the `Q-engine` monorepo. Engine-independent
physics, file-format and protocol contracts live in
[`../../specifications/`](../../specifications/README.md); the Python
frontend reaches this engine through the `q-engine-rust` entry point
described in [engine-protocol.md](../../specifications/engine-protocol.md).
Agents working here should read [AGENTS.md](AGENTS.md).

**Status:** Q `main`'s qdyn/qfep features are implemented and validated
against Q, plus selected features of newer Q branches (LINCS, SETTLE,
FIRE, nonlinear soft-core, non-equilibrium switching), a Python API and
an opt-in Metal path.

## Layout

| Path | Contents |
| --- | --- |
| `crates/rustfep` | The engine library: readers, force field, integrators, constraints, free-energy output, Metal path. |
| `crates/rustfep-cli` | The `rustfep` command (`qdyn`, `qfep`, `bar`). |
| `crates/rustfep-py` | The `q-engine-rust` Python package (module `rustfep`, PyO3 + maturin, abi3). |
| `scripts/check.sh` | The standard verification. |
| `reference/` | Fixture hashes (`fixtures.sha256`) and their [provenance](reference/PROVENANCE.md). |
| `docs/` | Engine-specific design and validation notes. |

## Setup and verification

The Rust toolchain is pinned in `rust-toolchain.toml`; any `rustup`
installation picks it up. With Homebrew's keg-only `rustup`
(`brew install rustup`), put it on `PATH` first, for example:

```sh
export PATH=/opt/homebrew/opt/rustup/bin:$PATH
```

The standard verification is one command, run from `engines/rust`
(details and the decisions behind it in [docs/test-infra.md](docs/test-infra.md)):

```sh
scripts/check.sh                          # fmt, clippy (workspace + rustfep-py), fixtures, debug pass (RUSTFEP_THREADS=1, 4), release pass, Python suite
scripts/check.sh fmt clippy fixture-free  # without reference fixtures (what CI runs)
```

Both test passes run `-- --include-ignored`: the debug pass (optimised test
profile with debug assertions and overflow checks, [docs/test-profile.md](docs/test-profile.md))
and the release pass (the profile users run). Heavy steps take a
machine-wide lock through `scripts/bench/locked.py`. Most tests need the
reference fixtures below; without them they fail naming the missing
fixture. `scripts/check.sh fixture-free` runs the suite in a tree without
fixtures and checks that only the tests listed in
`scripts/ci/fixture_free_tests.txt` pass.

CI lives in the repository's `.github/workflows/`. For changes under
`engines/rust/`:

- `rust-metal.yml` (macOS arm64) runs `scripts/check.sh fmt`, `clippy` and
  `fixture-free`, checks the `metal` feature build and builds the Metal
  Python wheel.
- `python-conformance.yml` builds `crates/rustfep-py` and runs the shared
  conformance suite in `validation/` against it.
- `build-wheels.yml` (on `v*` tags or manual dispatch) builds the release
  wheels of `q-engine-rust`.

No CI job has the reference fixtures, so the oracle tests run locally only.

### Reference fixtures

The oracle tests compare against Q reference fixtures, which are not
committed. They are looked up in `$RUSTFEP_REFERENCE`, then
`$Q_FIXTURES_DIR`, then `reference/system/`. Check a fixture tree against
the committed hashes with:

```sh
python3 scripts/reference/verify_fixtures.py   # checks reference/system/
```

The fixtures are produced by the generators in `scripts/reference/` from a
Q checkout (`$Q_REPO`) patched with the `reference/q6/` patches. Those
patches were not imported into this repository, so fixtures are
regenerated outside it; [reference/PROVENANCE.md](reference/PROVENANCE.md)
records the Q revisions and patch hashes they come from.

Single oracles:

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
```

## Command-line usage

```sh
cargo run --release -p rustfep-cli -- qdyn run.inp           # qdyn drop-in (Q's files, QGPU-format log)
cargo run --release -p rustfep-cli -- qfep < run.qfep.inp   # qfep drop-in (Q dev: also writes energies.csv)
# add --no-energies-csv for Q main's qfep output exactly
cargo run --release -p rustfep-cli -- qdyn md.inp --energy-table all.csv [--run LABEL] [--continue-run|--replace-run]  # stream every energy frame to one CSV (label: energy file stem)
# nonlinear soft-core runs ([foreign_lambdas]) write no .en/.fhe: energies and foreign works go to the
# energy table (default energy_table.csv); BAR on the foreign works (QligFEP's analyze_fhe, specifications/foreign-work-table.md):
cargo run --release -p rustfep-cli -- bar energy_table.csv -T 298 [--skip 100] [--stride 1] [-o foreign_bar]
```

## Modes: exact, fast, Metal

| Mode | Selected by | What it is for |
| --- | --- | --- |
| exact | `RUSTFEP_FAST=0` (the library and test default) | Uses serial Q's summation order on any thread count. The validation reference includes deliberate repairs to Q (see below). |
| fast | the default of `rustfep qdyn` | The CPU production mode: block-ordered sums and vectorised kernels, the same result on any thread count, differing from exact mode in rounding only. |
| Metal | `RUSTFEP_METAL=1` on a build with `--features metal` (macOS) | Fast mode with the MD step on the GPU in mixed precision (f32 pair terms, fixed-point and double-single sums); energies that enter the free energy are evaluated in f64 on the CPU at the output steps. Not for periodic boxes or minimisation, which run on the CPU. |

A change to a kernel is validated in that order: exact mode against Q's
fixtures byte for byte, fast mode against exact mode at the same positions,
Metal against the f64 CPU kernels on the same positions and lists within a
bound written beforehand ([docs/metal.md](docs/metal.md)).

Threads and modes (environment variables of `rustfep qdyn`):

```sh
RUSTFEP_THREADS=4 rustfep qdyn run.inp                  # fast mode (the command's default): same result on any thread count; rounding differs from serial Q, as Q MPI's does
RUSTFEP_THREADS=4 RUSTFEP_FAST=0 rustfep qdyn run.inp   # exact mode: serial Q summation order (the library and test default)
cargo test --release --test fast_mode                   # fast mode vs default mode (static terms, short trajectories)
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
The affected benzene fixtures are regenerated in order with
`scripts/reference/qdyn_reference.py`, `bonded_cases.py`, then
`evb_md_cases.py`.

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
workers polling (experimental).

## Metal

The Metal GPU path is opt-in, macOS only and mixed precision; design and
precision policy are in [docs/metal.md](docs/metal.md) and
[docs/metal-precision.md](docs/metal-precision.md). It needs the cargo
feature `metal`; the default build contains none of it. On a sphere run
the whole step stays on the GPU for Gapsys, Beutler and linear soft-core,
with SHAKE or LINCS + SETTLE, Q-atom bonded terms, restraints and NEQ
switching (Gapsys and linear). The log line
`Metal GPU-resident steps: N of M; rollbacks: R` counts the steps of
batches handed to that path; a rolled-back batch is replayed on the CPU
and still counted, so every step ran on the GPU only when N = M and R = 0.
Known limit: no periodic boxes. Restart continuity (a restarted run
writes the same final restart file as an uninterrupted one) is checked by
the test `metal_restart_lincs_reprojection_and_ds_floor`. CI checks that the feature builds
but runs no Metal tests.

```sh
cargo build --release --features metal -p rustfep-cli
RUSTFEP_METAL=1 RUSTFEP_THREADS=4 rustfep qdyn run.inp   # pair forces of sphere runs on the GPU (the log says "Metal mode")
cargo test --release --features metal -p rustfep --test metal_gate   # static and trajectory bounds, repeatability
RUSTFEP_THREADS=4 cargo test --release --features metal -p rustfep --test metal_gate -- --ignored --nocapture   # drift vs CPU spread, relaxed-gate replicas (~25 min)
RUSTFEP_METAL=1 RUSTFEP_THREADS=4 cargo test --release --features metal -p rustfep --test relaxed_gate -- --ignored --nocapture
```

## Python package

The `q-engine-rust` package (`crates/rustfep-py`, module `rustfep`)
drives qdyn in-process: the system is read once, runs continue in memory,
lambdas change between runs, energies come back as NumPy arrays, and qfep
runs on energies in memory. Each `run()` equals `rustfep qdyn` on
`engine.input_text` from the engine's state. It also registers the `rust`
backend of the `q-engine` frontend. Details, the API and the validation
are in [docs/python-api.md](docs/python-api.md).

```sh
uv venv .venv && uv pip install -p .venv/bin/python maturin==1.16.0 numpy pytest
(cd crates/rustfep-py && VIRTUAL_ENV=../../.venv ../../.venv/bin/maturin develop --release)
.venv/bin/python crates/rustfep-py/examples/fep_windows.py      # notebook-style example
python3 scripts/bench/locked.py scripts/python/test.sh           # Python suite (-m slow: thrombin)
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

`LGPL-2.1-or-later` (see [LICENSE](LICENSE)).

## Related

- Q: `$Q_REPO` (upstream `qusers/Q`, reference: `main` `ebb00769`; see `scripts/reference/q_revision.py`).
- Shared specifications, including Q's numerical conventions and the
  validation method: [`../../specifications/`](../../specifications/README.md),
  [q-conventions.md](../../specifications/q-conventions.md).
