# rustFEP

A Rust implementation of Q's free energy perturbation (FEP) molecular
dynamics. It is validated against the reference Q (the Fortran in Q `main`, `ebb00769`) and aims
for Q-level speed on macOS, including a Metal GPU path.

**Status:** Cargo workspace and Q reference pipeline in place; physics not yet implemented. The
acceptance contract is [docs/goal.md](docs/goal.md); the current state and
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
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace     # needs the regenerated fixtures below
cargo test --release --test dynamics_oracle -- --ignored   # solvated thrombin dynamics (~2 min)
cargo test --release --test energy_file_oracle            # 35 FEP windows, energy files vs Q
cargo test --release --test geometric_solvent_oracle -- --include-ignored  # geometric water, SPC and 3-atom
cargo test --release --test restraint_cases_oracle -- --include-ignored   # all restraint sections, Born correction
cargo test --release --test qatom_oracle -- --include-ignored             # q_atom cut-off, list variants, library LJ, polar pairs
cargo test --release --test evb_oracle                    # EVB couplings and off-diagonals
cargo test --release --test pbc_oracle -- --include-ignored              # periodic box (NVT, no LRF)
cargo test --release --test trajectory_oracle -- --include-ignored  # DCD trajectories vs Q
cargo test --release --test qfep_oracle                   # qfep reports vs Q (byte for byte)
cargo test --release --test qfep_dev_oracle               # qfep energies.csv vs Q dev
cargo test --release --test energy_table                 # appendable energy table (docs/energy-table.md)
cargo test --release --test qdyn_oracle -- --include-ignored  # qdyn driver + qdyn→qfep pipeline (~3 min)
cargo test --release --test qgpu_log_oracle -- --include-ignored  # QGPU-format log vs QGPU
cargo run --release -p rustfep-cli -- qdyn run.inp           # qdyn drop-in (Q's files, QGPU-format log)
cargo run --release -p rustfep-cli -- qfep < run.qfep.inp   # qfep drop-in (Q dev: also writes energies.csv)
# add --no-energies-csv for Q main's qfep output exactly
cargo run --release -p rustfep-cli -- qdyn md.inp --energy-table all.csv [--run LABEL]  # append every energy frame to one CSV
```

Threads and modes (environment variables of `rustfep qdyn`):

```sh
RUSTFEP_THREADS=4 rustfep qdyn run.inp                  # fast mode (the command's default): same result on any thread count; rounding differs from serial Q, as Q MPI's does
RUSTFEP_THREADS=4 RUSTFEP_FAST=0 rustfep qdyn run.inp   # exact mode: bit-identical to serial Q on any thread count (slower on threads; the library and test default)
cargo test --release --test fast_mode                   # fast mode vs default mode (static terms, short trajectories)
python3 scripts/bench/fast_mode_check.py                # fast mode: thread-count invariance; default mode: identity with Q
python3 scripts/bench/thrombin_bench.py                 # speed benchmark (rustfep_tN default, rustfep_fN fast mode; run on mains power)
python3 scripts/reference/thrombin_dg.py fast && python3 scripts/reference/thrombin_dg.py fast-report  # fast-mode ΔG replicas vs Q (~25 min)
```

`[MD] minimize_reset_polarisation on` (default off) is a rustFEP input key
without a counterpart in Q `ebb00769`: see [docs/watpol-minimize.md](docs/watpol-minimize.md).

`RUSTFEP_PROFILE=1` prints phase times; `RUSTFEP_SPIN=1` keeps idle
workers polling (experimental). See [docs/4-thread-gap.md](docs/4-thread-gap.md).

Metal GPU path (opt-in, macOS, mixed precision; design, policy and results
in [docs/metal.md](docs/metal.md)). It needs the cargo feature `metal`;
the default build contains none of it:

```sh
cargo build --release --features metal -p rustfep-cli
RUSTFEP_METAL=1 RUSTFEP_THREADS=4 rustfep qdyn run.inp   # pair forces of sphere runs on the GPU (the log says "Metal mode")
cargo test --release --features metal -p rustfep --test metal_gate   # static and trajectory bounds, repeatability
RUSTFEP_THREADS=4 cargo test --release --features metal -p rustfep --test metal_gate -- --ignored --nocapture   # drift vs CPU spread, relaxed-gate replicas (~25 min)
RUSTFEP_METAL=1 RUSTFEP_THREADS=4 cargo test --release --features metal -p rustfep --test relaxed_gate -- --ignored --nocapture
python3 scripts/bench/metal_check.py                     # run-to-run and thread-count identity (feature build)
python3 scripts/bench/thrombin_bench.py --rounds 7 --configs rustfep_f4,rustfep_m4 --label metal   # feature build
python3 scripts/reference/thrombin_dg.py metal && python3 scripts/reference/thrombin_dg.py metal-report   # ΔG replicas
python3 scripts/reference/thrombin_dg.py metal --seeds 3001-3040 && python3 scripts/reference/thrombin_dg.py metal-hpc-report   # 40 replicas vs the habrok CPU replicas (~2.5 h); exits 1 if not met
RUSTFEP_THREADS=4 cargo test --release --features metal -p rustfep --test metal_gate metal_relaxed_matched_starts -- --ignored --nocapture   # S3: Q's 16 starts, Metal vs fast (~15 min)
```

Q reference fixtures (needs GNU Fortran, Python 3 with NumPy, and the Q
checkout; provenance in [reference/PROVENANCE.md](reference/PROVENANCE.md)):

```sh
Q=/Users/davidararipe/projects/Q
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
python3 scripts/reference/restraint_cases.py $Q           # restraint and Born fixtures (~20 s)
python3 scripts/reference/qatom_cases.py $Q               # Q-atom option fixtures (~20 s)
python3 scripts/reference/evb_md_cases.py $Q              # EVB fixtures (~5 s)
python3 scripts/reference/pbc_cases.py $Q                 # periodic-box fixtures via Q's qprep, NPT/control_box (~1 min)
python3 scripts/reference/sphere_cases.py $Q              # sphere fixtures for T8 (~25 s)
# Force-field SMARTS/aromaticity oracle (RDKit 2025.09.6, OpenFF Toolkit 0.19.0; ~15 s)
~/micromamba/envs/qligfep_new_ref/bin/python -I scripts/forcefield/smarts_reference.py /Users/davidararipe/projects/Q-firefix
~/micromamba/envs/qligfep_new_ref/bin/python -I scripts/forcefield/smirnoff_labels.py    # OpenFF labels (~1 min)
~/micromamba/envs/qligfep_new_ref/bin/python -I scripts/forcefield/protein_smarts_reference.py  # after openmm_reference.py
# OpenMM/Interchange systems and energies (not checksummed; see docs/forcefield-import.md)
~/micromamba/envs/qligfep_new_ref/bin/python -I scripts/forcefield/openmm_reference.py reference/system/ff_openmm
python3 scripts/reference/verify_fixtures.py
```

## Preparing systems from OpenMM/OpenFF force fields (experimental)

> Experimental, not merged: see the note at the top of
> [docs/forcefield-import.md](docs/forcefield-import.md).

`rustfep prep` writes a Q topology (readable by rustFEP and Fortran qdyn)
from a protein PDB with OpenMM ForceField XML (e.g. Amber ff14SB + TIP3P)
and ligand SDFs with SMIRNOFF `.offxml` force fields (OpenFF Sage), or from
a serialized OpenMM System. Residues are recognised from their bonds, so
atom names and HIS/CYS/terminal variants need not be right; the output PDB
carries the force-field names. Ligand SDFs need explicit hydrogens and
partial charges (`atom.dprop.PartialCharge`). Missing hydrogens are built
where the residue name or atoms fix the protonation state (e.g. `GLH`
without `HE2`, as in Q); Q's `AMBER14sb.lib` residues such as `ARN` are
available by default.

```bash
rustfep prep --pdb protein.pdb --ligand lig.sdf:LIG --offxml openff-2.2.1 \
    --sphere 25 -o complex.top        # also writes complex.pdb
rustfep prep --help
rustfep offxml2q --ligand lig.sdf -o LIG   # internal: Q .lib/.prm/.pdb from .offxml
```

Bundled force fields are in [forcefields/](forcefields/README.md). Design,
validation and limitations: [docs/forcefield-import.md](docs/forcefield-import.md).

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

GPL-3.0, as Q (see [LICENSE](LICENSE), copied from Q `c783d270`).

## Related

- Q: `/Users/davidararipe/projects/Q` (reference: `main` `ebb00769`; see `scripts/reference/q_revision.py`).
- Prior art: `/Users/davidararipe/projects/tools/bendFEP`; see
  [docs/lessons-from-bendfep.md](docs/lessons-from-bendfep.md).
