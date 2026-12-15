# Migration Provenance (`qusers/Q-engine`)

This directory records the exact commit-level provenance of the two upstream repositories consolidated into `qusers/Q-engine` via `git filter-repo`.

## Upstream Sources

| Source Repository | Source Ref & Tip SHA | Target Paths in `Q-engine` | Curated Commits | Rewritten Tip SHA |
|---|---|---|---|---|
| `David-Araripe/rustFEP` | `main` @ `615195f` (`feat/offxml-forcefields` @ `ce682d9`) | `engines/rust/` (shared physics & format specs promoted to `specifications/`) | 624 unique (607 on `main`, 215 on `feature/rust-offxml-forcefields`) | `8a4c347d` (`main`), `82edc909` (`feature/rust-offxml-forcefields`) |
| `qusers/Q` | `feature/qgpu` @ `825bf3ce` (plus 4 `feature/qgpu*` branches) | `engines/qgpu/` (from `src/core/`), `benchmarks/qgpu/` (from `benchmark-qgpu/`), `legacy/qprep/` (16 minimal Fortran `qprep` files from `src/q6/`) | 373 unique across 5 branches | `6e0757fd` (`feature/qgpu`) |

Both histories were filtered in single-pass `git filter-repo` runs with `--prune-empty always` to strip large binary benchmark archives, ephemeral trial logs, and unrelated legacy Fortran executables (`qdyn`, `qfep`, `qcalc`), while preserving original commit authors, timestamps, commit messages, and shared branch merge-bases.

The two filtered trees were merged into `main` with full history via:

- `458317c` — `chore(migration): import QGPU (C++/CUDA) and minimal qprep Fortran with history`
- `5c00ca2` — `chore(migration): import rustFEP (Rust CPU/Metal) with curated history`

## Looking Up Historical Commits

Every imported commit preserves its original upstream SHA in two places:

### 1. Commit Map TSV Files

- [`rustfep-commit-map.tsv`](rustfep-commit-map.tsv) — 624 mappings from `David-Araripe/rustFEP`
- [`qgpu-commit-map.tsv`](qgpu-commit-map.tsv) — 373 mappings from `qusers/Q`

Each TSV file has a `original_sha<TAB>rewritten_sha` header followed by full 40-character commit hashes (pruned empty commits are omitted).

```sh
# Find the rewritten Q-engine commit for an upstream rustFEP SHA
grep '^615195f' docs/migration/rustfep-commit-map.tsv

# Find the rewritten Q-engine commit for an upstream qusers/Q SHA
grep '^825bf3ce' docs/migration/qgpu-commit-map.tsv

# Reverse lookup: find the original upstream SHA from a Q-engine commit
awk -F'\t' '$2 ~ /^8a4c347d/' docs/migration/rustfep-commit-map.tsv
```

### 2. Git Commit Trailers (`Original-Commit:`)

Every rewritten commit message ends with an `Original-Commit:` trailer pointing to its upstream repository and full SHA:

```sh
# Search by original rustFEP commit SHA (prefix or full 40-char hash)
git log --all --grep="Original-Commit: David-Araripe/rustFEP@615195f"

# Search by original qusers/Q commit SHA
git log --all --grep="Original-Commit: qusers/Q@825bf3ce"

# Inspect full blame across promoted specifications
git log --follow --oneline specifications/q-conventions.md
```

## Preserved Feature Branches

All active feature branches from both upstream repositories were filtered alongside their respective primary branches so their shared merge-bases remain intact in `qusers/Q-engine`:

| Branch in `qusers/Q-engine` | Upstream Origin | Original Tip | Rewritten Tip | Purpose |
|---|---|---|---|---|
| `feature/qgpu_fep_workflow` | `qusers/Q` (`feature/qgpu_fep_workflow`) | `a91127cc` | `2f8623e0` | QGPU FEP workflow helpers, Langevin thermostat, HMR, log-scale Q-bonds, and `Engine.load_restart`; clean 0-conflict merge against `main`. |
| `feature/qgpu_support_hip` | `qusers/Q` (`feature/qgpu_support_hip`) | `d7aa5cfc` | `a755e01c` | AMD ROCm/HIP port of QGPU; retains shared ancestor with `main` for follow-up conflict resolution and testing on AMD hardware. |
| `feature/qgpu_optimize_shake_check` | `qusers/Q` (`feature/qgpu_optimize_shake_check`) | `f063850a` | `01bba5f6` | SHAKE convergence check optimizations in QGPU. |
| `feature/qgpu_support_evb` | `qusers/Q` (`feature/qgpu_support_evb`) | `dbb72d24` | `5d29054b` | Empirical Valence Bond (EVB) support in QGPU. |
| `feature/rust-offxml-forcefields` | `David-Araripe/rustFEP` (`feat/offxml-forcefields`) | `ce682d9` | `82edc909` | Rust OpenFF/XML force-field import and topology preparation, seeding **PR #1** to replace and remove `legacy/qprep/`. |
