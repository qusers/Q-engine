# QGPU history imported from `qusers/Q`

The QGPU engine, its benchmarks and the minimal Fortran `qprep` were imported
from [`qusers/Q`](https://github.com/qusers/Q) with their commit history,
rewritten with `git filter-repo` so that only these paths remain:

| Path in `qusers/Q` | Path in this repository |
|---|---|
| `src/core/` | `engines/qgpu/` |
| `benchmark-qgpu/` | `engines/qgpu/benchmarks/` (imported as `benchmarks/qgpu/`, moved later) |
| `src/q6/` (the `qprep` sources only) | `legacy/qprep/` |

The import started from `feature/qgpu` at `825bf3ce`. Authors, dates and
messages are unchanged; commit hashes are not.

## Finding an imported commit

[`qgpu-commit-map.tsv`](qgpu-commit-map.tsv) lists
`original_sha<TAB>rewritten_sha` for the 373 imported commits (full
40-character hashes). Each rewritten commit also ends with an
`Original-Commit: qusers/Q@<sha>` trailer.

```sh
# Rewritten commit for a qusers/Q hash
grep '^825bf3ce' docs/migration/qgpu-commit-map.tsv
git log --all --grep="Original-Commit: qusers/Q@825bf3ce"
```

## Branches imported with `main`

These `qusers/Q` branches were rewritten in the same pass, so they share
history with `main`:

| Branch | Contents |
|---|---|
| `feature/qgpu_fep_workflow` | FEP workflow helpers, Langevin thermostat, HMR, `Engine.load_restart` |
| `feature/qgpu_support_hip` | AMD HIP port |
| `feature/qgpu_optimize_shake_check` | SHAKE convergence check optimisations |
| `feature/qgpu_support_evb` | Empirical valence bond (EVB) support |
