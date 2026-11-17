# Reference pipeline provenance

- **Q reference:** QGPU `c783d27062f47e256edf3b82ba8d842290e5240e`, exported
  with `git archive` (`src/q6`, `test/data/topology`, `test/data/inputs`);
  the Q checkout is never modified. Q's license: [q6/LICENSE](q6/LICENSE).
- **Patch:** [q6/qdyn.patch](q6/qdyn.patch), sha256
  `7e93bed6bf70b1121cfa67ee0bc9293e2a3672fa2541036d2bcc5867bdf47529`. It
  types the no-op signal stub for modern gfortran and adds an opt-in
  full-precision dump (environment variables `BENDFEP_DUMP*`; the names are
  kept so the patch and fixtures stay byte-identical to bendFEP's).
- **Imported from bendFEP `fad2408`:** the patch and license, and
  `scripts/reference/`: `qdyn_reference.py`, `q_topology.py`, `q_fep.py`,
  `q_lrf.py`, `q_restart.py`, `q_restraints.py`, `q_shake.py`,
  `q_softcore.py`, `q_watpol.py`, `fep_estimators.py`. Changes: the repository
  root and patch path, `sys.path` to `scripts/reference`, the license output
  path, and `f32`/vector helpers moved to `q_num.py` (copied from bendFEP's
  `bonded_support.py`/`split_inputs.py`). Generated text (including the
  "bendFEP synthetic perturbation" comments) is unchanged. Docstrings still
  cite bendFEP docs (e.g. `docs/softcore.md`); those paths are in bendFEP.
- **Build:** serial qdyn and qfep, GNU Fortran (Homebrew GCC 15.2.0),
  `-O2 -fno-fast-math -ffp-contract=off -std=legacy
  -fallow-argument-mismatch -ffree-line-length-none -cpp`, in `build/qdyn`.

## Reader oracle

`scripts/reference/reader_corpus.py` (rustFEP's own, not from bendFEP)
compiles `scripts/reference/reader_dump.f90` against Q's unmodified `topo.f90`
from the same `git archive`, using the same flags. It dumps every topology
tracked in Q at `c783d270`, plus synthetic variants of
`test/data/topology/benzene-vacuum.top`, into `reference/system/readers/`
(about 20 MB). Its hashes are in [fixtures.sha256](fixtures.sha256) as well;
two regenerations were byte-identical.

## qdyn input oracle

`reference/q6/rustfep-input.patch` is rustFEP's own patch. It is applied
after bendFEP's `qdyn.patch`, which stays unchanged, into `build/qdyn-input`.
It adds `rustfep_input_sentinels` and `rustfep_input_dump` to `md.f90`, and
two calls around `initialize()` in `qdyn.f90`. Both routines do nothing
unless `RUSTFEP_INPUT_DUMP` is set. `scripts/reference/input_corpus.py`
writes `reference/system/inputs/` (about 20 MB), which is hash-checked and
regenerates byte for byte.

## Fixtures

Fixtures (about 83 MB) are regenerated, not committed; `reference/system/` is
ignored by git. [fixtures.sha256](fixtures.sha256) records bendFEP's frozen
fixture hashes, and a regeneration must match them
(`scripts/reference/verify_fixtures.py`).

Regeneration on 2026-11-17 (macOS 26.7, arm64) matched all 170 bendFEP files.
Notes:

- `manifest.json` records the compiler string and `platform.platform()`; a
  compiler or OS update changes its hash without changing any data.
- `solvated/thrombin_relaxed.json` records `reproduced_frozen_file`, which is
  `false` on a fresh tree because no restart file exists yet. Run the
  `relaxed` case a second time: it then checks that the relaxation
  reproduces the frozen restart byte for byte, and records `true`.
