# Reference pipeline provenance

The Q patches the generators apply are in [`q6/`](q6/) (for example
[`qdyn.patch`](q6/qdyn.patch), [`rustfep-input.patch`](q6/rustfep-input.patch),
[`sequence-centre.patch`](q6/sequence-centre.patch),
[`q-planar.patch`](q6/q-planar.patch),
[`qimproper-sign.patch`](q6/qimproper-sign.patch),
[`rustfep-mcvolume.patch`](q6/rustfep-mcvolume.patch) and
[`rustfep-neq.patch`](q6/rustfep-neq.patch)), and the Fortran drivers
[`reader_dump.f90`](../scripts/reference/reader_dump.f90) and
[`softcore_grid.f90`](../scripts/reference/softcore_grid.f90) are in
`scripts/reference/`. The revisions, patch hashes and procedures below are the
record of how the fixtures were made; the hashes they must match are in
[fixtures.sha256](fixtures.sha256). Some patch headers cite historical
development notes (for example `docs/fire-fix.md`) that are not in this
repository; the patch bytes are kept unchanged because fixture manifests
record their hashes.

**Licensing.** The patches under `q6/` and the Fortran helpers
`reader_dump.f90` and `softcore_grid.f90` derive from Q, which was originally
distributed under GPLv3. They are distributed here under `LGPL-2.1-or-later`,
like the rest of `engines/rust/` (see [LICENSE](../LICENSE)), with the
agreement of Q's original author. Q's own licence text is not kept in this
repository.

- **Q reference (since 2026-11-18):** Q `main`
  `ebb00769cc91e6c1cb1c9eccf4be4adb97ce743a` for `src/q6`; test data
  (`test/data/topology`, `test/data/inputs`) from
  `c783d27062f47e256edf3b82ba8d842290e5240e`, because `main` lacks part of it
  (every file present in both is byte-identical). Both pinned in
  `scripts/reference/q_revision.py`, exported with `git archive`; the Q
  checkout is never modified.
  Before 2026-11-18 the reference was `c783d270` (`feature/qgpu`) for both.
- **Patch:** [`q6/qdyn.patch`](q6/qdyn.patch), sha256
  `67f0414e05078a64584f5349fe2da3f11e28273f3aeb9b59a7668a8467eb6a24`: the base dump patch, ported to `main`
  (the dump call moved after `pot_energy`'s new NEQ block). It types the
  no-op signal stub for modern gfortran and adds an opt-in full-precision
  dump (environment variables `BENDFEP_DUMP*`). The `bendfep` names come from
  bendFEP, an abandoned earlier port of Q that first wrote this pipeline;
  they are kept because fixture hashes depend on the patch text. No bendFEP
  checkout is needed.
- **QGPU log oracle:** QGPU `src/core` at
  `7ba77fd56fb7a98eaab6178b19b25bf68a18cff0`
  (`feature/qgpu_support_python_api`), CPU path built without CUDA by
  `scripts/reference/qgpu_cases.py` with the stand-ins in
  `scripts/reference/qgpu_cpu/` (QGPU source unchanged).
- **Originally imported from bendFEP `fad2408`** (historical; now maintained here): the patch, a copy of Q's license (since dropped), and
  `scripts/reference/`: `qdyn_reference.py`, `q_topology.py`, `q_fep.py`,
  `q_lrf.py`, `q_restart.py`, `q_restraints.py`, `q_shake.py`,
  `q_softcore.py`, `q_watpol.py`, `fep_estimators.py`. Changes: the repository
  root and patch path, `sys.path` to `scripts/reference`, the license output
  path (that output has since been removed), and `f32`/vector helpers moved
  to `q_num.py` (copied from bendFEP's
  `bonded_support.py`/`split_inputs.py`). Generated text (including the
  "bendFEP synthetic perturbation" comments) is unchanged, because fixture
  hashes depend on it.
- **Build:** serial qdyn and qfep, GNU Fortran (Homebrew GCC 15.2.0),
  `-O2 -fno-fast-math -ffp-contract=off -std=legacy
  -fallow-argument-mismatch -ffree-line-length-none -cpp`, in `build/qdyn`.

## Reader oracle

`scripts/reference/reader_corpus.py` (rustFEP's own)
compiles [`scripts/reference/reader_dump.f90`](../scripts/reference/reader_dump.f90)
against Q's unmodified `topo.f90`
from the same `git archive`, using the same flags. It dumps every topology
tracked in Q at the reference revision and the test-data revision, plus synthetic variants of
`test/data/topology/benzene-vacuum.top`, into `reference/system/readers/`
(about 20 MB). Its hashes are in [fixtures.sha256](fixtures.sha256) as well;
two regenerations were byte-identical.

## qdyn input oracle

`reference/q6/rustfep-input.patch` is rustFEP's own patch. It is applied
after the unchanged base `qdyn.patch` into `build/qdyn-input`.
It adds `rustfep_input_sentinels` and `rustfep_input_dump` to `md.f90`, and
two calls around `initialize()` in `qdyn.f90`. Both routines do nothing
unless `RUSTFEP_INPUT_DUMP` is set. `scripts/reference/input_corpus.py`
writes `reference/system/inputs/` (about 20 MB), which is hash-checked and
regenerates byte for byte.

## Sequence restraint oracle (T6.2)

Only `scripts/reference/restraint_cases.py` applies
`q6/sequence-centre.patch` after the dump
patch, in `build/qdyn-restraints`. It changes only the two centre
gradients in `p_restrain` (see [the derivation](../docs/sequence-centre.md)).
Both case records include the two patch hashes. The Born case uses no
sequence restraints. Other builds, including the T6.1 mode-0 oracle,
use no centre patch.

## Planar Q-atom oracle acceptance (#49)

For the derivative checks of the planar correction, isolate the corrected Fortran
builds from the dump-only build. Change only `qtorsion` and `qimproper`:
use a signed `atan2` angle and direct Cartesian gradients when
`1 − |scp| ≤ 1e-8`, and wrap all improper displacements with binary64
2π (choose −π at an exact tie). Keep Q's parameter conversions, both
revision pins, and the T7.2-only Morse sign repair.

Accept a new hash only for the `a`, `b`, and `mid` JSON records of
`fep/benzene_bonded_{geometric,arithmetic}_synthetic`,
`bonded/benzene_morse`, and `evb/benzene_evb`, and the corresponding EVB
energy files. Record the patch hashes in each corrected JSON file.
Regenerate twice and compare SHA-256 digests. Check every other output
of `qdyn_reference.py` (vacuum, FEP, and windows), `bonded_cases.py`,
and `evb_md_cases.py` against the frozen manifest, including the inputs.
Report any compiler or platform metadata mismatch without rebaselining it.

`qdyn_reference.py` and `bonded_cases.py` apply
`q6/q-planar.patch` after the dump patch in
`build/qdyn-planar` for the T2.2 cases listed above. Other cases,
including ordinary GROMOS and CHARMM impropers, still use `build/qdyn`.
The JSON field `q_planar_patch_sha256` identifies the repair. The dump
patch and the shared `manifest.json` format are unchanged.

The corrected fixtures use the same flags with GNU Fortran 15.1.0 on
macOS 15.6.1 (arm64). The dump-only control reproduced the frozen
vacuum, FEP, and window data. Only the `manifest.json` compiler and OS
fields and the `windows/*.qfep.out` compiler banners differed. Replacing
just those fields in memory with the recorded build metadata reproduced
the frozen hashes. Keep the original digests for these files.

## EVB oracle (T7.2)

Only `scripts/reference/evb_md_cases.py` applies
`q6/qimproper-sign.patch` after the dump patch
and before the planar patch, in `build/qdyn-evb-planar`. For improper
coupling flag 1, `qimproper` uses
`γ = 1 − g`, so the Morse gradient term must change sign
(see [the derivation](../docs/q-bonded-gradients.md)). The patch leaves
the energy and the direct improper gradient unchanged at fixed coordinates.
Each EVB case records all three patch hashes. T2.2 omits the sign patch.

## MC_volume oracle (T7.5c)

`reference/q6/rustfep-mcvolume.patch` is rustFEP's own patch, applied after
the unchanged base `qdyn.patch` into `build/qdyn-npt`. It adds one
`write` to `MC_volume` (after the accept/reject decision): a
`RUSTFEP_MCV` line on stdout with the step, the decision and the bit
patterns (`z16.16` of `transfer(…, 1_8)`) of the old and tried box
lengths, both `new_potential` values, ΔV, ΔW and the box centre. Nothing
else changes. `scripts/reference/pbc_cases.py` builds it and runs the
T7.5c cases (constant pressure, `control_box`, restart box) with it,
storing the records in each case's JSON (`mc_volume`, `driver_mc_volume`).

## NEQ oracle (T8.5)

`reference/q6/rustfep-neq.patch` (rustFEP's own) is applied after the
unchanged base `qdyn.patch` into `build/qdyn-neq`. It adds two `write`s: in
`pot_energy`'s NEQ block a `RUSTFEP_NEQ` line (step, the switched λ of both
states, dλ, dU/dλ) and in `md_run` after the work update a `RUSTFEP_NEQW`
line (step, accumulated work), as `z16.16` bit patterns. Nothing else
changes. `scripts/reference/sphere_cases.py` stores them in the NEQ cases'
JSON (`neq`, `driver_neq`).

## Fixtures

Fixtures (about 83 MB) are regenerated, not committed; `reference/system/` is
ignored by git. Tests look for them in `$RUSTFEP_REFERENCE`, then
`$Q_FIXTURES_DIR`, then `reference/system/`. [fixtures.sha256](fixtures.sha256) records the frozen
fixture hashes, and a regeneration must match them
(`scripts/reference/verify_fixtures.py`).

Regeneration on 2026-11-17 (macOS 26.7, arm64) matched all 170 original fixture files.
Notes:

- `manifest.json` records the compiler string and `platform.platform()`.
  The `windows/*.qfep.out` banners also include the compiler version and
  flags. A compiler or OS update can change those hashes even when the
  numerical results match.
- `solvated/thrombin_relaxed.json` records `reproduced_frozen_file`, which is
  `false` on a fresh tree because no restart file exists yet. Run the
  `relaxed` case a second time: it then checks that the relaxation
  reproduces the frozen restart byte for byte, and records `true`.
