# Readers: acceptance criteria

Written before evaluation. Q reference: QGPU `c783d270`.

## Oracle

Q's own readers, compiled unmodified from `git archive` of the reference
(`topo.f90`, `qatom.f90` and their module dependencies), run under a small
dump driver (`scripts/reference/reader_dump.f90`). The driver writes every
parsed field in a canonical text form: integers in decimal, `real(8)` and
default `REAL` values as the hexadecimal bit pattern of their storage type,
strings trimmed. rustFEP's reader writes the same form from its own parse.

Corpus: every `*.top` (and, for 3b, `*.fep`) file tracked in the Q
repository at `c783d270`, plus the fixture topologies and FEP files in
`reference/system/`.

## 3a. Q topology (`topo_read`, `require_version = 4.15` as in qdyn)

1. For every corpus topology that Q reads successfully, rustFEP's dump is
   byte-identical to Q's. This means exact values, including the
   single-precision fields (`crg`, `torlib`, `implib`), not a tolerance.
2. For every topology Q rejects, rustFEP returns an error.
3. The test runs in `cargo test` when the regenerated dumps are present.

## 3b. FEP file (`qatom_load_atoms` + `qatom_load_fep`, new and legacy formats)

The same criteria apply for each (topology, FEP file) pair that Q's corpus
places together, with the topology charges copied into `qcrg` first, as
`get_fep` does. The md-level post-processing in `get_fep` (removing
redefined bonded terms, special exclusions, `sqrt` of arithmetic epsilon) is
setup logic and is validated with the force field, not here.

## 3c. qdyn input (keyword and legacy `old_initialize` formats)

To be written before 3c starts.
