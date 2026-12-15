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

**Result (2026-11-17): met.** The corpus has 66 unique tracked topologies
(Q versions 5.06, 5.7 and 6.01; both LJ rules) and 12 synthetic variants:
periodic box, a version-4.50 shell radius, a 3-atom solvent, CRLF, tabs,
commas, `D` exponents, repeat counts, missing optional counts, a skipped
malformed count line, and four rejections. All 74 accepted dumps match
byte for byte, and all 4 rejections are rejected
(`cargo test --test topology_oracle`). The test fails if a dump is
altered.

Recorded behaviour and deliberate differences (`topology.rs`, module
doc):
- gfortran ends records at CRLF as well as LF.
- Q skips the atom-code count line unread.
- Q accepts a read error in the atom-type-name records as an early,
  successful end of file; rustFEP rejects such a file.
- rustFEP rejects list-directed null values and records that Q would leave
  partly undefined (short bond or angle library lines).

## 3b. FEP file (`qatom_load_atoms` + `qatom_load_fep`, new and legacy formats)

The same criteria apply for each (topology, FEP file) pair that Q's corpus
places together, with the topology charges copied into `qcrg` first, as
`get_fep` does. The md-level post-processing in `get_fep` (removing
redefined bonded terms, special exclusions, `sqrt` of arithmetic epsilon) is
setup logic and is validated with the force field, not here.

**Result (2026-11-17): met.** The corpus has 640 unique tracked FEP files
in 676 pairings, plus 28 synthetic cases (`scripts/reference/fep_synthetic.py`)
that cover:
- every remaining section, Morse and harmonic bonds, Urey–Bradley terms and
  all couplings;
- EVB off-diagonals, the legacy format (with and without excluded pairs) and
  the switch atom for a periodic topology;
- the three offset keys, residue and name selection, keyword-file quirks
  and CRLF;
- maximum-potential soft-core for both LJ rules;
- 13 rejections.

Of 692 unique pairings, Q accepts 676 and rustFEP's dumps match all of them
byte for byte, including the soft-core lookup tables. Q rejects 16 (three of
them are QligFEP templates without atom types for every Q atom), and
rustFEP rejects the same 16. Run `cargo test --release --test fep_oracle`.
Q evaluates `x**6` as `(x*x*x)**2`; the test fails for `x2*x2*x2`.

Deliberate differences: where Q would go on with undefined values (gaps in
type libraries, unassigned Q atoms or rows, out-of-range indices, Q atom 0),
rustFEP rejects the file. Recorded Q behaviour that rustFEP keeps: an
unknown `offset_name` gives offset 0, and `prm_open_section(s, file)` does
not reload a file it last opened.

## 3c. qdyn input (T1.2 in overnight-plan.md)

The criterion is in [overnight-plan.md](overnight-plan.md) (T1.2), written
before evaluation. The oracle is `reference/q6/rustfep-input.patch`, applied
after the unchanged base `qdyn.patch`. It fills every variable `initialize` may set
with a sentinel, runs `initialize` unchanged, then dumps the state and stops.
`scripts/reference/input_corpus.py` builds the corpus:
- all 1,209 tracked `*.inp` files;
- instantiated copies of the QligFEP templates;
- 46 synthetic cases (`input_synthetic.py`).

**Result (2026-11-17): met with two documented deviations.** Of 2,385 unique
inputs, Q accepts 1,243. rustFEP's dump matches 1,241 of them byte for byte,
and rustFEP rejects all 1,142 that Q rejects. Run
`cargo test --release --test input_oracle`; the test fails if a dump is
altered.

Deviations: two instantiated templates contain the placeholder line
`WATER_RESTRAINT` in `[sequence_restraints]`. Q keeps an uninitialised
restraint (observed as zeros; a later restraint on atom 0 would read outside
Q's arrays), and rustFEP rejects the file. The test names this case
explicitly.

Findings:
- **Legacy positional inputs cannot be read by the reference qdyn.**
  `initialize` closes the keyword file before `old_initialize` reads its
  first line through it, so every legacy input stops with "Wrong input
  format" (verified with the reference build). rustFEP rejects them the
  same way. This is a question for the user in the handoff.
- QligFEP inputs write `polarisation`/`polarisation_force`, but Q only reads
  `polarization`, so these keys are silently ignored and the defaults apply
  (on; force set later from the radius). rustFEP behaves identically.
- `shell_default = 0.85` is a default-`REAL` literal, so `rexcl_i`
  defaults to `f32(0.85)`.
- Only the first line of `[lambdas]` is read.

## Restart files (T1.3 in overnight-plan.md)

**Result (2026-11-17): met.** `scripts/reference/restart_corpus.py` collects
106 unique restart files written by the reference qdyn: vacuum, FEP and
solvated runs, thrombin with its polarisation record, and a new
periodic-box benzene run. `crates/rustfep/src/restart.rs` reads every file
and rewrites it byte for byte, and the atom-count check rejects a mismatched
topology. For the periodic file, the positions and velocities rustFEP reads
equal, bit for bit, the step-0 state of a Q run that restarts from it
(`cargo test --release --test restart_oracle`).

Recorded behaviour:
- the polarisation record is used only when its shell count matches;
- periodic runs need every cut-off below half the box (Q stops with "Q-atom
  cut-off radii too large" otherwise).
