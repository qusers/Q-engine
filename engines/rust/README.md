# rustFEP

A Rust implementation of Q's free energy perturbation (FEP) molecular
dynamics. It is validated against the reference Q (QGPU `c783d270`) and aims
for Q-level speed on macOS, including a Metal GPU path.

**Status:** the Q reference pipeline is in place; no Rust code yet. The
acceptance contract is [docs/goal.md](docs/goal.md); the current state and
next action are in [docs/startup-handoff.md](docs/startup-handoff.md).

## Working with agents

Development is agent-driven; see [AGENTS.md](AGENTS.md). Typing "continue"
resumes from the handoff's next action. Larger objectives can be set as
long-running goals that refer to `docs/goal.md`.

## Setup and verification

Rust: to be added in increment 0 (a pinned toolchain in
`rust-toolchain.toml`, then `cargo fmt --check`, `cargo clippy` and
`cargo test`).

Q reference fixtures (needs GNU Fortran, Python 3 with NumPy, and the Q
checkout; provenance in [reference/PROVENANCE.md](reference/PROVENANCE.md)):

```sh
Q=/Users/davidararipe/projects/Q
python3 scripts/reference/qdyn_reference.py $Q            # vacuum, FEP, windows (~20 s)
python3 scripts/reference/qdyn_reference.py $Q thrombin   # solvated thrombin (~4 min)
python3 scripts/reference/qdyn_reference.py $Q relaxed    # relaxed runs (~16 min; run twice on a fresh tree)
python3 scripts/reference/verify_fixtures.py
```

## Related

- Q: `/Users/davidararipe/projects/Q` (reference revision `c783d270`).
- Prior art: `/Users/davidararipe/projects/tools/bendFEP`; see
  [docs/lessons-from-bendfep.md](docs/lessons-from-bendfep.md).
