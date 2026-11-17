# rustFEP

A Rust implementation of Q's free energy perturbation (FEP) molecular
dynamics. It is validated against the reference Q (QGPU `c783d270`) and aims
for Q-level speed on macOS, including a Metal GPU path.

**Status:** the repository has just been created. There is no code yet. The
acceptance contract is [docs/goal.md](docs/goal.md); the current state and
next action are in [docs/startup-handoff.md](docs/startup-handoff.md).

## Working with agents

Development is agent-driven; see [AGENTS.md](AGENTS.md). Typing "continue"
resumes from the handoff's next action. Larger objectives can be set as
long-running goals that refer to `docs/goal.md`.

## Setup and verification

To be added in increment 0. Planned: a pinned Rust toolchain
(`rust-toolchain.toml`), then `cargo fmt --check`, `cargo clippy` and
`cargo test`. The Q reference build needs GNU Fortran.

## Related

- Q: `/Users/davidararipe/projects/Q` (reference revision `c783d270`).
- Prior art: `/Users/davidararipe/projects/tools/bendFEP`; see
  [docs/lessons-from-bendfep.md](docs/lessons-from-bendfep.md).
