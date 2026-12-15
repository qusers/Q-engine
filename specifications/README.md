# Q-engine Specifications

Engine-independent contracts, numerical conventions, file formats, and feature
specifications shared across all `Q-engine` backends (`engines/rust/`,
`engines/qgpu/`, and the pure-Python `q_engine` frontend).

| Specification | Scope |
| --- | --- |
| [engine-protocol.md](engine-protocol.md) | Unified `q_engine` Python frontend contract, entry-point discovery (`q_engine.backends`), capabilities, `Engine`/`Config`/`State`/`RunResult`, and `WorkerPool` protocol. |
| [q-conventions.md](q-conventions.md) | Q numerical conventions, units, physical constants, and oracle validation methodology. |
| [energy-table.md](energy-table.md) | Appendable multi-run CSV energy-table format (`--energy-table`) and column semantics. |
| [foreign-work-table.md](foreign-work-table.md) | Foreign-work storage in the energy table (replacing `.fhe` sidecars) and BAR analysis contract. |
| [softcore-nonlinear.md](softcore-nonlinear.md) | Nonlinear soft-core potentials (Gapsys, Beutler), per-state Born correction, and foreign-work evaluation. |
| [softcore-constraints.md](softcore-constraints.md) | Interaction between nonlinear soft-core potentials and constraint solvers (`LINCS`, `SETTLE`, strict `SHAKE`). |
| [lincs-settle.md](lincs-settle.md) | Constraint solver specifications (`LINCS`, `SETTLE`, and strict `SHAKE`), input keys, and convergence criteria. |
| [fire-minimiser.md](fire-minimiser.md) | FIRE energy minimiser contract, constraint projection, and removal of `excluded_thermostat frozen`. |
| [readers.md](readers.md) | Input/topology/FEP/restart reader acceptance criteria and Q parity rules. |
