//! Q-equivalent free energy perturbation (FEP) molecular dynamics.
//!
//! The numerical reference is Q (Q main `ebb00769`, `src/q6`). Shared
//! contracts are in the repository's `specifications/`.

pub mod bonded;
pub mod constraints;
pub mod energy_file;
pub mod energy_table;
pub mod fep;
pub mod foreign_bar;
pub mod fortran;
pub mod hmr;
pub mod input;
pub mod lincs;
pub mod lrf;
pub mod md;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;
pub mod neighbours;
pub mod nonbonded;
pub mod par;
pub mod pbc;
pub mod prestrain;
pub mod prmfile;
pub mod qbonded;
pub mod qdyn;
pub mod qfep;
pub mod qgpu_log;
pub mod qnonbonded;
pub mod reference;
pub mod restart;
pub mod restraints;
pub mod settle;
pub mod shake;
pub mod softcore;
pub mod solvent;
pub mod topology;
pub mod trajectory;

/// The Q source revision this implementation reproduces.
/// Whether this build contains the opt-in Metal GPU path (cargo feature
/// `metal` on macOS; `docs/metal.md`).
pub const METAL_AVAILABLE: bool = cfg!(all(feature = "metal", target_os = "macos"));

pub const Q_REVISION: &str = "ebb00769cc91e6c1cb1c9eccf4be4adb97ce743a";
