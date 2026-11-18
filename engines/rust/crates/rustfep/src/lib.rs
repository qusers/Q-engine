//! Q-equivalent free energy perturbation (FEP) molecular dynamics.
//!
//! The numerical reference is Q (QGPU `c783d270`, `src/q6`). See
//! `docs/goal.md` for the acceptance contract.

pub mod bonded;
pub mod energy_file;
pub mod fep;
pub mod fortran;
pub mod input;
pub mod lrf;
pub mod md;
pub mod nonbonded;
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
pub mod shake;
pub mod solvent;
pub mod topology;
pub mod trajectory;

/// The Q source revision this implementation reproduces.
pub const Q_REVISION: &str = "c783d27062f47e256edf3b82ba8d842290e5240e";
