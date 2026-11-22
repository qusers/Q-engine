//! Force-field import: SMIRNOFF `.offxml` (OpenFF) and OpenMM ForceField
//! XML, lowered to Q topologies. Plan and acceptance criteria:
//! `docs/forcefield-import.md`; format research:
//! `docs/forcefield-formats-research.md`.

pub mod chem;
pub mod perception;
pub mod sdf;
pub mod smarts;
