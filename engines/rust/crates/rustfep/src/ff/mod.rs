//! Force-field import: SMIRNOFF `.offxml` (OpenFF) and OpenMM ForceField
//! XML, lowered to Q topologies. Plan and acceptance criteria:
//! `docs/forcefield-import.md`; format research:
//! `docs/forcefield-formats-research.md`.

pub mod chem;
pub mod energy;
pub mod hydrogens;
pub mod lower;
pub mod openmm_system;
pub mod openmm_xml;
pub mod pdb;
pub mod perception;
pub mod prep;
pub mod qformat;
pub mod sdf;
pub mod smarts;
pub mod smirnoff;
pub mod system;
pub mod units;
