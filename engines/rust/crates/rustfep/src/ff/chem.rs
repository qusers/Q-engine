//! Molecular graphs for force-field assignment.
//!
//! A [`Molecule`] has explicit hydrogens and Kekulé bond orders, as the
//! OpenFF toolkit requires. [`Perception`] holds the derived chemistry that
//! SMARTS queries use (rings, MDL aromaticity).

/// One atom. `element` is the atomic number.
#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    pub element: u8,
    pub formal_charge: i8,
    pub name: String,
}

/// A bond between atoms `i` and `j` (0-based) with Kekulé order 1, 2 or 3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bond {
    pub i: usize,
    pub j: usize,
    pub order: u8,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Molecule {
    pub name: String,
    pub atoms: Vec<Atom>,
    pub bonds: Vec<Bond>,
    /// Ångström.
    pub coords: Vec<[f64; 3]>,
    /// Partial charges (e) supplied with the input, if any.
    pub partial_charges: Option<Vec<f64>>,
}
