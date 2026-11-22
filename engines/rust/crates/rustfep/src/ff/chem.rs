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

/// Element symbols by atomic number (index 0 is the dummy atom `*`).
const SYMBOLS: [&str; 119] = [
    "*", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
    "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge",
    "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
    "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Atomic number of an element symbol (case-sensitive, `"Cl"`), if known.
pub fn atomic_number(symbol: &str) -> Option<u8> {
    SYMBOLS
        .iter()
        .skip(1)
        .position(|&s| s == symbol)
        .map(|k| (k + 1) as u8)
}

/// Element symbol of an atomic number (`"*"` for 0 or out of range).
pub fn element_symbol(element: u8) -> &'static str {
    SYMBOLS.get(element as usize).copied().unwrap_or("*")
}

impl Molecule {
    /// Index of the bond between atoms `i` and `j`, if any.
    pub fn bond_between(&self, i: usize, j: usize) -> Option<usize> {
        self.bonds
            .iter()
            .position(|b| (b.i == i && b.j == j) || (b.i == j && b.j == i))
    }
}
