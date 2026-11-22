//! Minimal PDB reader/writer for force-field preparation: ATOM/HETATM
//! (first model, first alternate location), TER, CRYST1 and CONECT.

#[derive(Debug, Clone, PartialEq)]
pub struct PdbAtom {
    pub serial: i64,
    pub name: String,
    pub res_name: String,
    pub chain: String,
    pub res_seq: i32,
    pub insertion: char,
    pub x: [f64; 3],
    /// Element symbol from columns 77–78, or guessed from the name.
    pub element: String,
    pub hetatm: bool,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Pdb {
    pub atoms: Vec<PdbAtom>,
    /// Indices into `atoms` after which a TER record (chain break) occurs.
    pub ter_after: Vec<usize>,
    pub cryst1: Option<[f64; 6]>,
    /// CONECT bonds as atom indices `(i < j)`.
    pub conect: Vec<(usize, usize)>,
}

fn col(line: &str, a: usize, b: usize) -> &str {
    let a = a.min(line.len());
    let b = b.min(line.len());
    line.get(a..b).unwrap_or("")
}

/// The element of a PDB atom without an element column: the first letter
/// of the name, or two letters for common ions/halogens in column 13.
pub fn guess_element(name_field: &str, res_name: &str) -> String {
    let raw = name_field;
    let trimmed = raw.trim();
    // Q library ion names (AMBER14sb.lib, OPLS libraries).
    let q_ions = [
        ("SOD", "NA"),
        ("POT", "K"),
        ("CHL", "CL"),
        ("ZIN", "ZN"),
        ("MAG", "MG"),
        ("CAL", "CA"),
        ("CLA", "CL"),
    ];
    for (q, el) in q_ions {
        if trimmed.eq_ignore_ascii_case(q) && res_name.trim().eq_ignore_ascii_case(q) {
            return el.to_string();
        }
    }
    let two = trimmed
        .chars()
        .take(2)
        .collect::<String>()
        .to_ascii_uppercase();
    let ions = [
        "NA", "CL", "MG", "ZN", "CA", "FE", "BR", "LI", "MN", "CU", "CO", "NI", "CS", "RB",
    ];
    // Column-13 two-letter names (e.g. "CL  ", "NA  ") or single-atom residues.
    if ions.contains(&two.as_str())
        && (!raw.starts_with(' ') || res_name.trim().eq_ignore_ascii_case(trimmed))
    {
        return two;
    }
    trimmed
        .chars()
        .find(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_uppercase().to_string())
        .unwrap_or_default()
}

pub fn parse(text: &str) -> Result<Pdb, String> {
    let mut pdb = Pdb::default();
    let mut serial_index = std::collections::HashMap::new();
    let mut seen_alt = std::collections::HashSet::new();
    let mut guessed: Vec<usize> = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let rec = col(line, 0, 6);
        match rec.trim_end() {
            "ATOM" | "HETATM" => {
                let alt = col(line, 16, 17);
                let name = col(line, 12, 16).to_string();
                let res_name = col(line, 17, 21).trim().to_string();
                let chain = col(line, 21, 22).trim().to_string();
                let res_seq: i32 = col(line, 22, 26)
                    .trim()
                    .parse()
                    .map_err(|_| format!("PDB line {}: bad residue number", ln + 1))?;
                let insertion = col(line, 26, 27).chars().next().unwrap_or(' ');
                if !alt.trim().is_empty() {
                    let key = (chain.clone(), res_seq, insertion, name.trim().to_string());
                    if !seen_alt.insert(key) {
                        continue; // keep the first alternate location only
                    }
                }
                let mut x = [0.0; 3];
                for (c, v) in x.iter_mut().enumerate() {
                    *v = col(line, 30 + 8 * c, 38 + 8 * c)
                        .trim()
                        .parse()
                        .map_err(|_| format!("PDB line {}: bad coordinate", ln + 1))?;
                }
                let el = col(line, 76, 78).trim();
                if el.is_empty() {
                    guessed.push(pdb.atoms.len());
                }
                let element = if el.is_empty() {
                    guess_element(&name, &res_name)
                } else {
                    let mut e = el.to_ascii_uppercase();
                    e.retain(|c| c.is_ascii_alphabetic());
                    e
                };
                let serial: i64 = col(line, 6, 11).trim().parse().unwrap_or(-1);
                if serial >= 0 {
                    serial_index.insert(serial, pdb.atoms.len());
                }
                pdb.atoms.push(PdbAtom {
                    serial,
                    name: name.trim().to_string(),
                    res_name,
                    chain,
                    res_seq,
                    insertion,
                    x,
                    element,
                    hetatm: rec.starts_with("HETATM"),
                });
            }
            "TER" => {
                if !pdb.atoms.is_empty() {
                    pdb.ter_after.push(pdb.atoms.len() - 1);
                }
            }
            "CRYST1" => {
                let mut c = [0.0; 6];
                for (k, v) in c.iter_mut().enumerate() {
                    let (a, b) = if k < 3 {
                        (6 + 9 * k, 15 + 9 * k)
                    } else {
                        (33 + 7 * (k - 3), 40 + 7 * (k - 3))
                    };
                    *v = col(line, a, b).trim().parse().unwrap_or(0.0);
                }
                pdb.cryst1 = Some(c);
            }
            "CONECT" => {
                let fields: Vec<i64> = (0..5)
                    .filter_map(|k| col(line, 6 + 5 * k, 11 + 5 * k).trim().parse().ok())
                    .collect();
                if let Some((&a, rest)) = fields.split_first() {
                    for &b in rest {
                        if let (Some(&i), Some(&j)) = (serial_index.get(&a), serial_index.get(&b))
                            && i != j
                        {
                            pdb.conect.push((i.min(j), i.max(j)));
                        }
                    }
                }
            }
            "ENDMDL" => break,
            _ => {}
        }
    }
    pdb.conect.sort_unstable();
    pdb.conect.dedup();
    // Without an element column, a two-letter element (ion) is only
    // plausible for a single-atom residue: in a residue of several atoms,
    // left-justified names such as "CA  " (Q-written PDBs) are carbon.
    let key = |a: &PdbAtom| (a.chain.clone(), a.res_seq, a.insertion, a.res_name.clone());
    let mut counts: std::collections::HashMap<_, usize> = std::collections::HashMap::new();
    for a in &pdb.atoms {
        *counts.entry(key(a)).or_insert(0) += 1;
    }
    for k in guessed {
        let a = &pdb.atoms[k];
        if a.element.len() == 2 && counts[&key(a)] > 1 {
            let first = a.element[..1].to_string();
            pdb.atoms[k].element = first;
        }
    }
    Ok(pdb)
}

/// Write atoms as PDB ATOM/HETATM records (names are placed PDB-style:
/// four-character names from column 13, shorter ones from column 14).
pub fn write(atoms: &[PdbAtom], ter_after: &[usize], cryst1: Option<[f64; 6]>) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    if let Some(c) = cryst1 {
        let _ = writeln!(
            out,
            "CRYST1{:9.3}{:9.3}{:9.3}{:7.2}{:7.2}{:7.2} P 1           1",
            c[0], c[1], c[2], c[3], c[4], c[5]
        );
    }
    for (k, a) in atoms.iter().enumerate() {
        let name = if a.name.len() >= 4 || a.element.len() == 2 {
            format!("{:<4}", a.name)
        } else {
            format!(" {:<3}", a.name)
        };
        let _ = writeln!(
            out,
            "{:<6}{:>5} {} {}{}{:>4}{}   {:8.3}{:8.3}{:8.3}{:6.2}{:6.2}          {:>2}",
            if a.hetatm { "HETATM" } else { "ATOM" },
            (k + 1) % 100_000,
            name,
            // Columns 18-21: three-letter names right-justified in 18-20,
            // four-letter names (NALA, CGLY, …) fill 18-21.
            if a.res_name.len() >= 4 {
                a.res_name.chars().take(4).collect::<String>()
            } else {
                format!("{:>3} ", a.res_name)
            },
            a.chain.chars().next().unwrap_or(' '),
            a.res_seq % 10_000,
            a.insertion,
            a.x[0],
            a.x[1],
            a.x[2],
            1.0,
            0.0,
            a.element
        );
        if ter_after.contains(&k) {
            let _ = writeln!(out, "TER");
        }
    }
    let _ = writeln!(out, "END");
    out
}

const SYMBOLS: [&str; 118] = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl",
    "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As",
    "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In",
    "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl",
    "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk",
    "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh",
    "Fl", "Mc", "Lv", "Ts", "Og",
];

/// Atomic number of an element symbol (case-insensitive).
pub fn atomic_number(symbol: &str) -> Option<u8> {
    let s = symbol.trim();
    SYMBOLS
        .iter()
        .position(|e| e.eq_ignore_ascii_case(s))
        .map(|p| p as u8 + 1)
}

pub fn element_symbol(z: u8) -> &'static str {
    SYMBOLS
        .get(usize::from(z).wrapping_sub(1))
        .copied()
        .unwrap_or("X")
}

/// Whether [`element_mass`] has a tabulated value for `z`.
pub fn element_mass_known(z: u8) -> bool {
    matches!(
        z,
        1 | 6 | 7 | 8 | 9 | 11 | 12 | 15 | 16 | 17 | 19 | 20 | 30 | 35 | 53
    )
}

/// Standard atomic weight (for OpenMM's improper tie-breaking only).
pub fn element_mass(z: u8) -> f64 {
    match z {
        1 => 1.008,
        6 => 12.011,
        7 => 14.007,
        8 => 15.999,
        9 => 18.998,
        11 => 22.990,
        12 => 24.305,
        15 => 30.974,
        16 => 32.06,
        17 => 35.45,
        19 => 39.098,
        20 => 40.078,
        30 => 65.38,
        35 => 79.904,
        53 => 126.90,
        _ => f64::from(z) * 2.0,
    }
}
