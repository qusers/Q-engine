//! MDL V2000 molfile / SD file reader.
//!
//! Reads atoms, Kekulé bonds (orders 1-3), formal charges (`M  CHG`, or the
//! atom-block charge field when no `M  CHG` line is present), coordinates,
//! the record name and partial charges from the SD property
//! `atom.dprop.PartialCharge` (space separated, the OpenFF/RDKit convention).
//! Aromatic bond order 4 is rejected: force-field assignment needs a Kekulé
//! structure, from which aromaticity is perceived ([`super::perception`]).

use super::chem::{Atom, Bond, Molecule, atomic_number, element_symbol};

const PARTIAL_CHARGE_PROPERTY: &str = "atom.dprop.PartialCharge";

/// Parse every record of an SD file (or a single molfile).
pub fn read_sdf(text: &str) -> Result<Vec<Molecule>, String> {
    let lines: Vec<&str> = text.lines().map(|l| l.trim_end_matches('\r')).collect();
    let mut molecules = Vec::new();
    let mut start = 0;
    while start < lines.len() {
        // Skip blank lines between records (and at the end of the file).
        if lines[start..].iter().all(|l| l.trim().is_empty()) {
            break;
        }
        let end = lines[start..]
            .iter()
            .position(|l| l.starts_with("$$$$"))
            .map_or(lines.len(), |k| start + k);
        let record = molecules.len() + 1;
        let molecule =
            read_record(&lines[start..end]).map_err(|e| format!("SD record {record}: {e}"))?;
        molecules.push(molecule);
        start = end + 1;
    }
    Ok(molecules)
}

/// Fixed-width field `[a, b)` of a line, trimmed; empty if the line is short.
fn field(line: &str, a: usize, b: usize) -> &str {
    let b = b.min(line.len());
    if a >= b {
        return "";
    }
    line.get(a..b).unwrap_or("").trim()
}

fn parse_int(text: &str, what: &str) -> Result<i64, String> {
    text.trim()
        .parse()
        .map_err(|_| format!("invalid {what} {text:?}"))
}

fn read_record(lines: &[&str]) -> Result<Molecule, String> {
    if lines.len() < 4 {
        return Err("truncated header".into());
    }
    let name = lines[0].trim().to_string();
    let counts = lines[3];
    if counts.contains("V3000") {
        return read_v3000(name, &lines[4..]);
    }
    let n_atoms = parse_int(field(counts, 0, 3), "atom count")? as usize;
    let n_bonds = parse_int(field(counts, 3, 6), "bond count")? as usize;
    if lines.len() < 4 + n_atoms + n_bonds {
        return Err("truncated atom or bond block".into());
    }

    let mut atoms = Vec::with_capacity(n_atoms);
    let mut coords = Vec::with_capacity(n_atoms);
    let mut block_charges = Vec::with_capacity(n_atoms);
    let mut per_element = [0usize; 256];
    for (k, line) in lines[4..4 + n_atoms].iter().enumerate() {
        let mut xyz = [0.0; 3];
        for (d, value) in xyz.iter_mut().enumerate() {
            let text = field(line, 10 * d, 10 * d + 10);
            *value = text
                .parse()
                .map_err(|_| format!("atom {}: invalid coordinate {text:?}", k + 1))?;
        }
        let symbol = field(line, 31, 34);
        let element = atomic_number(symbol)
            .ok_or_else(|| format!("atom {}: unknown element {symbol:?}", k + 1))?;
        // Atom-block charge code: 1..3 = +3..+1, 4 = doublet radical, 5..7 = -1..-3.
        let code = field(line, 36, 39);
        let charge = match if code.is_empty() {
            0
        } else {
            parse_int(code, "charge code")?
        } {
            0 | 4 => 0,
            c @ 1..=3 => 4 - c as i8,
            c @ 5..=7 => 4 - c as i8,
            c => return Err(format!("atom {}: invalid charge code {c}", k + 1)),
        };
        per_element[element as usize] += 1;
        atoms.push(Atom {
            element,
            formal_charge: 0,
            name: format!(
                "{}{}",
                element_symbol(element),
                per_element[element as usize]
            ),
        });
        coords.push(xyz);
        block_charges.push(charge);
    }

    let mut bonds = Vec::with_capacity(n_bonds);
    for (k, line) in lines[4 + n_atoms..4 + n_atoms + n_bonds].iter().enumerate() {
        let i = parse_int(field(line, 0, 3), "bond atom")?;
        let j = parse_int(field(line, 3, 6), "bond atom")?;
        let order = parse_int(field(line, 6, 9), "bond order")?;
        if i < 1 || j < 1 || i as usize > n_atoms || j as usize > n_atoms || i == j {
            return Err(format!("bond {}: invalid atoms {i} {j}", k + 1));
        }
        let order = match order {
            1..=3 => order as u8,
            4 => {
                return Err(format!(
                    "bond {}: aromatic bond order 4; the input must be Kekulé \
                     (e.g. RDKit Chem.Kekulize(mol, clearAromaticFlags=True))",
                    k + 1
                ));
            }
            o => return Err(format!("bond {}: unsupported bond order {o}", k + 1)),
        };
        bonds.push(Bond {
            i: i as usize - 1,
            j: j as usize - 1,
            order,
        });
    }

    // Properties block up to `M  END`, then SD data items.
    let mut rest = lines[4 + n_atoms + n_bonds..].iter();
    let mut charges: Option<Vec<i8>> = None;
    let mut ended = false;
    for line in rest.by_ref() {
        if line.starts_with("M  END") {
            ended = true;
            break;
        }
        if let Some(body) = line.strip_prefix("M  CHG") {
            let values: Vec<&str> = body.split_whitespace().collect();
            let count = parse_int(values.first().copied().unwrap_or(""), "M  CHG count")?;
            if values.len() != 1 + 2 * count as usize {
                return Err(format!("malformed M  CHG line {line:?}"));
            }
            let charges = charges.get_or_insert_with(|| vec![0; n_atoms]);
            for pair in values[1..].chunks(2) {
                let atom = parse_int(pair[0], "M  CHG atom")?;
                if atom < 1 || atom as usize > n_atoms {
                    return Err(format!("M  CHG atom {atom} out of range"));
                }
                charges[atom as usize - 1] = parse_int(pair[1], "M  CHG charge")? as i8;
            }
        }
    }
    if !ended {
        return Err("missing M  END".into());
    }
    // An M  CHG line supersedes every atom-block charge (MDL convention).
    for (atom, q) in atoms.iter_mut().zip(charges.unwrap_or(block_charges)) {
        atom.formal_charge = q;
    }

    let rest: Vec<&str> = rest.copied().collect();
    let partial_charges = sd_partial_charges(&rest, n_atoms)?;

    Ok(Molecule {
        name,
        atoms,
        bonds,
        coords,
        partial_charges,
    })
}

/// The `atom.dprop.PartialCharge` SD data item, if present.
fn sd_partial_charges(lines: &[&str], n_atoms: usize) -> Result<Option<Vec<f64>>, String> {
    let mut partial_charges = None;
    let mut rest = lines.iter().peekable();
    while let Some(line) = rest.next() {
        let Some(header) = line.strip_prefix('>') else {
            continue;
        };
        let key = header
            .split('<')
            .nth(1)
            .and_then(|s| s.split('>').next())
            .unwrap_or("");
        let mut value = String::new();
        while let Some(line) = rest.peek() {
            if line.trim().is_empty() {
                break;
            }
            value.push_str(line);
            value.push(' ');
            rest.next();
        }
        if key == PARTIAL_CHARGE_PROPERTY {
            let q: Vec<f64> = value
                .split_whitespace()
                .map(|t| {
                    t.parse()
                        .map_err(|_| format!("invalid partial charge {t:?}"))
                })
                .collect::<Result<_, _>>()?;
            if q.len() != n_atoms {
                return Err(format!(
                    "{PARTIAL_CHARGE_PROPERTY} has {} values for {n_atoms} atoms",
                    q.len()
                ));
            }
            partial_charges = Some(q);
        }
    }

    Ok(partial_charges)
}

/// A V3000 connection table (`M  V30` lines; continuation lines end in
/// `-`), as RDKit writes for more than 999 atoms. Atoms: element,
/// coordinates and `CHG=`; bonds: orders 1-3.
fn read_v3000(name: String, lines: &[&str]) -> Result<Molecule, String> {
    let mut logical: Vec<String> = Vec::new();
    let mut end = None;
    let mut pending = String::new();
    for (k, line) in lines.iter().enumerate() {
        if line.starts_with("M  END") {
            end = Some(k + 1);
            break;
        }
        let Some(body) = line.strip_prefix("M  V30 ") else {
            continue;
        };
        pending.push_str(body.trim_end());
        if pending.ends_with('-') {
            pending.pop();
            continue;
        }
        logical.push(std::mem::take(&mut pending));
    }
    let end = end.ok_or("missing M  END")?;
    let mut section = "";
    let (mut atoms, mut coords, mut bonds) = (Vec::new(), Vec::new(), Vec::new());
    let mut index = std::collections::HashMap::new();
    let mut per_element = [0usize; 256];
    for l in &logical {
        let t = l.trim();
        if let Some(sec) = t.strip_prefix("BEGIN ") {
            section = if sec.starts_with("ATOM") {
                "atom"
            } else if sec.starts_with("BOND") {
                "bond"
            } else {
                ""
            };
            continue;
        }
        if t.starts_with("END ") {
            section = "";
            continue;
        }
        let f: Vec<&str> = t.split_whitespace().collect();
        match section {
            "atom" => {
                if f.len() < 6 {
                    return Err(format!("V3000 atom line {t:?}"));
                }
                let element =
                    atomic_number(f[1]).ok_or_else(|| format!("unknown element {:?}", f[1]))?;
                let mut xyz = [0.0; 3];
                for d in 0..3 {
                    xyz[d] = f[2 + d]
                        .parse()
                        .map_err(|_| format!("V3000 coordinate in {t:?}"))?;
                }
                let charge = f[6..]
                    .iter()
                    .find_map(|kv| kv.strip_prefix("CHG="))
                    .map_or(Ok(0), |v| {
                        v.parse::<i8>()
                            .map_err(|_| format!("V3000 charge in {t:?}"))
                    })?;
                index.insert(f[0].to_string(), atoms.len());
                per_element[element as usize] += 1;
                atoms.push(Atom {
                    element,
                    formal_charge: charge,
                    name: format!(
                        "{}{}",
                        element_symbol(element),
                        per_element[element as usize]
                    ),
                });
                coords.push(xyz);
            }
            "bond" => {
                if f.len() < 4 {
                    return Err(format!("V3000 bond line {t:?}"));
                }
                let order: u8 = match f[1] {
                    "1" => 1,
                    "2" => 2,
                    "3" => 3,
                    "4" => return Err("aromatic bond order 4; the input must be Kekulé".into()),
                    o => return Err(format!("unsupported bond order {o}")),
                };
                let at = |s: &str| {
                    index
                        .get(s)
                        .copied()
                        .ok_or_else(|| format!("V3000 bond to unknown atom {s}"))
                };
                bonds.push(Bond {
                    i: at(f[2])?,
                    j: at(f[3])?,
                    order,
                });
            }
            _ => {}
        }
    }
    let n_atoms = atoms.len();
    let partial_charges = sd_partial_charges(&lines[end..], n_atoms)?;
    Ok(Molecule {
        name,
        atoms,
        bonds,
        coords,
        partial_charges,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const WATER_ACETATE: &str = "water
  test

  3  2  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
    0.9572    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
   -0.2400    0.9266    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  1  3  1  0
M  END
> <atom.dprop.PartialCharge>
-0.834 0.417 0.417

$$$$
formate
  test

  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
    1.2000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
   -0.6000    1.0000    0.0000 O   0  5  0  0  0  0  0  0  0  0  0  0
   -0.6000   -1.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  2  0
  1  3  1  0
  1  4  1  0
M  END
$$$$
";

    #[test]
    fn reads_records_charges_and_names() {
        let mols = read_sdf(WATER_ACETATE).unwrap();
        assert_eq!(mols.len(), 2);
        assert_eq!(mols[0].name, "water");
        assert_eq!(mols[0].atoms[2].name, "H2");
        assert_eq!(
            mols[0].partial_charges.as_deref(),
            Some(&[-0.834, 0.417, 0.417][..])
        );
        assert_eq!(mols[0].coords[1], [0.9572, 0.0, 0.0]);
        assert_eq!(
            mols[1].atoms[2].formal_charge, -1,
            "atom-block charge code 5"
        );
        assert_eq!(
            mols[1].bonds[0],
            Bond {
                i: 0,
                j: 1,
                order: 2
            }
        );
        assert!(mols[1].partial_charges.is_none());
    }

    #[test]
    fn m_chg_supersedes_atom_block_charges() {
        let text = WATER_ACETATE
            .split("$$$$\n")
            .nth(1)
            .unwrap()
            .replace("M  END", "M  CHG  1   2   1\nM  END");
        let mol = &read_sdf(&text).unwrap()[0];
        let q: Vec<i8> = mol.atoms.iter().map(|a| a.formal_charge).collect();
        assert_eq!(q, [0, 1, 0, 0]);
    }

    #[test]
    fn rejects_aromatic_bonds_reads_v3000() {
        let text = WATER_ACETATE.replacen("  1  2  1  0", "  1  2  4  0", 1);
        assert!(read_sdf(&text).unwrap_err().contains("Kekulé"));
        let v3000 = "w\n  t\n\n  0  0  0     0  0            999 V3000\nM  V30 BEGIN CTAB\nM  V30 COUNTS 3 2 0 0 0\nM  V30 BEGIN ATOM\nM  V30 1 O 0 0 0 0 CHG=-1\nM  V30 2 H 0.96 0 0 0\nM  V30 3 C -0.24 0.93 -\nM  V30 0 0\nM  V30 END ATOM\nM  V30 BEGIN BOND\nM  V30 1 1 1 2\nM  V30 2 1 1 3\nM  V30 END BOND\nM  V30 END CTAB\nM  END\n$$$$\n";
        let m = &read_sdf(v3000).unwrap()[0];
        assert_eq!(m.atoms.len(), 3);
        assert_eq!(m.atoms[0].formal_charge, -1);
        assert_eq!(m.bonds.len(), 2);
        assert!((m.coords[2][1] - 0.93).abs() < 1e-12);
        let text = WATER_ACETATE.replacen("-0.834 0.417 0.417", "-0.834 0.417", 1);
        assert!(read_sdf(&text).unwrap_err().contains("PartialCharge"));
    }
}
