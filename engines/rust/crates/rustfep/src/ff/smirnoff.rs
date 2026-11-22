//! SMIRNOFF force fields (`.offxml`, OpenFF Sage and others) applied to
//! molecules with explicit hydrogens and Kekulé bond orders.
//!
//! Each handler assigns independently; within a handler the last matching
//! parameter wins for each interaction (SMIRNOFF specification,
//! "hierarchical"). Interaction keys follow the OpenFF toolkit: bonds and
//! constraints by atom pair, angles with the centre fixed, propers by the
//! tuple or its reverse, impropers by the central atom (`:2`) and the sorted
//! outer atoms. Impropers are emitted as OpenFF Interchange does: for a key
//! (c; p, q, r) the three evaluated dihedrals (c,p,q,r), (c,q,r,p),
//! (c,r,p,q), each with k/idivf (idivf defaults to 3).
//!
//! Charges: partial charges supplied with the molecule (SDF property
//! `atom.dprop.PartialCharge`) take precedence, as OpenFF's
//! `charge_from_molecules`; otherwise `LibraryCharges` must cover the whole
//! molecule (water, ions). AM1-BCC/NAGL charges are not computed.
//!
//! Supported handlers: Constraints, Bonds, Angles, ProperTorsions,
//! ImproperTorsions, vdW (Lennard-Jones 12-6, Lorentz–Berthelot),
//! Electrostatics, LibraryCharges, ToolkitAM1BCC/NAGLCharges (as markers).
//! Fractional bond orders, virtual sites, GBSA and charge increments are
//! rejected when they carry parameters.

use super::chem::Molecule;
use super::perception::Perception;
use super::smarts::Smarts;
use super::system::{Angle, Atom, Bond, Constraint, Residue, System, Torsion, TorsionTerm};
use super::units::convert;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
struct Param<T> {
    smirks: Smarts,
    id: String,
    data: T,
}

#[derive(Debug, Clone, Copy)]
struct BondP {
    length: f64,
    k: f64,
}

#[derive(Debug, Clone, Copy)]
struct AngleP {
    angle: f64,
    k: f64,
}

#[derive(Debug, Clone)]
struct TorsionP {
    /// (periodicity, phase °, k kcal/mol, idivf)
    terms: Vec<(u32, f64, f64, Option<f64>)>,
}

#[derive(Debug, Clone, Copy)]
struct VdwP {
    sigma: f64,
    epsilon: f64,
}

/// A loaded SMIRNOFF force field (one or more files, parameters appended
/// in file order).
#[derive(Debug, Clone, Default)]
pub struct SmirnoffForceField {
    constraints: Vec<Param<Option<f64>>>,
    bonds: Vec<Param<BondP>>,
    angles: Vec<Param<AngleP>>,
    propers: Vec<Param<TorsionP>>,
    impropers: Vec<Param<TorsionP>>,
    vdw: Vec<Param<VdwP>>,
    library_charges: Vec<Param<Vec<f64>>>,
    elec14: Option<f64>,
    vdw14: Option<f64>,
    proper_default_idivf: Option<f64>,
    improper_default_idivf: Option<f64>,
    /// "ToolkitAM1BCC", "NAGLCharges", … for error messages.
    pub charge_methods: Vec<String>,
    pub sources: Vec<String>,
}

fn attr<'a>(n: roxmltree::Node<'a, '_>, a: &str) -> Result<&'a str, String> {
    n.attribute(a)
        .ok_or_else(|| format!("<{}> lacks {a}", n.tag_name().name()))
}

fn qty(n: roxmltree::Node, a: &str, unit: &str) -> Result<f64, String> {
    convert(attr(n, a)?, unit).map_err(|e| format!("<{}> {a}: {e}", n.tag_name().name()))
}

fn plain(v: &str) -> Result<f64, String> {
    v.trim().parse().map_err(|_| format!("bad number '{v}'"))
}

fn idivf_default(n: roxmltree::Node) -> Result<Option<f64>, String> {
    match n.attribute("default_idivf") {
        None | Some("auto") => Ok(None),
        Some(v) => plain(v).map(Some),
    }
}

fn check_scales(n: roxmltree::Node) -> Result<f64, String> {
    let get = |a: &str, d: f64| n.attribute(a).map_or(Ok(d), plain);
    let (s12, s13, s15) = (
        get("scale12", 0.0)?,
        get("scale13", 0.0)?,
        get("scale15", 1.0)?,
    );
    if s12 != 0.0 || s13 != 0.0 || s15 != 1.0 {
        return Err(format!(
            "<{}> scale12/13/15 = {s12}/{s13}/{s15}; Q supports only 0/0/1",
            n.tag_name().name()
        ));
    }
    get("scale14", 0.5)
}

fn torsion_terms(n: roxmltree::Node) -> Result<TorsionP, String> {
    let mut terms = Vec::new();
    for i in 1.. {
        let Some(p) = n.attribute(format!("periodicity{i}").as_str()) else {
            break;
        };
        if n.attribute(format!("k{i}_bondorder1").as_str()).is_some() {
            return Err("fractional bond-order torsions are not supported".into());
        }
        let per = plain(p)?;
        if per < 1.0 || per.fract() != 0.0 {
            return Err(format!("periodicity{i} = {p}"));
        }
        let idivf = match n.attribute(format!("idivf{i}").as_str()) {
            Some(v) => Some(plain(v)?),
            None => None,
        };
        terms.push((
            per as u32,
            qty(n, &format!("phase{i}"), "degree")?,
            qty(n, &format!("k{i}"), "kilocalorie/mole")?,
            idivf,
        ));
    }
    if terms.is_empty() {
        return Err(format!(
            "torsion {} has no terms",
            n.attribute("id").unwrap_or("?")
        ));
    }
    Ok(TorsionP { terms })
}

impl SmirnoffForceField {
    /// Parse one or more `.offxml` texts (with names for messages).
    pub fn parse(files: &[(String, String)]) -> Result<SmirnoffForceField, String> {
        let mut ff = SmirnoffForceField::default();
        for (name, text) in files {
            let doc = roxmltree::Document::parse(text).map_err(|e| format!("{name}: {e}"))?;
            let root = doc.root_element();
            if !root.has_tag_name("SMIRNOFF") {
                return Err(format!(
                    "{name}: not a SMIRNOFF file (root <{}>)",
                    root.tag_name().name()
                ));
            }
            if let Some(m) = root.attribute("aromaticity_model")
                && m != "OEAroModel_MDL"
                && m != "MDL"
            {
                return Err(format!(
                    "{name}: aromaticity model {m} is not supported (MDL only)"
                ));
            }
            ff.sources.push(name.clone());
            for h in root.children().filter(|c| c.is_element()) {
                let tag = h.tag_name().name();
                let params = || h.children().filter(|c| c.is_element());
                let smirks = |p: roxmltree::Node| -> Result<(Smarts, String), String> {
                    let s = attr(p, "smirks")?;
                    let sm = Smarts::parse(s).map_err(|e| format!("{name}: SMIRKS {s}: {e}"))?;
                    Ok((sm, p.attribute("id").unwrap_or("").to_string()))
                };
                match tag {
                    "Author" | "Date" => {}
                    "Constraints" => {
                        for p in params() {
                            let (sm, id) = smirks(p)?;
                            let d = match p.attribute("distance") {
                                Some(_) => Some(qty(p, "distance", "angstrom")?),
                                None => None,
                            };
                            ff.constraints.push(Param {
                                smirks: sm,
                                id,
                                data: d,
                            });
                        }
                    }
                    "Bonds" => {
                        for p in params() {
                            let (sm, id) = smirks(p)?;
                            if p.attribute("k_bondorder1").is_some()
                                || p.attribute("length_bondorder1").is_some()
                            {
                                return Err(format!(
                                    "{name}: bond {id}: fractional bond orders are not supported"
                                ));
                            }
                            let data = BondP {
                                length: qty(p, "length", "angstrom")?,
                                k: qty(p, "k", "kilocalorie/mole/angstrom**2")?,
                            };
                            ff.bonds.push(Param {
                                smirks: sm,
                                id,
                                data,
                            });
                        }
                    }
                    "Angles" => {
                        for p in params() {
                            let (sm, id) = smirks(p)?;
                            let data = AngleP {
                                angle: qty(p, "angle", "degree")?,
                                k: qty(p, "k", "kilocalorie/mole/radian**2")?,
                            };
                            ff.angles.push(Param {
                                smirks: sm,
                                id,
                                data,
                            });
                        }
                    }
                    "ProperTorsions" | "ImproperTorsions" => {
                        if let Some(pot) = h.attribute("potential")
                            && pot != "k*(1+cos(periodicity*theta-phase))"
                        {
                            return Err(format!(
                                "{name}: torsion potential '{pot}' is not supported"
                            ));
                        }
                        let d = idivf_default(h)?;
                        for p in params() {
                            let (sm, id) = smirks(p)?;
                            let data =
                                torsion_terms(p).map_err(|e| format!("{name}: {id}: {e}"))?;
                            if tag == "ProperTorsions" {
                                ff.proper_default_idivf = d;
                                ff.propers.push(Param {
                                    smirks: sm,
                                    id,
                                    data,
                                });
                            } else {
                                ff.improper_default_idivf = d;
                                ff.impropers.push(Param {
                                    smirks: sm,
                                    id,
                                    data,
                                });
                            }
                        }
                    }
                    "vdW" => {
                        if let Some(pot) = h.attribute("potential")
                            && pot != "Lennard-Jones-12-6"
                        {
                            return Err(format!("{name}: vdW potential '{pot}' is not supported"));
                        }
                        if let Some(c) = h.attribute("combining_rules")
                            && c != "Lorentz-Berthelot"
                        {
                            return Err(format!("{name}: combining rule '{c}' is not supported"));
                        }
                        ff.vdw14 = Some(check_scales(h)?);
                        for p in params() {
                            let (sm, id) = smirks(p)?;
                            let epsilon = qty(p, "epsilon", "kilocalorie/mole")?;
                            let sigma = match (p.attribute("sigma"), p.attribute("rmin_half")) {
                                (Some(_), None) => qty(p, "sigma", "angstrom")?,
                                (None, Some(_)) => {
                                    qty(p, "rmin_half", "angstrom")? * 2.0 / 2f64.powf(1.0 / 6.0)
                                }
                                _ => {
                                    return Err(format!(
                                        "{name}: vdW {id}: need exactly one of sigma, rmin_half"
                                    ));
                                }
                            };
                            ff.vdw.push(Param {
                                smirks: sm,
                                id,
                                data: VdwP { sigma, epsilon },
                            });
                        }
                    }
                    "Electrostatics" => {
                        ff.elec14 = Some(check_scales(h)?);
                    }
                    "LibraryCharges" => {
                        for p in params() {
                            let (sm, id) = smirks(p)?;
                            let mut q = Vec::new();
                            for i in 1.. {
                                let k = format!("charge{i}");
                                if p.attribute(k.as_str()).is_none() {
                                    break;
                                }
                                q.push(qty(p, &k, "elementary_charge")?);
                            }
                            if q.len() != sm.n_tagged() {
                                return Err(format!(
                                    "{name}: library charge {id}: {} charges for {} tagged atoms",
                                    q.len(),
                                    sm.n_tagged()
                                ));
                            }
                            ff.library_charges.push(Param {
                                smirks: sm,
                                id,
                                data: q,
                            });
                        }
                    }
                    "ToolkitAM1BCC" | "NAGLCharges" => ff.charge_methods.push(tag.to_string()),
                    "ChargeIncrementModel" | "VirtualSites" | "GBSA" => {
                        if params().next().is_some() {
                            return Err(format!("{name}: <{tag}> is not supported"));
                        }
                        if tag == "ChargeIncrementModel" {
                            ff.charge_methods.push(tag.to_string());
                        }
                    }
                    other => return Err(format!("{name}: unknown SMIRNOFF section <{other}>")),
                }
            }
        }
        Ok(ff)
    }
}

/// OpenMM's element masses (what OpenFF Interchange writes).
pub fn openmm_mass(z: u8) -> Result<f64, String> {
    Ok(match z {
        1 => 1.007947,
        2 => 4.003,
        3 => 6.9412,
        4 => 9.0121823,
        5 => 10.8117,
        6 => 12.01078,
        7 => 14.00672,
        8 => 15.99943,
        9 => 18.99840325,
        10 => 20.17976,
        11 => 22.989769282,
        12 => 24.30506,
        13 => 26.98153868,
        14 => 28.08553,
        15 => 30.9737622,
        16 => 32.0655,
        17 => 35.4532,
        18 => 39.9481,
        19 => 39.09831,
        20 => 40.0784,
        21 => 44.9559126,
        22 => 47.8671,
        23 => 50.94151,
        24 => 51.99616,
        25 => 54.9380455,
        26 => 55.8452,
        27 => 58.9331955,
        28 => 58.69342,
        29 => 63.5463,
        30 => 65.4094,
        31 => 69.7231,
        32 => 72.641,
        33 => 74.921602,
        34 => 78.963,
        35 => 79.9041,
        36 => 83.7982,
        37 => 85.46783,
        38 => 87.621,
        39 => 88.905852,
        40 => 91.2242,
        41 => 92.906382,
        42 => 95.942,
        43 => 98.0,
        44 => 101.072,
        45 => 102.905502,
        46 => 106.421,
        47 => 107.86822,
        48 => 112.4118,
        49 => 114.8183,
        50 => 118.7107,
        51 => 121.7601,
        52 => 127.603,
        53 => 126.904473,
        54 => 131.2936,
        55 => 132.90545192,
        56 => 137.3277,
        57 => 138.905477,
        58 => 140.1161,
        59 => 140.907652,
        60 => 144.2423,
        61 => 145.0,
        62 => 150.362,
        63 => 151.9641,
        64 => 157.253,
        65 => 158.925352,
        66 => 162.5001,
        67 => 164.930322,
        68 => 167.2593,
        69 => 168.934212,
        70 => 173.043,
        71 => 174.9671,
        72 => 178.492,
        73 => 180.947882,
        74 => 183.841,
        75 => 186.2071,
        76 => 190.233,
        77 => 192.2173,
        78 => 195.0849,
        79 => 196.9665694,
        80 => 200.592,
        81 => 204.38332,
        82 => 207.21,
        83 => 208.980401,
        84 => 209.0,
        85 => 210.0,
        86 => 222.018,
        87 => 223.0,
        88 => 226.0,
        89 => 227.0,
        90 => 232.038062,
        91 => 231.035882,
        92 => 238.028913,
        93 => 237.0,
        94 => 244.0,
        95 => 243.0,
        96 => 247.0,
        97 => 247.0,
        98 => 251.0,
        99 => 252.0,
        100 => 257.0,
        101 => 258.0,
        102 => 259.0,
        103 => 262.0,
        104 => 261.0,
        105 => 262.0,
        106 => 266.0,
        107 => 264.0,
        108 => 269.0,
        109 => 268.0,
        110 => 281.0,
        111 => 272.0,
        112 => 285.0,
        113 => 284.0,
        114 => 289.0,
        115 => 288.0,
        116 => 292.0,

        _ => return Err(format!("no mass for element {z}")),
    })
}

/// Parameter ids assigned to each interaction, keyed as the OpenFF toolkit
/// keys them (for comparison with `ForceField.label_molecules`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Labels {
    pub handlers: BTreeMap<String, BTreeMap<Vec<usize>, String>>,
}

/// Last-match-wins assignment: key → (parameter index, tagged atoms).
fn assign<T>(
    params: &[Param<T>],
    mol: &Molecule,
    p: &Perception,
    key: impl Fn(&[usize]) -> Vec<usize>,
) -> BTreeMap<Vec<usize>, (usize, Vec<usize>)> {
    let mut out = BTreeMap::new();
    for (k, par) in params.iter().enumerate() {
        for m in par.smirks.tagged_matches(mol, p) {
            out.insert(key(&m), (k, m));
        }
    }
    out
}

fn pair_key(m: &[usize]) -> Vec<usize> {
    vec![m[0].min(m[1]), m[0].max(m[1])]
}
fn angle_key(m: &[usize]) -> Vec<usize> {
    if m[0] < m[2] {
        m.to_vec()
    } else {
        vec![m[2], m[1], m[0]]
    }
}
fn proper_key(m: &[usize]) -> Vec<usize> {
    if m[0] < m[3] {
        m.to_vec()
    } else {
        vec![m[3], m[2], m[1], m[0]]
    }
}
fn improper_key(m: &[usize]) -> Vec<usize> {
    let mut outer = [m[0], m[2], m[3]];
    outer.sort_unstable();
    vec![outer[0], m[1], outer[1], outer[2]]
}

type Assigned = BTreeMap<Vec<usize>, (usize, Vec<usize>)>;

struct Matches {
    bonds: Assigned,
    angles: Assigned,
    propers: Assigned,
    impropers: Assigned,
    vdw: Assigned,
    constraints: Assigned,
    labels: Labels,
}

/// Parameter ids per interaction, as `ForceField.label_molecules` reports
/// them (no coverage requirement).
pub fn label(ff: &SmirnoffForceField, mol: &Molecule) -> Labels {
    matches(ff, mol, &Perception::new(mol)).labels
}

fn matches(ff: &SmirnoffForceField, mol: &Molecule, p: &Perception) -> Matches {
    let mut labels = Labels::default();
    let mut lab = |h: &str,
                   map: &BTreeMap<Vec<usize>, (usize, Vec<usize>)>,
                   ids: &dyn Fn(usize) -> String| {
        labels.handlers.insert(
            h.to_string(),
            map.iter().map(|(k, (i, _))| (k.clone(), ids(*i))).collect(),
        );
    };
    let bonds = assign(&ff.bonds, mol, p, pair_key);
    lab("Bonds", &bonds, &|i| ff.bonds[i].id.clone());
    let angles = assign(&ff.angles, mol, p, angle_key);
    lab("Angles", &angles, &|i| ff.angles[i].id.clone());
    let propers = assign(&ff.propers, mol, p, proper_key);
    lab("ProperTorsions", &propers, &|i| ff.propers[i].id.clone());
    let impropers = assign(&ff.impropers, mol, p, improper_key);
    lab("ImproperTorsions", &impropers, &|i| {
        ff.impropers[i].id.clone()
    });
    let vdw = assign(&ff.vdw, mol, p, |m| vec![m[0]]);
    lab("vdW", &vdw, &|i| ff.vdw[i].id.clone());
    let constraints = assign(&ff.constraints, mol, p, pair_key);
    lab("Constraints", &constraints, &|i| {
        ff.constraints[i].id.clone()
    });
    Matches {
        bonds,
        angles,
        propers,
        impropers,
        vdw,
        constraints,
        labels,
    }
}

/// Parameterise one molecule. `residue_name` names its single residue.
pub fn parameterize(
    ff: &SmirnoffForceField,
    mol: &Molecule,
    residue_name: &str,
) -> Result<(System, Labels), String> {
    let p = Perception::new(mol);
    let n = mol.atoms.len();
    let what = if mol.name.is_empty() {
        "molecule".to_string()
    } else {
        format!("molecule '{}'", mol.name)
    };
    let Matches {
        bonds,
        angles,
        propers,
        impropers,
        vdw,
        constraints,
        labels,
    } = matches(ff, mol, &p);
    let mut nb = vec![Vec::new(); n];
    for b in &mol.bonds {
        nb[b.i].push(b.j);
        nb[b.j].push(b.i);
    }

    let mut sys = System {
        coulomb14_scale: ff
            .elec14
            .ok_or("force field has no Electrostatics section")?,
        lj14_scale: ff.vdw14.ok_or("force field has no vdW section")?,
        molecules: vec![0],
        coords: mol.coords.clone(),
        sources: ff.sources.clone(),
        residues: vec![Residue {
            name: residue_name.to_string(),
            number: 1,
            chain: String::new(),
            start: 0,
        }],
        ..System::default()
    };
    // Charges.
    let charges: Vec<f64> = if let Some(q) = &mol.partial_charges {
        if q.len() != n {
            return Err(format!("{what}: {} partial charges for {n} atoms", q.len()));
        }
        q.clone()
    } else {
        let mut q = vec![None; n];
        for par in &ff.library_charges {
            for m in par.smirks.tagged_matches(mol, &p) {
                for (a, c) in m.iter().zip(&par.data) {
                    q[*a] = Some(*c);
                }
            }
        }
        if q.iter().any(Option::is_none) {
            let methods = if ff.charge_methods.is_empty() {
                "a charge model".to_string()
            } else {
                ff.charge_methods.join("/")
            };
            return Err(format!(
                "{what}: library charges do not cover the molecule and rustFEP does not compute {methods} charges; \
                 supply partial charges in the SDF (property atom.dprop.PartialCharge)"
            ));
        }
        q.into_iter().map(Option::unwrap).collect()
    };
    for (a, atom) in mol.atoms.iter().enumerate() {
        let (pi, _) = vdw.get(&vec![a]).ok_or_else(|| {
            format!(
                "{what}: no vdW parameter for atom {} ({})",
                a + 1,
                atom.name
            )
        })?;
        let v = ff.vdw[*pi].data;
        sys.atoms.push(Atom {
            name: atom.name.clone(),
            element: atom.element,
            mass: openmm_mass(atom.element)?,
            charge: charges[a],
            sigma: v.sigma,
            epsilon: v.epsilon,
            type_name: ff.vdw[*pi].id.clone(),
            residue: 0,
        });
    }
    // Bonds: every chemical bond needs a parameter.
    for b in &mol.bonds {
        let key = pair_key(&[b.i, b.j]);
        let (pi, _) = bonds.get(&key).ok_or_else(|| {
            format!(
                "{what}: no bond parameter for atoms {} {}",
                b.i + 1,
                b.j + 1
            )
        })?;
        let d = ff.bonds[*pi].data;
        sys.bonds.push(Bond {
            i: key[0],
            j: key[1],
            k: d.k,
            r0: d.length,
            id: ff.bonds[*pi].id.clone(),
        });
    }
    for (j, bonded) in nb.iter().enumerate() {
        for (x, &i) in bonded.iter().enumerate() {
            for &k in &bonded[x + 1..] {
                let key = angle_key(&[i, j, k]);
                let (pi, _) = angles.get(&key).ok_or_else(|| {
                    format!(
                        "{what}: no angle parameter for atoms {} {} {}",
                        i + 1,
                        j + 1,
                        k + 1
                    )
                })?;
                let d = ff.angles[*pi].data;
                sys.angles.push(Angle {
                    i: key[0],
                    j,
                    k_atom: key[2],
                    k: d.k,
                    theta0: d.angle,
                    id: ff.angles[*pi].id.clone(),
                });
            }
        }
    }
    // Propers over every bonded path i-j-k-l.
    let mut paths = std::collections::BTreeSet::new();
    for b in &mol.bonds {
        for &i in &nb[b.i] {
            for &l in &nb[b.j] {
                if i != b.j && l != b.i && i != l {
                    paths.insert(proper_key(&[i, b.i, b.j, l]));
                }
            }
        }
    }
    for key in paths {
        let (pi, _) = propers.get(&key).ok_or_else(|| {
            format!(
                "{what}: no proper torsion parameter for atoms {:?}",
                key.iter().map(|a| a + 1).collect::<Vec<_>>()
            )
        })?;
        let par = &ff.propers[*pi];
        let mut terms = Vec::new();
        for &(per, phase, k, idivf) in &par.data.terms {
            let d = match idivf.or(ff.proper_default_idivf) {
                Some(d) => d,
                None => {
                    // SMIRNOFF "auto": (deg(j) - 1)(deg(k) - 1) is not what
                    // the toolkit implements; Sage always gives idivf.
                    return Err(format!(
                        "{what}: proper {} relies on default_idivf=\"auto\" (unsupported)",
                        par.id
                    ));
                }
            };
            terms.push(TorsionTerm {
                periodicity: per,
                phase,
                k: k / d,
            });
        }
        sys.propers.push(Torsion {
            atoms: [key[0], key[1], key[2], key[3]],
            terms,
            id: par.id.clone(),
        });
    }
    // Impropers: trefoil around the centre.
    for (key, (pi, _)) in &impropers {
        let par = &ff.impropers[*pi];
        let (c, pp, q, r) = (key[1], key[0], key[2], key[3]);
        let mut terms = Vec::new();
        for &(per, phase, k, idivf) in &par.data.terms {
            let d = idivf.or(ff.improper_default_idivf).unwrap_or(3.0);
            terms.push(TorsionTerm {
                periodicity: per,
                phase,
                k: k / d,
            });
        }
        for atoms in [[c, pp, q, r], [c, q, r, pp], [c, r, pp, q]] {
            sys.impropers.push(Torsion {
                atoms,
                terms: terms.clone(),
                id: par.id.clone(),
            });
        }
    }
    // Constraints (kept for information; Q uses its SHAKE settings).
    for (key, (pi, _)) in &constraints {
        let par = &ff.constraints[*pi];
        let distance = match par.data {
            Some(d) => d,
            None => sys
                .bonds
                .iter()
                .find(|b| b.i == key[0] && b.j == key[1])
                .map(|b| b.r0)
                .ok_or_else(|| {
                    format!(
                        "{what}: constraint {} on a pair without bond length",
                        par.id
                    )
                })?,
        };
        sys.constraints.push(Constraint {
            i: key[0],
            j: key[1],
            distance,
            id: par.id.clone(),
        });
    }
    Ok((sys, labels))
}
