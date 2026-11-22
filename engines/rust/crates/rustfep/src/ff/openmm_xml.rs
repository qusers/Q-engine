//! OpenMM ForceField XML (e.g. `amber14/protein.ff14SB.xml`,
//! `amber14/tip3p.xml`) applied to a PDB.
//!
//! Residues are recognised by their bond graph, as OpenMM does: each PDB
//! residue is matched to the template with the same elements, internal
//! bonds and number of external bonds per atom. Bonds come from the
//! coordinates (and CONECT), not from atom names, so wrongly named atoms
//! and generic residue names (HIS for HID/HIE/HIP, CYS for CYX, ALA for an
//! N-terminal NALA) are recognised; matched atoms and residues take the
//! template's names. Parameter assignment follows OpenMM 8.4's generators
//! (`forcefield.py`): first matching bond/angle definition, specific proper
//! torsions before wildcard ones, impropers per centre with OpenMM's
//! `ordering` rules and its per-type-signature cache.
//!
//! Supported: `AtomTypes`, `Residues` (`Atom`, `Bond`, `ExternalBond`,
//! `override`), `HarmonicBondForce`, `HarmonicAngleForce`,
//! `PeriodicTorsionForce` (`Proper`, `Improper`, `ordering`),
//! `NonbondedForce` (with `UseAttributeFromResidue`), `Include`. Anything
//! else that would change the energy (patches, virtual sites, CMAP, custom
//! forces, scripts) is rejected.

use super::openmm_system::skeleton;
use super::pdb::{Pdb, atomic_number};
use super::system::{Angle, Bond, System, Torsion, TorsionTerm};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

const KJ: f64 = 1.0 / 4.184;

#[derive(Debug, Clone)]
struct AtomTypeDef {
    name: String,
    class: String,
    element: Option<u8>,
    mass: f64,
}

#[derive(Debug, Clone)]
struct TemplateAtom {
    name: String,
    typ: usize,
    charge: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct Template {
    pub name: String,
    override_level: i32,
    atoms: Vec<TemplateAtom>,
    bonds: Vec<(usize, usize)>,
    external: Vec<usize>,
}

/// Atom-type set of one position of a parameter definition.
#[derive(Debug, Clone, PartialEq)]
struct TypeSet {
    members: Vec<bool>,
    wildcard: bool,
}

impl TypeSet {
    fn has(&self, t: usize) -> bool {
        self.members[t]
    }
}

#[derive(Debug, Clone)]
struct BondDef {
    t: [TypeSet; 2],
    length: f64,
    k: f64,
}

#[derive(Debug, Clone)]
struct AngleDef {
    t: [TypeSet; 3],
    angle: f64,
    k: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Ordering {
    Default,
    Charmm,
    Amber,
    Smirnoff,
}

#[derive(Debug, Clone)]
struct TorsionDef {
    t: [TypeSet; 4],
    terms: Vec<TorsionTerm>,
    ordering: Ordering,
}

impl TorsionDef {
    fn has_wildcard(&self) -> bool {
        self.t.iter().any(|s| s.wildcard)
    }
}

/// A loaded OpenMM ForceField (one or more XML files).
#[derive(Debug, Clone, Default)]
pub struct ForceFieldXml {
    types: Vec<AtomTypeDef>,
    type_index: HashMap<String, usize>,
    pub templates: Vec<Template>,
    bonds: Vec<BondDef>,
    angles: Vec<AngleDef>,
    propers: Vec<TorsionDef>,
    impropers: Vec<TorsionDef>,
    nb_type: HashMap<usize, (Option<f64>, f64, f64)>,
    charge_from_residue: bool,
    scales: Option<(f64, f64)>,
    pub sources: Vec<String>,
}

fn num(n: roxmltree::Node, a: &str) -> Result<f64, String> {
    let v = n
        .attribute(a)
        .ok_or_else(|| format!("<{}> lacks {a}", n.tag_name().name()))?;
    v.trim()
        .parse()
        .map_err(|_| format!("<{}> {a}: bad number '{v}'", n.tag_name().name()))
}

/// Resolve an `<Include file=…>` or a force-field name: as given, relative
/// to `base`, then in each search directory.
fn resolve(name: &str, base: Option<&Path>, search: &[PathBuf]) -> Option<PathBuf> {
    let p = Path::new(name);
    if p.is_file() {
        return Some(p.to_path_buf());
    }
    if let Some(b) = base
        && b.join(p).is_file()
    {
        return Some(b.join(p));
    }
    search.iter().map(|d| d.join(p)).find(|q| q.is_file())
}

impl ForceFieldXml {
    /// Load the files (paths or names under `search`), resolving `Include`.
    pub fn load(files: &[String], search: &[PathBuf]) -> Result<ForceFieldXml, String> {
        let mut texts: Vec<(PathBuf, String)> = Vec::new();
        let mut queue: Vec<(String, Option<PathBuf>)> =
            files.iter().map(|f| (f.clone(), None)).collect();
        let mut seen = HashSet::new();
        while let Some((name, base)) = queue.pop() {
            let path = resolve(&name, base.as_deref(), search)
                .ok_or_else(|| format!("force-field file '{name}' not found"))?;
            let canon = path.canonicalize().unwrap_or(path.clone());
            if !seen.insert(canon) {
                continue;
            }
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let doc = roxmltree::Document::parse(&text)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let dir = path.parent().map(Path::to_path_buf);
            for inc in doc
                .root_element()
                .children()
                .filter(|c| c.has_tag_name("Include"))
            {
                if let Some(f) = inc.attribute("file") {
                    queue.push((f.to_string(), dir.clone()));
                }
            }
            texts.push((path, text));
        }
        // Includes are loaded before the including file, as OpenMM does.
        texts.reverse();
        let docs: Vec<(PathBuf, roxmltree::Document)> = texts
            .iter()
            .map(|(p, t)| (p.clone(), roxmltree::Document::parse(t).unwrap()))
            .collect();
        let mut ff = ForceFieldXml::default();
        // Pass 1: atom types from every file.
        for (path, doc) in &docs {
            ff.sources.push(path.display().to_string());
            let root = doc.root_element();
            if !root.has_tag_name("ForceField") {
                return Err(format!(
                    "{}: not an OpenMM <ForceField> file",
                    path.display()
                ));
            }
            for t in root
                .children()
                .filter(|c| c.has_tag_name("AtomTypes"))
                .flat_map(|g| g.children().filter(|c| c.has_tag_name("Type")))
            {
                let name = t
                    .attribute("name")
                    .ok_or("<Type> without name")?
                    .to_string();
                if ff.type_index.contains_key(&name) {
                    return Err(format!("atom type '{name}' defined twice"));
                }
                let element = match t.attribute("element") {
                    Some(e) => {
                        Some(atomic_number(e).ok_or_else(|| format!("unknown element '{e}'"))?)
                    }
                    None => None,
                };
                ff.type_index.insert(name.clone(), ff.types.len());
                ff.types.push(AtomTypeDef {
                    name,
                    class: t.attribute("class").unwrap_or("").to_string(),
                    element,
                    mass: num(t, "mass")?,
                });
            }
        }
        // Pass 2: residues and forces.
        for (path, doc) in &docs {
            let root = doc.root_element();
            for sec in root.children().filter(|c| c.is_element()) {
                let tag = sec.tag_name().name();
                match tag {
                    "Info" | "AtomTypes" | "Include" => {}
                    "Residues" => {
                        for r in sec.children().filter(|c| c.has_tag_name("Residue")) {
                            ff.add_template(r)?;
                        }
                    }
                    "HarmonicBondForce" => {
                        for b in sec.children().filter(|c| c.has_tag_name("Bond")) {
                            if let Some(t) = ff.find_types(b, 2)? {
                                ff.bonds.push(BondDef {
                                    t: [t[0].clone(), t[1].clone()],
                                    length: num(b, "length")? * 10.0,
                                    k: num(b, "k")? * KJ / 100.0,
                                });
                            }
                        }
                    }
                    "HarmonicAngleForce" => {
                        for a in sec.children().filter(|c| c.has_tag_name("Angle")) {
                            if let Some(t) = ff.find_types(a, 3)? {
                                ff.angles.push(AngleDef {
                                    t: [t[0].clone(), t[1].clone(), t[2].clone()],
                                    angle: num(a, "angle")?.to_degrees(),
                                    k: num(a, "k")? * KJ,
                                });
                            }
                        }
                    }
                    "PeriodicTorsionForce" => {
                        let ordering = match sec.attribute("ordering").unwrap_or("default") {
                            "default" => Ordering::Default,
                            "charmm" => Ordering::Charmm,
                            "amber" => Ordering::Amber,
                            "smirnoff" => Ordering::Smirnoff,
                            o => return Err(format!("unknown improper ordering '{o}'")),
                        };
                        for t in sec.children().filter(|c| c.is_element()) {
                            let improper = match t.tag_name().name() {
                                "Proper" => false,
                                "Improper" => true,
                                other => {
                                    return Err(format!(
                                        "unsupported <{other}> in PeriodicTorsionForce"
                                    ));
                                }
                            };
                            let Some(ts) = ff.find_types(t, 4)? else {
                                continue;
                            };
                            let mut terms = Vec::new();
                            for i in 1.. {
                                let Some(p) = t.attribute(format!("periodicity{i}").as_str())
                                else {
                                    break;
                                };
                                let per: u32 = p
                                    .trim()
                                    .parse()
                                    .map_err(|_| format!("bad periodicity '{p}'"))?;
                                terms.push(TorsionTerm {
                                    periodicity: per,
                                    phase: num(t, &format!("phase{i}"))?.to_degrees(),
                                    k: num(t, &format!("k{i}"))? * KJ,
                                });
                            }
                            let def = TorsionDef {
                                t: [ts[0].clone(), ts[1].clone(), ts[2].clone(), ts[3].clone()],
                                terms,
                                ordering,
                            };
                            if improper {
                                ff.impropers.push(def);
                            } else {
                                ff.propers.push(def);
                            }
                        }
                    }
                    "NonbondedForce" => {
                        let s = (num(sec, "coulomb14scale")?, num(sec, "lj14scale")?);
                        if let Some(old) = ff.scales
                            && old != s
                        {
                            return Err(format!(
                                "{}: NonbondedForce 1-4 scales {s:?} differ from an earlier file's {old:?}",
                                path.display()
                            ));
                        }
                        ff.scales = Some(s);
                        let mut from_residue = false;
                        for c in sec.children().filter(|c| c.is_element()) {
                            match c.tag_name().name() {
                                "UseAttributeFromResidue" => {
                                    if c.attribute("name") != Some("charge") {
                                        return Err("only charge can come from residues".into());
                                    }
                                    from_residue = true;
                                }
                                "Atom" => {
                                    let Some(ts) = ff.find_types(c, 1)? else {
                                        continue;
                                    };
                                    let q = if from_residue {
                                        None
                                    } else {
                                        Some(num(c, "charge")?)
                                    };
                                    let p = (q, num(c, "sigma")? * 10.0, num(c, "epsilon")? * KJ);
                                    for t in 0..ff.types.len() {
                                        if ts[0].has(t) {
                                            ff.nb_type.insert(t, p);
                                        }
                                    }
                                }
                                other => {
                                    return Err(format!("unsupported <{other}> in NonbondedForce"));
                                }
                            }
                        }
                        ff.charge_from_residue |= from_residue;
                    }
                    other => {
                        return Err(format!(
                            "{}: <{other}> is not supported (rustFEP reads AtomTypes, Residues, harmonic bonds/angles, periodic torsions and NonbondedForce)",
                            path.display()
                        ));
                    }
                }
            }
        }
        if ff.scales.is_none() {
            return Err("no NonbondedForce in the force field".into());
        }
        Ok(ff)
    }

    fn add_template(&mut self, r: roxmltree::Node) -> Result<(), String> {
        let name = r
            .attribute("name")
            .ok_or("<Residue> without name")?
            .to_string();
        let override_level: i32 = r
            .attribute("override")
            .map_or(Ok(0), |v| v.parse().map_err(|_| "bad override"))?;
        let mut atoms = Vec::new();
        let mut names = HashMap::new();
        let mut bonds = Vec::new();
        let mut ext_atoms = Vec::new();
        for c in r.children().filter(|c| c.is_element()) {
            match c.tag_name().name() {
                "Atom" => {
                    let an = c
                        .attribute("name")
                        .ok_or("<Atom> without name")?
                        .to_string();
                    let tn = c.attribute("type").ok_or("<Atom> without type")?;
                    let typ = *self
                        .type_index
                        .get(tn)
                        .ok_or_else(|| format!("residue {name}: unknown atom type '{tn}'"))?;
                    let charge = match c.attribute("charge") {
                        Some(_) => Some(num(c, "charge")?),
                        None => None,
                    };
                    names.insert(an.clone(), atoms.len());
                    atoms.push(TemplateAtom {
                        name: an,
                        typ,
                        charge,
                    });
                }
                "Bond" => {
                    let ab = |k: &str, idx: &str| -> Result<usize, String> {
                        if let Some(n) = c.attribute(k) {
                            names
                                .get(n)
                                .copied()
                                .ok_or_else(|| format!("residue {name}: bond to unknown atom {n}"))
                        } else {
                            Ok(num(c, idx)? as usize)
                        }
                    };
                    bonds.push((ab("atomName1", "from")?, ab("atomName2", "to")?));
                }
                "ExternalBond" => {
                    let a = if let Some(n) = c.attribute("atomName") {
                        *names.get(n).ok_or_else(|| {
                            format!("residue {name}: external bond on unknown atom {n}")
                        })?
                    } else {
                        num(c, "from")? as usize
                    };
                    ext_atoms.push(a);
                }
                "VirtualSite" => {
                    return Err(format!("residue {name}: virtual sites are not supported"));
                }
                "AllowPatch" => return Err(format!("residue {name}: patches are not supported")),
                other => return Err(format!("residue {name}: unsupported <{other}>")),
            }
        }
        let mut external = vec![0; atoms.len()];
        for a in ext_atoms {
            external[a] += 1;
        }
        let t = Template {
            name: name.clone(),
            override_level,
            atoms,
            bonds,
            external,
        };
        if let Some(k) = self.templates.iter().position(|x| x.name == name) {
            let old = self.templates[k].override_level;
            if t.override_level > old {
                self.templates[k] = t;
            } else if t.override_level == old {
                return Err(format!(
                    "residue template {name} defined twice with the same override level"
                ));
            }
        } else {
            self.templates.push(t);
        }
        Ok(())
    }

    /// `_findAtomTypes`: per position, the set of matching types; `None`
    /// if a class or type is unknown (the definition is then ignored).
    fn find_types(&self, n: roxmltree::Node, count: usize) -> Result<Option<Vec<TypeSet>>, String> {
        let nt = self.types.len();
        let mut out = Vec::new();
        for i in 0..count {
            let suffix = if count == 1 {
                String::new()
            } else {
                (i + 1).to_string()
            };
            let class = n.attribute(format!("class{suffix}").as_str());
            let typ = n.attribute(format!("type{suffix}").as_str());
            let set = match (class, typ) {
                (Some(_), Some(_)) => return Err("both a type and a class for one atom".into()),
                (Some(c), None) | (None, Some(c)) if c.is_empty() => TypeSet {
                    members: vec![true; nt],
                    wildcard: true,
                },
                (Some(c), None) => {
                    let members: Vec<bool> = self.types.iter().map(|t| t.class == c).collect();
                    if !members.iter().any(|&m| m) {
                        return Ok(None);
                    }
                    TypeSet {
                        members,
                        wildcard: false,
                    }
                }
                (None, Some(t)) => {
                    let Some(&k) = self.type_index.get(t) else {
                        return Ok(None);
                    };
                    let mut members = vec![false; nt];
                    members[k] = true;
                    TypeSet {
                        members,
                        wildcard: false,
                    }
                }
                (None, None) => {
                    return Err(format!(
                        "<{}> lacks type/class{suffix}",
                        n.tag_name().name()
                    ));
                }
            };
            out.push(set);
        }
        Ok(Some(out))
    }

    fn element_of_type(&self, t: usize) -> Option<u8> {
        self.types[t].element
    }
}

/// Covalent radii (Å, Cordero et al. 2008) for bond perception. Elements
/// without a radius (metal ions) are never bonded by geometry.
fn covalent_radius(z: u8) -> Option<f64> {
    Some(match z {
        1 => 0.31,
        5 => 0.84,
        6 => 0.76,
        7 => 0.71,
        8 => 0.66,
        9 => 0.57,
        14 => 1.11,
        15 => 1.07,
        16 => 1.05,
        17 => 1.02,
        34 => 1.20,
        35 => 1.20,
        53 => 1.39,
        _ => return None,
    })
}

/// Bond tolerance added to the sum of covalent radii (Å).
pub const BOND_TOLERANCE: f64 = 0.45;

/// Bonds from geometry: within a residue between any atoms with known
/// radii, across residues between heavy atoms only (peptide, disulfide,
/// covalent ligands); a hydrogen keeps only its nearest partner. CONECT
/// bonds are added as given.
pub fn perceive_bonds(sys: &System, conect: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let n = sys.atoms.len();
    let x = &sys.coords;
    let cell = 2.5;
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    let key = |p: [f64; 3]| [0, 1, 2].map(|c| (p[c] / cell).floor() as i64);
    for (a, p) in x.iter().enumerate() {
        grid.entry(key(*p)).or_default().push(a);
    }
    let mut cand: Vec<(usize, usize, f64)> = Vec::new();
    for a in 0..n {
        let Some(ra) = covalent_radius(sys.atoms[a].element) else {
            continue;
        };
        let k = key(x[a]);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let Some(list) = grid.get(&[k[0] + dx, k[1] + dy, k[2] + dz]) else {
                        continue;
                    };
                    for &b in list {
                        if b <= a {
                            continue;
                        }
                        let Some(rb) = covalent_radius(sys.atoms[b].element) else {
                            continue;
                        };
                        let same_res = sys.atoms[a].residue == sys.atoms[b].residue;
                        let hydrogen = sys.atoms[a].element == 1 || sys.atoms[b].element == 1;
                        if !same_res && hydrogen {
                            continue;
                        }
                        let d2: f64 = (0..3).map(|c| (x[a][c] - x[b][c]).powi(2)).sum();
                        let max = ra + rb + BOND_TOLERANCE;
                        if d2 > 0.16 && d2 < max * max {
                            cand.push((a, b, d2.sqrt()));
                        }
                    }
                }
            }
        }
    }
    // Each hydrogen keeps its nearest partner.
    let mut best_h: HashMap<usize, (f64, usize)> = HashMap::new();
    for (k, &(a, b, d)) in cand.iter().enumerate() {
        for h in [a, b] {
            if sys.atoms[h].element == 1 {
                let e = best_h.entry(h).or_insert((d, k));
                if d < e.0 {
                    *e = (d, k);
                }
            }
        }
    }
    let mut bonds: HashSet<(usize, usize)> = HashSet::new();
    for (k, &(a, b, _)) in cand.iter().enumerate() {
        let ok = [a, b]
            .iter()
            .all(|&h| sys.atoms[h].element != 1 || best_h.get(&h).map(|e| e.1) == Some(k));
        if ok {
            bonds.insert((a, b));
        }
    }
    bonds.extend(conect.iter().copied());
    let mut v: Vec<(usize, usize)> = bonds.into_iter().collect();
    v.sort_unstable();
    v
}

/// The result of matching one residue: template and, per residue atom (in
/// residue order), the template atom index.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidueMatch {
    pub template: usize,
    pub map: Vec<usize>,
}

/// OpenMM's `matchResidueToTemplate` (8.4, `app/internal/compiled.pyx`):
/// candidates by element, internal degree and external-bond count; search
/// order starts at the atom with the fewest candidates (lowest index on
/// ties) and continues through a priority queue of atoms bonded to placed
/// ones, keyed by (candidate count, index); candidates are tried in template
/// order. Names are not used, so symmetric atoms map as OpenMM maps them.
fn match_template(
    ff: &ForceFieldXml,
    t: &Template,
    elems: &[u8],
    adj: &[Vec<usize>],
    ext: &[usize],
) -> Option<Vec<usize>> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let n = elems.len();
    if t.atoms.len() != n {
        return None;
    }
    let mut tadj = vec![Vec::new(); n];
    for &(a, b) in &t.bonds {
        tadj[a].push(b);
        tadj[b].push(a);
    }
    let telem: Vec<Option<u8>> = t.atoms.iter().map(|a| ff.element_of_type(a.typ)).collect();
    let cands: Vec<Vec<usize>> = (0..n)
        .map(|i| {
            (0..n)
                .filter(|&j| {
                    telem[j].is_none_or(|e| e == elems[i])
                        && tadj[j].len() == adj[i].len()
                        && t.external[j] == ext[i]
                })
                .collect()
        })
        .collect();
    if cands.iter().any(Vec::is_empty) {
        return None;
    }
    let mut order = Vec::with_capacity(n);
    let mut to_order = vec![true; n];
    let mut in_heap = vec![false; n];
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::new();
    while order.len() < n {
        let next = if let Some(Reverse((_, i))) = heap.pop() {
            in_heap[i] = false;
            i
        } else {
            let mut best = None;
            for i in (0..n).filter(|&i| to_order[i]) {
                if best.is_none_or(|b: usize| cands[i].len() < cands[b].len()) {
                    best = Some(i);
                }
            }
            best.unwrap()
        };
        order.push(next);
        to_order[next] = false;
        for &i in &adj[next] {
            if to_order[i] && !in_heap[i] {
                in_heap[i] = true;
                heap.push(Reverse((cands[i].len(), i)));
            }
        }
    }
    let mut pos = vec![0; n];
    for (k, &a) in order.iter().enumerate() {
        pos[a] = k;
    }
    let bonded: Vec<Vec<usize>> = order
        .iter()
        .map(|&a| adj[a].iter().map(|&b| pos[b]).collect())
        .collect();
    let ordered: Vec<&Vec<usize>> = order.iter().map(|&a| &cands[a]).collect();
    let mut matches = vec![0usize; n];
    let mut used = vec![false; n];
    fn rec(
        k: usize,
        ordered: &[&Vec<usize>],
        bonded: &[Vec<usize>],
        tadj: &[Vec<usize>],
        matches: &mut [usize],
        used: &mut [bool],
    ) -> bool {
        if k == matches.len() {
            return true;
        }
        for &c in ordered[k] {
            if used[c] {
                continue;
            }
            if bonded[k]
                .iter()
                .all(|&b| b > k || tadj[c].contains(&matches[b]))
            {
                matches[k] = c;
                used[c] = true;
                if rec(k + 1, ordered, bonded, tadj, matches, used) {
                    return true;
                }
                used[c] = false;
            }
        }
        false
    }
    if !rec(0, &ordered, &bonded, &tadj, &mut matches, &mut used) {
        return None;
    }
    Some((0..n).map(|i| matches[pos[i]]).collect())
}

/// Options for [`build`].
#[derive(Debug, Clone, Default)]
pub struct BuildOptions {
    /// Force a template for residues (index into the PDB's residue list).
    pub residue_templates: HashMap<usize, String>,
}

/// Report of a build: what each residue was recognised as.
#[derive(Debug, Clone, Default)]
pub struct BuildReport {
    pub templates: Vec<String>,
    pub renamed_atoms: usize,
    pub renamed_residues: usize,
}

/// Parameterise `pdb` with `ff`. Returns the system (atoms renamed to the
/// template names) and a report.
pub fn build(
    ff: &ForceFieldXml,
    pdb: &Pdb,
    opts: &BuildOptions,
) -> Result<(System, BuildReport), String> {
    let mut sys = skeleton(pdb)?;
    let n = sys.atoms.len();
    let graph = perceive_bonds(&sys, &pdb.conect);
    let mut nb = vec![Vec::new(); n];
    for &(a, b) in &graph {
        nb[a].push(b);
        nb[b].push(a);
    }
    for l in &mut nb {
        l.sort_unstable();
    }
    let nres = sys.residues.len();
    let res_end = |r: usize, sys: &System| sys.residues.get(r + 1).map_or(n, |x| x.start);
    // Template signatures: sorted element list.
    let mut by_sig: HashMap<Vec<Option<u8>>, Vec<usize>> = HashMap::new();
    for (k, t) in ff.templates.iter().enumerate() {
        let mut sig: Vec<Option<u8>> = t.atoms.iter().map(|a| ff.element_of_type(a.typ)).collect();
        sig.sort_unstable();
        by_sig.entry(sig).or_default().push(k);
    }
    let mut report = BuildReport::default();
    let mut atom_type = vec![0usize; n];
    let mut atom_tindex = vec![0usize; n];
    let mut charges = vec![0.0; n];
    for r in 0..nres {
        let (s, e) = (sys.residues[r].start, res_end(r, &sys));
        let elems: Vec<u8> = (s..e).map(|a| sys.atoms[a].element).collect();
        let adj: Vec<Vec<usize>> = (s..e)
            .map(|a| {
                nb[a]
                    .iter()
                    .filter(|&&b| b >= s && b < e)
                    .map(|&b| b - s)
                    .collect()
            })
            .collect();
        let ext: Vec<usize> = (s..e)
            .map(|a| nb[a].iter().filter(|&&b| b < s || b >= e).count())
            .collect();
        let mut sig: Vec<Option<u8>> = elems.iter().map(|&z| Some(z)).collect();
        sig.sort_unstable();
        let candidates: Vec<usize> = match opts.residue_templates.get(&r) {
            Some(name) => vec![
                ff.templates
                    .iter()
                    .position(|t| &t.name == name)
                    .ok_or_else(|| format!("requested template {name} does not exist"))?,
            ],
            None => by_sig.get(&sig).cloned().unwrap_or_default(),
        };
        let mut matches: Vec<ResidueMatch> = Vec::new();
        for &k in &candidates {
            if let Some(map) = match_template(ff, &ff.templates[k], &elems, &adj, &ext) {
                matches.push(ResidueMatch { template: k, map });
            }
        }
        let res = &sys.residues[r];
        let label = format!(
            "residue {} {}{} (chain '{}')",
            res.name, res.number, "", res.chain
        );
        if matches.is_empty() {
            let hint = describe_mismatch(ff, &elems, &ext, &candidates);
            return Err(format!(
                "{label}: no template matches its atoms and bonds. {hint}"
            ));
        }
        // Ambiguous: keep one if all assign the same parameters, or prefer
        // the template named like the residue.
        let params = |m: &ResidueMatch| -> Vec<(usize, Option<u64>)> {
            let t = &ff.templates[m.template];
            m.map
                .iter()
                .map(|&j| (t.atoms[j].typ, t.atoms[j].charge.map(f64::to_bits)))
                .collect()
        };
        let chosen = if matches.iter().all(|m| params(m) == params(&matches[0])) {
            matches
                .iter()
                .find(|m| ff.templates[m.template].name == res.name)
                .unwrap_or(&matches[0])
                .clone()
        } else if let Some(m) = matches
            .iter()
            .find(|m| ff.templates[m.template].name == res.name)
        {
            m.clone()
        } else {
            let names: Vec<&str> = matches
                .iter()
                .map(|m| ff.templates[m.template].name.as_str())
                .collect();
            return Err(format!(
                "{label}: several templates match with different parameters ({}); choose one explicitly",
                names.join(", ")
            ));
        };
        let t = &ff.templates[chosen.template];
        for (i, &j) in chosen.map.iter().enumerate() {
            let a = s + i;
            let ta = &t.atoms[j];
            atom_type[a] = ta.typ;
            atom_tindex[a] = j;
            if sys.atoms[a].name != ta.name {
                report.renamed_atoms += 1;
                sys.atoms[a].name = ta.name.clone();
            }
            let def = &ff.types[ta.typ];
            sys.atoms[a].mass = def.mass;
            sys.atoms[a].type_name = def.name.clone();
            let nbp = ff
                .nb_type
                .get(&ta.typ)
                .ok_or_else(|| format!("{label}: no nonbonded parameters for type {}", def.name))?;
            charges[a] = match (ff.charge_from_residue, ta.charge, nbp.0) {
                (_, Some(q), _) => q,
                (_, None, Some(q)) => q,
                _ => return Err(format!("{label}: atom {} has no charge", ta.name)),
            };
            sys.atoms[a].sigma = nbp.1;
            sys.atoms[a].epsilon = nbp.2;
        }
        if sys.residues[r].name != t.name {
            report.renamed_residues += 1;
            sys.residues[r].name = t.name.clone();
        }
        report.templates.push(t.name.clone());
    }
    for (a, q) in charges.into_iter().enumerate() {
        sys.atoms[a].charge = q;
    }
    let (c14, lj14) = ff.scales.unwrap();
    sys.coulomb14_scale = c14;
    sys.lj14_scale = lj14;

    // Bonds.
    let ty = |a: usize| atom_type[a];
    for &(a, b) in &graph {
        let def = ff.bonds.iter().find(|d| {
            (d.t[0].has(ty(a)) && d.t[1].has(ty(b))) || (d.t[0].has(ty(b)) && d.t[1].has(ty(a)))
        });
        let Some(d) = def else {
            return Err(format!(
                "no bond parameters for {}-{} (types {} {})",
                atom_label(&sys, a),
                atom_label(&sys, b),
                ff.types[ty(a)].name,
                ff.types[ty(b)].name
            ));
        };
        // k = 0 bonds stay in the graph (exclusions) with no energy.
        sys.bonds.push(Bond {
            i: a,
            j: b,
            k: d.k,
            r0: d.length,
            id: String::new(),
        });
    }
    // Angles: OpenMM's unique (i, j, k) with i < k.
    let mut angles = std::collections::BTreeSet::new();
    for (j, bonded) in nb.iter().enumerate() {
        for (x, &i) in bonded.iter().enumerate() {
            for &k in &bonded[x + 1..] {
                angles.insert((i.min(k), j, i.max(k)));
            }
        }
    }
    for &(i, j, k) in &angles {
        let def = ff.angles.iter().find(|d| {
            d.t[1].has(ty(j))
                && ((d.t[0].has(ty(i)) && d.t[2].has(ty(k)))
                    || (d.t[0].has(ty(k)) && d.t[2].has(ty(i))))
        });
        if let Some(d) = def
            && d.k != 0.0
        {
            {
                sys.angles.push(Angle {
                    i,
                    j,
                    k_atom: k,
                    k: d.k,
                    theta0: d.angle,
                    id: String::new(),
                });
            }
        }
    }
    // Proper torsions.
    let mut propers = std::collections::BTreeSet::new();
    for &(i, j, k) in &angles {
        for &h in &nb[i] {
            if h != j && h != k {
                propers.insert(if h < k { (h, i, j, k) } else { (k, j, i, h) });
            }
        }
        for &l in &nb[k] {
            if l != i && l != j {
                propers.insert(if l > i { (i, j, k, l) } else { (l, k, j, i) });
            }
        }
    }
    let mut cache: HashMap<[usize; 4], Option<usize>> = HashMap::new();
    for &(a, b, c, d) in &propers {
        let ts = [ty(a), ty(b), ty(c), ty(d)];
        let key = if ts <= [ts[3], ts[2], ts[1], ts[0]] {
            ts
        } else {
            [ts[3], ts[2], ts[1], ts[0]]
        };
        let m = *cache.entry(key).or_insert_with(|| {
            let mut found = None;
            for (k, def) in ff.propers.iter().enumerate() {
                let fw = def.t[0].has(ts[0])
                    && def.t[1].has(ts[1])
                    && def.t[2].has(ts[2])
                    && def.t[3].has(ts[3]);
                let bw = def.t[0].has(ts[3])
                    && def.t[1].has(ts[2])
                    && def.t[2].has(ts[1])
                    && def.t[3].has(ts[0]);
                if fw || bw {
                    let wc = def.has_wildcard();
                    if found.is_none() || !wc {
                        found = Some(k);
                    }
                    if !wc {
                        break;
                    }
                }
            }
            found
        });
        if let Some(k) = m {
            let terms: Vec<TorsionTerm> = ff.propers[k]
                .terms
                .iter()
                .copied()
                .filter(|t| t.k != 0.0)
                .collect();
            if !terms.is_empty() {
                sys.propers.push(Torsion {
                    atoms: [a, b, c, d],
                    terms,
                    id: String::new(),
                });
            }
        }
    }
    // Impropers.
    let residue_of = |a: usize| sys.atoms[a].residue;
    let mut icache: HashMap<[usize; 4], Option<([usize; 4], usize)>> = HashMap::new();
    for (center, bonded) in nb.iter().enumerate() {
        if bonded.len() < 3 {
            continue;
        }
        for x in 0..bonded.len() {
            for y in x + 1..bonded.len() {
                for z in y + 1..bonded.len() {
                    let torsion = [center, bonded[x], bonded[y], bonded[z]];
                    let sig = torsion.map(ty);
                    let hit = match icache.get(&sig) {
                        Some(None) => continue,
                        Some(Some((perm, def))) => Some((perm.map(|p| torsion[p]), *def)),
                        None => {
                            let m = match_improper(
                                ff,
                                &torsion,
                                &ty,
                                &|a| sys.atoms[a].element,
                                &residue_of,
                                &atom_tindex,
                            );
                            icache.insert(
                                sig,
                                m.map(|(atoms, def)| {
                                    (
                                        atoms
                                            .map(|a| torsion.iter().position(|&t| t == a).unwrap()),
                                        def,
                                    )
                                }),
                            );
                            m
                        }
                    };
                    if let Some((atoms, k)) = hit {
                        let def = &ff.impropers[k];
                        for term in def.terms.iter().filter(|t| t.k != 0.0) {
                            let mut push = |at: [usize; 4]| {
                                sys.impropers.push(Torsion {
                                    atoms: at,
                                    terms: vec![*term],
                                    id: String::new(),
                                })
                            };
                            if def.ordering == Ordering::Smirnoff {
                                let [a1, a2, a3, a4] = atoms;
                                push([a1, a2, a3, a4]);
                                push([a1, a3, a4, a2]);
                                push([a1, a4, a2, a3]);
                            } else {
                                push(atoms);
                            }
                        }
                    }
                }
            }
        }
    }
    sys.molecules = sys.molecule_starts()?;
    sys.sources = ff.sources.clone();
    Ok((sys, report))
}

fn atom_label(sys: &System, a: usize) -> String {
    let r = &sys.residues[sys.atoms[a].residue];
    format!("{}{}:{}", r.name, r.number, sys.atoms[a].name)
}

/// OpenMM's `_matchImproper` (8.4).
fn match_improper(
    ff: &ForceFieldXml,
    torsion: &[usize; 4],
    ty: &dyn Fn(usize) -> usize,
    element: &dyn Fn(usize) -> u8,
    residue: &dyn Fn(usize) -> usize,
    tindex: &[usize],
) -> Option<([usize; 4], usize)> {
    let t: [usize; 4] = torsion.map(ty);
    let mut found: Option<([usize; 4], usize)> = None;
    let perms = [
        [1, 2, 3],
        [1, 3, 2],
        [2, 1, 3],
        [2, 3, 1],
        [3, 1, 2],
        [3, 2, 1],
    ];
    let mass = |a: usize| super::pdb::element_mass(element(a));
    for (k, def) in ff.impropers.iter().enumerate() {
        let wc = def.has_wildcard();
        if found.is_some() && wc {
            continue;
        }
        if !def.t[0].has(t[0]) {
            continue;
        }
        for p in perms {
            let (p2, p3, p4) = (p[0], p[1], p[2]);
            if !(def.t[1].has(t[p2]) && def.t[2].has(t[p3]) && def.t[3].has(t[p4])) {
                continue;
            }
            let center_third = |a1: usize, a2: usize| {
                let (mut a1, mut a2) = (a1, a2);
                let (e1, e2) = (element(a1), element(a2));
                // OpenMM: `if e1 == e2 and a1 > a2: swap` /
                // `elif e1 != C and (e2 == C or m1 < m2): swap`.
                let same = e1 == e2;
                if (same && a1 > a2) || (!same && e1 != 6 && (e2 == 6 || mass(a1) < mass(a2))) {
                    std::mem::swap(&mut a1, &mut a2);
                }
                (a1, a2)
            };
            let m = match def.ordering {
                Ordering::Default => {
                    let (a1, a2) = center_third(torsion[p2], torsion[p3]);
                    [a1, a2, torsion[0], torsion[p4]]
                }
                Ordering::Charmm => {
                    if wc {
                        let (a1, a2) = center_third(torsion[p2], torsion[p3]);
                        [a1, a2, torsion[0], torsion[p4]]
                    } else {
                        [torsion[0], torsion[p2], torsion[p3], torsion[p4]]
                    }
                }
                Ordering::Amber => {
                    let (mut a2, mut a3, mut a4) = (torsion[p2], torsion[p3], torsion[p4]);
                    let key = |a: usize| (residue(a), tindex[a]);
                    if !wc {
                        if t[p2] == t[p4] && key(a2) > key(a4) {
                            std::mem::swap(&mut a2, &mut a4);
                        }
                        // Types follow the atoms after a swap.
                        if ty(a3) == ty(a4) && key(a3) > key(a4) {
                            std::mem::swap(&mut a3, &mut a4);
                        }
                        if ty(a2) == ty(a3) && key(a2) > key(a3) {
                            std::mem::swap(&mut a2, &mut a3);
                        }
                    } else {
                        if element(a2) == element(a4) && key(a2) > key(a4) {
                            std::mem::swap(&mut a2, &mut a4);
                        }
                        if element(a3) == element(a4) && key(a3) > key(a4) {
                            std::mem::swap(&mut a3, &mut a4);
                        }
                        if key(a2) > key(a3) {
                            std::mem::swap(&mut a2, &mut a3);
                        }
                    }
                    [a2, a3, torsion[0], a4]
                }
                Ordering::Smirnoff => [torsion[0], torsion[p2], torsion[p3], torsion[p4]],
            };
            found = Some((m, k));
            break;
        }
    }
    found
}

fn describe_mismatch(
    ff: &ForceFieldXml,
    elems: &[u8],
    ext: &[usize],
    candidates: &[usize],
) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for &z in elems {
        *counts.entry(super::pdb::element_symbol(z)).or_default() += 1;
    }
    let formula: String = counts.iter().map(|(e, c)| format!("{e}{c}")).collect();
    let next = ext.iter().sum::<usize>();
    if candidates.is_empty() {
        format!(
            "No template has composition {formula}; missing or extra atoms (hydrogens?) or a wrong element column. \
             {next} bond(s) to other residues were found."
        )
    } else {
        let names: Vec<&str> = candidates
            .iter()
            .map(|&k| ff.templates[k].name.as_str())
            .collect();
        format!(
            "Templates with composition {formula} ({}) differ in bonds or external bonds ({next} found); \
             check for missing/extra bonds (distances) or a chain break.",
            names.join(", ")
        )
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn covalent_radii_bond_peptide_and_disulfide() {
        let r = super::covalent_radius;
        assert!(1.33 < r(6).unwrap() + r(7).unwrap() + super::BOND_TOLERANCE);
        assert!(2.05 < 2.0 * r(16).unwrap() + super::BOND_TOLERANCE);
        // Water H...H (1.51 Å) is not a bond.
        assert!(1.51 > 2.0 * r(1).unwrap() + super::BOND_TOLERANCE);
    }
}
