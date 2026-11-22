//! Serialized OpenMM `System` XML (`XmlSerializer.serialize`) plus a PDB
//! for names and residues. Lets any OpenMM-parameterised system (Amber,
//! OpenFF/Interchange, GAFF via openmmforcefields, …) be run by rustFEP.
//!
//! Supported forces: `HarmonicBondForce`, `HarmonicAngleForce`,
//! `PeriodicTorsionForce`, `NonbondedForce` (charges, LJ, exceptions) and
//! `CMMotionRemover` (ignored). Any other force is rejected. Exceptions must
//! be exclusions of 1-2/1-3 pairs and uniformly scaled 1-4 pairs, which is
//! what Q represents; anything else is rejected with the offending pair.

use super::pdb::{Pdb, atomic_number};
use super::system::{Angle, Atom, Bond, Constraint, Residue, System, Torsion, TorsionTerm};
use std::collections::{HashMap, HashSet};

const KJ: f64 = 1.0 / 4.184;

fn attr(n: roxmltree::Node, name: &str) -> Result<f64, String> {
    let v = n
        .attribute(name)
        .ok_or_else(|| format!("<{}> lacks attribute {name}", n.tag_name().name()))?;
    v.parse().map_err(|_| {
        format!(
            "<{}> attribute {name}: bad number '{v}'",
            n.tag_name().name()
        )
    })
}

fn idx(n: roxmltree::Node, name: &str, natoms: usize) -> Result<usize, String> {
    let v = attr(n, name)?;
    if v < 0.0 || v.fract() != 0.0 || v as usize >= natoms {
        return Err(format!(
            "<{}> {name}={v} is not an atom index",
            n.tag_name().name()
        ));
    }
    Ok(v as usize)
}

fn children<'a, 'i>(
    n: roxmltree::Node<'a, 'i>,
    group: &'a str,
    item: &'a str,
) -> impl Iterator<Item = roxmltree::Node<'a, 'i>> + 'a {
    n.children()
        .filter(move |c| c.has_tag_name(group))
        .flat_map(move |g| g.children().filter(move |c| c.has_tag_name(item)))
}

/// Residues and atoms of a PDB as the skeleton of a [`System`].
pub fn skeleton(pdb: &Pdb) -> Result<System, String> {
    let mut sys = System {
        coulomb14_scale: 1.0,
        lj14_scale: 1.0,
        ..System::default()
    };
    let mut prev: Option<(String, i32, char, String)> = None;
    for (k, a) in pdb.atoms.iter().enumerate() {
        let key = (a.chain.clone(), a.res_seq, a.insertion, a.res_name.clone());
        let new_chain_seg = k > 0 && pdb.ter_after.contains(&(k - 1));
        if prev.as_ref() != Some(&key) || new_chain_seg {
            sys.residues.push(Residue {
                name: a.res_name.clone(),
                number: a.res_seq,
                chain: a.chain.clone(),
                start: k,
            });
            prev = Some(key);
        }
        let element = atomic_number(&a.element).ok_or_else(|| {
            format!(
                "atom {} ({}): unknown element '{}'",
                k + 1,
                a.name,
                a.element
            )
        })?;
        sys.atoms.push(Atom {
            name: a.name.clone(),
            element,
            mass: 0.0,
            charge: 0.0,
            sigma: 0.0,
            epsilon: 0.0,
            type_name: String::new(),
            residue: sys.residues.len() - 1,
        });
        sys.coords.push(a.x);
    }
    if let Some(c) = pdb.cryst1 {
        sys.box_lengths = Some([c[0], c[1], c[2]]);
    }
    Ok(sys)
}

/// Read a serialized OpenMM System; `pdb` supplies atom names, residues and
/// coordinates in the same atom order.
pub fn read(xml: &str, pdb: &Pdb) -> Result<System, String> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| format!("System XML: {e}"))?;
    let root = doc.root_element();
    if !root.has_tag_name("System") {
        return Err("not a serialized OpenMM System (root element is not <System>)".into());
    }
    let mut sys = skeleton(pdb)?;
    let n = sys.atoms.len();
    let masses: Vec<f64> = children(root, "Particles", "Particle")
        .map(|p| attr(p, "mass"))
        .collect::<Result<_, _>>()?;
    if masses.len() != n {
        return Err(format!(
            "System has {} particles, PDB has {n} atoms",
            masses.len()
        ));
    }
    for (a, m) in sys.atoms.iter_mut().zip(&masses) {
        if *m == 0.0 {
            return Err(format!(
                "atom {} has zero mass (virtual sites are not supported)",
                a.name
            ));
        }
        a.mass = *m;
    }
    for c in children(root, "Constraints", "Constraint") {
        sys.constraints.push(Constraint {
            i: idx(c, "p1", n)?,
            j: idx(c, "p2", n)?,
            distance: attr(c, "d")? * 10.0,
            id: String::new(),
        });
    }
    let mut torsions: Vec<Torsion> = Vec::new();
    let mut nonbonded = None;
    for f in root
        .children()
        .filter(|c| c.has_tag_name("Forces"))
        .flat_map(|g| g.children().filter(|c| c.has_tag_name("Force")))
    {
        let kind = f.attribute("type").unwrap_or("");
        match kind {
            "HarmonicBondForce" => {
                for b in children(f, "Bonds", "Bond") {
                    sys.bonds.push(Bond {
                        i: idx(b, "p1", n)?,
                        j: idx(b, "p2", n)?,
                        r0: attr(b, "d")? * 10.0,
                        k: attr(b, "k")? * KJ / 100.0,
                        id: String::new(),
                    });
                }
            }
            "HarmonicAngleForce" => {
                for a in children(f, "Angles", "Angle") {
                    sys.angles.push(Angle {
                        i: idx(a, "p1", n)?,
                        j: idx(a, "p2", n)?,
                        k_atom: idx(a, "p3", n)?,
                        theta0: attr(a, "a")?.to_degrees(),
                        k: attr(a, "k")? * KJ,
                        id: String::new(),
                    });
                }
            }
            "PeriodicTorsionForce" => {
                for t in children(f, "Torsions", "Torsion") {
                    let atoms = [
                        idx(t, "p1", n)?,
                        idx(t, "p2", n)?,
                        idx(t, "p3", n)?,
                        idx(t, "p4", n)?,
                    ];
                    let per = attr(t, "periodicity")?;
                    if per < 0.0 || per.fract() != 0.0 {
                        return Err(format!("torsion {atoms:?}: periodicity {per}"));
                    }
                    let term = TorsionTerm {
                        periodicity: per as u32,
                        phase: attr(t, "phase")?.to_degrees(),
                        k: attr(t, "k")? * KJ,
                    };
                    torsions.push(Torsion {
                        atoms,
                        terms: vec![term],
                        id: String::new(),
                    });
                }
            }
            "NonbondedForce" => nonbonded = Some(f),
            "CMMotionRemover" => {}
            other => return Err(format!("unsupported OpenMM force '{other}'")),
        }
    }
    // Bond graph: bonds, plus constraints that are not 1-3 (rigid water H-H).
    let bonded: HashSet<(usize, usize)> = sys
        .bonds
        .iter()
        .map(|b| (b.i.min(b.j), b.i.max(b.j)))
        .collect();
    let mut nb: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    for &(i, j) in &bonded {
        nb[i].insert(j);
        nb[j].insert(i);
    }
    for c in &sys.constraints.clone() {
        let key = (c.i.min(c.j), c.i.max(c.j));
        if bonded.contains(&key) || nb[c.i].intersection(&nb[c.j]).next().is_some() {
            continue;
        }
        // A constrained bond without a bond term: add it to the graph with
        // its constraint length (and no force constant) so exclusions match.
        sys.bonds.push(Bond {
            i: key.0,
            j: key.1,
            r0: c.distance,
            k: 0.0,
            id: "constraint".into(),
        });
        nb[c.i].insert(c.j);
        nb[c.j].insert(c.i);
    }
    let is_bonded = |a: usize, b: usize| nb[a].contains(&b);
    for t in torsions {
        let [i, j, k, l] = t.atoms;
        if is_bonded(i, j) && is_bonded(j, k) && is_bonded(k, l) {
            sys.propers.push(t);
        } else {
            sys.impropers.push(t);
        }
    }
    let nbf = nonbonded.ok_or("System has no NonbondedForce")?;
    let parts: Vec<roxmltree::Node> = children(nbf, "Particles", "Particle").collect();
    if parts.len() != n {
        return Err("NonbondedForce particle count differs from the System".into());
    }
    for (a, p) in sys.atoms.iter_mut().zip(&parts) {
        a.charge = attr(*p, "q")?;
        a.sigma = attr(*p, "sig")? * 10.0;
        a.epsilon = attr(*p, "eps")? * KJ;
    }
    sys.molecules = sys.molecule_starts()?;
    let lists = sys.pair_lists();
    let excluded: HashSet<(usize, usize)> = lists.excluded.iter().copied().collect();
    let pairs14: HashSet<(usize, usize)> = lists.pairs14.iter().copied().collect();
    let mut seen = HashMap::new();
    let (mut s_el, mut s_lj): (Option<f64>, Option<f64>) = (None, None);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 * a.abs().max(b.abs()).max(1e-30);
    for e in children(nbf, "Exceptions", "Exception") {
        let (i, j) = (idx(e, "p1", n)?, idx(e, "p2", n)?);
        let key = (i.min(j), i.max(j));
        let (qq, sig, eps) = (attr(e, "q")?, attr(e, "sig")? * 10.0, attr(e, "eps")? * KJ);
        let (ai, aj) = (&sys.atoms[key.0], &sys.atoms[key.1]);
        let what = format!(
            "exception {}-{} ({} {})",
            key.0 + 1,
            key.1 + 1,
            ai.name,
            aj.name
        );
        if excluded.contains(&key) {
            if qq != 0.0 || eps != 0.0 {
                return Err(format!("{what}: a 1-2/1-3 pair with a nonzero interaction"));
            }
        } else if pairs14.contains(&key) {
            let q0 = ai.charge * aj.charge;
            if q0 != 0.0 {
                let s = qq / q0;
                match s_el {
                    None => s_el = Some(s),
                    Some(s0) if !close(s0, s) => {
                        return Err(format!("{what}: Coulomb 1-4 scale {s} differs from {s0}"));
                    }
                    _ => {}
                }
            } else if qq != 0.0 {
                return Err(format!("{what}: charge product without atomic charges"));
            }
            let e0 = (ai.epsilon * aj.epsilon).sqrt();
            if e0 != 0.0 {
                let s = eps / e0;
                match s_lj {
                    None => s_lj = Some(s),
                    Some(s0) if !close(s0, s) => {
                        return Err(format!("{what}: LJ 1-4 scale {s} differs from {s0}"));
                    }
                    _ => {}
                }
                if eps != 0.0 && !close(sig, 0.5 * (ai.sigma + aj.sigma)) {
                    return Err(format!("{what}: sigma is not the Lorentz mean"));
                }
            } else if eps != 0.0 {
                return Err(format!("{what}: LJ 1-4 term without atomic epsilons"));
            }
        } else {
            return Err(format!(
                "{what}: an exception between atoms more than three bonds apart"
            ));
        }
        seen.insert(key, ());
    }
    for p in excluded.iter().chain(&pairs14) {
        if !seen.contains_key(p) {
            return Err(format!(
                "pair {}-{} is 1-2/1-3/1-4 in the bond graph but has no exception",
                p.0 + 1,
                p.1 + 1
            ));
        }
    }
    sys.coulomb14_scale = s_el.unwrap_or(1.0 / 1.2);
    sys.lj14_scale = s_lj.unwrap_or(0.5);
    // Constraints are also bonds here; keep only the list for SHAKE-type use.
    sys.sources.push("OpenMM System XML".into());
    Ok(sys)
}
