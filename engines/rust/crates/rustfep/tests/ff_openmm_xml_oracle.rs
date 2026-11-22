//! Criterion F5 (docs/forcefield-import.md): OpenMM ForceField XML
//! (ff14SB + TIP3P) applied by rustFEP gives OpenMM's templates and its
//! exact interaction inventory on correctly named inputs, and the same
//! types, charges and energies after atom names are replaced by generic
//! ones, residue variants by base names and atom order within residues is
//! shuffled.

use rustfep::ff::energy;
use rustfep::ff::openmm_xml::{self, BuildOptions, ForceFieldXml};
use rustfep::ff::system::System;
use rustfep::ff::{openmm_system, pdb};
use rustfep::reference::fixture;
use serde_json::Value;
use std::collections::BTreeMap;

fn ff() -> ForceFieldXml {
    let dir = fixture("ff_openmm/protein.ff14SB.xml")
        .parent()
        .unwrap()
        .to_path_buf();
    ForceFieldXml::load(&["protein.ff14SB.xml".into(), "tip3p.xml".into()], &[dir]).unwrap()
}

fn load(case: &str) -> (pdb::Pdb, System, Value) {
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("ff_openmm/{case}.json"))).unwrap(),
    )
    .unwrap();
    let p =
        pdb::parse(&std::fs::read_to_string(fixture(&format!("ff_openmm/{case}.pdb"))).unwrap())
            .unwrap();
    let xml = std::fs::read_to_string(fixture(&format!("ff_openmm/{case}_system.xml"))).unwrap();
    let reference = openmm_system::read(&xml, &p).unwrap();
    (p, reference, json)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

/// Canonical inventory of the interactions (atom tuples and parameters
/// rounded to 1e-9 relative), for exact comparison.
fn inventory(s: &System) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    let r = |v: f64| format!("{:.9e}", v);
    let mut add = |k: String| *m.entry(k).or_insert(0) += 1;
    for b in &s.bonds {
        if b.k != 0.0 {
            add(format!(
                "b {} {} {} {}",
                b.i.min(b.j),
                b.i.max(b.j),
                r(b.k),
                r(b.r0)
            ));
        }
    }
    for a in &s.angles {
        let (i, k) = (a.i.min(a.k_atom), a.i.max(a.k_atom));
        add(format!("a {i} {} {k} {} {}", a.j, r(a.k), r(a.theta0)));
    }
    for (tag, list) in [("p", &s.propers), ("i", &s.impropers)] {
        for t in list {
            for term in &t.terms {
                // Propers are reversible; impropers are compared in order.
                let at = if tag == "p" && t.atoms[0] > t.atoms[3] {
                    [t.atoms[3], t.atoms[2], t.atoms[1], t.atoms[0]]
                } else {
                    t.atoms
                };
                add(format!(
                    "{tag} {at:?} {} {} {}",
                    term.periodicity,
                    r(term.phase),
                    r(term.k)
                ));
            }
        }
    }
    m
}

fn torsions_as_one(s: &System) -> System {
    // OpenMM's System has a single PeriodicTorsionForce; the System XML
    // reader classifies by bond graph. Put all torsions in one list here.
    let mut s = s.clone();
    let mut all = s.propers.clone();
    all.extend(s.impropers.clone());
    let (p, i): (Vec<_>, Vec<_>) = all.into_iter().partition(|t| {
        let nb = |a: usize, b: usize| {
            s.bonds
                .iter()
                .any(|x| (x.i == a && x.j == b) || (x.i == b && x.j == a))
        };
        nb(t.atoms[0], t.atoms[1]) && nb(t.atoms[1], t.atoms[2]) && nb(t.atoms[2], t.atoms[3])
    });
    s.propers = p;
    s.impropers = i;
    s
}

fn check_named(case: &str) -> Vec<String> {
    let (p, reference, json) = load(case);
    let (sys, report) = openmm_xml::build(&ff(), &p, &BuildOptions::default())
        .unwrap_or_else(|e| panic!("{case}: {e}"));
    let mut fails = Vec::new();
    if let Some(t) = json.get("templates") {
        let want: Vec<String> = t
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        if report.templates != want {
            let k = report
                .templates
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            fails.push(format!(
                "{case}: template {k}: {:?} vs OpenMM {:?}",
                report.templates.get(k),
                want.get(k)
            ));
        }
    }
    for (k, (a, b)) in sys.atoms.iter().zip(&reference.atoms).enumerate() {
        if !(close(a.charge, b.charge)
            && close(a.sigma, b.sigma)
            && close(a.epsilon, b.epsilon)
            && close(a.mass, b.mass))
        {
            fails.push(format!(
                "{case}: atom {} {}: q/σ/ε/m {:?} vs {:?}",
                k + 1,
                a.name,
                (a.charge, a.sigma, a.epsilon, a.mass),
                (b.charge, b.sigma, b.epsilon, b.mass)
            ));
            break;
        }
    }
    let (ours, theirs) = (inventory(&torsions_as_one(&sys)), inventory(&reference));
    if ours != theirs {
        let only_ours: Vec<&String> = ours
            .keys()
            .filter(|k| ours.get(*k) != theirs.get(*k))
            .take(5)
            .collect();
        let only_ref: Vec<&String> = theirs
            .keys()
            .filter(|k| ours.get(*k) != theirs.get(*k))
            .take(5)
            .collect();
        fails.push(format!(
            "{case}: inventory differs; ours: {only_ours:?}; OpenMM: {only_ref:?}"
        ));
    }
    if !close(sys.coulomb14_scale, reference.coulomb14_scale)
        || !close(sys.lj14_scale, reference.lj14_scale)
    {
        fails.push(format!("{case}: 1-4 scales"));
    }
    fails
}

/// Generic names, base residue names, shuffled atom order within residues.
fn scrambled(p: &pdb::Pdb) -> (pdb::Pdb, Vec<usize>) {
    let mut out = p.clone();
    let mut order: Vec<usize> = Vec::new();
    let mut k = 0;
    let mut seed = 12345u64;
    while k < p.atoms.len() {
        let start = k;
        let key = |a: &pdb::PdbAtom| (a.chain.clone(), a.res_seq, a.insertion);
        while k < p.atoms.len() && key(&p.atoms[k]) == key(&p.atoms[start]) {
            k += 1;
        }
        let mut idx: Vec<usize> = (start..k).collect();
        for i in (1..idx.len()).rev() {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            idx.swap(i, (seed >> 33) as usize % (i + 1));
        }
        order.extend(idx);
    }
    out.atoms = order.iter().map(|&o| p.atoms[o].clone()).collect();
    for (k, a) in out.atoms.iter_mut().enumerate() {
        a.name = format!("{}{}", a.element, k % 97);
        a.res_name = match a.res_name.as_str() {
            "HID" | "HIE" | "HIP" => "HIS".into(),
            "CYX" => "CYS".into(),
            other => other.into(),
        };
    }
    out.conect.clear();
    (out, order)
}

fn remap(s: &System, order: &[usize]) -> System {
    let mut s = s.clone();
    let m = |a: &mut usize| *a = order[*a];
    for b in &mut s.bonds {
        m(&mut b.i);
        m(&mut b.j);
    }
    for a in &mut s.angles {
        m(&mut a.i);
        m(&mut a.j);
        m(&mut a.k_atom);
    }
    for t in s.propers.iter_mut().chain(s.impropers.iter_mut()) {
        t.atoms.iter_mut().for_each(m);
    }
    s
}

/// Scrambled input: identical templates, per-atom parameters and
/// bond/angle/proper inventory (mapped back to the original atoms); the
/// same impropers up to the order of their outer atoms. ff14SB's "amber"
/// improper ordering breaks ties by the template index of symmetric atoms
/// (e.g. ASN HD21/HD22), which atom names no longer determine, so those
/// impropers can be evaluated with permuted outer atoms; their energy
/// difference is reported, not required to vanish.
fn check_scrambled(case: &str) -> Vec<String> {
    let (p, reference, json) = load(case);
    let (sp, order) = scrambled(&p);
    let (sys, report) = openmm_xml::build(&ff(), &sp, &BuildOptions::default())
        .unwrap_or_else(|e| panic!("{case} scrambled: {e}"));
    let mut fails = Vec::new();
    if let Some(t) = json.get("templates") {
        let want: Vec<String> = t
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        if report.templates != want {
            fails.push(format!("{case} scrambled: templates differ"));
        }
    }
    for (k, &o) in order.iter().enumerate() {
        let (a, b) = (&sys.atoms[k], &reference.atoms[o]);
        if !(close(a.charge, b.charge) && close(a.sigma, b.sigma) && close(a.epsilon, b.epsilon)) {
            fails.push(format!(
                "{case} scrambled: atom {} (orig {}): q {} vs {}",
                k + 1,
                o + 1,
                a.charge,
                b.charge
            ));
            break;
        }
    }
    let mapped = remap(&torsions_as_one(&sys), &order);
    let (mut ours, mut theirs) = (inventory(&mapped), inventory(&reference));
    let impropers = |m: &mut BTreeMap<String, usize>| -> BTreeMap<String, usize> {
        let keys: Vec<String> = m.keys().filter(|k| k.starts_with("i ")).cloned().collect();
        let mut out = BTreeMap::new();
        for k in keys {
            let c = m.remove(&k).unwrap();
            // "i [a, b, c, d] rest": keep the centre (third) and the sorted set.
            let (atoms, rest) = k[2..].split_once(']').unwrap();
            let v: Vec<usize> = atoms
                .trim_start_matches('[')
                .split(", ")
                .map(|x| x.parse().unwrap())
                .collect();
            let mut outer = vec![v[0], v[1], v[3]];
            outer.sort();
            *out.entry(format!("centre {} outer {outer:?}{rest}", v[2]))
                .or_insert(0) += c;
        }
        out
    };
    let (io, it) = (impropers(&mut ours), impropers(&mut theirs));
    if ours != theirs {
        let d: Vec<&String> = ours
            .keys()
            .filter(|k| ours.get(*k) != theirs.get(*k))
            .take(5)
            .collect();
        let e: Vec<&String> = theirs
            .keys()
            .filter(|k| ours.get(*k) != theirs.get(*k))
            .take(5)
            .collect();
        fails.push(format!(
            "{case} scrambled: inventory differs; ours {d:?}; OpenMM {e:?}"
        ));
    }
    if io != it {
        fails.push(format!("{case} scrambled: improper sets differ"));
    }
    // Energies: everything but impropers exactly as OpenMM.
    let x: Vec<[f64; 3]> = sys.coords.clone();
    let kc = json["coulomb_constant"].as_f64().unwrap();
    let (e, _) = energy::evaluate(&sys, &x, kc);
    let (eref, _) = energy::evaluate(&torsions_as_one(&reference), &reference.coords, kc);
    for (what, ours, theirs) in [
        ("bond", e.bond, eref.bond),
        ("angle", e.angle, eref.angle),
        ("proper", e.proper, eref.proper),
        ("coulomb", e.coulomb, eref.coulomb),
        ("lj", e.lj, eref.lj),
    ] {
        if (ours - theirs).abs() > 1e-6 + 1e-9 * theirs.abs() {
            fails.push(format!(
                "{case} scrambled {what}: {ours:.8} vs OpenMM {theirs:.8}"
            ));
        }
    }
    eprintln!(
        "{case} scrambled: improper energy {:.6} vs OpenMM {:.6} (outer-atom order of symmetric atoms)",
        e.improper, eref.improper
    );
    fails
}

#[test]
fn water_and_ions() {
    let mut f = check_named("water_ions");
    f.extend(check_scrambled("water_ions"));
    assert!(f.is_empty(), "{}", f.join("\n"));
}

#[test]
#[ignore = "slow in debug builds; run with --release --ignored"]
fn proteins_named() {
    let mut f = Vec::new();
    for c in ["a2a_fixed", "cdk2"] {
        f.extend(check_named(c));
    }
    assert!(f.is_empty(), "{}", f.join("\n"));
}

#[test]
#[ignore = "slow in debug builds; run with --release --ignored"]
fn proteins_scrambled() {
    let mut f = Vec::new();
    for c in ["a2a_fixed", "cdk2"] {
        f.extend(check_scrambled(c));
    }
    assert!(f.is_empty(), "{}", f.join("\n"));
}
