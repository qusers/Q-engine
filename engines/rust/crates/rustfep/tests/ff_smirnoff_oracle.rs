//! Criterion F2 (docs/forcefield-import.md): SMIRNOFF assignment equals
//! OpenFF Toolkit's `label_molecules` for every corpus molecule and Sage
//! 2.2.1/2.3.0 (constrained and unconstrained), and the parameterised
//! systems equal OpenFF Interchange's (exact interaction inventory, per-atom
//! parameters and energies) on the OpenMM fixtures.

use rustfep::ff::smirnoff::{self, SmirnoffForceField};
use rustfep::ff::system::System;
use rustfep::ff::{energy, openmm_system, pdb, sdf};
use rustfep::reference::fixture;
use serde_json::Value;
use std::collections::BTreeMap;

fn load_ff(dir: &std::path::Path, name: &str) -> SmirnoffForceField {
    let text = std::fs::read_to_string(dir.join(name)).unwrap();
    SmirnoffForceField::parse(&[(name.to_string(), text)]).unwrap()
}

#[test]
fn labels_match_openff_toolkit() {
    let labels_path = fixture("ff/smirnoff_labels.json");
    let dir = labels_path.parent().unwrap().to_path_buf();
    let reference: Value =
        serde_json::from_str(&std::fs::read_to_string(&labels_path).unwrap()).unwrap();
    let mols = sdf::read_sdf(&std::fs::read_to_string(dir.join("corpus.sdf")).unwrap()).unwrap();
    assert_eq!(mols.len() as u64, reference["molecules"].as_u64().unwrap());
    let mut fails = Vec::new();
    let mut compared = 0usize;
    for (name, per_mol) in reference["forcefields"].as_object().unwrap() {
        let ff = load_ff(&dir, name);
        for (k, (mol, want)) in mols.iter().zip(per_mol.as_array().unwrap()).enumerate() {
            let got = smirnoff::label(&ff, mol);
            for (handler, entries) in want.as_object().unwrap() {
                let want: BTreeMap<Vec<usize>, String> = entries
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|e| {
                        let atoms = e[0]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|a| a.as_u64().unwrap() as usize)
                            .collect();
                        (atoms, e[1].as_str().unwrap().to_string())
                    })
                    .collect();
                let empty = BTreeMap::new();
                let ours = got.handlers.get(handler).unwrap_or(&empty);
                compared += want.len();
                if ours != &want {
                    let diff: Vec<String> = want
                        .iter()
                        .filter(|(k, v)| ours.get(*k) != Some(v))
                        .take(3)
                        .map(|(k, v)| format!("{k:?}: OpenFF {v}, ours {:?}", ours.get(k)))
                        .chain(
                            ours.keys()
                                .filter(|k| !want.contains_key(*k))
                                .take(2)
                                .map(|k| format!("{k:?}: extra")),
                        )
                        .collect();
                    fails.push(format!(
                        "{name} mol {k} ({}) {handler}: {}",
                        mol.name,
                        diff.join("; ")
                    ));
                }
            }
        }
    }
    assert!(compared > 100_000, "only {compared} labels compared");
    eprintln!("{compared} labels compared");
    assert!(
        fails.is_empty(),
        "{} mismatches:\n{}",
        fails.len(),
        fails[..fails.len().min(30)].join("\n")
    );
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn inventory(s: &System) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    let r = |v: f64| format!("{:.8e}", v);
    let mut add = |k: String| *m.entry(k).or_insert(0) += 1;
    for b in &s.bonds {
        add(format!(
            "b {} {} {} {}",
            b.i.min(b.j),
            b.i.max(b.j),
            r(b.k),
            r(b.r0)
        ));
    }
    for a in &s.angles {
        add(format!(
            "a {} {} {} {} {}",
            a.i.min(a.k_atom),
            a.j,
            a.i.max(a.k_atom),
            r(a.k),
            r(a.theta0)
        ));
    }
    for t in s.propers.iter().chain(&s.impropers) {
        for term in &t.terms {
            if term.k == 0.0 {
                continue;
            }
            let at = if t.atoms[0] > t.atoms[3] {
                [t.atoms[3], t.atoms[2], t.atoms[1], t.atoms[0]]
            } else {
                t.atoms
            };
            add(format!(
                "t {at:?} {} {} {}",
                term.periodicity,
                r(term.phase),
                r(term.k)
            ));
        }
    }
    m
}

#[test]
fn systems_match_openff_interchange() {
    let dir = fixture("ff_openmm/water_ions.json")
        .parent()
        .unwrap()
        .to_path_buf();
    let mut cases: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .strip_suffix(".sdf")
                .map(str::to_string)
        })
        .collect();
    cases.sort();
    assert!(cases.len() >= 40);
    let mut fails = Vec::new();
    for case in &cases {
        let ffname = if case.contains("2.2.1") {
            "openff-2.2.1.offxml"
        } else {
            "openff-2.3.0.offxml"
        };
        let ff = load_ff(&dir, ffname);
        let mols =
            sdf::read_sdf(&std::fs::read_to_string(dir.join(format!("{case}.sdf"))).unwrap())
                .unwrap();
        let json: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join(format!("{case}.json"))).unwrap(),
        )
        .unwrap();
        let mut mol = mols[0].clone();
        let q: Vec<f64> = json["charges"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        mol.partial_charges = Some(q);
        let (mut sys, _) =
            smirnoff::parameterize(&ff, &mol, "LIG").unwrap_or_else(|e| panic!("{case}: {e}"));
        // The fixtures use the constrained Sage files: Interchange replaces
        // constrained bonds (X-H) by constraints without a harmonic term.
        for c in &sys.constraints.clone() {
            for b in sys
                .bonds
                .iter_mut()
                .filter(|b| (b.i, b.j) == (c.i.min(c.j), c.i.max(c.j)))
            {
                b.k = 0.0;
            }
        }
        let p =
            pdb::parse(&std::fs::read_to_string(dir.join(format!("{case}.pdb"))).unwrap()).unwrap();
        let reference = openmm_system::read(
            &std::fs::read_to_string(dir.join(format!("{case}_system.xml"))).unwrap(),
            &p,
        )
        .unwrap();
        for (k, (a, b)) in sys.atoms.iter().zip(&reference.atoms).enumerate() {
            if !(close(a.mass, b.mass)
                && close(a.charge, b.charge)
                && close(a.sigma, b.sigma)
                && close(a.epsilon, b.epsilon))
            {
                fails.push(format!(
                    "{case}: atom {k}: {:?} vs {:?}",
                    (a.mass, a.charge, a.sigma, a.epsilon),
                    (b.mass, b.charge, b.sigma, b.epsilon)
                ));
                break;
            }
        }
        let (ours, theirs) = (inventory(&sys), inventory(&reference));
        if ours != theirs {
            let a: Vec<&String> = ours
                .keys()
                .filter(|k| ours.get(*k) != theirs.get(*k))
                .take(3)
                .collect();
            let b: Vec<&String> = theirs
                .keys()
                .filter(|k| ours.get(*k) != theirs.get(*k))
                .take(3)
                .collect();
            fails.push(format!("{case}: inventory; ours {a:?}; Interchange {b:?}"));
        }
        if !close(sys.coulomb14_scale, reference.coulomb14_scale)
            || !close(sys.lj14_scale, reference.lj14_scale)
        {
            fails.push(format!(
                "{case}: 1-4 scales {} {} vs {} {}",
                sys.coulomb14_scale,
                sys.lj14_scale,
                reference.coulomb14_scale,
                reference.lj14_scale
            ));
        }
        let kc = json["coulomb_constant"].as_f64().unwrap();
        let (e, _) = energy::evaluate(&sys, &sys.coords, kc);
        let get = |f: &str| {
            json["forces"]
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["force"] == f)
                .map_or(0.0, |v| v["energy"].as_f64().unwrap())
        };
        for (what, ours, theirs) in [
            ("bond", e.bond, get("HarmonicBondForce")),
            ("angle", e.angle, get("HarmonicAngleForce")),
            (
                "torsion",
                e.proper + e.improper,
                get("PeriodicTorsionForce"),
            ),
            ("nonbonded", e.coulomb + e.lj, get("NonbondedForce")),
        ] {
            if (ours - theirs).abs() > 1e-6 + 1e-9 * theirs.abs() {
                fails.push(format!("{case} {what}: {ours:.8} vs OpenMM {theirs:.8}"));
            }
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn water_and_ions_take_library_charges() {
    let dir = fixture("ff/smirnoff_labels.json")
        .parent()
        .unwrap()
        .to_path_buf();
    let ff = load_ff(&dir, "openff_unconstrained-2.3.0.offxml");
    let water = "\n  test\n\n  3  2  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n    0.9572    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n   -0.2400    0.9266    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0\n  1  3  1  0\nM  END\n$$$$\n";
    let mol = &sdf::read_sdf(water).unwrap()[0];
    let (sys, _) = smirnoff::parameterize(&ff, mol, "HOH").unwrap();
    let q: Vec<f64> = sys.atoms.iter().map(|a| a.charge).collect();
    assert!(
        (q[0] + 0.834).abs() < 1e-12 && (q[1] - 0.417).abs() < 1e-12,
        "{q:?}"
    );
    // TIP3P rigid-water constraints survive in the unconstrained file.
    assert_eq!(sys.constraints.len(), 3);
    // A ligand without charges is rejected with a clear message.
    let benzene_like = "\n  t\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n    1.0900    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  1  0\nM  END\n$$$$\n";
    let m = &sdf::read_sdf(benzene_like).unwrap()[0];
    let err = smirnoff::parameterize(&ff, m, "LIG").unwrap_err();
    assert!(err.contains("PartialCharge"), "{err}");
}
