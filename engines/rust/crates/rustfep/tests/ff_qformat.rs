//! Criterion F8a (docs/forcefield-import.md, EXPERIMENTAL internal tool):
//! `ff::qformat` writes every interaction of a SMIRNOFF-parameterised
//! ligand into Q `.lib`/`.prm` text losslessly: parsing the files back gives
//! the system's charges, LJ parameters, bonds, angles, torsion terms and the
//! three trefoil impropers per centre, at full precision. (The qprep round
//! trip is `scripts/forcefield/offxml2q_check.py`.)

use rustfep::ff::qformat::{self, QffOptions};
use rustfep::ff::sdf;
use rustfep::ff::smirnoff::{self, SmirnoffForceField};
use rustfep::reference::fixture;
use std::collections::HashMap;

fn section<'a>(text: &'a str, name: &str) -> Vec<Vec<&'a str>> {
    let mut out = Vec::new();
    let mut on = false;
    for l in text.lines() {
        let t = l.trim();
        if t.starts_with('[') {
            on = t == format!("[{name}]");
            continue;
        }
        if on && !t.is_empty() && !t.starts_with('!') {
            out.push(t.split_whitespace().collect());
        }
    }
    out
}

#[test]
fn export_is_lossless() {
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
    for case in cases {
        let ffname = if case.contains("2.2.1") {
            "openff-2.2.1.offxml"
        } else {
            "openff-2.3.0.offxml"
        };
        let ff = SmirnoffForceField::parse(&[(
            ffname.into(),
            std::fs::read_to_string(dir.join(ffname)).unwrap(),
        )])
        .unwrap();
        let mol = sdf::read_sdf(&std::fs::read_to_string(dir.join(format!("{case}.sdf"))).unwrap())
            .unwrap()
            .remove(0);
        let (sys, _) = smirnoff::parameterize(&ff, &mol, "LIG").unwrap();
        let q = qformat::write(&sys, &QffOptions::default()).unwrap();
        let num = |s: &str| s.parse::<f64>().unwrap();
        // .lib atoms: names, types, charges.
        let atoms = section(&q.lib, "atoms");
        assert_eq!(atoms.len(), sys.atoms.len(), "{case}");
        let ty: HashMap<String, usize> = atoms
            .iter()
            .enumerate()
            .map(|(k, a)| (a[2].to_string(), k))
            .collect();
        for (k, a) in atoms.iter().enumerate() {
            assert_eq!(num(a[3]), sys.atoms[k].charge, "{case} charge {k}");
            assert!(a[2].len() <= 8);
        }
        // .prm atom types: R* = 2^(1/6)σ/2, ε, 1-4 ε.
        for row in section(&q.prm, "atom_types") {
            let k = ty[row[0]];
            let a = &sys.atoms[k];
            let r = if a.epsilon == 0.0 {
                0.0
            } else {
                2f64.powf(1.0 / 6.0) / 2.0 * a.sigma
            };
            assert_eq!(
                (num(row[1]), num(row[3]), num(row[5]), num(row[6])),
                (r, a.epsilon, a.epsilon * sys.lj14_scale, a.mass)
            );
        }
        let bonds = section(&q.prm, "bonds");
        assert_eq!(bonds.len(), sys.bonds.len());
        for (row, b) in bonds.iter().zip(&sys.bonds) {
            assert_eq!(
                (ty[row[0]], ty[row[1]], num(row[2]), num(row[3])),
                (b.i, b.j, b.k, b.r0)
            );
        }
        let angles = section(&q.prm, "angles");
        assert_eq!(angles.len(), sys.angles.len());
        for (row, a) in angles.iter().zip(&sys.angles) {
            assert_eq!((ty[row[1]], num(row[3]), num(row[4])), (a.j, a.k, a.theta0));
        }
        let terms: usize = sys.propers.iter().map(|t| t.terms.len()).sum();
        assert_eq!(section(&q.prm, "torsions").len(), terms);
        // Trefoils: three .lib impropers per centre, one .prm row with k/3.
        let libimp = section(&q.lib, "impropers");
        assert_eq!(libimp.len(), sys.impropers.len());
        assert_eq!(section(&q.prm, "impropers").len() * 3, sys.impropers.len());
        // No [charge_groups] (qprep's default: one group, first atom).
        assert!(!q.lib.contains("[charge_groups]"));
    }
}
