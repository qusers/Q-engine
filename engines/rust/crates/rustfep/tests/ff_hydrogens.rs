//! Criterion F7a (docs/forcefield-import.md): hydrogens missing from a PDB
//! are rebuilt with the force field's names and parameters, at positions
//! close to the originals, and residue names decide protonation states the
//! way Q does (GLH without HE2 stays neutral).

use rustfep::ff::energy;
use rustfep::ff::openmm_system;
use rustfep::ff::openmm_xml::{self, BuildOptions, ForceFieldXml};
use rustfep::ff::pdb;
use rustfep::reference::fixture;
use std::collections::HashMap;

fn ff() -> ForceFieldXml {
    let dir = fixture("ff_openmm/protein.ff14SB.xml")
        .parent()
        .unwrap()
        .to_path_buf();
    ForceFieldXml::load(&["protein.ff14SB.xml".into(), "tip3p.xml".into()], &[dir]).unwrap()
}

fn key(sys: &rustfep::ff::system::System, a: usize) -> (i32, String, String) {
    let r = &sys.residues[sys.atoms[a].residue];
    (r.number, r.chain.clone(), sys.atoms[a].name.clone())
}

#[test]
fn stripped_hydrogens_are_rebuilt() {
    let dir = fixture("ff_openmm/cdk2.pdb")
        .parent()
        .unwrap()
        .to_path_buf();
    let text = std::fs::read_to_string(dir.join("cdk2.pdb")).unwrap();
    let full = pdb::parse(&text).unwrap();
    // Reference: the complete PDB built the same way (its parameters equal
    // OpenMM's createSystem, criterion F5), with force-field atom names.
    let (reference, _) = openmm_xml::build(&ff(), &full, &BuildOptions::default()).unwrap();
    let omm = openmm_system::read(
        &std::fs::read_to_string(dir.join("cdk2_system.xml")).unwrap(),
        &full,
    )
    .unwrap();
    assert!(
        reference
            .atoms
            .iter()
            .zip(&omm.atoms)
            .all(|(a, b)| a.charge == b.charge)
    );
    // Remove every hydrogen of residues 20-60 of chain A (all residue types,
    // backbone H, rotors, aromatic and amide H) except histidines, whose
    // tautomer a bare HIS does not determine (rustFEP then asks for HID,
    // HIE or HIP, as Q needs).
    let mut stripped = full.clone();
    stripped.atoms.retain(|a| {
        !(a.element == "H"
            && a.chain == "A"
            && (20..=60).contains(&a.res_seq)
            && a.res_name != "HIS")
    });
    stripped.ter_after.clear();
    stripped.conect.clear();
    let removed = full.atoms.len() - stripped.atoms.len();
    assert!(removed > 300, "only {removed} hydrogens removed");
    let (sys, report) = openmm_xml::build(&ff(), &stripped, &BuildOptions::default()).unwrap();
    assert_eq!(report.built_hydrogens, removed);
    assert_eq!(sys.atoms.len(), reference.atoms.len());
    // Same atoms (by residue and name) with the same parameters.
    let refmap: HashMap<_, usize> = (0..reference.atoms.len())
        .map(|a| (key(&reference, a), a))
        .collect();
    let (mut sq_fixed, mut n_fixed, mut sq_rot, mut n_rot) = (0.0, 0, 0.0, 0);
    let nb = sys.neighbours();
    for a in 0..sys.atoms.len() {
        let k = key(&sys, a);
        // Symmetric hydrogens may swap labels (HB2/HB3, HD21/HD22): match
        // each built H to the nearest original H of the same parent.
        let r = *refmap
            .get(&k)
            .unwrap_or_else(|| panic!("atom {k:?} not in the reference"));
        let (x, y) = (&sys.atoms[a], &reference.atoms[r]);
        assert!(
            (x.charge - y.charge).abs() < 1e-12
                && (x.sigma - y.sigma).abs() < 1e-9
                && (x.epsilon - y.epsilon).abs() < 1e-12,
            "{k:?}"
        );
        if x.element == 1 && (20..=60).contains(&k.0) && k.1 == "A" {
            let parent = nb[a][0];
            let heavy_nbrs = nb[parent]
                .iter()
                .filter(|&&b| sys.atoms[b].element != 1)
                .count();
            let siblings: Vec<usize> = nb[parent]
                .iter()
                .copied()
                .filter(|&b| sys.atoms[b].element == 1)
                .collect();
            let d2 = siblings
                .iter()
                .filter_map(|&b| refmap.get(&key(&sys, b)))
                .map(|&o| {
                    (0..3)
                        .map(|c| (sys.coords[a][c] - reference.coords[o][c]).powi(2))
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min);
            if heavy_nbrs >= 2
                || sys.atoms[parent].element == 6 && heavy_nbrs == 1 && siblings.len() == 1
            {
                sq_fixed += d2;
                n_fixed += 1;
            } else {
                sq_rot += d2;
                n_rot += 1;
            }
        }
    }
    let rmsd_fixed = (sq_fixed / f64::from(n_fixed)).sqrt();
    let rmsd_rot = (sq_rot / f64::from(n_rot.max(1))).sqrt();
    // Energies: the rebuilt structure against OpenMM's original coordinates.
    let kc = energy::OPENMM_COULOMB;
    let (e_built, _) = energy::evaluate(&sys, &sys.coords, kc);
    let order: Vec<usize> = (0..sys.atoms.len())
        .map(|a| refmap[&key(&sys, a)])
        .collect();
    let x_ref: Vec<[f64; 3]> = order.iter().map(|&r| reference.coords[r]).collect();
    let (e_orig, _) = energy::evaluate(&sys, &x_ref, kc);
    eprintln!(
        "rebuilt {removed} H: RMSD {rmsd_fixed:.3} A ({n_fixed} determined by geometry), {rmsd_rot:.3} A ({n_rot} rotor H); \
         energy {:.2} vs original {:.2} kcal/mol",
        e_built.total(),
        e_orig.total()
    );
    assert!(rmsd_fixed < 0.15, "geometry-determined H RMSD {rmsd_fixed}");
    assert!(
        e_built.total() < e_orig.total() + 25.0,
        "rebuilt H much worse than OpenMM's"
    );
}

#[test]
fn residue_name_decides_protonation() {
    let dir = fixture("ff_openmm/cdk2.pdb")
        .parent()
        .unwrap()
        .to_path_buf();
    let mut p = pdb::parse(&std::fs::read_to_string(dir.join("cdk2.pdb")).unwrap()).unwrap();
    p.conect.clear();
    let glu = p
        .atoms
        .iter()
        .find(|a| a.res_name == "GLU")
        .map(|a| (a.chain.clone(), a.res_seq))
        .unwrap();
    for a in p
        .atoms
        .iter_mut()
        .filter(|a| (a.chain.clone(), a.res_seq) == glu)
    {
        a.res_name = "GLH".into();
    }
    let (sys, report) = openmm_xml::build(&ff(), &p, &BuildOptions::default()).unwrap();
    assert_eq!(report.built_hydrogens, 1);
    let r = sys
        .residues
        .iter()
        .position(|r| (r.chain.clone(), r.number) == glu)
        .unwrap();
    assert_eq!(sys.residues[r].name, "GLH");
    let he2 = sys
        .atoms
        .iter()
        .position(|a| a.residue == r && a.name == "HE2")
        .expect("HE2 built");
    let oe2 = sys
        .atoms
        .iter()
        .position(|a| a.residue == r && a.name == "OE2")
        .unwrap();
    let d: f64 = (0..3)
        .map(|c| (sys.coords[he2][c] - sys.coords[oe2][c]).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!((d - 0.974).abs() < 0.05, "O-H {d}");
    let q: f64 = sys
        .atoms
        .iter()
        .filter(|a| a.residue == r)
        .map(|a| a.charge)
        .sum();
    assert!(q.abs() < 1e-9, "GLH is neutral: {q}");
    // A residue named GLU keeps its charge.
    let (sys2, _) = openmm_xml::build(
        &ff(),
        &pdb::parse(&std::fs::read_to_string(dir.join("cdk2.pdb")).unwrap()).unwrap(),
        &BuildOptions::default(),
    )
    .unwrap();
    let q2: f64 = sys2.atoms.iter().map(|a| a.charge).sum();
    let q1: f64 = sys.atoms.iter().map(|a| a.charge).sum();
    assert!((q1 - q2 - 1.0).abs() < 1e-9);
}
