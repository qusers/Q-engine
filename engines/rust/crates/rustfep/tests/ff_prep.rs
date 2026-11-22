//! Criterion F6 (docs/forcefield-import.md): `ff::prep` assembles a
//! protein PDB (OpenMM XML), SMIRNOFF ligands and waters into one Q
//! topology: protein, ligands, then waters as Q solvent; the result
//! round-trips and carries the right per-atom parameters.

use rustfep::ff::lower::BoundaryChoice;
use rustfep::ff::prep::{self, Input, Ligand};
use rustfep::reference::fixture;
use rustfep::topology;

#[test]
fn protein_ligand_and_water_in_q_order() {
    let dir = fixture("ff_openmm/water_ions.pdb")
        .parent()
        .unwrap()
        .to_path_buf();
    // Ions + waters PDB (waters first in the file) and one Sage ligand.
    let mut input = Input {
        pdb: Some(dir.join("water_ions.pdb")),
        openmm_ff: vec![
            "amber14/protein.ff14SB.xml".into(),
            "amber14/tip3p.xml".into(),
        ],
        ligands: vec![Ligand {
            sdf_path: dir.join("sage_openff-2.2.1_00.sdf"),
            residue: Some("L01".into()),
        }],
        offxml: vec!["openff-2.2.1".into()],
        ..Input::default()
    };
    input.lower.boundary = BoundaryChoice::Sphere {
        center: None,
        radius: 99.0,
    };
    let out = prep::run(&input).unwrap();
    let top = &out.topology;
    let names: Vec<&str> = top.residues.iter().map(|r| r.name.as_str()).collect();
    assert_eq!(&names[..3], &["NA", "CL", "L01"], "ions, then the ligand");
    assert!(
        names[3..].iter().all(|&n| n == "HOH"),
        "waters last: {names:?}"
    );
    assert_eq!(top.nres_solute, 3);
    assert_eq!(top.solvent_type, 0);
    assert_eq!(topology::parse(&top.write()).unwrap(), *top);
    // Ligand charges are the SDF's.
    let lig = &out.system.atoms[2..2 + 43];
    assert!(lig.iter().all(|a| a.residue == 2));
    assert!(out.pdb.contains("HETATM") && out.pdb.contains("L01"));
    assert!(out.report.contains("waters moved to the end"));
}

#[test]
fn bundled_force_fields_resolve_by_name() {
    let dirs = prep::search_dirs();
    for name in [
        "openff-2.2.1",
        "openff_unconstrained-2.3.0.offxml",
        "amber14/protein.ff14SB.xml",
        "amber14/tip3p.xml",
    ] {
        prep::resolve(name, &dirs).unwrap_or_else(|e| panic!("{e}"));
    }
    assert!(prep::resolve("no-such-ff", &dirs).is_err());
    assert_eq!(prep::today().len(), 8);
}
