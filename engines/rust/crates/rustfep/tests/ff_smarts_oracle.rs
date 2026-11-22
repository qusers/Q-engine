//! Criterion F1 (docs/forcefield-import.md): on the ligand corpus (the FEP
//! benchmark sets plus hand-picked edge cases), per-atom and per-bond MDL
//! aromaticity equals RDKit's, and for every distinct Sage 2.2.1/2.3.0 SMIRKS
//! the set of tagged matches equals RDKit `GetSubstructMatches(uniquify =
//! False)` on the molecule prepared as OpenFF does. Zero mismatches.
//! Fixtures: `scripts/forcefield/smarts_reference.py` (see README).

use std::collections::BTreeSet;

use rustfep::ff::perception::Perception;
use rustfep::ff::sdf::read_sdf;
use rustfep::ff::smarts::Smarts;
use rustfep::reference::fixture;
use serde_json::Value;

type Tuples = BTreeSet<Vec<usize>>;

fn tuples(v: &Value) -> Tuples {
    v.as_array()
        .unwrap()
        .iter()
        .map(|t| {
            t.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect()
        })
        .collect()
}

#[test]
fn smarts_and_aromaticity_match_rdkit() {
    let reference: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("ff/smarts_reference.json")).unwrap(),
    )
    .unwrap();
    let molecules = read_sdf(&std::fs::read_to_string(fixture("ff/corpus.sdf")).unwrap()).unwrap();
    let records = reference["molecules"].as_array().unwrap();
    assert_eq!(molecules.len(), records.len());
    assert!(records.len() >= 500, "corpus too small: {}", records.len());
    let smirks: Vec<Smarts> = reference["smirks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| Smarts::parse(s.as_str().unwrap()).unwrap())
        .collect();
    assert!(smirks.len() >= 500, "too few SMIRKS: {}", smirks.len());

    let mut mismatches: Vec<String> = Vec::new();
    let (mut pairs, mut tuples_compared, mut arom_atoms) = (0usize, 0usize, 0usize);
    let empty = Value::Array(Vec::new());
    for (mol, rec) in molecules.iter().zip(records) {
        let name = rec["name"].as_str().unwrap();
        assert_eq!(mol.name, name);
        assert_eq!(mol.atoms.len() as u64, rec["n_atoms"].as_u64().unwrap());
        let p = Perception::new(mol);

        let want_atoms: BTreeSet<usize> = rec["aromatic_atoms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        let got_atoms: BTreeSet<usize> = (0..mol.atoms.len())
            .filter(|&a| p.aromatic_atom[a])
            .collect();
        arom_atoms += want_atoms.len();
        if want_atoms != got_atoms {
            mismatches.push(format!(
                "{name}: aromatic atoms rustFEP {got_atoms:?} RDKit {want_atoms:?}"
            ));
        }
        let want_bonds = tuples(&rec["aromatic_bonds"]);
        let got_bonds: Tuples = mol
            .bonds
            .iter()
            .enumerate()
            .filter(|(k, _)| p.aromatic_bond[*k])
            .map(|(_, b)| vec![b.i.min(b.j), b.i.max(b.j)])
            .collect();
        if want_bonds != got_bonds {
            mismatches.push(format!(
                "{name}: aromatic bonds rustFEP {got_bonds:?} RDKit {want_bonds:?}"
            ));
        }

        for (k, query) in smirks.iter().enumerate() {
            let want = tuples(rec["matches"].get(k.to_string()).unwrap_or(&empty));
            let got_list = query.tagged_matches(mol, &p);
            let got: Tuples = got_list.iter().cloned().collect();
            assert_eq!(
                got.len(),
                got_list.len(),
                "tagged_matches returned duplicates"
            );
            pairs += 1;
            tuples_compared += want.len();
            if want != got {
                let missing: Vec<_> = want.difference(&got).take(3).collect();
                let extra: Vec<_> = got.difference(&want).take(3).collect();
                mismatches.push(format!(
                    "{name} × {}: RDKit {} rustFEP {} (missing {missing:?}, extra {extra:?})",
                    query.source(),
                    want.len(),
                    got.len()
                ));
            }
        }
    }
    println!(
        "{} molecules, {} SMIRKS, {pairs} pairs, {tuples_compared} reference tuples, \
         {arom_atoms} aromatic atoms; {} mismatches",
        molecules.len(),
        smirks.len(),
        mismatches.len()
    );
    assert!(
        mismatches.is_empty(),
        "{} mismatches; first:\n{}",
        mismatches.len(),
        mismatches
            .iter()
            .take(25)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}
