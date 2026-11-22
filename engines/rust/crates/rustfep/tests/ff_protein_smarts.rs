//! Criterion F1b (docs/forcefield-import.md): the SMARTS matcher on a whole
//! protein (CDK2 chain A, 4825 atoms) finds exactly RDKit's tagged matches
//! for every Sage SMIRKS (count and SHA-256 of the sorted list), and its
//! run time is reported.

use rustfep::ff::perception::Perception;
use rustfep::ff::sdf;
use rustfep::ff::smarts::Smarts;
use rustfep::reference::fixture;
use serde_json::Value;
use sha2::{Digest, Sha256};

#[test]
fn protein_matches_equal_rdkit() {
    let refp = fixture("ff/protein_smarts_reference.json");
    let dir = refp.parent().unwrap().to_path_buf();
    let reference: Value = serde_json::from_str(&std::fs::read_to_string(&refp).unwrap()).unwrap();
    let mol = sdf::read_sdf(&std::fs::read_to_string(dir.join("protein_cdk2.sdf")).unwrap())
        .unwrap()
        .remove(0);
    assert_eq!(mol.atoms.len() as u64, reference["atoms"].as_u64().unwrap());
    let t0 = std::time::Instant::now();
    let p = Perception::new(&mol);
    let t_perc = t0.elapsed();
    let mut fails = Vec::new();
    let mut total = 0usize;
    let t1 = std::time::Instant::now();
    for (smirks, want) in reference["smirks"].as_object().unwrap() {
        let q = Smarts::parse(smirks).unwrap();
        let mut tuples = q.tagged_matches(&mol, &p);
        tuples.sort();
        tuples.dedup();
        total += tuples.len();
        let text: Vec<String> = tuples
            .iter()
            .map(|t| {
                t.iter()
                    .map(|a| a.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let digest: String = Sha256::digest(text.join("\n").as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let (n, h) = (
            want[0].as_u64().unwrap() as usize,
            want[1].as_str().unwrap(),
        );
        if tuples.len() != n || digest != h {
            fails.push(format!("{smirks}: {} matches vs RDKit {n}", tuples.len()));
        }
    }
    let t_match = t1.elapsed();
    eprintln!(
        "{} atoms: perception {:.3} s, {} SMIRKS {:.3} s ({} matches); RDKit {:.3} s",
        mol.atoms.len(),
        t_perc.as_secs_f64(),
        reference["smirks"].as_object().unwrap().len(),
        t_match.as_secs_f64(),
        total,
        reference["rdkit_seconds"].as_f64().unwrap()
    );
    assert!(
        fails.is_empty(),
        "{} mismatches:\n{}",
        fails.len(),
        fails[..fails.len().min(20)].join("\n")
    );
}
