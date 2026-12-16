//! Criterion 3b (specifications/readers.md): rustFEP's FEP loader reproduces Q's own
//! loader exactly on every corpus pairing, and rejects what Q rejects.

use rustfep::reference::fixture;
use rustfep::{fep, topology};

#[test]
fn fep_loader_matches_q_loader_dumps() {
    let index_path = fixture("readers/index.json");
    let root = index_path.parent().unwrap().to_path_buf();
    let index = std::fs::read_to_string(&index_path).unwrap();
    // Extract the "feps" entries without a JSON dependency.
    let feps = &index[index.find("\"feps\"").expect("no feps in index")..];
    let mut cases: Vec<(String, String, String)> = Vec::new();
    let (mut fep_blob, mut top_blob) = (String::new(), String::new());
    for line in feps.lines().map(str::trim) {
        let value = |prefix: &str| {
            line.strip_prefix(prefix)
                .map(|r| r.trim_end_matches(',').trim_matches('"').to_string())
        };
        if let Some(v) = value("\"fep\": ") {
            fep_blob = v;
        } else if let Some(v) = value("\"top\": ") {
            top_blob = v;
        } else if let Some(v) = value("\"status\": ") {
            cases.push((fep_blob.clone(), top_blob.clone(), v));
        }
    }
    cases.sort();
    cases.dedup();
    assert!(cases.len() >= 690, "corpus too small: {}", cases.len());
    let (mut compared, mut rejected, mut failures) = (0, 0, Vec::new());
    for (fep_blob, top_blob, status) in &cases {
        let top =
            topology::read(&root.join(format!("top/{top_blob}.top"))).expect("corpus topology");
        let text = String::from_utf8_lossy(
            &std::fs::read(root.join(format!("fep/{fep_blob}.fep"))).unwrap(),
        )
        .into_owned();
        let name = format!("{fep_blob} with {top_blob}");
        match (status.as_str(), fep::load(&text, &top)) {
            ("ok", Ok(f)) => {
                let expected =
                    std::fs::read_to_string(root.join(format!("fep/{fep_blob}__{top_blob}.dump")))
                        .unwrap();
                let actual = f.canonical_dump(top.atom_types.len());
                if actual == expected {
                    compared += 1;
                } else {
                    let at = actual
                        .lines()
                        .zip(expected.lines())
                        .position(|(a, b)| a != b);
                    let detail = at.map_or("length".to_string(), |k| {
                        format!(
                            "line {}: rust {:?} q {:?}",
                            k + 1,
                            actual.lines().nth(k).unwrap(),
                            expected.lines().nth(k).unwrap()
                        )
                    });
                    failures.push(format!("{name}: {detail}"));
                }
            }
            ("ok", Err(e)) => failures.push(format!("{name}: Q accepts, rustFEP rejects: {e}")),
            (_, Ok(_)) => failures.push(format!("{name}: Q {status}, rustFEP accepts")),
            (_, Err(_)) => rejected += 1,
        }
    }
    assert_eq!(compared + rejected + failures.len(), cases.len());
    assert!(
        rejected >= 16,
        "expected Q's rejections in the corpus, got {rejected}"
    );
    assert!(
        failures.is_empty(),
        "{} of {} differ:\n{}",
        failures.len(),
        cases.len(),
        failures.join("\n")
    );
}
