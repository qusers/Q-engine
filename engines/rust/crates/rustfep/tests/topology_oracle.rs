//! Criterion 3a (specifications/readers.md): rustFEP's topology reader reproduces Q's
//! own reader exactly on every corpus topology, and rejects what Q rejects.

use rustfep::reference::fixture;
use rustfep::topology;

#[test]
fn topology_reader_matches_q_reader_dumps() {
    let index_path = fixture("readers/index.json");
    let dir = index_path.parent().unwrap().join("top");
    let index = std::fs::read_to_string(&index_path).unwrap();
    // Minimal extraction of "blob"/"status" pairs; avoids a JSON dependency.
    let mut blobs: Vec<(String, String)> = Vec::new();
    for line in index.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("\"blob\": \"") {
            blobs.push((rest.trim_end_matches("\",").to_string(), String::new()));
        } else if let Some(rest) = line.strip_prefix("\"status\": \"") {
            blobs.last_mut().unwrap().1 = rest.trim_end_matches('"').to_string();
        }
    }
    blobs.sort();
    blobs.dedup();
    assert!(blobs.len() >= 78, "corpus too small: {}", blobs.len());
    let mut failures = Vec::new();
    let (mut compared, mut rejected) = (0, 0);
    for (blob, status) in &blobs {
        let parsed = topology::read(&dir.join(format!("{blob}.top")));
        match (status.as_str(), parsed) {
            ("ok", Ok(top)) => {
                let expected = std::fs::read_to_string(dir.join(format!("{blob}.dump"))).unwrap();
                let actual = top.canonical_dump();
                compared += 1;
                if actual != expected {
                    let line = actual
                        .lines()
                        .zip(expected.lines())
                        .position(|(a, b)| a != b)
                        .map_or("length".to_string(), |k| {
                            format!(
                                "line {}: rust {:?} q {:?}",
                                k + 1,
                                actual.lines().nth(k).unwrap(),
                                expected.lines().nth(k).unwrap()
                            )
                        });
                    failures.push(format!("{blob}: dump differs at {line}"));
                }
            }
            ("ok", Err(e)) => failures.push(format!("{blob}: Q accepts, rustFEP rejects: {e}")),
            (_, Ok(_)) => failures.push(format!("{blob}: Q {status}, rustFEP accepts")),
            (_, Err(_)) => rejected += 1,
        }
    }
    assert_eq!(compared + rejected + failures.len(), blobs.len());
    assert!(
        rejected >= 4,
        "expected Q's rejections in the corpus, got {rejected}"
    );
    assert!(
        failures.is_empty(),
        "{} of {} differ:\n{}",
        failures.len(),
        blobs.len(),
        failures.join("\n")
    );
}
