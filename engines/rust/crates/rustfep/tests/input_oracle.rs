//! Criterion T1.2 (docs/overnight-plan.md): rustFEP's qdyn input reader
//! reproduces Q's `initialize` state exactly on every corpus input and
//! rejects what Q rejects.

use rustfep::input;
use rustfep::reference::fixture;

#[test]
fn input_reader_matches_q_initialize() {
    let index_path = fixture("inputs/index.json");
    let dir = index_path.parent().unwrap().to_path_buf();
    let index = std::fs::read_to_string(&index_path).unwrap();
    let mut cases: Vec<(String, String)> = Vec::new();
    let mut blob = String::new();
    for line in index.lines().map(str::trim) {
        let value = |p: &str| {
            line.strip_prefix(p)
                .map(|r| r.trim_end_matches(',').trim_matches('"').to_string())
        };
        if let Some(v) = value("\"blob\": ") {
            blob = v;
        } else if let Some(v) = value("\"status\": ") {
            cases.push((blob.clone(), v));
        }
    }
    cases.sort();
    cases.dedup();
    assert!(cases.len() >= 2380, "corpus too small: {}", cases.len());
    let (mut compared, mut rejected, mut deviations, mut failures) = (0, 0, 0, Vec::new());
    let mut frozen_removed = 0;
    for (blob, status) in &cases {
        let text =
            String::from_utf8_lossy(&std::fs::read(dir.join(format!("{blob}.inp"))).unwrap())
                .into_owned();
        match (status.as_str(), input::parse(&text)) {
            ("ok", Ok(parsed)) => {
                let expected = std::fs::read_to_string(dir.join(format!("{blob}.dump"))).unwrap();
                let actual = parsed.canonical_dump();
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
                    failures.push(format!("{blob}: {detail}"));
                }
            }
            // Documented deviation (specifications/readers.md, T1.2): Q accepts an
            // unreadable sequence-restraint line and keeps uninitialised
            // values (observed as zeros); rustFEP rejects it.
            ("ok", Err(e)) if e.0.starts_with("incomplete sequence restraint") => deviations += 1,
            // Q dev `344d17cc` (specifications/fire-minimiser.md, F2): `excluded_thermostat
            // frozen` was removed; Q main accepts it, Q dev and rustFEP reject it.
            ("ok", Err(e)) if e.0 == "excluded_thermostat must be separate, none or legacy" => {
                frozen_removed += 1
            }
            ("ok", Err(e)) => failures.push(format!("{blob}: Q accepts, rustFEP rejects: {e}")),
            (_, Ok(_)) => failures.push(format!("{blob}: Q {status}, rustFEP accepts")),
            (_, Err(_)) => rejected += 1,
        }
    }
    assert_eq!(
        compared + rejected + deviations + frozen_removed + failures.len(),
        cases.len()
    );
    assert_eq!(
        frozen_removed, 1,
        "Q main inputs with excluded_thermostat frozen"
    );
    assert!(deviations <= 2, "unexpected deviations: {deviations}");
    assert!(
        rejected >= 1100,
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
