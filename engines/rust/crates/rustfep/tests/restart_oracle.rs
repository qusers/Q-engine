//! Criterion T1.3 (docs/overnight-plan.md): Q restart files are read as Q
//! reads them and rewritten byte for byte.

use rustfep::reference::fixture;
use rustfep::restart::{self, Restart};

fn index() -> (std::path::PathBuf, String) {
    let path = fixture("restarts/index.json");
    let text = std::fs::read_to_string(&path).unwrap();
    (path.parent().unwrap().to_path_buf(), text)
}

fn field<'a>(text: &'a str, key: &str) -> &'a str {
    let start = text.find(&format!("\"{key}\": ")).unwrap() + key.len() + 4;
    text[start..]
        .split([',', '\n'])
        .next()
        .unwrap()
        .trim_matches('"')
}

/// Infer the layout of a Q-written file from its records and read it back.
#[test]
fn every_q_restart_file_round_trips_byte_for_byte() {
    let (dir, text) = index();
    let shas: Vec<&str> = text
        .lines()
        .filter_map(|l| {
            l.trim()
                .strip_prefix("\"sha256\": \"")
                .map(|s| s.trim_end_matches("\","))
        })
        .collect();
    assert!(shas.len() >= 100, "corpus too small: {}", shas.len());
    let pbc = field(&text, "pbc_restart");
    let (mut with_theta, mut periodic) = (0, 0);
    for sha in &shas {
        let data = std::fs::read(dir.join(format!("{sha}.re"))).unwrap();
        let recs = restart::records(&data).unwrap();
        let natom = i32::from_le_bytes(recs[0][..4].try_into().unwrap()) as usize / 3;
        let is_pbc = *sha == pbc;
        let r = Restart::read(&data, natom, is_pbc).unwrap();
        let theta = if is_pbc {
            periodic += 1;
            None
        } else if recs.len() == 3 {
            with_theta += 1;
            let n = i32::from_le_bytes(recs[2][..4].try_into().unwrap()) as usize;
            Some(r.theta_corr(n).unwrap().expect("matching shell count"))
        } else {
            None
        };
        let rewritten = restart::write(&r.x, &r.v, theta.as_deref(), r.periodic_box);
        assert!(rewritten == data, "{sha}: rewrite differs");
        assert!(
            Restart::read(&data, natom + 1, is_pbc).is_err(),
            "{sha}: atom-count check"
        );
    }
    assert!(
        with_theta > 0 && periodic == 1,
        "coverage: theta {with_theta}, periodic {periodic}"
    );
}

/// Q's own reading of the periodic file: the step-0 state of a run that
/// restarts from it.
#[test]
fn periodic_restart_matches_q_step0_state() {
    let (dir, text) = index();
    let pbc = field(&text, "pbc_restart");
    let natom: usize = field(&text, "natom_pbc").parse().unwrap();
    let data = std::fs::read(dir.join(format!("{pbc}.re"))).unwrap();
    let r = Restart::read(&data, natom, true).unwrap();
    let q: Vec<f64> = std::fs::read(dir.join("pbc_restart_step0.f64"))
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    assert_eq!(q.len(), 6 * natom);
    let bits = |a: &[f64]| a.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&r.x), bits(&q[..3 * natom]), "x");
    assert_eq!(bits(&r.v), bits(&q[3 * natom..]), "v");
    let (l, _) = r.periodic_box.unwrap();
    assert_eq!(l, [30.0, 31.0, 32.5]);
    // A sphere file has no box records.
    assert!(r.theta_corr(3).unwrap().is_none());
}
