//! The energy table of a nonlinear soft-core run against the Q branch's
//! `run.en` and `run.en.fhe` (specifications/foreign-work-table.md, F2 and F3).
//! Shared by the soft-core oracles (`#[path]` module).

use rustfep::energy_file::{QStateEnergies, put_ene};
use rustfep::energy_table::Frame;
use rustfep::fortran::{es_edit, i_edit};
use std::path::Path;

/// Q's energy file rebuilt from the table's λ and per-state columns.
pub fn en_bytes(frames: &[Frame]) -> Vec<u8> {
    let mut out = Vec::new();
    for f in frames {
        let eq: Vec<QStateEnergies> =
            f.q.iter()
                .zip(&f.lambdas)
                .map(|(v, &lambda)| QStateEnergies {
                    lambda,
                    total: v[0],
                    q: [v[1], v[2], v[3], v[4]],
                    qx: (v[5], v[6]),
                    restraint: v[7],
                    qq: (v[8], v[9]),
                    qp: (v[10], v[11]),
                    qw: (v[12], v[13]),
                })
                .collect();
        put_ene(&mut out, &eq, &[]).unwrap();
    }
    out
}

fn es(v: f64) -> String {
    format!(" {}", es_edit(24, 16, v))
}

/// The `.fhe` lines Q writes for these frames: the target line and the
/// data rows (`write_foreign_hamiltonians`, `I10` and `ES24.16`).
pub fn fhe_lines(frames: &[Frame]) -> (String, Vec<String>) {
    let targets = frames
        .first()
        .and_then(|f| f.foreign.as_ref())
        .expect("foreign works in the table");
    let head = format!(
        "# target_state2_weights{}",
        targets.targets.iter().map(|&v| es(v)).collect::<String>()
    );
    let rows = frames
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let fw = f.foreign.as_ref().expect("foreign works in every row");
            assert_eq!(fw.targets, targets.targets);
            format!(
                "{}{}{}{}",
                i_edit(10, i as i64 + 1),
                es(f.lambdas[0]),
                es(f.lambdas[1]),
                fw.work.iter().map(|&v| es(v)).collect::<String>()
            )
        })
        .collect();
    (head, rows)
}

/// F2 and F3: the table reproduces Q's energy file byte for byte and every
/// data row and the target line of Q's `.fhe` file.
pub fn check(tag: &str, frames: &[Frame], want_en: &[u8], want_fhe: &str) {
    assert!(!frames.is_empty(), "{tag}: no table rows");
    assert!(
        en_bytes(frames) == want_en,
        "{tag}: table per-state columns differ from Q's energy file"
    );
    let (head, rows) = fhe_lines(frames);
    // G1: the method columns give Q's `# method` and `# softcore_parameters`.
    let fw = frames[0].foreign.as_ref().unwrap();
    let meta = [
        format!("# method {}", fw.method),
        format!(
            "# softcore_parameters{}",
            fw.parameters.iter().map(|&v| es(v)).collect::<String>()
        ),
    ];
    for line in &meta {
        assert!(
            want_fhe.lines().any(|l| l == line),
            "{tag}: {line:?} not in Q's .fhe"
        );
    }
    let want_head = want_fhe
        .lines()
        .find(|l| l.starts_with("# target_state2_weights"))
        .expect("target line");
    assert_eq!(head, want_head, "{tag}: target weights");
    let want_rows: Vec<&str> = want_fhe.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(rows.len(), want_rows.len(), "{tag}: row count");
    for (a, b) in rows.iter().zip(&want_rows) {
        assert_eq!(a, b, "{tag}: foreign-work row");
    }
}

/// F1 and F4: a nonlinear run leaves neither an energy file nor a sidecar.
pub fn assert_no_energy_files(tag: &str, dir: &Path) {
    for e in std::fs::read_dir(dir).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().into_owned();
        assert!(
            !name.ends_with(".en") && !name.ends_with(".fhe"),
            "{tag}: {name} written"
        );
    }
}
