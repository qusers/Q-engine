//! Criterion T7.4 (docs/overnight-plan.md): fed each window fixture's
//! `*.qfep.inp`, rustFEP's qfep report is byte-identical to Q's
//! `*.qfep.out` from the first prompt on (the banner names the compiler),
//! also for the extra qfep cases in `reference/system/qfep/`.

use rustfep::qfep;
use rustfep::reference::fixture;

fn check_dir(probe: &str) -> usize {
    let dir = fixture(probe).parent().unwrap().to_path_buf();
    let mut cases: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.to_string_lossy().ends_with(".qfep.inp"))
        .collect();
    cases.sort();
    for inp in &cases {
        let name = inp
            .file_name()
            .unwrap()
            .to_string_lossy()
            .replace(".qfep.inp", "");
        let input = std::fs::read_to_string(inp).unwrap();
        let want = std::fs::read_to_string(dir.join(format!("{name}.qfep.out"))).unwrap();
        let want = &want[want.find("--> Number of energy files:").unwrap()..];
        let ours = qfep::run(&input, |f| std::fs::read(dir.join(f))).unwrap();
        if ours != want {
            let line = ours
                .lines()
                .zip(want.lines())
                .position(|(a, b)| a != b)
                .unwrap_or(ours.lines().count().min(want.lines().count()));
            panic!(
                "{name}: report differs at line {}:\n ours: {:?}\n    Q: {:?}",
                line + 1,
                ours.lines().nth(line),
                want.lines().nth(line)
            );
        }
        println!("{name}: {} bytes identical", ours.len());
    }
    cases.len()
}

#[test]
fn qfep_reports_match_q() {
    assert_eq!(check_dir("windows/synthetic_gaussian.qfep.inp"), 8);
}

/// Extra cases (scripts/reference/qfep_cases.py): alpha and the QQ-only
/// mode, two-state EVB couplings, three-state diagonalisation.
#[test]
fn qfep_evb_and_options_match_q() {
    assert_eq!(check_dir("qfep/evb_two_state.qfep.inp"), 3);
}
