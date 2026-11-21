//! Q `dev` qfep (`energies.csv`, docs/qfep-energies-csv.md), fixtures from
//! `scripts/reference/qfep_csv_cases.py` (Q `dev` 74f4739c2a):
//! C1 every qfep case gives Q dev's report and `energies.csv` byte for byte;
//! C2 the `F0.6` writer matches gfortran;
//! C4 a run that fails inside part 0 leaves Q dev's partial CSV.

use rustfep::fortran::f0_edit;
use rustfep::qfep;
use rustfep::reference::fixture;
use std::path::{Path, PathBuf};

fn first_diff(ours: &str, want: &str) -> String {
    let line = ours
        .lines()
        .zip(want.lines())
        .position(|(a, b)| a != b)
        .unwrap_or(ours.lines().count().min(want.lines().count()));
    format!(
        "line {}:\n ours: {:?}\n    Q: {:?}",
        line + 1,
        ours.lines().nth(line),
        want.lines().nth(line)
    )
}

fn dev_dir() -> PathBuf {
    fixture("qfep-dev/cases.json")
        .parent()
        .unwrap()
        .to_path_buf()
}

fn case_input(name: &str) -> (PathBuf, String) {
    for sub in ["windows", "qfep"] {
        let p = dev_dir()
            .parent()
            .unwrap()
            .join(format!("{sub}/{name}.qfep.inp"));
        if p.exists() {
            let text = std::fs::read_to_string(&p).unwrap();
            return (p.parent().unwrap().to_path_buf(), text);
        }
    }
    panic!("no input for {name}");
}

fn check(name: &str, input: &str, files: &Path) -> qfep::DevRun {
    let run = qfep::run_dev(input, |f| std::fs::read(files.join(f)));
    let want = std::fs::read_to_string(dev_dir().join(format!("{name}.energies.csv"))).unwrap();
    let csv = run.energies_csv.as_deref().expect("energies.csv opened");
    assert!(
        csv == want,
        "{name}: energies.csv differs at {}",
        first_diff(csv, &want)
    );
    run
}

#[test]
fn qfep_dev_reports_and_csv_match_q() {
    let mut n = 0;
    let mut entries: Vec<_> = std::fs::read_dir(dev_dir())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter_map(|f| f.strip_suffix(".qfep.out").map(str::to_string))
        .filter(|f| f != "skip_too_many")
        .collect();
    entries.sort();
    for name in &entries {
        let (files, input) = case_input(name);
        let run = check(name, &input, &files);
        let want = std::fs::read_to_string(dev_dir().join(format!("{name}.qfep.out"))).unwrap();
        let want = &want[want.find("--> Number of energy files:").unwrap()..];
        let ours = run
            .report
            .unwrap_or_else(|e| panic!("{name}: {}", e.message));
        assert!(
            ours == want,
            "{name}: report differs at {}",
            first_diff(&ours, want)
        );
        n += 1;
    }
    assert_eq!(n, 11);
}

#[test]
fn qfep_main_mode_has_no_csv_line() {
    let (files, input) = case_input("evb_two_state");
    let ours = qfep::run(&input, |f| std::fs::read(files.join(f))).unwrap();
    assert!(!ours.contains("Consolidated energy CSV"));
}

#[test]
fn csv_is_complete_when_part0_fails() {
    let input = std::fs::read_to_string(dev_dir().join("skip_too_many.qfep.inp")).unwrap();
    let files = fixture("qfep/evb_two_state.qfep.inp")
        .parent()
        .unwrap()
        .to_path_buf();
    let run = check("skip_too_many", &input, &files);
    let Err(err) = run.report else {
        panic!("qfep should fail")
    };
    let want = std::fs::read_to_string(dev_dir().join("skip_too_many.qfep.out")).unwrap();
    let want = &want[want.find("--> Number of energy files:").unwrap()..];
    assert_eq!(err.output, want);
}

#[test]
fn f0_edit_matches_gfortran() {
    let text = std::fs::read_to_string(dev_dir().join("f06_values.txt")).unwrap();
    let mut n = 0;
    for line in text.lines() {
        let (bits, want) = line.split_once(' ').unwrap();
        let x = f64::from_bits(bits.parse::<i64>().unwrap() as u64);
        assert_eq!(f0_edit(6, x), want, "{x:e}");
        n += 1;
    }
    assert!(n >= 30);
}
