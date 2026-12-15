//! Criterion T7.8 (docs/overnight-plan.md): `rustfep qdyn`'s log has QGPU's
//! layout line for line (numbers masked), and from a shared restart file
//! its step-0 values agree with QGPU's within 1e-5·(1+|v|) (later steps
//! within 1e-3, as QGPU drifts from Q by its own arithmetic), with the first
//! `Tscale` line identical. Oracle: scripts/reference/qgpu_cases.py.
//!
//! Hot-atom warnings are left out of the layout comparison: Q main zeroes a
//! hot atom's velocity (so it warns once), QGPU does not (it warns every
//! step). Value comparisons use start states without hot atoms.

use rustfep::qdyn;
use rustfep::reference::fixture;
use std::path::Path;

/// Splits a line into its text skeleton and its numbers.
fn split(line: &str) -> (String, Vec<f64>) {
    let mut skeleton = String::new();
    let mut numbers = Vec::new();
    let mut rest = line;
    while !rest.is_empty() {
        let bytes = rest.as_bytes();
        let starts_number = bytes[0].is_ascii_digit()
            || (bytes[0] == b'-' && bytes.get(1).is_some_and(u8::is_ascii_digit));
        let word_char = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let prev_word = skeleton.chars().last().is_some_and(word_char);
        if starts_number && !prev_word {
            let end = rest[1..]
                .find(|c: char| !(c.is_ascii_digit() || c == '.'))
                .map_or(rest.len(), |k| k + 1);
            numbers.push(rest[..end].parse().unwrap());
            skeleton.push('#');
            rest = &rest[end..];
        } else {
            let c = rest.chars().next().unwrap();
            skeleton.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    (skeleton, numbers)
}

fn check(case: &str, top: &str, fep: &str, restart: Option<&str>, values: bool) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("qgpu_{case}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(fixture(top), dir.join("system.top")).unwrap();
    std::fs::copy(fixture(fep), dir.join("system.fep")).unwrap();
    let restart_file = match restart {
        Some("relaxed") => Some("solvated/thrombin_relaxed.re".to_string()),
        Some(r) => Some(format!("qdyn/{r}/final.re")),
        None => None,
    };
    if let Some(r) = restart_file {
        std::fs::copy(fixture(&r), dir.join("restart.re")).unwrap();
    }
    let text = std::fs::read_to_string(fixture(&format!("qgpu/{case}.inp"))).unwrap();
    let mut log = Vec::new();
    qdyn::run(&text, &dir, &mut log).unwrap();
    let ours = String::from_utf8(log).unwrap();
    let want = std::fs::read_to_string(fixture(&format!("qgpu/{case}.log"))).unwrap();
    let keep = |l: &&str| !l.starts_with(">>> WARNING: hot atom");
    let (a, b): (Vec<&str>, Vec<&str>) = (
        ours.lines().filter(keep).collect(),
        want.lines().filter(keep).collect(),
    );
    assert_eq!(a.len(), b.len(), "{case}: line count");
    let mut worst = 0.0f64;
    let mut step0 = true;
    for (k, (x, y)) in a.iter().zip(&b).enumerate() {
        if y.starts_with("== STEP") || y.starts_with("MD loop") {
            step0 = false;
        }
        let tol = if step0 { 1e-5 } else { 1e-3 };
        let ((sx, nx), (sy, ny)) = (split(x), split(y));
        assert_eq!(
            sx,
            sy,
            "{case}: line {} layout:\n ours {x}\n QGPU {y}",
            k + 1
        );
        if !values || x.starts_with("MD loop") {
            continue;
        }
        for (u, v) in nx.iter().zip(&ny) {
            let d = (u - v).abs() / (1.0 + v.abs());
            if step0 {
                worst = worst.max(d);
            }
            assert!(
                d <= tol,
                "{case}: line {} value:\n ours {x}\n QGPU {y}",
                k + 1
            );
        }
    }
    if values {
        let first = |s: &[&str]| {
            s.iter()
                .find(|l| l.starts_with("Tscale"))
                .unwrap()
                .to_string()
        };
        assert_eq!(first(&a), first(&b), "{case}: first Tscale line");
    }
    println!(
        "{case}: {} lines, layout identical, worst step-0 value difference {worst:e}",
        a.len()
    );
}

#[test]
fn vacuum_logs_follow_qgpu() {
    let (top, fep) = (
        "benzene_arithmetic_synthetic.top",
        "fep/benzene_fep_arithmetic_synthetic.fep",
    );
    check("vacuum_restart_log", top, fep, Some("vacuum_seed"), true);
    check("vacuum_seed_log", top, fep, None, false);
}

// About 30 s in release mode.
#[test]
#[ignore = "long: cargo test --release --test qgpu_log_oracle -- --ignored"]
fn thrombin_logs_follow_qgpu() {
    let (top, fep) = ("solvated/thrombin.top", "solvated/thrombin_mid.fep");
    check("thrombin_relaxed_log", top, fep, Some("relaxed"), true);
    check("thrombin_seed_log", top, fep, None, false);
}

#[test]
fn split_masks_numbers_only() {
    let (s, n) = split("Tscale = 1.001062, tau_T = 2.046200, Temp = -3.5");
    assert_eq!(s, "Tscale = #, tau_T = #, Temp = #");
    assert_eq!(n, vec![1.001062, 2.0462, -3.5]);
    assert_eq!(
        split("shell 0: (23.510000, 23.010000)").0,
        "shell #: (#, #)"
    );
    assert_eq!(split("Ubond\tUangle").0, "Ubond\tUangle");
}
