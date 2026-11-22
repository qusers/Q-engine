//! Minimisers under Q dev's constraint rules (docs/minimise-constraints.md)
//! against `scripts/reference/minconstr_cases.py`'s fixtures
//! (`reference/system/minconstr/`: Q dev `74f4739c` plus
//! `reference/q6/fire-constraint-projection.patch`, `1ba96fe8` reverted).
//!
//! - M1/M2/M9: run.en and final.re byte-identical, FIRE log block identical
//!   (`na_*` and `thr_*` cases, including the restarts). One Na⁺ FIRE case
//!   and one steepest-descent case run in the default suite, the rest with
//!   `--ignored` (release).
//! - M3: steepest descent with constraints on moving solute atoms is
//!   refused before any output is written.
//! - M4: in every FIRE case, every constraint holds after every FIRE step
//!   (LINCS relative error ≤ 1e-6, SETTLE ≤ 1e-10, strict SHAKE
//!   |d² − d0²|/d0² < 1e-4).
//! - M6: frozen Q-atoms in a LINCS constraint stop the run with patched Q
//!   dev's message.

use rustfep::qdyn;
use rustfep::reference::{fixture, repository_root};
use std::path::{Path, PathBuf};

fn cases() -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(fixture("minconstr/cases.json")).unwrap())
        .unwrap()
}

fn fire_block(log: &str) -> Option<String> {
    let lines: Vec<&str> = log.lines().collect();
    let start = lines
        .iter()
        .position(|l| l.starts_with("Fast inertial relaxation engine"))?;
    let end = lines
        .iter()
        .rposition(|l| l.starts_with("Pair list rebuilds"))?;
    Some(lines[start..=end].join("\n") + "\n")
}

/// The input files of a case, as the fixture script gave them to Q.
fn inputs(case: &str) -> Vec<(&'static str, PathBuf)> {
    let sys = |rel: &str| repository_root().join("reference/system").join(rel);
    let mut files = if case.starts_with("thr_") {
        vec![
            ("system.top", sys("solvated/thrombin.top")),
            ("system.fep", sys("solvated/thrombin_mid.fep")),
            ("restart.re", sys("qdyn/thrombin_seed/final.re")),
        ]
    } else if case.starts_with("na_sd_") {
        vec![
            ("system.top", sys("sphere/na_water_shake_constraints.top")),
            ("system.fep", sys("sphere/na_water_minimize.fep")),
        ]
    } else {
        vec![
            ("system.top", sys("sphere/na_water_shake_constraints.top")),
            ("system.fep", sys("minconstr/na_c1c2.fep")),
        ]
    };
    if let Some(base) = case.strip_suffix("_restart") {
        files.retain(|(f, _)| *f != "restart.re");
        files.push(("restart.re", sys(&format!("minconstr/{base}/final.re"))));
    }
    files
}

fn scratch(case: &str) -> PathBuf {
    scratch_tagged(case, "run")
}

/// A fresh directory per test (`tag`) and case: tests run in parallel.
fn scratch_tagged(case: &str, tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "minconstr_{tag}_{case}_{}",
        rustfep::par::threads()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (name, path) in inputs(case) {
        std::fs::copy(path, dir.join(name)).unwrap();
    }
    dir
}

fn input_text(case: &str) -> String {
    std::fs::read_to_string(fixture(&format!("minconstr/{case}/run.inp"))).unwrap()
}

/// M4 bounds on one record of `fire_violations`.
fn check_violations(case: &str, v: &[[f64; 3]]) {
    assert_eq!(v.len(), 2, "{case}: one violation record per FIRE phase");
    for (phase, w) in v.iter().enumerate() {
        assert!(
            w[0] <= 1.0e-6,
            "{case} phase {}: LINCS {:e}",
            phase + 1,
            w[0]
        );
        assert!(
            w[1] <= 1.0e-10,
            "{case} phase {}: SETTLE {:e}",
            phase + 1,
            w[1]
        );
        assert!(
            w[2] < 1.0e-4,
            "{case} phase {}: SHAKE {:e}",
            phase + 1,
            w[2]
        );
    }
    println!(
        "{case}: max violation over FIRE steps (phase 1 | 2): LINCS {:.2e} | {:.2e}, SETTLE {:.2e} | {:.2e}, SHAKE {:.2e} | {:.2e}",
        v[0][0], v[1][0], v[0][1], v[1][1], v[0][2], v[1][2]
    );
}

fn run(case: &str) {
    let dir = scratch(case);
    let mut log = Vec::new();
    let summary = qdyn::run(&input_text(case), &dir, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    for f in ["run.en", "final.re"] {
        let ours = std::fs::read(dir.join(f)).unwrap();
        let want = std::fs::read(fixture(&format!("minconstr/{case}/{f}"))).unwrap();
        assert!(
            ours == want,
            "{case}/{f} differs from patched Q dev ({} vs {} bytes, first byte {:?})",
            ours.len(),
            want.len(),
            ours.iter().zip(&want).position(|(a, b)| a != b)
        );
    }
    let want = std::fs::read_to_string(
        repository_root().join(format!("reference/system/minconstr/{case}/fire.txt")),
    )
    .ok();
    assert_eq!(fire_block(&log), want, "{case}: FIRE log block");
    if want.is_some() {
        check_violations(case, &summary.fire_violations);
    }
    println!(
        "{case}: run.en, final.re{} identical to patched Q dev (threads {}, {} MD steps)",
        if want.is_some() { ", FIRE log" } else { "" },
        rustfep::par::threads(),
        summary.steps
    );
}

/// Cases where FIRE's hydrogen group shares atoms with a LINCS constraint
/// or another SHAKE group: rustFEP re-applies LINCS and SHAKE, Q dev does
/// not (amendments 1 and 2).
const SHARED: [&str; 4] = [
    "na_fire_lincs",
    "na_fire_lincs_settle",
    "na_fire_settle",
    "na_fire_shake",
];

/// The phase-2 `Energy after minimization` of a FIRE log block.
fn final_energy(block: &str) -> f64 {
    let line = block
        .lines()
        .rfind(|l| l.starts_with("Energy after minimization"))
        .unwrap();
    line.split('=')
        .nth(1)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

/// M1′ for [`SHARED`]: completes (FIRE and the MD), M4 holds, and the
/// minimised energy is within 1 % of patched Q dev's.
fn run_shared(case: &str) {
    let dir = scratch(case);
    let mut log = Vec::new();
    let summary = qdyn::run(&input_text(case), &dir, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert_eq!(summary.steps, 30, "{case}: MD after FIRE");
    check_violations(case, &summary.fire_violations);
    let ours = final_energy(&fire_block(&log).unwrap());
    let q = final_energy(
        &std::fs::read_to_string(fixture(&format!("minconstr/{case}/fire.txt"))).unwrap(),
    );
    let rel = ((ours - q) / q).abs();
    println!(
        "{case}: minimised energy {ours} vs patched Q dev {q} (relative {rel:.2e}); 30 MD steps"
    );
    assert!(rel <= 0.01, "{case}: minimised energy {ours} vs Q {q}");
}

fn names(prefix: &str) -> Vec<String> {
    cases()["cases"]
        .as_object()
        .unwrap()
        .keys()
        .filter(|k| k.starts_with(prefix) && !k.contains("freeze"))
        .cloned()
        .collect()
}

// M1, M4, M9 (default suite: one case with all three solvers).
#[test]
fn na_fire_lincs_settle_h_matches_q() {
    run("na_fire_lincs_settle_h");
}

// M2 (default suite).
#[test]
fn na_sd_settle_matches_q() {
    run("na_sd_settle");
}

// M1, M4
#[test]
#[ignore = "long: cargo test --release --test minconstr_oracle -- --ignored"]
fn na_fire_matches_q() {
    let all = names("na_fire_");
    assert_eq!(all.len(), 9);
    for case in all {
        if SHARED.contains(&case.as_str()) {
            run_shared(&case);
        } else {
            run(&case);
        }
    }
}

// M2
#[test]
#[ignore = "long: cargo test --release --test minconstr_oracle -- --ignored"]
fn na_sd_matches_q() {
    let all = names("na_sd_");
    assert_eq!(all.len(), 4);
    for case in all {
        run(&case);
    }
}

// M1, M2, M4, M9 (thrombin)
#[test]
#[ignore = "long: cargo test --release --test minconstr_oracle -- --ignored"]
fn thrombin_matches_q() {
    let all = names("thr_");
    assert_eq!(all.len(), 13);
    for case in all {
        run(&case);
    }
}

// M3
#[test]
fn sd_refuses_unheld_constraints() {
    for set in ["shake", "lincs", "settle", "lincs_settle"] {
        let base = format!("na_sd_{set}");
        let text = input_text(&base).replace(
            "constrain_hydrogens       off",
            "constrain_hydrogens       on",
        );
        // The sets of the Q records (`LINCS SHAKE` for `lincs`).
        let text = if set == "lincs" {
            text.replace("LINCS LINCS", "LINCS SHAKE")
        } else {
            text
        };
        assert!(text.contains("constrain_hydrogens       on"));
        let dir = scratch_tagged(&base, "refuse");
        let e = qdyn::run(&text, &dir, &mut std::io::sink()).unwrap_err();
        assert!(
            e.starts_with("steepest descent does not hold constraints on moving solute atoms"),
            "{set}: {e}"
        );
        assert!(
            !dir.join("run.en").exists() && !dir.join("final.re").exists(),
            "{set}: output written before the refusal"
        );
        println!("{set}_h: {e}");
    }
    // Without constraints on moving atoms it runs (M2), and Q main's rules
    // keep Q main's steepest descent whatever SHAKE holds.
}

// M6
#[test]
fn freeze_with_lincs_stops_as_q() {
    let case = "thr_fire_freeze_lincs";
    let reason = cases()["cases"][case]["q_outcome"]["reason"]
        .as_str()
        .unwrap()
        .to_string();
    let want = "minimize_freeze_qatoms: a Q-atom is in a LINCS constraint (use SHAKE)";
    assert!(reason.contains(want), "Q's reason: {reason}");
    let dir = scratch_tagged(case, "freeze");
    let e = qdyn::run(&input_text(case), &dir, &mut std::io::sink()).unwrap_err();
    assert_eq!(e, want);
    println!("{case}: {e} (Q: {reason})");
}

fn dist2(x: &[f64], i: usize, j: usize) -> f64 {
    (0..3).map(|c| (x[3 * i + c] - x[3 * j + c]).powi(2)).sum()
}

/// Largest LINCS relative error, SETTLE relative error and strict-SHAKE
/// |d² − d0²|/d0² over the MD constraints of `sys` at `x`.
fn md_errors(sys: &rustfep::md::System, x: &[f64]) -> [f64; 3] {
    let mut e = [0.0f64; 3];
    if let Some(l) = &sys.constraints.lincs {
        for k in 0..l.len() {
            let r = dist2(x, l.atom_i[k], l.atom_j[k]).sqrt();
            e[0] = e[0].max((r / l.target[k] - 1.0).abs());
        }
    }
    if let Some(s) = &sys.constraints.settle {
        e[1] = s.max_error(x);
    }
    for c in sys.shake.molecules.iter().flatten() {
        e[2] = e[2].max((dist2(x, c.i, c.j) - c.dist2).abs() / c.dist2);
    }
    e
}

fn within(e: [f64; 3]) -> bool {
    e[0] <= 1.0e-6 && e[1] <= 1.0e-10 && e[2] < 1.0e-4
}

// M5: 500 MD steps of 1 fs after FIRE (Na⁺, LINCS(H)/SETTLE), every
// constraint within the M4 bounds at the start and after every step.
#[test]
#[ignore = "long: cargo test --release --test minconstr_oracle -- --ignored"]
fn md_after_fire_holds_constraints() {
    use rustfep::{fep, input, md, topology};
    let case = "na_fire_lincs_settle_h";
    let top = topology::read(&fixture("sphere/na_water_shake_constraints.top")).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("minconstr/na_c1c2.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let text = input_text(case)
        .replace(
            "steps                     30",
            "steps                     500",
        )
        .replace(
            "stepsize                  0.5",
            "stepsize                  1.0",
        );
    let inp = input::parse(&text).unwrap();
    assert_eq!(inp.nsteps, 500);
    let mut sys = md::System::try_new(&top, Some(&fep), &inp).unwrap();
    let mut x = top.xtop.clone();
    sys.project_initial(&mut x).unwrap();
    let (mut v, _) = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap();
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let mut lines = Vec::new();
    sys.fire_minimize(&mut x, &mut v, &md::Fire::from_input(&inp), &mut lines)
        .unwrap();
    let start = md_errors(&sys, &x);
    assert!(within(start), "minimised structure: {start:?}");
    let mut worst = [0.0f64; 3];
    let mut tmax = 0.0f64;
    for istep in 0..500 {
        let (_, t) = sys.step(istep, &mut x, &mut v).unwrap();
        tmax = tmax.max(t.temp);
        let e = md_errors(&sys, &x);
        assert!(within(e), "step {istep}: {e:?}");
        for k in 0..3 {
            worst[k] = worst[k].max(e[k]);
        }
    }
    println!(
        "{case} + 500 MD steps of 1 fs: start {start:?}; worst over the MD: LINCS {:.2e}, SETTLE {:.2e}, SHAKE {:.2e}; max T_tot {tmax:.1} K",
        worst[0], worst[1], worst[2]
    );
}
