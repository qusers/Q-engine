//! Q `dev` constraint solvers (docs/lincs-settle.md, criteria C1, C3–C6),
//! against `scripts/reference/constraint_cases.py`'s fixtures
//! (`reference/system/constraints/`, Q `dev` `74f4739c` with `1ba96fe8`
//! reverted in `md.f90`).
//!
//! - Echo (C1, default): the switches, algorithms and per-solver constraint
//!   counts Q printed for every case.
//! - Failure (C5, default): Q's LINCS failure on the H7–H10 FEP constraint
//!   is reproduced with the same message.
//! - Runs (C3–C6, `--ignored`, release): run.en, run.dcd and final.re
//!   byte-identical to Q's.

use rustfep::constraints::Constraints;
use rustfep::input::{self, ConstraintAlgorithm, ConstraintRules};
use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, qdyn, topology};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn cases() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture("constraints/cases.json")).unwrap())
        .unwrap()
}

/// The case's input as rustFEP runs it: Q's run.inp, with
/// `constraint_rules dev` for the legacy-key (strict SHAKE) cases, and
/// `lincs_reproject_restart on` for unpatched-Q bit-identity on a LINCS
/// continuation restart.
fn input_text(name: &str) -> String {
    let text = std::fs::read_to_string(fixture(&format!("constraints/{name}/run.inp"))).unwrap();
    if name.starts_with("shake_strict") {
        text.replacen("[MD]\n", "[MD]\nconstraint_rules          dev\n", 1)
    } else if name == "lincs_water_restart" {
        text.replacen("[MD]\n", "[MD]\nlincs_reproject_restart   on\n", 1)
    } else {
        text
    }
}

fn scratch(name: &str) -> PathBuf {
    scratch_in("constraints", name)
}

/// A fresh directory `<prefix>_<name>` with the case's input files. Tests
/// run in parallel: each test uses its own prefix, so none removes a
/// directory another is writing to.
fn scratch_in(prefix: &str, name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{prefix}_{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["system.top", "system.fep", "restart.re"] {
        let rel = format!("constraints/{name}/{f}");
        let path = rustfep::reference::repository_root()
            .join("reference/system")
            .join(&rel);
        if path.is_file() {
            std::fs::copy(path, dir.join(f)).unwrap();
        }
    }
    dir
}

fn onoff(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

fn name(a: ConstraintAlgorithm) -> &'static str {
    match a {
        ConstraintAlgorithm::Shake => "SHAKE",
        ConstraintAlgorithm::Settle => "SETTLE",
        ConstraintAlgorithm::Lincs => "LINCS",
    }
}

/// rustFEP's version of Q's echo lines for a case.
fn echo(name_: &str) -> Vec<String> {
    let dir = scratch_in("constraints_echo", name_);
    let inp = input::parse(&input_text(name_)).unwrap();
    assert_eq!(inp.constraint_rules, ConstraintRules::Dev);
    let top = topology::read(&dir.join("system.top")).unwrap();
    let fep = (!inp.fep_file.is_empty()).then(|| {
        fep::load(
            &std::fs::read_to_string(dir.join("system.fep")).unwrap(),
            &top,
        )
        .unwrap()
    });
    let sys = System::try_new(&top, fep.as_ref(), &inp).unwrap();
    let line = |part: &str, v: bool| format!("{:<31}= {}", format!("Constrain {part}"), onoff(v));
    vec![
        line("solvent", inp.shake_solvent),
        line("solute", inp.shake_solute),
        line("bonds to hydrogen", inp.shake_hydrogens),
        format!(
            "Constraint algorithms = {} {}",
            name(inp.solute_constraint),
            name(inp.solvent_constraint)
        ),
        Constraints::report(&sys.constraints, &sys.shake),
    ]
}

#[test]
fn echo_matches_q_dev() {
    let all = cases();
    for (case, data) in all["cases"].as_object().unwrap() {
        let want: Vec<String> = data["echo"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .filter(|l| !l.starts_with("Terminating"))
            .collect();
        assert_eq!(echo(case), want, "{case}");
        println!("{case}: {}", want.last().unwrap());
    }
}

#[test]
fn lincs_failure_matches_q_dev() {
    let case = "default_h_hh";
    let want = cases()["cases"][case]["echo"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str().unwrap().strip_prefix("Terminating due to "))
        .next()
        .unwrap()
        .to_string();
    let dir = scratch(case);
    let got = qdyn::run(&input_text(case), &dir, &mut std::io::sink()).unwrap_err();
    assert_eq!(got, want);
    println!("{case}: {got}");
}

fn run(case: &str) {
    run_with_input(case, &input_text(case), "constraints");
}

fn run_with_input(case: &str, text: &str, prefix: &str) {
    let dir = scratch_in(prefix, case);
    let summary = qdyn::run(text, &dir, &mut std::io::sink()).unwrap();
    for f in ["run.en", "run.dcd", "final.re"] {
        let ours = std::fs::read(dir.join(f)).unwrap();
        let want = std::fs::read(fixture(&format!("constraints/{case}/{f}"))).unwrap();
        assert!(
            ours == want,
            "{case}/{f} differs ({} vs {} bytes, first byte {:?})",
            ours.len(),
            want.len(),
            ours.iter().zip(&want).position(|(a, b)| a != b)
        );
    }
    println!(
        "{case}: run.en, run.dcd, final.re identical (threads {}, fast {}; {} steps)",
        rustfep::par::threads(),
        rustfep::par::fast(),
        summary.steps
    );
}

// C3
#[test]
#[ignore = "long: cargo test --release --test constraints_oracle -- --ignored"]
fn strict_shake_matches_q_dev() {
    for w in ["l0", "l5", "l10"] {
        let name = format!("shake_strict_{w}");
        run(&name);
        // Same input without forcing dev rules: main keys alone must
        // now produce Q dev's corrected files, including FEP distances.
        let text =
            std::fs::read_to_string(fixture(&format!("constraints/{name}/run.inp"))).unwrap();
        assert_eq!(
            input::parse(&text).unwrap().constraint_rules,
            ConstraintRules::Main
        );
        run_with_input(&name, &text, "constraints_main_keys");
    }
}

// C4
#[test]
#[ignore = "long: cargo test --release --test constraints_oracle -- --ignored"]
fn settle_matches_q_dev() {
    for w in ["l0", "l5", "l10"] {
        run(&format!("settle_shake_{w}"));
    }
}

// C5
#[test]
#[ignore = "long: cargo test --release --test constraints_oracle -- --ignored"]
fn lincs_matches_q_dev() {
    for w in ["l0", "l5", "l10"] {
        run(&format!("default_h_{w}"));
    }
    run("lincs_solute");
    run("lincs_water");
    run("lincs_water_restart");
}

// C6
#[test]
#[ignore = "long: cargo test --release --test constraints_oracle -- --ignored"]
fn thrombin_lincs_matches_q_dev() {
    run("thrombin_lincs");
}
