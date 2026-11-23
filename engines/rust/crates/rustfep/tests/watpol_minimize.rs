//! Criterion T12.3 (docs/overnight-plan.md): Q's water-polarisation
//! running averages collect the minimiser's force calls. rustFEP clears
//! them after the minimisation by default (docs/watpol-minimize.md);
//! `[MD] minimize_reset_polarisation off` reproduces Q's defect for
//! comparisons with unpatched Q.
//! Fixture: Na⁺–benzene–SPC water with minimisation (Q `ebb00769`).

use rustfep::md::{Minimize, System};
use rustfep::reference::fixture;
use rustfep::{fep, input, qdyn, topology};
use serde_json::Value;

/// Runs the minimisation and 101 MD steps; returns the shell averages
/// right after the minimisation and the water-polarisation energy at
/// steps 99 and 100 (the first shell update is at step 100).
fn run(reset: bool, min_steps: usize) -> (Vec<(f32, f32)>, f64, f64) {
    let case = "na_water_minimize";
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("sphere/{case}.json"))).unwrap(),
    )
    .unwrap();
    let raw = std::fs::read(fixture(&format!("sphere/{case}.f64"))).unwrap();
    let all: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let top = topology::read(&fixture(&format!("sphere/{case}.top"))).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture(&format!("sphere/{case}.fep"))).unwrap(),
        &top,
    )
    .unwrap();
    let mut text = meta["input"].as_str().unwrap().to_string();
    if !reset {
        text = text.replacen("[MD]\n", "[MD]\nminimize_reset_polarisation off\n", 1);
    }
    let inp = input::parse(&text).unwrap();
    assert_eq!(inp.min_reset_wpol, reset);
    let n = 3 * top.nat_pro;
    let (mut x, mut v) = (all[..n].to_vec(), all[n..2 * n].to_vec());
    let mut sys = System::new(&top, Some(&fep), &inp);
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let m = Minimize {
        max_steps: min_steps,
        tolerance: 0.0,
        step: inp.min_step.unwrap(),
        q_dev: false,
    };
    sys.minimize(&mut x, &m, |_, _, _| {}, &mut Vec::new());
    if inp.min_reset_wpol {
        sys.restraints.reset_polarisation_history();
    }
    let after: Vec<(f32, f32)> = (sys.restraints.shells.iter())
        .map(|s| (s.avtheta, s.avn_insh))
        .collect();
    let (mut e99, mut e100) = (0.0, 0.0);
    for istep in 0..=100 {
        let (e, _) = sys.step(istep, &mut x, &mut v).unwrap();
        if istep == 99 {
            e99 = e.water_pol;
        }
        if istep == 100 {
            e100 = e.water_pol;
        }
    }
    (after, e99, e100)
}

#[test]
fn minimiser_calls_enter_the_shell_average_unless_reset() {
    const CALLS: usize = 300;
    let (legacy, l99, l100) = run(false, CALLS);
    let (reset, r99, r100) = run(true, CALLS);
    // Mechanism: phase 2 of the minimiser left CALLS force calls in the sums.
    let waters: f32 = legacy.iter().map(|s| s.1).sum();
    assert!(waters > 0.0, "the minimiser did not touch the averages");
    for (l, r) in legacy.iter().zip(&reset) {
        assert_eq!(*r, (0.0, 0.0));
        // avn_insh is CALLS times a whole number of waters in the shell.
        assert_eq!(l.1 % CALLS as f32, 0.0, "{l:?}");
    }
    // Before the first shell update the two runs are the same trajectory.
    assert_eq!(l99.to_bits(), r99.to_bits());
    // At the update, Q's convention applies a correction from an average
    // that is (CALLS + 100)/100 times too large.
    println!(
        "water polarisation energy at step 99: {l99:.2}; at step 100: Q {l100:.2}, reset {r100:.2}"
    );
    assert!(r100 < 10.0 * r99.max(1.0), "reset: {r99} -> {r100}");
    assert!(l100 > 1000.0 * r100, "legacy {l100} against reset {r100}");
}

#[test]
fn key_is_on_by_default_and_checked() {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("sphere/na_water_minimize.json")).unwrap(),
    )
    .unwrap();
    let text = meta["input"].as_str().unwrap();
    assert!(input::parse(text).unwrap().min_reset_wpol);
    let off = text.replacen("[MD]\n", "[MD]\nminimize_reset_polarisation off\n", 1);
    assert!(!input::parse(&off).unwrap().min_reset_wpol);
    let bad = text.replacen("[MD]\n", "[MD]\nminimize_reset_polarisation maybe\n", 1);
    assert!(input::parse(&bad).is_err());
}

/// End to end through `qdyn::run` (the place where the reset is called):
/// the driver input with 300 minimiser iterations and 101 MD steps, key
/// off and on. Returns the log's reset line count and the largest
/// water-polarisation energy printed.
fn driver(reset: bool) -> (usize, f64) {
    let case = "na_water_minimize";
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "watpol_minimize_{}",
        if reset { "on" } else { "off" }
    ));
    std::fs::create_dir_all(&dir).unwrap();
    for ext in ["top", "fep"] {
        std::fs::copy(
            fixture(&format!("sphere/{case}.{ext}")),
            dir.join(format!("system.{ext}")),
        )
        .unwrap();
    }
    let mut text = std::fs::read_to_string(fixture(&format!("sphere/{case}_driver.inp"))).unwrap();
    for (old, new) in [
        (
            "max_minimize_steps        8",
            "max_minimize_steps        300",
        ),
        (
            "steps                     30",
            "steps                     101",
        ),
    ] {
        assert!(text.contains(old), "driver input changed: {old}");
        text = text.replacen(old, new, 1);
    }
    if !reset {
        text = text.replacen("[MD]\n", "[MD]\nminimize_reset_polarisation off\n", 1);
    }
    let mut log = Vec::new();
    qdyn::run(&text, &dir, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    let lines = log
        .lines()
        .filter(|l| l.starts_with("Water polarisation averages reset"))
        .count();
    let worst = log
        .lines()
        .filter_map(|l| l.strip_prefix("Upolx\t"))
        .map(|v| v.trim().parse::<f64>().unwrap())
        .fold(0.0, f64::max);
    (lines, worst)
}

#[test]
fn qdyn_applies_the_reset_after_the_minimisation() {
    let (off_lines, off_worst) = driver(false);
    let (on_lines, on_worst) = driver(true);
    println!("largest water polarisation energy in the log: Q {off_worst:.2}, reset {on_worst:.2}");
    assert_eq!((off_lines, on_lines), (0, 1));
    assert!(off_worst > 10_000.0, "Q's bookkeeping: {off_worst}");
    assert!(on_worst < 100.0, "with the reset: {on_worst}");
}
