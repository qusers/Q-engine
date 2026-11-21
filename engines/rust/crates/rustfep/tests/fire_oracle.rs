//! The FIRE minimiser against patched Q dev (Q dev `74f4739c2a` plus
//! `reference/q6/fire-constraint-projection.patch`; docs/fire-fix.md,
//! Part 2, R2) on the Na⁺–benzene–SPC water sphere. Fixtures:
//! `scripts/reference/fire_fixtures.py fix` (`reference/system/fire_fix/`).
//!
//! - `na_water_fire`: FIRE (200 steps per phase, phase 2 SHAKEs every
//!   water bond) then 30 MD steps; energy file and restart byte-identical.
//!   Control `na_water_fire_off`: the same input without minimisation.
//! - `na_water_fire_shake`: `shake_solvent on`, frozen Q-atom, no MD steps;
//!   `na_water_fire_hshake`: `shake_solvent` and `shake_hydrogens` on: the
//!   coordinates right after FIRE are bit-identical.
//! - The FIRE block of the log equals patched Q dev's stdout.

use rustfep::qdyn;
use rustfep::reference::fixture;
use std::path::Path;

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

fn driver(case: &str) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("fire_{case}_{}", rustfep::par::threads()));
    std::fs::create_dir_all(&dir).unwrap();
    for ext in ["top", "fep"] {
        std::fs::copy(
            fixture(&format!("sphere/na_water_minimize.{ext}")),
            dir.join(format!("system.{ext}")),
        )
        .unwrap();
    }
    let text = std::fs::read_to_string(fixture(&format!("fire_fix/{case}.inp"))).unwrap();
    let mut log = Vec::new();
    qdyn::run(&text, &dir, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    for (ours, ext) in [("run.en", "en"), ("final.re", "re")] {
        let a = std::fs::read(dir.join(ours)).unwrap();
        let b = std::fs::read(fixture(&format!("fire_fix/{case}.{ext}"))).unwrap();
        assert!(a == b, "{case}: {ours} differs from patched Q dev");
    }
    // The `minimize off` control has no FIRE block (and no such fixture).
    let want = std::fs::read_to_string(
        rustfep::reference::repository_root()
            .join(format!("reference/system/fire_fix/{case}.fire.txt")),
    )
    .ok();
    assert_eq!(fire_block(&log), want, "{case}: FIRE log block");
    println!("{case}: energy file, restart and FIRE log identical to patched Q dev");
}

#[test]
fn fire_driver_matches_q_dev() {
    driver("na_water_fire_off");
    driver("na_water_fire");
}

fn f64s(bytes: &[u8]) -> Vec<f64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

/// Q dev's MD starts by constraining x and v with its own SHAKE (8fd45975,
/// ported by `feat/lincs-settle`), so FIRE starts here from patched Q dev's
/// state right before `fire_minimize` (`.pre`: x, v) and must end on its
/// coordinates right after it (`.post`) bit for bit.
fn minimise_from_dump(case: &str) {
    use rustfep::{fep, input, md, topology};
    let top = topology::read(&fixture("sphere/na_water_minimize.top")).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("sphere/na_water_minimize.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let inp =
        input::parse(&std::fs::read_to_string(fixture(&format!("fire_fix/{case}.inp"))).unwrap())
            .unwrap();
    assert!(inp.shake_solvent);
    let n = 3 * top.nat_pro;
    let pre = f64s(&std::fs::read(fixture(&format!("fire_fix/{case}.pre"))).unwrap());
    let post = f64s(&std::fs::read(fixture(&format!("fire_fix/{case}.post"))).unwrap());
    assert_eq!((pre.len(), post.len()), (2 * n, n));
    let (mut x, mut v) = (pre[..n].to_vec(), pre[n..].to_vec());
    let mut sys = md::System::try_new(&top, Some(&fep), &inp).unwrap();
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let mut lines = Vec::new();
    sys.fire_minimize(&mut x, &mut v, &md::Fire::from_input(&inp), &mut lines)
        .unwrap();
    assert!(v == pre[n..], "{case}: MD velocities not restored");
    let worst = x
        .iter()
        .zip(&post)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let differing = x
        .iter()
        .zip(&post)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(
        differing, 0,
        "{case}: {differing} coordinates differ from patched Q dev (worst {worst:e} Å)"
    );
    let want = std::fs::read_to_string(fixture(&format!("fire_fix/{case}.fire.txt"))).unwrap();
    assert_eq!(
        fire_block(&lines.join("\n")),
        Some(want),
        "{case}: FIRE log block"
    );
    println!("{case}: coordinates after FIRE and FIRE log identical to patched Q dev");
}

#[test]
fn fire_with_md_constraints_and_frozen_qatoms_matches_q_dev() {
    minimise_from_dump("na_water_fire_shake");
}

#[test]
fn fire_with_hydrogen_constraints_matches_q_dev() {
    minimise_from_dump("na_water_fire_hshake");
}

/// P4: Q dev's `minimize_method` keywords; rustFEP's default stays Q
/// main's steepest descent.
#[test]
fn minimize_method_keywords() {
    use rustfep::input::{MinMethod, parse};
    let base = std::fs::read_to_string(fixture("sphere/na_water_minimize_driver.inp")).unwrap();
    let with = |extra: &str| base.replacen("[MD]\n", &format!("[MD]\n{extra}\n"), 1);
    let inp = parse(&base).unwrap();
    assert_eq!(inp.min_method, None);
    assert!(!inp.min_freeze_qatoms);
    for (word, want) in [
        ("FIRE", MinMethod::Fire),
        ("fire", MinMethod::Fire),
        ("SD", MinMethod::SteepestDescent),
        ("Steepest_Descent", MinMethod::SteepestDescent),
    ] {
        let inp = parse(&with(&format!("minimize_method {word}"))).unwrap();
        assert_eq!(inp.min_method, Some(want), "{word}");
    }
    let e = parse(&with("minimize_method lbfgs")).unwrap_err();
    assert!(e.0.contains("unknown minimize_method: LBFGS"), "{e}");
    let inp = parse(&with(
        "minimize_method FIRE\nminimize_freeze_qatoms on\nfire_dt_start 0.2\nfire_dt_max 2\n\
         fire_nmin 7\nfire_maxmove 0.05\nfire_list_skin 0.3",
    ))
    .unwrap();
    assert!(inp.min_freeze_qatoms);
    assert_eq!(
        (
            inp.fire_dt_start,
            inp.fire_dt_max,
            inp.fire_nmin,
            inp.fire_maxmove,
            inp.fire_list_skin
        ),
        (0.2, 2.0, 7, 0.05, 0.3)
    );
    let inp = parse(&with("minimize_method FIRE")).unwrap();
    assert_eq!(
        (
            inp.fire_dt_start,
            inp.fire_dt_max,
            inp.fire_nmin,
            inp.fire_maxmove,
            inp.fire_list_skin
        ),
        (0.1, 1.0, 5, 0.1, 0.1)
    );
    // Without `minimize on` the keywords are not read, as in Q dev.
    let off = with("minimize_method lbfgs").replace(
        "minimize                  on",
        "minimize                  off",
    );
    assert_eq!(parse(&off).unwrap().min_method, None);
}
