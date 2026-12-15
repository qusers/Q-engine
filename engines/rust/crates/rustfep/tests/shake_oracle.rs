//! Criterion T5.2 (docs/overnight-plan.md): SHAKE setup and iteration agree
//! with Q (constraint and degree-of-freedom counts, iteration counts exact,
//! positions within policy A) on Q's own thrombin SHAKE kernel steps.

#![allow(clippy::needless_range_loop)]

#[path = "support/q_main_shake.rs"]
mod q_main_shake;

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::shake::Shake;
use rustfep::{fep, input, topology};
use serde_json::Value;

fn kernel() -> (
    topology::Topology,
    fep::Fep,
    Value,
    input::QdynInput,
    Vec<f64>,
) {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_shake_kernel.json")).unwrap(),
    )
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let raw = std::fs::read(fixture("solvated/thrombin_shake_kernel.f64")).unwrap();
    let all: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    (top, f, meta, inp, all)
}

#[test]
fn thrombin_shake_kernel_matches_q() {
    let (top, f, meta, inp, all) = kernel();
    let mut sys = System::new(&top, Some(&f), &inp);
    q_main_shake::replay(&mut sys, &top, &f, &inp, &meta);
    let sh = &sys.shake;
    let s = &meta["shake"];
    assert_eq!(
        sh.constraints() as u64,
        s["constraints"].as_u64().unwrap(),
        "constraints"
    );
    assert_eq!(
        sh.molecules.len() as u64,
        s["listed_molecules"].as_u64().unwrap(),
        "molecules"
    );
    assert_eq!(
        sh.removed_bonds.len() as u64,
        s["removed_bonds"].as_u64().unwrap(),
        "removed bonds"
    );
    assert_eq!(
        sh.cleared_angles.len() as u64,
        s["cleared_angles"].as_u64().unwrap(),
        "cleared angles"
    );
    assert_eq!(sh.ndegf as u64, s["ndegf"].as_u64().unwrap(), "Ndegf");
    assert_eq!(
        sh.ndegfree as u64,
        s["ndegfree"].as_u64().unwrap(),
        "Ndegfree"
    );

    let n = 3 * top.nat_pro;
    let frames = meta["frames"].as_array().unwrap();
    // Q's update (Berendsen factors from the frame's velocities, excluded
    // atoms on their own bath, hot atoms zeroed) through rustFEP's System.
    let mut worst: f64 = 0.0;
    for k in 0..frames.len() - 1 {
        let b = &all[k * 3 * n..(k + 1) * 3 * n];
        let (x0, v0, d) = (&b[..n], &b[n..2 * n], &b[2 * n..3 * n]);
        let mut x = x0.to_vec();
        let mut v = v0.to_vec();
        sys.temperature(&mut v);
        // Frame k records the SHAKE call of step k (the one producing frame k+1).
        let (iters, _) = sys.integrate(&mut x, &mut v, d).unwrap();
        let next = &all[(k + 1) * 3 * n..(k + 2) * 3 * n];
        assert_eq!(
            iters as u64,
            frames[k]["shake"]["iterations"].as_u64().unwrap(),
            "step {k} iterations"
        );
        let wx = (0..n).map(|c| (x[c] - next[c]).abs()).fold(0.0, f64::max);
        let wv = (0..n)
            .map(|c| (v[c] - next[n + c]).abs())
            .fold(0.0, f64::max);
        println!("step {k}: {iters} iterations; worst x {wx:e}, v {wv:e}");
        worst = worst.max(wx).max(wv);
    }
    assert!(worst <= 1e-9, "trajectory differs: {worst:e}");
}

/// Measure *returned* coordinates, not each bond at its own last update.
fn worst(shake: &Shake, x: &[f64]) -> f64 {
    let mut max = 0.0_f64;
    for c in shake.molecules.iter().flatten() {
        let d2: f64 = (0..3)
            .map(|k| (x[3 * c.i + k] - x[3 * c.j + k]).powi(2))
            .sum();
        let err = (d2 - c.dist2).abs() / c.dist2;
        assert!(err.is_finite(), "{c:?} non-finite error");
        max = max.max(err);
    }
    max
}

#[test]
fn legacy_shake_holds_after_startup_and_each_q_trial() {
    let (top, f, meta, inp, all) = kernel();
    let mut sys = System::new(&top, Some(&f), &inp);
    assert_eq!(inp.constraint_rules, input::ConstraintRules::Main);
    assert!(sys.shake.constraints() > 0);
    let mut owner = vec![None; sys.natom];
    let mut shared = 0;
    for (m, group) in sys.shake.molecules.iter().enumerate() {
        for c in group {
            for atom in [c.i, c.j] {
                if owner[atom].replace(m).is_some_and(|prev| prev != m) {
                    shared += 1;
                }
            }
        }
    }
    assert_eq!(shared, 0, "a SHAKE group overlaps an earlier group");
    let mut x = top.xtop.clone();
    let (v, _) = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap();
    // Removing centre-of-mass velocity translates the reconstructed
    // earlier positions by a constant and doesn't change any length.
    let back: Vec<_> = x.iter().zip(v).map(|(r, v)| r - sys.dt * v).collect();
    let start = [worst(&sys.shake, &x), worst(&sys.shake, &back)];
    let n = 3 * top.nat_pro;
    let frames = meta["frames"].as_array().unwrap().len();
    assert_eq!(all.len(), 3 * n * frames);
    let mut q_max = 0.0_f64;
    let mut rust_max = 0.0_f64;
    let records = all.chunks_exact(3 * n);
    for (b, next) in records.clone().zip(records.skip(1)) {
        let mut x = b[..n].to_vec();
        let mut v = b[n..2 * n].to_vec();
        sys.temperature(&mut v);
        sys.integrate(&mut x, &mut v, &b[2 * n..]).unwrap();
        q_max = q_max.max(worst(&sys.shake, &next[..n]));
        rust_max = rust_max.max(worst(&sys.shake, &x));
    }
    println!("worst |d²-target²|/target²: startup {start:?}, Q main {q_max:e}, Rust {rust_max:e}");
    assert!(q_max > 1e-4, "Q control no longer exposes #51");
    assert!(start.into_iter().all(|err| err < 1e-4));
    assert!(rust_max < 1e-4);
    assert!(sys.shake.strict);
}
