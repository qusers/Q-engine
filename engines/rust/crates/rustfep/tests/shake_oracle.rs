//! Criterion T5.2 (docs/overnight-plan.md): SHAKE setup and iteration agree
//! with Q (constraint and degree-of-freedom counts, iteration counts exact,
//! positions within policy A) on Q's own thrombin SHAKE kernel steps.

#![allow(clippy::needless_range_loop)]

use rustfep::md::System;
use rustfep::nonbonded::SolutePairs;
use rustfep::reference::fixture;
use rustfep::shake::{Shake, ShakeFlags};
use rustfep::{fep, input, topology};
use serde_json::Value;

#[test]
fn thrombin_shake_kernel_matches_q() {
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
    let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
    let sp = SolutePairs::new(&top, &q_atoms);
    let flags = ShakeFlags {
        solvent: inp.shake_solvent,
        solute: inp.shake_solute,
        hydrogens: inp.shake_hydrogens,
    };
    let sh = Shake::new(&top, Some(&f), &inp.lambdas, flags, &sp.excl);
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

    let raw = std::fs::read(fixture("solvated/thrombin_shake_kernel.f64")).unwrap();
    let all: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let n = 3 * top.nat_pro;
    let frames = meta["frames"].as_array().unwrap();
    // Q's update (Berendsen factors from the frame's velocities, excluded
    // atoms on their own bath, hot atoms zeroed) through rustFEP's System.
    let mut sys = System::new(&top, Some(&f), &inp);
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
