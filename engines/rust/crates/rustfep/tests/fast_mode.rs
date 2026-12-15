//! The opt-in fast threaded mode against the default mode, which is
//! bit-identical to Q (`ebb00769`): (b) static terms at the first force call
//! and (c) a 120-step trajectory. Thread-count invariance is checked by
//! `scripts/bench/fast_mode_check.py`.

use rustfep::md::{Energies, System};
use rustfep::reference::fixture;
use rustfep::{fep, input, restart, topology};
use serde_json::Value;

const EPS: f64 = f64::EPSILON;

/// Thrombin (arithmetic rule, LRF, SHAKE) from the relaxed restart.
fn thrombin() -> (System, Vec<f64>, Vec<f64>) {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
    )
    .unwrap();
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let mut sys = System::new(&top, Some(&fep), &inp);
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let n = sys.restraints.shells.len();
    if let Some(t) = r.theta_corr(n).unwrap() {
        for (s, t) in sys.restraints.shells.iter_mut().zip(t) {
            s.theta_corr = t;
        }
    }
    (sys, r.x, r.v)
}

/// Na⁺–benzene in SPC water (geometric rule, 10 Å cut-offs), Q's frame 0.
fn geometric() -> (System, Vec<f64>, Vec<f64>) {
    let case = "na_water_geometric_cut";
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("solvent/{case}.json"))).unwrap(),
    )
    .unwrap();
    let raw = std::fs::read(fixture(&format!("solvent/{case}.f64"))).unwrap();
    let all: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let top = topology::read(&fixture(&format!("solvent/{case}.top"))).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("solvent/na_water.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let n = 3 * top.nat_pro;
    let sys = System::new(&top, Some(&fep), &inp);
    (sys, all[..n].to_vec(), all[n..2 * n].to_vec())
}

/// The energy components the fast mode sums differently, with the number
/// of terms of each: `(name, value, terms)`.
fn components(e: &Energies, sizes: [usize; 6], nq: usize) -> Vec<(String, f64, usize)> {
    let [pp, pw, _, ww, qp, qw] = sizes;
    let mut out = vec![
        ("pp_el".to_string(), e.pp_el, pp),
        ("pp_vdw".to_string(), e.pp_vdw, 2 * pp),
        ("pw_el".to_string(), e.pw_el, pw),
        ("pw_vdw".to_string(), e.pw_vdw, 2 * pw),
        ("ww_el".to_string(), e.ww_el, 9 * ww),
        ("ww_vdw".to_string(), e.ww_vdw, 18 * ww),
    ];
    for (s, q) in e.q.iter().enumerate() {
        out.push((format!("qp_el[{s}]"), q.qp_el, qp));
        out.push((format!("qp_vdw[{s}]"), q.qp_vdw, 2 * qp));
    }
    for (s, q) in e.qw.iter().enumerate() {
        out.push((format!("qw_el[{s}]"), q.0, 3 * qw * nq));
        out.push((format!("qw_vdw[{s}]"), q.1, 6 * qw * nq));
    }
    out
}

/// (b) Policy A at the first force call. The bound uses lower bounds of
/// `Σ|t_i|` (the absolute block sums for gradients, `|E|` for energies),
/// so it is stricter than the policy.
fn static_check(name: &str, (mut exact, x, _): (System, Vec<f64>, Vec<f64>)) {
    let (mut fast, _, _) = if name == "thrombin" {
        thrombin()
    } else {
        geometric()
    };
    exact.set_fast(false);
    fast.set_fast(true);
    exact.make_pair_lists(&x);
    fast.make_pair_lists(&x);
    let (ee, de) = exact.pot_energy(0, &x);
    let (ef, df) = fast.pot_energy(0, &x);
    let (abs, count) = fast.fast_diagnostics();
    let (mut worst, mut differing) = (0.0f64, 0usize);
    for k in 0..x.len() {
        // Pair contributions, plus bonded terms, LRF and restraints.
        let n = count[k / 3] + 64;
        let bound = (2 * n + 16) as f64 * EPS * abs[k];
        let diff = (df[k] - de[k]).abs();
        differing += usize::from(diff != 0.0);
        if abs[k] > 0.0 {
            worst = worst.max(diff / bound);
        }
        assert!(diff <= bound, "{name}: gradient {k}: {diff:e} > {bound:e}");
    }
    let nq = exact.q.as_ref().map_or(0, |(qp, _)| qp.iqseq.len());
    let sizes = exact.list_sizes();
    let mut worst_e = 0.0f64;
    for ((key, a, n), (_, b, _)) in components(&ee, sizes, nq)
        .into_iter()
        .zip(components(&ef, sizes, nq))
    {
        let bound = (2 * n + 16) as f64 * EPS * a.abs();
        assert!((a - b).abs() <= bound, "{name}: {key}: {a} vs {b}");
        if bound > 0.0 {
            worst_e = worst_e.max((a - b).abs() / bound);
        }
    }
    // Bonded terms and the LRF energy are summed per block as well; `n` is
    // bounded by ten terms per atom.
    for (key, a, b) in [
        ("lrf", ee.lrf, ef.lrf),
        ("bond", ee.bond, ef.bond),
        ("angle", ee.angle, ef.angle),
        ("torsion", ee.torsion, ef.torsion),
        ("improper", ee.improper, ef.improper),
        ("w_bond", ee.w_bond, ef.w_bond),
        ("w_angle", ee.w_angle, ef.w_angle),
    ] {
        let bound = (2 * 10 * x.len() / 3 + 16) as f64 * EPS * a.abs();
        assert!((a - b).abs() <= bound, "{name}: {key}: {a} vs {b}");
    }
    assert!(differing > 0, "{name}: the fast mode was not active");
    println!(
        "{name}: {differing} of {} gradient components differ, worst {worst:.3} of the bound; \
         energies worst {worst_e:.3e} of the bound",
        x.len()
    );
}

#[test]
fn fast_mode_static_terms_within_policy_a() {
    static_check("thrombin", thrombin());
    static_check("na_water_geometric_cut", geometric());
}

/// (c) 120 steps from the same state: positions and velocities within
/// 1e-9, energies within `1e-9·(1 + |E|)` at every fifth step.
fn trajectory_check(name: &str, steps: usize) {
    let make = || {
        if name == "thrombin" {
            thrombin()
        } else {
            geometric()
        }
    };
    let (mut exact, mut xe, mut ve) = make();
    let (mut fast, mut xf, mut vf) = make();
    exact.set_fast(false);
    fast.set_fast(true);
    for (s, v) in [(&mut exact, &mut ve), (&mut fast, &mut vf)] {
        s.begin_md_run(v);
        s.temperature(v);
    }
    let (mut worst_x, mut worst_e) = (0.0f64, 0.0f64);
    for istep in 0..steps {
        let (ee, _) = exact.step(istep, &mut xe, &mut ve).unwrap();
        let (ef, _) = fast.step(istep, &mut xf, &mut vf).unwrap();
        for k in 0..xe.len() {
            worst_x = worst_x
                .max((xe[k] - xf[k]).abs())
                .max((ve[k] - vf[k]).abs());
        }
        if istep % 5 == 0 {
            let nq = exact.q.as_ref().map_or(0, |(qp, _)| qp.iqseq.len());
            let mut pairs = components(&ee, [0; 6], nq);
            let mut other = components(&ef, [0; 6], nq);
            for (e, list) in [(&ee, &mut pairs), (&ef, &mut other)] {
                let t = e.totals(&exact.lambdas);
                list.push(("potential".to_string(), t.potential, 0));
                list.push(("lrf".to_string(), e.lrf, 0));
                list.push(("restraint".to_string(), t.restraint, 0));
            }
            for ((key, a, _), (_, b, _)) in pairs.into_iter().zip(other) {
                let rel = (a - b).abs() / (1.0 + a.abs());
                assert!(rel <= 1e-9, "{name}: step {istep} {key}: {a} vs {b}");
                worst_e = worst_e.max(rel);
            }
        }
        assert!(worst_x <= 1e-9, "{name}: step {istep}: x/v {worst_x:e}");
    }
    println!("{name}: {steps} steps, worst x/v {worst_x:e}, worst energy rel {worst_e:e}");
}

#[test]
fn fast_mode_trajectories_stay_within_the_bound() {
    trajectory_check("thrombin", 120);
    trajectory_check("na_water_geometric_cut", 40);
}
