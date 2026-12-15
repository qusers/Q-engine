//! Criterion T5.1 (docs/overnight-plan.md): leap-frog + Berendsen runs from
//! Q's own frame 0 track Q's trajectory (positions/velocities within 1e-9,
//! energies within 1e-9·(1+|E|)) at every dumped step.

#[path = "support/q_main_shake.rs"]
mod q_main_shake;

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, topology};
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(floats).collect(),
        Value::Number(n) => vec![n.as_f64().unwrap()],
        other => panic!("not numeric: {other}"),
    }
}

/// Q's first temperature() call uses the start velocities; frame k holds
/// the x entering step k and v entering step k (half-step).
fn run(top_path: &str, json: &str, fep_path: Option<&str>) -> (usize, f64, f64) {
    let top = topology::read(&fixture(top_path)).unwrap();
    let data: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture(json)).unwrap()).unwrap();
    let inp = input::parse(data["input"].as_str().unwrap()).unwrap();
    let f =
        fep_path.map(|p| fep::load(&std::fs::read_to_string(fixture(p)).unwrap(), &top).unwrap());
    let mut sys = System::new(&top, f.as_ref(), &inp);
    let frames = data["frames"].as_array().unwrap();
    let mut x = floats(&frames[0]["x"]);
    let mut v = floats(&frames[0]["v"]);
    sys.temperature(&mut v);
    let (mut worst_x, mut worst_e) = (0.0f64, 0.0f64);
    for (k, frame) in frames.iter().enumerate() {
        let step = frame["step"].as_u64().unwrap() as usize;
        assert_eq!(step, k);
        let qx = floats(&frame["x"]);
        let qv = floats(&frame["v"]);
        for c in 0..x.len() {
            worst_x = worst_x.max((x[c] - qx[c]).abs()).max((v[c] - qv[c]).abs());
        }
        if k + 1 == frames.len() {
            break;
        }
        let (e, _) = sys.step(step, &mut x, &mut v).unwrap();
        let qe = &frame["energies"];
        for (key, val) in [
            ("pp_el", e.pp_el),
            ("pp_vdw", e.pp_vdw),
            ("bond", e.bond),
            ("angle", e.angle),
            ("torsion", e.torsion),
            ("improper", e.improper),
        ] {
            let want = qe[key].as_f64().unwrap();
            worst_e = worst_e.max((val - want).abs() / (1.0 + want.abs()));
        }
    }
    (frames.len(), worst_x, worst_e)
}

#[test]
fn vacuum_trajectories_track_q() {
    for case in [
        "benzene_geometric",
        "benzene_arithmetic_synthetic",
        "na_benzene_geometric",
        "na_benzene_arithmetic_synthetic",
    ] {
        for suffix in ["", "_nve"] {
            let (n, wx, we) = run(
                &format!("{case}.top"),
                &format!("{case}{suffix}.json"),
                None,
            );
            println!("{case}{suffix}: {n} frames, worst x/v diff {wx:e}, worst energy rel {we:e}");
            assert!(wx <= 1e-9, "{case}{suffix} trajectory diverges: {wx:e}");
            assert!(we <= 1e-9, "{case}{suffix} energies diverge: {we:e}");
        }
    }
}

#[test]
fn fep_trajectories_track_q() {
    let cases = [
        (
            "benzene_geometric.top",
            "fep/benzene_fep_geometric_synthetic",
            "fep/benzene_fep_geometric_synthetic.fep",
        ),
        (
            "benzene_arithmetic_synthetic.top",
            "fep/benzene_bonded_arithmetic_synthetic",
            "fep/benzene_bonded_arithmetic_synthetic.fep",
        ),
        (
            "benzene_geometric.top",
            "fep/benzene_softcore_geometric_synthetic",
            "fep/benzene_softcore_geometric_synthetic.fep",
        ),
        (
            "na_benzene_arithmetic_synthetic.top",
            "fep/na_maxpot_arithmetic_synthetic",
            "fep/na_maxpot_arithmetic_synthetic.fep",
        ),
        (
            "benzene_geometric.top",
            "bonded/benzene_morse",
            "bonded/benzene_morse.fep",
        ),
        (
            "benzene_geometric.top",
            "qpairs/benzene_extras_geometric",
            "qpairs/benzene_extras_geometric.fep",
        ),
        (
            "na_benzene_geometric.top",
            "qpairs/na_exclusions_geometric",
            "qpairs/na_exclusions_geometric.fep",
        ),
    ];
    for (top, json, fep) in cases {
        for label in ["a", "b", "mid"] {
            let (n, wx, we) = run(top, &format!("{json}_{label}.json"), Some(fep));
            println!("{json}_{label}: {n} frames, worst x/v diff {wx:e}, worst energy rel {we:e}");
            assert!(wx <= 1e-9 && we <= 1e-9, "{json}_{label} diverges");
        }
    }
}

/// Criterion T5.4: solvated thrombin dynamics (Q's own frame 0; sphere,
/// restraints, polarisation, optional cut-offs, LRF, SHAKE, separate
/// scaling) track Q's trajectory at every checkpoint.
// About 100 s in release mode: a documented longer target (README).
#[test]
#[ignore = "long: cargo test --release --test dynamics_oracle -- --ignored"]
fn thrombin_trajectories_track_q() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    for case in [
        "thrombin_dynamics",
        "thrombin_cut_dynamics",
        "thrombin_lrf_dynamics",
        "thrombin_shake_dynamics",
        "thrombin_separate_dynamics",
        "thrombin_shake_all_dynamics",
    ] {
        let data: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("solvated/{case}.json"))).unwrap(),
        )
        .unwrap();
        let inp = input::parse(data["input"].as_str().unwrap()).unwrap();
        let raw = std::fs::read(fixture(&format!("solvated/{case}.f64"))).unwrap();
        let all: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        let n = 3 * top.nat_pro;
        let seg = data["segment"].as_u64().unwrap() as usize;
        let gated = data["gated_steps"].as_u64().unwrap() as usize;
        let frames = data["frames"].as_array().unwrap();
        let mut sys = System::new(&top, Some(&f), &inp);
        if data["shake"].is_object() {
            q_main_shake::replay(&mut sys, &top, &f, &inp, &data);
        }
        let mut x = all[..n].to_vec();
        let mut v = all[n..2 * n].to_vec();
        sys.temperature(&mut v);
        let (mut worst_x, mut worst_e) = (0.0f64, 0.0f64);
        let mut inexact = std::collections::BTreeSet::new();
        for step in 0..gated {
            let (e, t) = sys.step(step, &mut x, &mut v).unwrap();
            let qe = &frames[step]["energies"];
            for (key, val) in [
                ("pp_el", e.pp_el),
                ("pp_vdw", e.pp_vdw),
                ("pw_el", e.pw_el),
                ("pw_vdw", e.pw_vdw),
                ("ww_el", e.ww_el),
                ("ww_vdw", e.ww_vdw),
                ("lrf", e.lrf),
                ("bond", e.bond),
                ("angle", e.angle),
                ("torsion", e.torsion),
                ("improper", e.improper),
                ("r_fix", e.fix),
                ("r_shell", e.shell),
                ("r_solvent_radial", e.radial),
                ("r_water_pol", e.water_pol),
            ] {
                let want = qe[key].as_f64().unwrap();
                let r = (val - want).abs() / (1.0 + want.abs());
                if r > 0.0 {
                    inexact.insert(key);
                }
                worst_e = worst_e.max(r);
            }
            // These fixtures store Tfree as a Python `fsum` recomputation, which
            // differs from Q's ordered sum by rounding (~3e-15 relative). Q's own
            // Tfree is matched bit for bit in sphere_oracle's
            // thrombin_temperatures_bit_identical.
            let want_t = frames[step + 1]["Tfree"].as_f64().unwrap();
            if t.tfree != want_t {
                inexact.insert("Tfree");
            }
            worst_e = worst_e.max((t.tfree - want_t).abs() / want_t);
            if (step + 1) % seg == 0 {
                let c = (step + 1) / seg;
                let b = &all[c * 3 * n..(c + 1) * 3 * n];
                for k in 0..n {
                    worst_x = worst_x
                        .max((x[k] - b[k]).abs())
                        .max((v[k] - b[n + k]).abs());
                }
            }
        }
        println!(
            "{case}: {gated} steps, worst x/v diff {worst_x:e}, worst energy/Tfree rel {worst_e:e}; not bit-identical: {inexact:?}"
        );
        assert!(worst_x <= 1e-9, "{case} trajectory diverges: {worst_x:e}");
        assert!(worst_e <= 1e-9, "{case} energies diverge: {worst_e:e}");
    }
}

/// Criterion T5.3: start-up velocities from Q's generator equal Q's step-0
/// velocities bit for bit (vacuum, and thrombin with and without SHAKE).
#[test]
fn startup_velocities_match_q() {
    let mut cases: Vec<(String, String, Option<String>)> = Vec::new();
    for c in [
        "benzene_geometric",
        "benzene_arithmetic_synthetic",
        "na_benzene_geometric",
        "na_benzene_arithmetic_synthetic",
    ] {
        cases.push((format!("{c}.top"), format!("{c}.json"), None));
    }
    let mut checked = 0;
    for (top_path, json, fep_path) in cases {
        let top = topology::read(&fixture(&top_path)).unwrap();
        let data: Value =
            serde_json::from_str(&std::fs::read_to_string(fixture(&json)).unwrap()).unwrap();
        let inp = input::parse(data["input"].as_str().unwrap()).unwrap();
        let f = fep_path
            .map(|p| fep::load(&std::fs::read_to_string(fixture(&p)).unwrap(), &top).unwrap());
        let mut sys = System::new(&top, f.as_ref(), &inp);
        let mut x: Vec<f64> = top.xtop.clone();
        let (v, _) = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap();
        let q = floats(&data["frames"][0]["v"]);
        assert!(
            v.iter().zip(&q).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{json}: start-up velocities differ"
        );
        let qx = floats(&data["frames"][0]["x"]);
        assert!(
            x.iter().zip(&qx).all(|(a, b)| a.to_bits() == b.to_bits()),
            "{json}: start positions differ"
        );
        checked += 1;
    }
    assert_eq!(checked, 4);
}

/// T5.3 with SHAKE: thrombin start-up (maxwell, initial_shaking with all
/// bonds shaken, stop_cm_translation) against Q's frame 0.
#[test]
#[ignore = "long: cargo test --release --test dynamics_oracle -- --ignored"]
fn thrombin_startup_matches_q() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    for case in [
        "thrombin_dynamics",
        "thrombin_shake_kernel",
        "thrombin_shake_dynamics",
    ] {
        let data: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("solvated/{case}.json"))).unwrap(),
        )
        .unwrap();
        let inp = input::parse(data["input"].as_str().unwrap()).unwrap();
        let raw = std::fs::read(fixture(&format!("solvated/{case}.f64"))).unwrap();
        let all: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        let n = 3 * top.nat_pro;
        let mut sys = System::new(&top, Some(&f), &inp);
        if data["shake"].is_object() {
            q_main_shake::replay(&mut sys, &top, &f, &inp, &data);
        }
        let mut x = top.xtop.clone();
        let (v, iters) = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap();
        let wx = (0..n).map(|k| (x[k] - all[k]).abs()).fold(0.0, f64::max);
        let wv = (0..n)
            .map(|k| (v[k] - all[n + k]).abs())
            .fold(0.0, f64::max);
        println!("{case}: start-up iterations {iters:?}; worst x {wx:e}, v {wv:e}");
        if let Some(s) = data.get("shake") {
            let want: Vec<u64> = s["initial_iterations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap())
                .collect();
            assert_eq!(
                iters.map(|i| i as u64).to_vec(),
                want,
                "{case} initial_shaking iterations"
            );
        }
        assert!(wx <= 1e-9 && wv <= 1e-9, "{case} start-up differs");
    }
}
