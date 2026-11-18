//! Criterion T7.1 (docs/overnight-plan.md): Q-atom options against Q main
//! on Na+ and benzene in water (scripts/reference/qatom_cases.py): a small
//! q_atom cut-off with both Q-ordinary list variants, library LJ for the Q
//! atom (no [change_atoms]) and polar (type-2) LJ pairs.
//! (1) Static, on every dumped frame: list sizes, pw/ww energies, DPW/DWW,
//!     per-state Q-water energies and the total gradient.
//! (2) Dynamics from Q's frame 0: positions, velocities and energies track
//!     Q's at every dumped step.
//! (3) A qdyn run from the seed writes Q's energy file byte for byte.

use rustfep::md::System;
use rustfep::nonbonded::SolutePairs;
use rustfep::qnonbonded::QPairs;
use rustfep::reference::fixture;
use rustfep::solvent::Solvent;
use rustfep::topology::Boundary;
use rustfep::{fep, input, qdyn, topology};
use serde_json::Value;
use std::path::Path;

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

fn check(name: &str, ours: &[f64], q: &[f64]) {
    assert_eq!(ours.len(), q.len(), "{name}: length");
    let bad: Vec<usize> = (0..q.len()).filter(|&k| !same(ours[k], q[k])).collect();
    if let Some(&k) = bad.first() {
        let worst = bad
            .iter()
            .map(|&k| (ours[k] - q[k]).abs() / (1.0 + q[k].abs()))
            .fold(0.0, f64::max);
        panic!(
            "{name}: {} of {} components differ; first [{k}] ours {:e} Q {:e}; worst rel {worst:e}",
            bad.len(),
            q.len(),
            ours[k],
            q[k]
        );
    }
}

fn check_value(name: &str, ours: f64, q: &Value) {
    let q = q.as_f64().unwrap();
    assert!(same(ours, q), "{name}: ours {ours:e} Q {q:e}");
}

struct Case {
    meta: Value,
    all: Vec<f64>,
    top: topology::Topology,
    fep: fep::Fep,
    inp: input::QdynInput,
}

fn load(case: &str) -> Case {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("qatom/{case}.json"))).unwrap(),
    )
    .unwrap();
    let raw = std::fs::read(fixture(&format!("qatom/{case}.f64"))).unwrap();
    let all = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let top = topology::read(&fixture(&format!("qatom/{case}.top"))).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture(&format!("qatom/{case}.fep"))).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    Case {
        meta,
        all,
        top,
        fep,
        inp,
    }
}

/// (1) Static terms on Q's dumped frames.
fn static_terms(case: &str) {
    let c = load(case);
    let n = 3 * c.top.nat_pro;
    let per = 5 * n;
    let frames = c.meta["frames"].as_array().unwrap();
    assert_eq!(c.all.len(), per * frames.len());
    let q_atoms: Vec<usize> = c.fep.iqseq.iter().map(|&a| a as usize - 1).collect();
    let mut sp = SolutePairs::new(&c.top, &q_atoms);
    sp.apply_special_exclusions(&c.fep).unwrap();
    let sv = Solvent::new(&c.top);
    let xpcent = match &c.top.boundary {
        Boundary::Sphere { xpcent, .. } => *xpcent,
        Boundary::Periodic { .. } => unreachable!(),
    };
    let three_atom = c.top.solvent_type == 1;
    let rc = 99.0;
    let rcq = c.meta["q_atom_cutoff"].as_f64().unwrap();
    let qp = QPairs::new(&c.top, &c.fep, &sp);
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    for (k, frame) in frames.iter().enumerate() {
        let b = &c.all[k * per..(k + 1) * per];
        let (x, v, d_q, dpw_q, dww_q) = (
            &b[..n],
            &b[n..2 * n],
            &b[2 * n..3 * n],
            &b[3 * n..4 * n],
            &b[4 * n..5 * n],
        );
        let step = frame["step"].as_u64().unwrap() as usize;
        let tag = format!("{case} step {step}");
        // List sizes.
        let pp = sp.list(x, rc);
        let pw = sv.pw_list(&sp, x, rc);
        let ww = sv.ww_list(&sp, x, rc);
        let qw = sv.qw_list(&sp, x, xpcent, rcq, q_atoms.len());
        let qpl = qp.qp_list(&sp, x, rcq);
        let ww_pairs = ww.iter().filter(|e| e.is_some()).count();
        let counts = &frame["pair_counts"];
        for (key, ours) in [
            ("nbpp", pp.len()),
            ("nbpw", pw.len()),
            ("nbww", ww.len()),
            ("nbww_true", 9 * ww_pairs),
            ("nbqw", qw.len()),
            ("nbqp", qpl.len()),
        ] {
            assert_eq!(ours as u64, counts[key].as_u64().unwrap(), "{tag} {key}");
        }
        // Solute-water and water-water terms alone.
        let e = &frame["energies"];
        let mut dpw = vec![0.0; n];
        let (el, vdw) = sv.pw_energy_geometric(&sp, &pw, None, x, &mut dpw);
        check_value(&format!("{tag} pw_el"), el, &e["pw_el"]);
        check_value(&format!("{tag} pw_vdw"), vdw, &e["pw_vdw"]);
        check(&format!("{tag} DPW"), &dpw, dpw_q);
        let mut dww = vec![0.0; n];
        let (el, vdw) = sv.ww_energy_geometric(&sp, &ww, three_atom, None, x, &mut dww);
        check_value(&format!("{tag} ww_el"), el, &e["ww_el"]);
        check_value(&format!("{tag} ww_vdw"), vdw, &e["ww_vdw"]);
        check(&format!("{tag} DWW"), &dww, dww_q);
        // Full force call: Q-water energies per state and the total gradient.
        let mut vv = v.to_vec();
        sys.temperature(&mut vv);
        sys.make_pair_lists(x);
        let (ours, d) = sys.pot_energy(step, x);
        for (s, eq) in frame["eq"].as_array().unwrap().iter().enumerate() {
            check_value(
                &format!("{tag} state {s} qw_el"),
                ours.qw[s].0,
                &eq["qw_el"],
            );
            check_value(
                &format!("{tag} state {s} qw_vdw"),
                ours.qw[s].1,
                &eq["qw_vdw"],
            );
        }
        check(&format!("{tag} total gradient"), &d, d_q);
    }
    println!(
        "{case}: static terms bit-identical on {} frames",
        frames.len()
    );
}

/// (2) Dynamics from Q's frame 0.
fn trajectory(case: &str) {
    let c = load(case);
    let n = 3 * c.top.nat_pro;
    let per = 5 * n;
    let frames = c.meta["frames"].as_array().unwrap();
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    let mut x = c.all[..n].to_vec();
    let mut v = c.all[n..2 * n].to_vec();
    sys.temperature(&mut v);
    let last = frames.last().unwrap()["step"].as_u64().unwrap() as usize;
    let (mut worst_x, mut worst_e) = (0.0f64, 0.0f64);
    let mut next = 1;
    for istep in 0..last {
        let (e, _) = sys.step(istep, &mut x, &mut v).unwrap();
        let frame_step = frames[next - 1]["step"].as_u64().unwrap() as usize;
        if istep == frame_step {
            let qe = &frames[next - 1]["energies"];
            for (key, val) in [
                ("pw_el", e.pw_el),
                ("pw_vdw", e.pw_vdw),
                ("ww_el", e.ww_el),
                ("ww_vdw", e.ww_vdw),
                ("pp_el", e.pp_el),
                ("pp_vdw", e.pp_vdw),
            ] {
                let want = qe[key].as_f64().unwrap();
                worst_e = worst_e.max((val - want).abs() / (1.0 + want.abs()));
            }
        }
        if next < frames.len() && istep + 1 == frames[next]["step"].as_u64().unwrap() as usize {
            let b = &c.all[next * per..(next + 1) * per];
            for k in 0..n {
                worst_x = worst_x
                    .max((x[k] - b[k]).abs())
                    .max((v[k] - b[n + k]).abs());
            }
            next += 1;
        }
    }
    println!("{case}: {last} steps, worst x/v {worst_x:e}, worst energy rel {worst_e:e}");
    assert!(worst_x <= 1e-9, "{case}: trajectory diverges: {worst_x:e}");
    assert!(worst_e <= 1e-9, "{case}: energies diverge: {worst_e:e}");
}

/// (3) qdyn from the seed: Q's energy file byte for byte.
fn driver(case: &str) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("qatom_{case}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        fixture(&format!("qatom/{case}.top")),
        dir.join("system.top"),
    )
    .unwrap();
    std::fs::copy(
        fixture(&format!("qatom/{case}.fep")),
        dir.join("system.fep"),
    )
    .unwrap();
    let text = std::fs::read_to_string(fixture(&format!("qatom/{case}_driver.inp"))).unwrap();
    qdyn::run(&text, &dir, &mut std::io::sink()).unwrap();
    let ours = std::fs::read(dir.join("run.en")).unwrap();
    let want = std::fs::read(fixture(&format!("qatom/{case}_driver.en"))).unwrap();
    assert!(ours == want, "{case}: energy file differs");
    println!(
        "{case}: driver energy file identical ({} bytes)",
        ours.len()
    );
}

const CASES: [&str; 3] = ["na_water_rcq", "na_water_rcq_lis2", "na_water_polar"];

#[test]
fn qatom_options_static_terms_match_q() {
    for case in CASES {
        static_terms(case);
    }
}

// About 10 s in release mode.
#[test]
#[ignore = "long: cargo test --release --test qatom_oracle -- --ignored"]
fn qatom_options_dynamics_match_q() {
    for case in CASES {
        trajectory(case);
        driver(case);
    }
}
