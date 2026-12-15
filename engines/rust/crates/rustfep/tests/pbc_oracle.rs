//! Periodic box, NVT, no LRF, against Q main (scripts/reference/pbc_cases.py):
//! Q's test ligand in a TIP3P box built by Q's qprep; geometric (SPC, with and
//! without switching atoms), arithmetic and three-atom variants, and the
//! geometric case with LRF. T7.5c: constant pressure (`MC_volume` every
//! 5 steps; geometric, with LRF, arithmetic, and from a restart where
//! `pressure_seed` seeds Q's generator), `control_box` (22 Å) and a restart box
//! of 22 Å (both keep the topology's `inv_boxl`, as Q): every volume move's
//! box, potentials, ΔW and decision bit-identical to Q's
//! (`RUSTFEP_MCV` records from reference/q6/rustfep-mcvolume.patch, which
//! is not in this repository; see reference/PROVENANCE.md).

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, qdyn, topology};
use serde_json::Value;
use std::path::Path;

const CASES: [&str; 5] = [
    "lig_box_geometric",
    "lig_box_geometric_lis2",
    "lig_box_arithmetic",
    "lig_box_3atom",
    "lig_box_geometric_lrf",
];

/// T7.5c cases (trajectory and driver).
const NPT_CASES: [&str; 6] = [
    "lig_box_npt",
    "lig_box_npt_lrf",
    "lig_box_npt_arithmetic",
    "lig_box_npt_restart",
    "lig_box_control",
    "lig_box_restart_box",
];

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

struct Case {
    meta: Value,
    all: Vec<f64>,
    top: topology::Topology,
    fep: fep::Fep,
    inp: input::QdynInput,
    n: usize,
}

fn load(case: &str) -> Case {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("pbc/{case}.json"))).unwrap(),
    )
    .unwrap();
    let raw = std::fs::read(fixture(&format!("pbc/{case}.f64"))).unwrap();
    let all = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let top = topology::read(&fixture(&format!("pbc/{case}.top"))).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture(&format!("pbc/{case}.fep"))).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let n = 3 * top.nat_pro;
    Case {
        meta,
        all,
        top,
        fep,
        inp,
        n,
    }
}

fn block(c: &Case, k: usize, part: usize) -> &[f64] {
    let per = 5 * c.n;
    &c.all[k * per + part * c.n..k * per + (part + 1) * c.n]
}

fn static_terms(case: &str) {
    let c = load(case);
    let frames = c.meta["frames"].as_array().unwrap();
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    for (k, f) in frames.iter().enumerate() {
        let (x, v, dq) = (block(&c, k, 0), block(&c, k, 1), block(&c, k, 2));
        let step = f["step"].as_u64().unwrap() as usize;
        let tag = format!("{case} step {step}");
        let mut vv = v.to_vec();
        sys.temperature(&mut vv);
        sys.make_pair_lists(x);
        let counts = &f["pair_counts"];
        for (key, ours) in ["nbpp", "nbpw", "nbww", "nbww_true", "nbqp", "nbqw"]
            .iter()
            .zip(sys.list_sizes())
        {
            assert_eq!(ours as u64, counts[*key].as_u64().unwrap(), "{tag} {key}");
        }
        let (e, d) = sys.pot_energy(step, x);
        let qe = &f["energies"];
        for (key, val) in [
            ("pp_el", e.pp_el),
            ("pp_vdw", e.pp_vdw),
            ("pw_el", e.pw_el),
            ("pw_vdw", e.pw_vdw),
            ("ww_el", e.ww_el),
            ("ww_vdw", e.ww_vdw),
            ("bond", e.bond),
            ("w_bond", e.w_bond),
            ("lrf", e.lrf),
        ] {
            let want = qe[key].as_f64().unwrap();
            assert!(same(val, want), "{tag} {key}: {val:e} vs {want:e}");
        }
        for (s, eq) in f["eq"].as_array().unwrap().iter().enumerate() {
            for (key, val) in [
                ("qp_el", e.q[s].qp_el),
                ("qp_vdw", e.q[s].qp_vdw),
                ("qq_el", e.q[s].qq_el),
                ("qw_el", e.qw[s].0),
                ("qw_vdw", e.qw[s].1),
            ] {
                let want = eq[key].as_f64().unwrap();
                assert!(
                    same(val, want),
                    "{tag} state {s} {key}: {val:e} vs {want:e}"
                );
            }
        }
        let bad: Vec<usize> = (0..c.n).filter(|&i| !same(d[i], dq[i])).collect();
        if let Some(&i) = bad.first() {
            panic!(
                "{tag}: {} gradient components differ; first atom {} ours {:e} Q {:e}",
                bad.len(),
                i / 3 + 1,
                d[i],
                dq[i]
            );
        }
    }
    println!(
        "{case}: lists, energies and gradient bit-identical on {} frames",
        frames.len()
    );
}

/// The state qdyn reaches before `md_run`: a restart box, `control_box`,
/// and Q's generator advanced by Maxwell's draws when there is a seed.
fn prepare(case: &str, c: &Case, sys: &mut System) {
    if let Some(name) = c.meta["run"]["restart"].as_str() {
        let data = std::fs::read(fixture(&format!("pbc/{name}"))).unwrap();
        let r = rustfep::restart::Restart::read(&data, c.top.nat_pro, true).unwrap();
        let (len, center) = r.periodic_box.unwrap();
        sys.restart_box(len, center);
    }
    if c.inp.control_box {
        sys.control_box(c.inp.new_boxl.unwrap()).unwrap();
    }
    if c.inp.iseed > 0 && sys.npt.is_some() {
        let mut x = c.top.xtop.clone();
        sys.startup(&mut x, c.inp.iseed, c.inp.tmaxw).unwrap();
    }
    let _ = case;
}

fn bits(s: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(s.as_str().unwrap(), 16).unwrap())
}

fn check_move(tag: &str, m: &rustfep::md::VolumeMove, q: &Value) {
    assert_eq!(
        m.accepted,
        q["accepted"].as_bool().unwrap(),
        "{tag}: decision"
    );
    for (name, ours, want) in [
        ("old_box", m.old_box, &q["old_box"]),
        ("new_box", m.new_box, &q["new_box"]),
        ("box_center", m.box_center, &q["box_center"]),
    ] {
        for k in 0..3 {
            let w = bits(&want[k]);
            assert!(
                same(ours[k], w),
                "{tag} {name}[{k}]: {:e} vs {w:e}",
                ours[k]
            );
        }
    }
    for (name, ours, key) in [
        ("old_potential", m.old_potential, "old_potential"),
        ("new_potential", m.new_potential, "new_potential"),
        ("delta_v", m.delta_v, "delta_v"),
        ("delta_w", m.delta_w, "delta_w"),
    ] {
        let w = bits(&q[key]);
        assert!(same(ours, w), "{tag} {name}: {ours:e} vs {w:e}");
    }
}

fn trajectory(case: &str) {
    let c = load(case);
    let frames = c.meta["frames"].as_array().unwrap();
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    prepare(case, &c, &mut sys);
    let moves = c.meta["mc_volume"].as_array().cloned().unwrap_or_default();
    let mut nmoves = 0;
    let mut x = block(&c, 0, 0).to_vec();
    let mut v = block(&c, 0, 1).to_vec();
    sys.temperature(&mut v);
    let last = frames.last().unwrap()["step"].as_u64().unwrap() as usize;
    let mut worst: f64 = 0.0;
    for istep in 0..last {
        let (mut e, _) = sys.step(istep, &mut x, &mut v).unwrap();
        if sys.volume_step(istep) {
            let m = sys.mc_volume(&mut x, &mut e).unwrap();
            let q = &moves[nmoves];
            assert_eq!(
                q["step"].as_u64().unwrap() as usize,
                istep,
                "{case}: move step"
            );
            check_move(&format!("{case} volume move at step {istep}"), &m, q);
            nmoves += 1;
        }
        if let Some(k) = frames
            .iter()
            .position(|f| f["step"].as_u64().unwrap() as usize == istep + 1)
        {
            // Q's frame holds the positions after its put_back_in_box at
            // this list update; apply ours before comparing.
            let mut xb = x.clone();
            if (istep + 1).is_multiple_of(sys.nb_cycle) {
                sys.clone_put_back(&mut xb);
            }
            let (qx, qv) = (block(&c, k, 0), block(&c, k, 1));
            for i in 0..c.n {
                worst = worst.max((xb[i] - qx[i]).abs()).max((v[i] - qv[i]).abs());
            }
        }
    }
    let expected = moves
        .iter()
        .filter(|m| (m["step"].as_u64().unwrap() as usize) < last)
        .count();
    assert_eq!(nmoves, expected, "{case}: number of volume moves");
    println!("{case}: {last} steps, {nmoves} volume moves, worst x/v {worst:e}");
    assert!(worst <= 1e-9, "{case}: trajectory diverges: {worst:e}");
}

fn driver(case: &str) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("pbc_{case}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(fixture(&format!("pbc/{case}.top")), dir.join("system.top")).unwrap();
    std::fs::copy(fixture(&format!("pbc/{case}.fep")), dir.join("system.fep")).unwrap();
    if let Some(name) = load(case).meta["run"]["restart"].as_str() {
        std::fs::copy(fixture(&format!("pbc/{name}")), dir.join("restart.re")).unwrap();
    }
    let text = std::fs::read_to_string(fixture(&format!("pbc/{case}_driver.inp"))).unwrap();
    let summary = qdyn::run(&text, &dir, &mut std::io::sink()).unwrap();
    let moves = load(case).meta["driver_mc_volume"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    assert_eq!(
        summary.volume_moves.len(),
        moves.len(),
        "{case}: driver moves"
    );
    for (m, q) in summary.volume_moves.iter().zip(&moves) {
        check_move(&format!("{case} driver step {}", q["step"]), m, q);
    }
    for (ours, want) in [("run.en", "driver.en"), ("final.re", "driver.re")] {
        let a = std::fs::read(dir.join(ours)).unwrap();
        let b = std::fs::read(fixture(&format!("pbc/{case}_{want}"))).unwrap();
        assert!(
            a == b,
            "{case}: {ours} differs ({} vs {} bytes)",
            a.len(),
            b.len()
        );
    }
    println!("{case}: driver run.en and final.re identical");
}

#[test]
fn box_static_terms_match_q() {
    for case in CASES {
        static_terms(case);
    }
}

// About 20 s in release mode.
#[test]
#[ignore = "long: cargo test --release --test pbc_oracle -- --ignored"]
fn box_dynamics_match_q() {
    for case in CASES {
        trajectory(case);
        driver(case);
    }
}

// T7.5c. About 20 s in release mode.
#[test]
#[ignore = "long: cargo test --release --test pbc_oracle -- --ignored"]
fn box_npt_and_control_box_match_q() {
    for case in NPT_CASES {
        trajectory(case);
        driver(case);
    }
}
