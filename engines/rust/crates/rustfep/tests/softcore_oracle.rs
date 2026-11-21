//! Nonlinear soft-core (Gapsys, Beutler) against Q branch
//! `feature/softcore-charge-changing` at `998f7498a4` (criteria C1–C11 of
//! docs/softcore-nonlinear.md; fixtures from
//! scripts/reference/softcore_cases.py in reference/system/softcore/).

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::softcore::{self, lj_pair};
use rustfep::{fep, input, qdyn, topology};
use serde_json::Value;
use std::path::{Path, PathBuf};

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
        let list: Vec<String> = bad
            .iter()
            .take(24)
            .map(|&k| format!("{}:{} {:e}/{:e}", k / 3, k % 3, ours[k], q[k]))
            .collect();
        panic!(
            "{name}: {} of {} components differ; first [{k}] ours {:e} Q {:e}; worst rel {worst:e}\n{}",
            bad.len(),
            q.len(),
            ours[k],
            q[k],
            list.join("\n")
        );
    }
}

fn check_value(name: &str, ours: f64, q: &Value) {
    let q = q.as_f64().unwrap();
    assert!(same(ours, q), "{name}: ours {ours:e} Q {q:e}");
}

fn json(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(path)).unwrap()).unwrap()
}

fn binary(path: &str) -> Vec<f64> {
    std::fs::read(fixture(path))
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

const CASES: [&str; 18] = [
    "gapsys_arithmetic_l000",
    "gapsys_arithmetic_l050",
    "gapsys_arithmetic_l100",
    "gapsys_geometric_l000",
    "gapsys_geometric_l050",
    "gapsys_geometric_l100",
    "gapsys_arithmetic_charge_l050",
    "gapsys_geometric_charge_l050",
    "gapsys_3atom_l050",
    "beutler_arithmetic_l000",
    "beutler_arithmetic_l050",
    "beutler_arithmetic_l100",
    "beutler_geometric_l000",
    "beutler_geometric_l050",
    "beutler_geometric_l100",
    "beutler_arithmetic_charge_l050",
    "beutler_geometric_charge_l050",
    "beutler_3atom_l050",
];

const DRIVERS: [&str; 6] = [
    "drv_gapsys_arithmetic_correction",
    "drv_gapsys_geometric_direct",
    "drv_beutler_arithmetic_validate",
    "drv_beutler_geometric_correction",
    "drv_gapsys_arithmetic_charge",
    "drv_beutler_geometric_charge",
];

struct Case {
    meta: Value,
    all: Vec<f64>,
    top: topology::Topology,
    fep: fep::Fep,
    inp: input::QdynInput,
}

fn load(case: &str) -> Case {
    let meta = json(&format!("softcore/{case}.json"));
    let all = binary(&format!("softcore/{case}.f64"));
    let top = topology::read(&fixture(&format!(
        "softcore/{}",
        meta["topology"].as_str().unwrap()
    )))
    .unwrap();
    let fep = fep::load(meta["fep"].as_str().unwrap(), &top).unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    Case {
        meta,
        all,
        top,
        fep,
        inp,
    }
}

// ---------------------------------------------------------------- C1

fn hex(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

#[test]
fn c1_pair_functions_match_q_grid() {
    let text = std::fs::read_to_string(fixture("softcore/softcore_grid.txt")).unwrap();
    let mut n = 0;
    for line in text.lines() {
        let (head, tail) = line.split_once(" :").unwrap();
        let mut h = head.split_whitespace();
        let tag = h.next().unwrap();
        let i: Vec<f64> = h.map(hex).collect();
        let t: Vec<&str> = tail.split_whitespace().collect();
        let o: Vec<f64> = t[..t.len() - 1].iter().map(|s| hex(s)).collect();
        let ov = t[t.len() - 1] == "1";
        let (e, dv, flag) = match tag {
            "glj" => softcore::eval_gapsys_lj(i[0], i[1], i[2], i[3]),
            "blj" => softcore::eval_beutler_lj(i[0], i[1], i[2], i[3]),
            "gq" => softcore::eval_gapsys_coulomb(i[0], i[1], i[2]),
            "bq" => softcore::eval_beutler_coulomb(i[0], i[1], i[2]),
            "gljd" => (
                softcore::gapsys_lj_energy_difference(i[0], i[1], i[2], i[3], i[4]),
                0.0,
                false,
            ),
            "bljd" => (
                softcore::beutler_lj_energy_difference(i[0], i[1], i[2], i[3], i[4]),
                0.0,
                false,
            ),
            "gqd" => (
                softcore::gapsys_coulomb_energy_difference(i[0], i[1], i[2], i[3]),
                0.0,
                false,
            ),
            "bqd" => (
                softcore::beutler_coulomb_energy_difference(i[0], i[1], i[2], i[3]),
                0.0,
                false,
            ),
            "glr" => (softcore::gapsys_lj_radius(i[0], i[1], i[2]), 0.0, false),
            "blr" => (softcore::beutler_lj_radius(i[0], i[1], i[2]), 0.0, false),
            "gqr" => (
                softcore::gapsys_coulomb_radius(i[0], i[1], i[2], i[3], i[4]),
                0.0,
                false,
            ),
            "bqr" => (softcore::beutler_coulomb_radius(i[0], i[1]), 0.0, false),
            t => panic!("unknown tag {t}"),
        };
        assert_eq!(e.to_bits(), o[0].to_bits(), "{line}: energy {e:e}");
        if o.len() > 1 {
            assert_eq!(dv.to_bits(), o[1].to_bits(), "{line}: dv {dv:e}");
        }
        assert_eq!(flag, ov, "{line}: overlap");
        n += 1;
    }
    assert!(n > 1000, "grid has {n} lines");
    // softcore_lj_pair: the arithmetic sigma divides by 2^(1/6) at run time.
    let (_, _, s) = lj_pair(false, 1.9, 0.1, 1.9, 0.1);
    assert_eq!(s, 3.8 / 2f64.powf(1.0 / 6.0));
    println!("C1: {n} grid evaluations bit-identical");
}

// ---------------------------------------------------------------- C3, C7

fn states(frame: &Value) -> Vec<Value> {
    frame["eq"].as_array().unwrap().clone()
}

/// C3 on every dumped frame of one case.
fn static_terms(case: &str) {
    let c = load(case);
    let n = 3 * c.top.nat_pro;
    let ns3 = 3 * c.top.nat_solute;
    let per = 3 * n + 2 * (2 * ns3 + n);
    let frames = c.meta["frames"].as_array().unwrap();
    assert_eq!(c.all.len(), per * frames.len());
    let mut sys = System::try_new(&c.top, Some(&c.fep), &c.inp).unwrap();
    let (qp, _) = sys.q.as_ref().unwrap();
    let nbqq: Vec<u64> = qp.qq.iter().map(|l| l.len() as u64).collect();
    let want: Vec<u64> = c.meta["nbqq_sizes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap())
        .collect();
    assert_eq!(nbqq, want, "{case} nbqq sizes");
    for (k, frame) in frames.iter().enumerate() {
        let b = &c.all[k * per..(k + 1) * per];
        let (x, v, d_q) = (&b[..n], &b[n..2 * n], &b[2 * n..3 * n]);
        let step = frame["step"].as_u64().unwrap() as usize;
        let tag = format!("{case} step {step}");
        let mut vv = v.to_vec();
        sys.temperature(&mut vv);
        sys.make_pair_lists(x);
        let sizes = sys.list_sizes();
        let counts = &frame["pair_counts"];
        assert_eq!(
            sizes[4] as u64,
            counts["nbqp"].as_u64().unwrap(),
            "{tag} nbqp"
        );
        assert_eq!(
            sizes[5] as u64,
            counts["nbqw"].as_u64().unwrap(),
            "{tag} nbqw"
        );
        let (e, d) = sys.pot_energy(step, x);
        let eq = rustfep::energy_file::q_state_energies(&e, &sys.lambdas);
        for (s, want) in states(frame).iter().enumerate() {
            let got = &eq[s];
            for (key, val) in [
                ("total", got.total),
                ("qq_el", got.qq.0),
                ("qq_vdw", got.qq.1),
                ("qp_el", got.qp.0),
                ("qp_vdw", got.qp.1),
                ("qw_el", got.qw.0),
                ("qw_vdw", got.qw.1),
            ] {
                check_value(&format!("{tag} state {} {key}", s + 1), val, &want[key]);
            }
        }
        check_value(
            &format!("{tag} E%potential"),
            e.totals(&sys.lambdas).potential,
            &frame["energies"]["potential"],
        );
        // Unit-weight per-state Q gradients (the patch's DQQ, DQP, DQW).
        let (qq, qp, qw) = sys.q_unit_terms(x);
        let mut off = 3 * n;
        for s in 0..2 {
            let dq = &frame["dq"][s];
            let (dqq, dqp, dqw) = (
                &b[off..off + ns3],
                &b[off + ns3..off + 2 * ns3],
                &b[off + 2 * ns3..off + 2 * ns3 + n],
            );
            off += 2 * ns3 + n;
            check(&format!("{tag} DQQ{}", s + 1), &qq[s].0[..ns3], dqq);
            check(&format!("{tag} DQP{}", s + 1), &qp[s].0[..ns3], dqp);
            check(&format!("{tag} DQW{}", s + 1), &qw[s].0, dqw);
            for (key, got, want) in [
                ("dqq", qq[s].1, &dq["dqq"]),
                ("dqp", qp[s].1, &dq["dqp"]),
                ("dqw", qw[s].1, &dq["dqw"]),
            ] {
                let w: Vec<f64> = want
                    .as_array()
                    .map_or(&[][..], |a| a)
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect();
                assert!(
                    w.is_empty() || (same(got.0, w[0]) && same(got.1, w[1])),
                    "{tag} {key}{}: ours {got:?} Q {w:?}",
                    s + 1
                );
            }
        }
        check(&format!("{tag} total gradient"), &d, d_q);
    }
}

#[test]
fn c3_c7_static_terms_match_q() {
    for case in CASES {
        static_terms(case);
    }
    println!("C3/C7: {} cases bit-identical on every frame", CASES.len());
}

// ---------------------------------------------------------------- C4

fn trajectory(case: &str) {
    let c = load(case);
    let n = 3 * c.top.nat_pro;
    let ns3 = 3 * c.top.nat_solute;
    let per = 3 * n + 2 * (2 * ns3 + n);
    let frames = c.meta["frames"].as_array().unwrap();
    let mut sys = System::try_new(&c.top, Some(&c.fep), &c.inp).unwrap();
    let mut x = c.all[..n].to_vec();
    let mut v = c.all[n..2 * n].to_vec();
    sys.temperature(&mut v);
    let last = frames.last().unwrap()["step"].as_u64().unwrap() as usize;
    let mut next = 1;
    for istep in 0..last {
        sys.step(istep, &mut x, &mut v).unwrap();
        if next < frames.len() && istep + 1 == frames[next]["step"].as_u64().unwrap() as usize {
            let b = &c.all[next * per..(next + 1) * per];
            check(&format!("{case} step {} x", istep + 1), &x, &b[..n]);
            check(&format!("{case} step {} v", istep + 1), &v, &b[n..2 * n]);
            next += 1;
        }
    }
    assert_eq!(next, frames.len());
}

#[test]
fn c4_trajectories_match_q() {
    for case in CASES {
        trajectory(case);
    }
    println!("C4: {} trajectories bit-identical", CASES.len());
}

// ---------------------------------------------------------------- C6, C7, C11

fn run_driver(name: &str, tag: &str) -> (Vec<u8>, Vec<u8>, PathBuf) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("softcore_{name}_{tag}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let inp = std::fs::read_to_string(fixture(&format!("softcore/{name}.inp"))).unwrap();
    let rule = ["arithmetic", "geometric"]
        .into_iter()
        .find(|r| name.contains(r))
        .unwrap();
    std::fs::copy(
        fixture(&format!("softcore/na_benzene_water_{rule}.top")),
        dir.join("system.top"),
    )
    .unwrap();
    std::fs::copy(
        fixture(&format!("softcore/{name}.fep")),
        dir.join("system.fep"),
    )
    .unwrap();
    qdyn::run(&inp, &dir, &mut std::io::sink()).unwrap();
    (
        std::fs::read(dir.join("run.en")).unwrap(),
        std::fs::read(dir.join("run.en.fhe")).unwrap(),
        dir,
    )
}

#[test]
fn c6_c7_drivers_write_q_energy_and_fhe_files() {
    for name in DRIVERS {
        let (en, fhe, _) = run_driver(name, "exact");
        let want_en = std::fs::read(fixture(&format!("softcore/{name}.en"))).unwrap();
        let want_fhe = std::fs::read(fixture(&format!("softcore/{name}.en.fhe"))).unwrap();
        assert!(en == want_en, "{name}: energy file differs");
        if fhe != want_fhe {
            let (a, b) = (
                String::from_utf8_lossy(&fhe),
                String::from_utf8_lossy(&want_fhe),
            );
            for (la, lb) in a.lines().zip(b.lines()) {
                assert_eq!(la, lb, "{name}: .fhe differs");
            }
            panic!("{name}: .fhe differs in length");
        }
    }
    println!(
        "C6/C7: {} driver runs, run.en and run.en.fhe identical",
        DRIVERS.len()
    );
}

// ---------------------------------------------------------------- C8

#[test]
fn c8_standard_offset_indexing_matches_both_q_revisions() {
    let meta = json("softcore/standard_offset.json");
    let top = topology::read(&fixture(&format!(
        "softcore/{}",
        meta["topology"].as_str().unwrap()
    )))
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let base = meta["fep"].as_str().unwrap();
    // Frame 0 of the step-1 run: x and v from the Maxwell start.
    for (label, fep_text) in [
        ("main", base.to_string()),
        (
            "branch",
            base.replacen(
                "softcore_method STANDARD",
                "softcore_method STANDARD\nsoftcore_qsolute_offset atom_type",
                1,
            ),
        ),
    ] {
        let f = fep::load(&fep_text, &top).unwrap();
        let mut sys = System::try_new(&top, Some(&f), &inp).unwrap();
        let mut x = top.xtop.clone();
        let mut v = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap().0;
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        sys.make_pair_lists(&x);
        let (e, _) = sys.pot_energy(0, &x);
        let eq = rustfep::energy_file::q_state_energies(&e, &sys.lambdas);
        for (s, want) in meta[label]["eq"].as_array().unwrap().iter().enumerate() {
            for (key, val) in [
                ("total", eq[s].total),
                ("qq_el", eq[s].qq.0),
                ("qq_vdw", eq[s].qq.1),
                ("qp_el", eq[s].qp.0),
                ("qp_vdw", eq[s].qp.1),
            ] {
                check_value(&format!("{label} state {} {key}", s + 1), val, &want[key]);
            }
        }
        // The unit-weight Q energies of the dump (DQQ, DQP, DQW lines).
        let (qq, qpo, qw) = sys.q_unit_terms(&x);
        for (s, dq) in meta[label]["dq"].as_array().unwrap().iter().enumerate() {
            // (Q main's dump has no DQW line.)
            for (key, got) in [("dqq", qq[s].1), ("dqp", qpo[s].1), ("dqw", qw[s].1)] {
                let w = &dq[key];
                if w.is_null() {
                    continue;
                }
                check_value(&format!("{label} {key}{} el", s + 1), got.0, &w[0]);
                check_value(&format!("{label} {key}{} vdw", s + 1), got.1, &w[1]);
            }
        }
    }
    let (b, m) = (&meta["branch"]["eq"][0], &meta["main"]["eq"][0]);
    assert_ne!(b["qp_vdw"], m["qp_vdw"], "the case must discriminate");
}

// ---------------------------------------------------------------- C9

#[test]
fn c9_qfep_refuses_energy_files_with_foreign_work() {
    let input = "1\n2 0\n0.596 0 0\n30\n5\n2.5\n0\n1 -1\nrun.en\n";
    let en = std::fs::read(fixture("softcore/drv_gapsys_arithmetic_correction.en")).unwrap();
    let fhe = std::fs::read(fixture("softcore/drv_gapsys_arithmetic_correction.en.fhe")).unwrap();
    let serve = |with_fhe: bool| {
        let (en, fhe) = (en.clone(), fhe.clone());
        move |name: &str| match name {
            "run.en" => Ok(en.clone()),
            "run.en.fhe" if with_fhe => Ok(fhe.clone()),
            _ => Err(std::io::Error::from(std::io::ErrorKind::NotFound)),
        }
    };
    let e = rustfep::qfep::run(input, serve(true)).expect_err("qfep read the energy file");
    assert_eq!(
        e.message,
        "Nonlinear foreign work found: use qligfep_fhe_analyze."
    );
    assert!(
        e.output
            .trim_end()
            .ends_with("--> Name of file number   1:"),
        "{}",
        e.output
    );
    // Without the sidecar the same file is analysed.
    if let Err(e) = rustfep::qfep::run(input, serve(false)) {
        panic!("without the sidecar: {}\n{}", e.message, e.output);
    }
}

// ---------------------------------------------------------------- C11

/// Fast mode keeps the Q-solute entries of the Q-Q list in `EQ%qp` (they
/// were dropped before; a regression check) and agrees with the exact mode
/// to rounding.
#[test]
fn c11_fast_mode_keeps_q_solute_energies() {
    let c = load("gapsys_arithmetic_l050");
    let n = 3 * c.top.nat_pro;
    let x = &c.all[..n];
    let mut exact = System::try_new(&c.top, Some(&c.fep), &c.inp).unwrap();
    let mut fast = System::try_new(&c.top, Some(&c.fep), &c.inp).unwrap();
    exact.set_fast(false);
    fast.set_fast(true);
    exact.make_pair_lists(x);
    fast.make_pair_lists(x);
    let (ee, _) = exact.pot_energy(0, x);
    let (ef, _) = fast.pot_energy(0, x);
    for s in 0..2 {
        for (a, b) in [
            (ee.q[s].qp_el, ef.q[s].qp_el),
            (ee.q[s].qp_vdw, ef.q[s].qp_vdw),
            (ee.q[s].qq_el, ef.q[s].qq_el),
            (ee.qw[s].0, ef.qw[s].0),
        ] {
            assert!(
                (a - b).abs() <= 1e-12 * (1.0 + a.abs()),
                "state {s}: {a} vs {b}"
            );
        }
    }
}
