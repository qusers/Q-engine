//! Criterion T4.1 (docs/overnight-plan.md): charge-group cut-offs and the
//! solvent kernels (arithmetic rule, thrombin) agree with Q.

use rustfep::nonbonded::SolutePairs;
use rustfep::qnonbonded::QPairs;
use rustfep::reference::fixture;
use rustfep::solvent::Solvent;
use rustfep::topology::Boundary;
use rustfep::{fep, topology};
use serde_json::Value;

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0) || (a.is_nan() && b.is_nan())
}

fn load(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(path)).unwrap()).unwrap()
}

fn binary(path: &str) -> Vec<f64> {
    let raw = std::fs::read(fixture(path)).unwrap();
    raw.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

fn check_all(name: &str, ours: &[f64], q: &[f64]) {
    for k in 0..q.len() {
        assert!(
            same(ours[k], q[k]),
            "{name}[{k}]: rust {:e} q {:e}",
            ours[k],
            q[k]
        );
    }
}

#[test]
fn thrombin_cutoff_lists_and_solvent_terms_match_q() {
    for (case, top_file) in [
        ("thrombin_cut", "thrombin.top"),
        ("thrombin_cut_switch", "thrombin_cut_switch.top"),
    ] {
        let top = topology::read(&fixture(&format!("solvated/{top_file}"))).unwrap();
        let f = fep::load(
            &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
            &top,
        )
        .unwrap();
        let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
        let mut sp = SolutePairs::new(&top, &q_atoms);
        sp.apply_special_exclusions(&f).unwrap();
        let qp = QPairs::new(&top, &f, &sp);
        let sv = Solvent::new(&top);
        let xpcent = match &top.boundary {
            Boundary::Sphere { xpcent, .. } => *xpcent,
            Boundary::Periodic { .. } => unreachable!(),
        };
        let meta = load(&format!("solvated/{case}.json"));
        let all = binary(&format!("solvated/{case}.f64"));
        let n = 3 * top.nat_pro;
        let per = 4 * n;
        let frames = meta["frames"].as_array().unwrap();
        assert_eq!(all.len(), per * frames.len());
        let x0 = &all[..n];
        let qp_list = qp.qp_list(&sp, x0, 99.0);
        let qw_list = sv.qw_list(&sp, x0, xpcent, 99.0, q_atoms.len());
        for (k, frame) in frames.iter().enumerate() {
            let b = &all[k * per..(k + 1) * per];
            let x = &b[..n];
            let pp = sp.list(x, 10.0);
            let pw = sv.pw_list(&sp, x, 10.0);
            let ww = sv.ww_list(&sp, x, 10.0);
            let counts = &frame["pair_counts"];
            let ww_pairs = ww.iter().filter(|e| e.is_some()).count();
            for (key, ours) in [
                ("nbpp", pp.len()),
                ("nbpw", pw.len()),
                ("nbww", ww.len()),
                ("nbww_true", 9 * ww_pairs),
                ("nbqp", qp_list.len()),
                ("nbqw", qw_list.len()),
            ] {
                assert_eq!(
                    ours as u64,
                    counts[key].as_u64().unwrap(),
                    "{case} frame {k} {key}"
                );
            }
            let e = &frame["energies"];
            let mut d = vec![0.0; n];
            let (el, vdw) = sp.energy(&pp, None, x, &mut d);
            assert!(
                same(el, e["pp_el"].as_f64().unwrap()) && same(vdw, e["pp_vdw"].as_f64().unwrap()),
                "{case} frame {k} pp"
            );
            let mut dpw = vec![0.0; n];
            let (el, vdw) = sv.pw_energy(&sp, &pw, None, x, &mut dpw);
            assert!(
                same(el, e["pw_el"].as_f64().unwrap()),
                "{case} frame {k} pw_el {el:e} vs {}",
                e["pw_el"]
            );
            assert!(
                same(vdw, e["pw_vdw"].as_f64().unwrap()),
                "{case} frame {k} pw_vdw {vdw:e} vs {}",
                e["pw_vdw"]
            );
            check_all(&format!("{case} frame {k} DPW"), &dpw, &b[2 * n..3 * n]);
            let mut dww = vec![0.0; n];
            let (el, vdw) = sv.ww_energy(&sp, &ww, None, x, &mut dww);
            assert!(
                same(el, e["ww_el"].as_f64().unwrap()),
                "{case} frame {k} ww_el {el:e} vs {}",
                e["ww_el"]
            );
            assert!(
                same(vdw, e["ww_vdw"].as_f64().unwrap()),
                "{case} frame {k} ww_vdw {vdw:e} vs {}",
                e["ww_vdw"]
            );
            check_all(&format!("{case} frame {k} DWW"), &dww, &b[3 * n..4 * n]);
        }
    }
}

#[test]
fn thrombin_q_water_terms_match_q() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
    let sp = SolutePairs::new(&top, &q_atoms);
    let qp = QPairs::new(&top, &f, &sp);
    let sv = Solvent::new(&top);
    let xpcent = match &top.boundary {
        Boundary::Sphere { xpcent, .. } => *xpcent,
        Boundary::Periodic { .. } => unreachable!(),
    };
    let meta = load("solvated/thrombin_mid.json");
    let all = binary("solvated/thrombin_mid.f64");
    let (n, ns) = (3 * top.nat_pro, 3 * top.nat_solute);
    let per = n + 5 * ns + 4 * n;
    let qw = sv.qw_list(&sp, &all[..n], xpcent, 99.0, q_atoms.len());
    for (k, frame) in meta["frames"].as_array().unwrap().iter().enumerate() {
        let x = &all[k * per..k * per + n];
        let states = frame["eq"].as_array().unwrap();
        let lambdas: Vec<f64> = states
            .iter()
            .map(|s| s["lambda"].as_f64().unwrap())
            .collect();
        let mut d = vec![0.0; n];
        let eq = sv.qw_energy(&sp, &qp, &qw, None, &lambdas, x, &mut d);
        for (s, st) in states.iter().enumerate() {
            let (el, vdw) = (
                st["qw_el"].as_f64().unwrap(),
                st["qw_vdw"].as_f64().unwrap(),
            );
            assert!(
                same(eq[s].0, el),
                "frame {k} state {s} qw_el {:e} vs {el:e}",
                eq[s].0
            );
            assert!(
                same(eq[s].1, vdw),
                "frame {k} state {s} qw_vdw {:e} vs {vdw:e}",
                eq[s].1
            );
        }
    }
}
