//! Criterion T3.2 (docs/overnight-plan.md): Q–Q and Q–ordinary pairs with
//! λ weighting and soft-core agree with Q.

use rustfep::nonbonded::SolutePairs;
use rustfep::qnonbonded::{QEnergies, QPairs};
use rustfep::reference::fixture;
use rustfep::{fep, topology};
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(floats).collect(),
        Value::Number(n) => vec![n.as_f64().unwrap()],
        Value::String(s) => vec![s.parse().unwrap()],
        other => panic!("not numeric: {other}"),
    }
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0) || (a.is_nan() && b.is_nan())
}

fn load(path: &str) -> Value {
    let text = std::fs::read_to_string(fixture(path))
        .unwrap()
        .replace("-Infinity", "\"-inf\"")
        .replace("Infinity", "\"inf\"")
        .replace("NaN", "\"NaN\"");
    serde_json::from_str(&text).unwrap()
}

fn check_all(name: &str, ours: &[f64], q: &[f64]) {
    assert_eq!(ours.len(), q.len(), "{name} length");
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
fn q_pairs_match_q_bit_for_bit() {
    let frames = check_families(
        "fep",
        &[
            ("benzene_qq_identical", "benzene_geometric"),
            ("benzene_fep_geometric_synthetic", "benzene_geometric"),
            (
                "benzene_fep_arithmetic_synthetic",
                "benzene_arithmetic_synthetic",
            ),
            ("benzene_softcore_geometric_synthetic", "benzene_geometric"),
            ("benzene_bonded_geometric_synthetic", "benzene_geometric"),
            (
                "benzene_bonded_arithmetic_synthetic",
                "benzene_arithmetic_synthetic",
            ),
            ("na_qp_identical", "na_benzene_geometric"),
            ("na_fep_geometric_synthetic", "na_benzene_geometric"),
            (
                "na_fep_arithmetic_synthetic",
                "na_benzene_arithmetic_synthetic",
            ),
            (
                "na_softcore_arithmetic_synthetic",
                "na_benzene_arithmetic_synthetic",
            ),
            (
                "na_maxpot_arithmetic_synthetic",
                "na_benzene_arithmetic_synthetic",
            ),
            ("dualtop_bundled", "dualtop_vacuum"),
        ],
    );
    println!("{frames} frames");
}

/// Criterion T3.3: per-state exclusions, soft pairs, el_scale, library
/// charges (fixtures from scripts/reference/qpair_cases.py).
#[test]
fn q_pair_extras_match_q_bit_for_bit() {
    let frames = check_families(
        "qpairs",
        &[
            ("benzene_extras_geometric", "benzene_geometric"),
            ("benzene_extras_arithmetic", "benzene_arithmetic_synthetic"),
            ("benzene_libcharges_geometric", "benzene_geometric"),
            (
                "benzene_libcharges_arithmetic",
                "benzene_arithmetic_synthetic",
            ),
            ("na_exclusions_geometric", "na_benzene_geometric"),
        ],
    );
    assert_eq!(frames, 5 * 3 * 101);
}

fn check_families(dir: &str, families: &[(&str, &str)]) -> usize {
    let mut frames = 0;
    for &(name, base) in families {
        let top = topology::read(&fixture(&format!("{base}.top"))).unwrap();
        let f = fep::load(
            &std::fs::read_to_string(fixture(&format!("{dir}/{name}.fep"))).unwrap(),
            &top,
        )
        .unwrap();
        let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
        let mut sp = SolutePairs::new(&top, &q_atoms);
        sp.apply_special_exclusions(&f).unwrap();
        let qp = QPairs::new(&top, &f, &sp);
        for label in ["a", "b", "mid"] {
            let data = load(&format!("{dir}/{name}_{label}.json"));
            let all = data["frames"].as_array().unwrap();
            let x0 = floats(&all[0]["x"]);
            // rcq (99 Å) exceeds the exclusion radius: Q builds this list once.
            let qp_list = qp.qp_list(&sp, &x0, 99.0);
            for (k, frame) in all.iter().enumerate() {
                let x = floats(&frame["x"]);
                let n = x.len();
                let states = frame["eq"].as_array().unwrap();
                let lambdas: Vec<f64> = states
                    .iter()
                    .map(|s| s["lambda"].as_f64().unwrap())
                    .collect();
                let mut eq = vec![QEnergies::default(); lambdas.len()];
                let mut d = vec![0.0; n];
                let pairs = sp.list(&x, 99.0);
                sp.energy(&pairs, None, &x, &mut d);
                qp.qp_energy(&sp, &qp_list, None, &lambdas, &x, &mut d, &mut eq);
                if k == 0 {
                    check_all(
                        &format!("{name}_{label} dnb"),
                        &d,
                        &floats(&frame["dnb"]["gradient"]),
                    );
                }
                qp.qq_energy(&sp, &lambdas, &x, &mut d, &mut eq);
                for (s, st) in states.iter().enumerate() {
                    for (key, v) in [
                        ("qq_el", eq[s].qq_el),
                        ("qq_vdw", eq[s].qq_vdw),
                        ("qp_el", eq[s].qp_el),
                        ("qp_vdw", eq[s].qp_vdw),
                    ] {
                        let want = floats(&st[key])[0];
                        assert!(
                            same(v, want),
                            "{name}_{label} frame {k} state {s} {key}: rust {v:e} q {want:e}"
                        );
                    }
                }
                if k == 0 {
                    // Q's per-state unweighted gradients (unit weight vectors).
                    for s in 0..lambdas.len() {
                        let mut unit = vec![0.0; lambdas.len()];
                        unit[s] = 1.0;
                        let mut e1 = vec![QEnergies::default(); lambdas.len()];
                        let mut g = vec![0.0; n];
                        qp.qq_energy(&sp, &unit, &x, &mut g, &mut e1);
                        check_all(
                            &format!("{name}_{label} dqq state {s}"),
                            &g,
                            &floats(&frame["dqq"][s]["gradient"]),
                        );
                        check_all(
                            &format!("{name}_{label} dqq energy {s}"),
                            &[e1[s].qq_el, e1[s].qq_vdw],
                            &floats(&frame["dqq"][s]["energy"]),
                        );
                        let mut e2 = vec![QEnergies::default(); lambdas.len()];
                        let mut g = vec![0.0; n];
                        qp.qp_energy(&sp, &qp_list, None, &unit, &x, &mut g, &mut e2);
                        check_all(
                            &format!("{name}_{label} dqp state {s}"),
                            &g,
                            &floats(&frame["dqp"][s]["gradient"]),
                        );
                        check_all(
                            &format!("{name}_{label} dqp energy {s}"),
                            &[e2[s].qp_el, e2[s].qp_vdw],
                            &floats(&frame["dqp"][s]["energy"]),
                        );
                    }
                }
                frames += 1;
            }
        }
    }
    frames
}

#[test]
fn thrombin_q_pairs_match_q() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
    let sp = SolutePairs::new(&top, &q_atoms);
    let qp = QPairs::new(&top, &f, &sp);
    let meta = load("solvated/thrombin_mid.json");
    let raw = std::fs::read(fixture("solvated/thrombin_mid.f64")).unwrap();
    let all: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let (n, ns) = (3 * top.nat_pro, 3 * top.nat_solute);
    let per = n + 5 * ns + 4 * n;
    // rcq (99 Å) exceeds the exclusion radius: the list is built once.
    let list = qp.qp_list(&sp, &all[..n], 99.0);
    assert_eq!(
        list.len() as u64,
        meta["nbqp"].as_u64().unwrap(),
        "Q-ordinary pair count"
    );
    for (k, frame) in meta["frames"].as_array().unwrap().iter().enumerate() {
        let x = &all[k * per..k * per + n];
        let states = frame["eq"].as_array().unwrap();
        let lambdas: Vec<f64> = states
            .iter()
            .map(|s| s["lambda"].as_f64().unwrap())
            .collect();
        let mut eq = vec![QEnergies::default(); lambdas.len()];
        let mut d = vec![0.0; n];
        qp.qp_energy(&sp, &list, None, &lambdas, x, &mut d, &mut eq);
        qp.qq_energy(&sp, &lambdas, x, &mut d, &mut eq);
        for (s, st) in states.iter().enumerate() {
            for (key, v) in [
                ("qq_el", eq[s].qq_el),
                ("qq_vdw", eq[s].qq_vdw),
                ("qp_el", eq[s].qp_el),
                ("qp_vdw", eq[s].qp_vdw),
            ] {
                let want = st[key].as_f64().unwrap();
                assert!(
                    same(v, want),
                    "thrombin frame {k} state {s} {key}: rust {v:e} q {want:e}"
                );
            }
        }
    }
}

fn weighted(
    qp: &QPairs,
    sp: &SolutePairs,
    list: &[rustfep::qnonbonded::QPPair],
    l: &[f64],
    x: &[f64],
) -> (f64, Vec<f64>) {
    let mut eq = vec![QEnergies::default(); l.len()];
    let mut d = vec![0.0; x.len()];
    qp.qp_energy(sp, list, None, l, x, &mut d, &mut eq);
    qp.qq_energy(sp, l, x, &mut d, &mut eq);
    let e = eq
        .iter()
        .zip(l)
        .map(|(e, w)| w * (e.qq_el + e.qq_vdw + e.qp_el + e.qp_vdw))
        .sum();
    (e, d)
}

#[test]
fn q_pair_gradients_pass_finite_differences() {
    for (name, base) in [
        ("benzene_softcore_geometric_synthetic", "benzene_geometric"),
        (
            "na_maxpot_arithmetic_synthetic",
            "na_benzene_arithmetic_synthetic",
        ),
        ("na_fep_geometric_synthetic", "na_benzene_geometric"),
    ] {
        let top = topology::read(&fixture(&format!("{base}.top"))).unwrap();
        let f = fep::load(
            &std::fs::read_to_string(fixture(&format!("fep/{name}.fep"))).unwrap(),
            &top,
        )
        .unwrap();
        let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
        let sp = SolutePairs::new(&top, &q_atoms);
        let qp = QPairs::new(&top, &f, &sp);
        let data = load(&format!("fep/{name}_mid.json"));
        for frame in [0, 50] {
            let x: Vec<f64> = floats(&data["frames"][frame]["x"])
                .iter()
                .enumerate()
                .map(|(i, v)| v + 0.05 * (((i * 7919) % 1000) as f64 / 500.0 - 1.0))
                .collect();
            let list = qp.qp_list(&sp, &x, 99.0);
            let l = [0.5, 0.5];
            let (_, g) = weighted(&qp, &sp, &list, &l, &x);
            let mut worst: f64 = 0.0;
            for k in 0..x.len() {
                let at = |s: f64| {
                    let mut y = x.clone();
                    y[k] += s * 1e-4;
                    weighted(&qp, &sp, &list, &l, &y).0
                };
                let fd = (at(-2.0) - 8.0 * at(-1.0) + 8.0 * at(1.0) - at(2.0)) / (12.0 * 1e-4);
                let tol = 1e-6 + 1e-6 * g[k].abs();
                assert!(
                    (fd - g[k]).abs() <= tol,
                    "{name} frame {frame} [{k}]: FD {fd:e} analytic {:e}",
                    g[k]
                );
                worst = worst.max((fd - g[k]).abs() / tol);
            }
            println!("{name} frame {frame}: worst FD error / tolerance {worst:.3}");
        }
    }
}
