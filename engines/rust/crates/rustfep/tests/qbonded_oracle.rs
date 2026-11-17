//! Criterion T2.2 (docs/overnight-plan.md): two-state Q bonded terms and the
//! ordinary bonded terms left after FEP removal agree with Q.

use rustfep::bonded::BondedTerms;
use rustfep::qbonded::{MorseState, QBonded};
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

/// One FEP fixture family at its three weight vectors.
fn check(dir: &str, base_top: &str, name: &str) -> usize {
    let top = topology::read(&fixture(base_top)).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture(&format!("{dir}/{name}.fep"))).unwrap(),
        &top,
    )
    .unwrap();
    let q = QBonded::new(&f, top.ff_type);
    let ordinary = BondedTerms::new(&top, Some(&f), false);
    let mut frames = 0;
    for label in ["a", "b", "mid"] {
        let data: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("{dir}/{name}_{label}.json"))).unwrap(),
        )
        .unwrap();
        let mut morse = MorseState::new(q.bonds.len());
        for (k, frame) in data["frames"].as_array().unwrap().iter().enumerate() {
            let x = floats(&frame["x"]);
            let n = x.len();
            let mut dq = vec![0.0; n];
            for (s, state) in frame["eq"].as_array().unwrap().iter().enumerate() {
                let lambda = state["lambda"].as_f64().unwrap();
                let e = q.state(s, lambda, &x, &mut dq, &mut morse);
                for (t, key) in ["q_bond", "q_angle", "q_torsion", "q_improper"]
                    .iter()
                    .enumerate()
                {
                    let qv = state[key].as_f64().unwrap();
                    assert!(
                        same(e[t], qv),
                        "{name}_{label} frame {k} state {s} {key}: rust {:e} q {qv:e}",
                        e[t]
                    );
                }
            }
            let mut d = vec![0.0; n];
            let e = ordinary.energies(false, &x, &mut d);
            for (t, key) in ["bond", "angle", "torsion", "improper"].iter().enumerate() {
                let qv = frame["energies"][key].as_f64().unwrap();
                assert!(
                    same(e[t], qv),
                    "{name}_{label} frame {k} ordinary {key}: rust {:e} q {qv:e}",
                    e[t]
                );
            }
            let has_q_bonded = !(q.bonds.is_empty()
                && q.angles.is_empty()
                && q.torsions.is_empty()
                && q.impropers.is_empty());
            // The residual check isolates the Q bonded gradient; it is only
            // meaningful where Q bonded terms exist (for na_fep_* Q's total and
            // dumped nonbonded parts disagree by O(1): examined in T3).
            if k == 0 && has_q_bonded {
                // Q's total gradient minus its other dumped parts is the
                // λ-weighted Q bonded gradient.
                let total = floats(&frame["d"]);
                let mut parts: Vec<Vec<f64>> = ["dnb", "dbond", "dangle", "dtorsion", "dimproper"]
                    .iter()
                    .map(|key| floats(&frame[*key]["gradient"]))
                    .collect();
                for (s, state) in frame["eq"].as_array().unwrap().iter().enumerate() {
                    let lambda = state["lambda"].as_f64().unwrap();
                    for key in ["dqq", "dqp"] {
                        parts.push(
                            floats(&frame[key][s]["gradient"])
                                .iter()
                                .map(|v| v * lambda)
                                .collect(),
                        );
                    }
                }
                for c in 0..n {
                    let residual = parts.iter().fold(total[c], |r, p| r - p[c]);
                    let scale: f64 = parts.iter().map(|p| p[c].abs()).sum::<f64>()
                        + total[c].abs()
                        + dq[c].abs();
                    assert!(
                        (residual - dq[c]).abs() <= 64.0 * f64::EPSILON * scale,
                        "{name}_{label} Q bonded gradient [{c}]: {residual:e} vs {:e}",
                        dq[c]
                    );
                }
            }
            frames += 1;
        }
    }
    frames
}

#[test]
fn q_bonded_terms_match_q() {
    let mut frames = 0;
    for (name, base) in [
        (
            "benzene_bonded_geometric_synthetic",
            "benzene_geometric.top",
        ),
        (
            "benzene_bonded_arithmetic_synthetic",
            "benzene_arithmetic_synthetic.top",
        ),
        ("benzene_fep_geometric_synthetic", "benzene_geometric.top"),
        ("na_fep_geometric_synthetic", "na_benzene_geometric.top"),
        ("dualtop_bundled", "dualtop_vacuum.top"),
    ] {
        frames += check("fep", base, name);
    }
    frames += check("bonded", "benzene_geometric.top", "benzene_morse");
    println!("{frames} frames");
    assert!(frames > 1000);
}

/// λ-weighted Q bonded energy and gradient (fresh Morse state: no couplings).
fn weighted(q: &QBonded, lambdas: &[f64], x: &[f64]) -> (f64, Vec<f64>) {
    let mut d = vec![0.0; x.len()];
    let mut morse = MorseState::new(q.bonds.len());
    let mut e = 0.0;
    for (s, &l) in lambdas.iter().enumerate() {
        e += l * q.state(s, l, x, &mut d, &mut morse).iter().sum::<f64>();
    }
    (e, d)
}

#[test]
fn q_bonded_gradients_pass_finite_differences() {
    for (dir, base, name) in [
        ("bonded", "benzene_geometric.top", "benzene_morse"),
        (
            "fep",
            "benzene_geometric.top",
            "benzene_bonded_geometric_synthetic",
        ),
    ] {
        let top = topology::read(&fixture(base)).unwrap();
        let f = fep::load(
            &std::fs::read_to_string(fixture(&format!("{dir}/{name}.fep"))).unwrap(),
            &top,
        )
        .unwrap();
        let q = QBonded::new(&f, top.ff_type);
        let data: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("{dir}/{name}_mid.json"))).unwrap(),
        )
        .unwrap();
        let lambdas = [0.5, 0.5];
        for frame in [0, 50] {
            let x: Vec<f64> = floats(&data["frames"][frame]["x"])
                .iter()
                .enumerate()
                .map(|(i, v)| v + 0.05 * (((i * 7919) % 1000) as f64 / 500.0 - 1.0))
                .collect();
            let (_, g) = weighted(&q, &lambdas, &x);
            let h = 1e-4;
            let mut worst: f64 = 0.0;
            for k in 0..x.len() {
                let at = |s: f64| {
                    let mut y = x.clone();
                    y[k] += s * h;
                    weighted(&q, &lambdas, &y).0
                };
                let fd = (at(-2.0) - 8.0 * at(-1.0) + 8.0 * at(1.0) - at(2.0)) / (12.0 * h);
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
