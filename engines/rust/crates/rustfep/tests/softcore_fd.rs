//! Criterion C5 (specifications/softcore-nonlinear.md): finite-difference checks of
//! the nonlinear soft-core Q-atom forces (Gapsys and Beutler, both
//! combination rules, state-2 weight 0, 0.25, 0.5, 0.75, 1), on a fixture
//! frame and on the same frame with pairs pushed into the soft region.

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, topology};
use serde_json::Value;

const H: f64 = 1.0e-5;

fn json(path: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(path)).unwrap()).unwrap()
}

fn frame0(case: &str, n: usize) -> Vec<f64> {
    let raw = std::fs::read(fixture(&format!("softcore/{case}.f64"))).unwrap();
    raw.as_chunks::<8>().0[..n]
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

fn dist(x: &[f64], a: usize, b: usize) -> f64 {
    let d: Vec<f64> = (0..3).map(|c| x[3 * b + c] - x[3 * a + c]).collect();
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// The frame with soft-region contacts, along the benzene ring normal `n`:
/// for each Q atom an oxygen of the nearest unused water at +2.0 Å, and a
/// water hydrogen at −1.6 Å (Na+ at −2.4 Å instead for the second Q atom).
/// Single atoms move (the water geometry does not enter the Q terms), so
/// no contact is shorter than about 1.6 Å.
fn soft_frame(x0: &[f64], q: &[usize], nat_solute: usize, natom: usize) -> (Vec<f64>, Vec<usize>) {
    let mut x = x0.to_vec();
    let p = |x: &[f64], a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
    let (a, b, c) = (p(&x, q[0]), p(&x, 1), p(&x, q[1]));
    let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let mut n = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    n = n.map(|t| t / len);
    let mut used = Vec::new();
    let mut moved = Vec::new();
    let mut put = |x: &mut Vec<f64>, atom: usize, at: [f64; 3]| {
        x[3 * atom..3 * atom + 3].copy_from_slice(&at);
        moved.push(atom);
    };
    let waters: Vec<usize> = (nat_solute..natom).step_by(3).collect();
    for (k, &i) in q.iter().enumerate() {
        let xi = p(&x, i);
        let mut ws: Vec<usize> = waters
            .iter()
            .copied()
            .filter(|w| !used.contains(w))
            .collect();
        ws.sort_by(|&a, &b| dist(&x, i, a).total_cmp(&dist(&x, i, b)));
        let (wo, wh) = (ws[0], ws[1]);
        used.extend([wo, wh]);
        put(&mut x, wo, std::array::from_fn(|c| xi[c] + 2.0 * n[c]));
        if k == 1 {
            // Na+ is the last solute atom of Na-benzene-water.top.
            put(
                &mut x,
                nat_solute - 1,
                std::array::from_fn(|c| xi[c] - 2.4 * n[c]),
            );
        } else {
            put(&mut x, wh + 1, std::array::from_fn(|c| xi[c] - 1.6 * n[c]));
        }
    }
    (x, moved)
}

fn check(
    tag: &str,
    sys: &System,
    x: &[f64],
    lambdas: &[f64],
    weights: &[f64],
    atoms: &[usize],
) -> usize {
    let energy = |x: &[f64]| -> f64 {
        let (_, e) = sys.q_nonbonded(x, lambdas);
        weights.iter().zip(&e).map(|(w, e)| w * e).sum()
    };
    let (g, _) = sys.q_nonbonded(x, lambdas);
    let mut xp = x.to_vec();
    let mut n = 0;
    for &a in atoms {
        for c in 0..3 {
            let k = 3 * a + c;
            xp[k] = x[k] + H;
            let ep = energy(&xp);
            xp[k] = x[k] - H;
            let em = energy(&xp);
            xp[k] = x[k];
            let fd = (ep - em) / (2.0 * H);
            let tol = 1.0e-6 * g[k].abs().max(1.0);
            assert!(
                (fd - g[k]).abs() <= tol,
                "{tag}: atom {a} component {c}: analytic {:e} finite difference {fd:e}",
                g[k]
            );
            n += 1;
        }
    }
    n
}

#[test]
fn c5_nonlinear_forces_match_finite_differences() {
    let mut total = 0;
    for method in ["gapsys", "beutler"] {
        for rule in ["arithmetic", "geometric"] {
            let case = format!("{method}_{rule}_l050");
            let meta = json(&format!("softcore/{case}.json"));
            let top = topology::read(&fixture(&format!(
                "softcore/{}",
                meta["topology"].as_str().unwrap()
            )))
            .unwrap();
            let f = fep::load(meta["fep"].as_str().unwrap(), &top).unwrap();
            let q: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
            let n = 3 * top.nat_pro;
            let x0 = frame0(&case, n);
            let (xs, moved) = soft_frame(&x0, &q, top.nat_solute, top.nat_pro);
            let text = meta["input"].as_str().unwrap();
            for l2 in [0.0, 0.25, 0.5, 0.75, 1.0] {
                let inp_text = text.replace(
                    "[lambdas]\n0.500000000000 0.500000000000",
                    &format!("[lambdas]\n{:.12} {:.12}", 1.0 - l2, l2),
                );
                assert!(inp_text != text || l2 == 0.5, "lambdas line not replaced");
                let inp = input::parse(&inp_text).unwrap();
                let lambdas = inp.lambdas.clone();
                let mut sys = System::try_new(&top, Some(&f), &inp).unwrap();
                for (label, x, extra) in [("frame", &x0, Vec::new()), ("soft", &xs, moved.clone())]
                {
                    sys.make_pair_lists(x);
                    // Q atoms, the moved partners and every atom within 4 Å of a Q atom.
                    let mut atoms = q.clone();
                    atoms.extend(&extra);
                    for a in 0..top.nat_pro {
                        if q.iter().any(|&i| dist(x, i, a) < 4.0) && !atoms.contains(&a) {
                            atoms.push(a);
                        }
                    }
                    let tag = format!("{case} lambda2 {l2} {label}");
                    // The λ-weighted energy the dynamics uses.
                    total += check(&tag, &sys, x, &lambdas, &lambdas, &atoms);
                    // Each state alone (unit weights), so the decoupled
                    // state's soft core is checked at the endpoints too.
                    for s in 0..2 {
                        let mut unit = vec![0.0; 2];
                        unit[s] = 1.0;
                        let tag = format!("{tag} state {} alone", s + 1);
                        total += check(&tag, &sys, x, &unit, &unit, &atoms);
                    }
                }
            }
        }
    }
    println!("C5: {total} gradient components match central differences");
}
