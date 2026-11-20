//! Criterion T3.1 (docs/overnight-plan.md): solute–solute pair lists equal
//! Q's (including LJ codes), and pair energies and gradients agree with Q.

use rustfep::nonbonded::SolutePairs;
use rustfep::reference::fixture;
use rustfep::{fep, topology};
use serde_json::Value;
use sha2::{Digest, Sha256};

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

#[test]
fn vacuum_pairs_match_q_bit_for_bit() {
    for case in [
        "benzene_geometric",
        "benzene_arithmetic_synthetic",
        "na_benzene_geometric",
        "na_benzene_arithmetic_synthetic",
        "dualtop_vacuum",
    ] {
        let top = topology::read(&fixture(&format!("{case}.top"))).unwrap();
        let sp = SolutePairs::new(&top, &[]);
        let data = load(&format!("{case}.json"));
        let rc = 99.0;
        for (k, frame) in data["frames"].as_array().unwrap().iter().enumerate() {
            let x = floats(&frame["x"]);
            let pairs = sp.list(&x, rc);
            if k == 0 {
                let q: Vec<(usize, usize, u8)> = data["pairs"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| {
                        (
                            p[0].as_u64().unwrap() as usize - 1,
                            p[1].as_u64().unwrap() as usize - 1,
                            p[2].as_u64().unwrap() as u8,
                        )
                    })
                    .collect();
                let ours: Vec<(usize, usize, u8)> =
                    pairs.iter().map(|p| (p.i(), p.j(), p.ljcod)).collect();
                assert_eq!(ours, q, "{case}: pair list");
            }
            let mut d = vec![0.0; x.len()];
            let (el, vdw) = sp.energy(&pairs, None, &x, &mut d);
            let e = &frame["energies"];
            assert!(
                same(el, floats(&e["pp_el"])[0]),
                "{case} frame {k} pp_el: {el:e} vs {:?}",
                e["pp_el"]
            );
            assert!(
                same(vdw, floats(&e["pp_vdw"])[0]),
                "{case} frame {k} pp_vdw: {vdw:e} vs {:?}",
                e["pp_vdw"]
            );
            let q = floats(&frame["dnb"]["gradient"]);
            for c in 0..q.len() {
                assert!(
                    same(d[c], q[c]),
                    "{case} frame {k} dnb[{c}]: {:e} vs {:e}",
                    d[c],
                    q[c]
                );
            }
        }
    }
}

#[test]
fn thrombin_pairs_match_q() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
    let sp = SolutePairs::new(&top, &q_atoms);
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
    let rc = 99.0;
    let pairs = sp.list(&all[..n], rc);
    assert_eq!(
        pairs.len() as u64,
        meta["nbpp"].as_u64().unwrap(),
        "pair count"
    );
    let mut canon: Vec<(usize, usize, u8)> = pairs
        .iter()
        .map(|p| (p.i().min(p.j()) + 1, p.i().max(p.j()) + 1, p.ljcod))
        .collect();
    canon.sort();
    let mut h = Sha256::new();
    for (i, j, c) in &canon {
        h.update(format!("{i} {j} {c}\n").as_bytes());
    }
    let digest: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(digest, meta["nbpp_sha256"].as_str().unwrap(), "pair digest");
    let inp = rustfep::input::parse(meta["input"].as_str().unwrap()).unwrap();
    let mut sys = rustfep::md::System::new(&top, Some(&f), &inp);
    for (k, frame) in meta["frames"].as_array().unwrap().iter().enumerate() {
        let b = &all[k * per..(k + 1) * per];
        let x = &b[..n];
        let mut d = vec![0.0; n];
        let (el, vdw) = sp.energy(&pairs, None, x, &mut d);
        let e = &frame["energies"];
        assert!(
            same(el, e["pp_el"].as_f64().unwrap()),
            "frame {k} pp_el {el:e} vs {}",
            e["pp_el"]
        );
        assert!(
            same(vdw, e["pp_vdw"].as_f64().unwrap()),
            "frame {k} pp_vdw {vdw:e} vs {}",
            e["pp_vdw"]
        );
        // Q's pp gradient here is derived: DNB - DPW - Σλ·DQP (Q sums pp, pw
        // and Q-ordinary terms into one array). Policy A over all those
        // contributions: (2n + 64)·ε·(Σ|pp terms| + |DPW| + |Q part|).
        let q = &b[n..n + ns];
        let pw = &b[n + 5 * ns..n + 5 * ns + n];
        let qpart = &b[n + 5 * ns + 3 * n..n + 5 * ns + 4 * n];
        let (sum, count) = sp.gradient_magnitudes(&pairs, x);
        let (mut exact, mut worst) = (0, 0.0f64);
        for c in 0..ns {
            if same(d[c], q[c]) {
                exact += 1;
            }
            if q[c].is_nan() {
                // Q atoms: pp is zero there, but the derivation subtracts Q's
                // non-finite Q-ordinary terms of coinciding dual-topology atoms.
                assert!(sp.is_q[c / 3] && d[c] == 0.0, "unexpected NaN at [{c}]");
                continue;
            }
            let bound =
                (2 * count[c] + 64) as f64 * f64::EPSILON * (sum[c] + pw[c].abs() + qpart[c].abs());
            assert!(
                (d[c] - q[c]).abs() <= bound,
                "frame {k} pp gradient [{c}]: {:e} vs {:e} (bound {bound:e})",
                d[c],
                q[c]
            );
            worst = worst.max((d[c] - q[c]).abs() / bound.max(f64::MIN_POSITIVE));
        }
        // The differences above come from the fixture's derivation, not from
        // rustFEP: forming the same `(DNB − DPW) − Σλ·DQP` from rustFEP's own
        // nonbonded gradient (Q's accumulation order) and Q's dumped DPW and
        // Q part reproduces Q's derived values bit for bit.
        sys.make_pair_lists(x);
        let dnb = sys.nonbonded_gradient(x);
        let derived = (0..ns)
            .filter(|&c| !q[c].is_nan())
            .filter(|&c| !same((dnb[c] - pw[c]) - qpart[c], q[c]))
            .count();
        assert_eq!(derived, 0, "frame {k}: derived pp gradient differs");
        println!(
            "thrombin frame {k}: {exact} of {ns} pp gradient components identical; worst error / policy-A bound {worst:.3e}; same derivation from rustFEP's nonbonded gradient: bit-identical"
        );
    }
}

/// Five-point FD (h = 1e-4 Å) of the pair energy over the pairs touching
/// each atom; |FD - g| <= 1e-6 + 1e-6·|g|.
fn finite_differences(
    sp: &SolutePairs,
    pairs: &[rustfep::nonbonded::Pair],
    x: &[f64],
    atoms: &[usize],
) -> f64 {
    let mut g = vec![0.0; x.len()];
    sp.energy(pairs, None, x, &mut g);
    let mut worst: f64 = 0.0;
    for &a in atoms {
        let local: Vec<_> = pairs
            .iter()
            .copied()
            .filter(|p| p.i() == a || p.j() == a)
            .collect();
        for c in 0..3 {
            let k = 3 * a + c;
            let at = |s: f64| {
                let mut y = x.to_vec();
                y[k] += s * 1e-4;
                let mut d = vec![0.0; y.len()];
                let (el, vdw) = sp.energy(&local, None, &y, &mut d);
                el + vdw
            };
            let fd = (at(-2.0) - 8.0 * at(-1.0) + 8.0 * at(1.0) - at(2.0)) / (12.0 * 1e-4);
            let tol = 1e-6 + 1e-6 * g[k].abs();
            assert!(
                (fd - g[k]).abs() <= tol,
                "atom {a} component {c}: FD {fd:e} analytic {:e}",
                g[k]
            );
            worst = worst.max((fd - g[k]).abs() / tol);
        }
    }
    worst
}

#[test]
fn pair_gradients_pass_finite_differences() {
    for case in [
        "benzene_geometric",
        "benzene_arithmetic_synthetic",
        "na_benzene_geometric",
    ] {
        let top = topology::read(&fixture(&format!("{case}.top"))).unwrap();
        let sp = SolutePairs::new(&top, &[]);
        let data = load(&format!("{case}.json"));
        for frame in [0, 20] {
            let x: Vec<f64> = floats(&data["frames"][frame]["x"])
                .iter()
                .enumerate()
                .map(|(i, v)| v + 0.05 * (((i * 7919) % 1000) as f64 / 500.0 - 1.0))
                .collect();
            let pairs = sp.list(&x, 99.0);
            let atoms: Vec<usize> = (0..top.nat_pro).collect();
            println!(
                "{case} frame {frame}: worst FD error / tolerance {:.3}",
                finite_differences(&sp, &pairs, &x, &atoms)
            );
        }
    }
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
    let sp = SolutePairs::new(&top, &q_atoms);
    let raw = std::fs::read(fixture("solvated/thrombin_mid.f64")).unwrap();
    let all: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let (n, ns) = (3 * top.nat_pro, 3 * top.nat_solute);
    let per = n + 5 * ns + 4 * n;
    let atoms: Vec<usize> = (0..30)
        .map(|k| (k * 7919) % top.nat_solute)
        .filter(|a| !sp.is_q[*a] && !sp.excl[*a])
        .collect();
    for frame in [0, 2] {
        let x = &all[frame * per..frame * per + n];
        let pairs = sp.list(x, 99.0);
        println!(
            "thrombin frame {frame}: worst FD error / tolerance {:.3}",
            finite_differences(&sp, &pairs, x, &atoms)
        );
    }
}
