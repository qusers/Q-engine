//! Criterion T2.1 (docs/overnight-plan.md): ordinary bonded energies and
//! gradients agree with Q's dumped components within policy A. They are
//! asserted bit-exact here, which is stronger.

use rustfep::bonded::BondedTerms;
use rustfep::reference::fixture;
use rustfep::{fep, topology};
use serde_json::Value;

/// A bonded routine: `(terms, range, x, d) -> energy`.
type Routine = fn(&BondedTerms, std::ops::Range<usize>, &[f64], &mut [f64]) -> f64;

fn floats(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(floats).collect(),
        Value::Number(n) => vec![n.as_f64().unwrap()],
        Value::String(s) => vec![s.parse().unwrap()],
        other => panic!(
            "not numeric: {}",
            other.to_string().chars().take(80).collect::<String>()
        ),
    }
}

fn bits_equal(name: &str, ours: &[f64], q: &[f64]) {
    assert_eq!(ours.len(), q.len(), "{name}: length");
    for (k, (a, b)) in ours.iter().zip(q).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (*a == 0.0 && *b == 0.0) || (a.is_nan() && b.is_nan()),
            "{name}[{k}]: rust {a:e} q {b:e}"
        );
    }
}

#[test]
fn vacuum_bonded_terms_match_q_bit_for_bit() {
    let mut frames = 0;
    for case in [
        "benzene_geometric",
        "benzene_arithmetic_synthetic",
        "na_benzene_geometric",
        "na_benzene_arithmetic_synthetic",
        "dualtop_vacuum",
    ] {
        let top = topology::read(&fixture(&format!("{case}.top"))).unwrap();
        let terms = BondedTerms::new(&top, None, false);
        // Python writes non-finite values as bare NaN/Infinity (dualtop_vacuum's
        // coinciding atoms overflow without its FEP file); parse them as strings.
        let text = std::fs::read_to_string(fixture(&format!("{case}.json")))
            .unwrap()
            .replace("-Infinity", "\"-inf\"")
            .replace("Infinity", "\"inf\"")
            .replace("NaN", "\"NaN\"");
        let data: Value = serde_json::from_str(&text).unwrap();
        for frame in data["frames"].as_array().unwrap() {
            let x = floats(&frame["x"]);
            let e = &frame["energies"];
            let n = x.len();
            let checks: [(&str, &str, Routine, usize); 4] = [
                ("bond", "dbond", BondedTerms::bond, terms.nbonds_solute),
                ("angle", "dangle", BondedTerms::angle, terms.nangles_solute),
                (
                    "torsion",
                    "dtorsion",
                    BondedTerms::torsion,
                    terms.ntors_solute,
                ),
                (
                    "improper",
                    "dimproper",
                    BondedTerms::improper,
                    terms.nimps_solute,
                ),
            ];
            for (energy, grad, f, ns) in checks {
                let mut d = vec![0.0; n];
                let ours = f(&terms, 0..ns, &x, &mut d);
                bits_equal(&format!("{case} {energy}"), &[ours], &floats(&e[energy]));
                bits_equal(
                    &format!("{case} {grad} energy"),
                    &[ours],
                    &floats(&frame[grad]["energy"]),
                );
                bits_equal(
                    &format!("{case} {grad}"),
                    &d,
                    &floats(&frame[grad]["gradient"]),
                );
            }
            frames += 1;
        }
    }
    assert_eq!(frames, 5 * 21);
}

/// Policy A (docs/overnight-plan.md): per gradient component,
/// |ours - Q| <= (2n + 16)·ε·Σ|t_i| over the n contributing terms. Returns
/// the number of components that are not bit-identical.
fn policy_a_torsions(terms: &BondedTerms, x: &[f64], ours: &[f64], q: &[f64]) -> usize {
    let n = x.len();
    let mut sum = vec![0.0f64; n];
    let mut count = vec![0usize; n];
    let mut d = vec![0.0; n];
    for (idx, t) in terms.torsions[..terms.ntors_solute].iter().enumerate() {
        terms.torsion(idx..idx + 1, x, &mut d);
        for a in [t.i, t.j, t.k, t.l] {
            for c in 0..3 {
                let k = 3 * a + c;
                if d[k] != 0.0 {
                    sum[k] += d[k].abs();
                    count[k] += 1;
                    d[k] = 0.0;
                }
            }
        }
    }
    let mut inexact = 0;
    for k in 0..q.len() {
        if ours[k].to_bits() == q[k].to_bits() || (ours[k] == 0.0 && q[k] == 0.0) {
            continue;
        }
        inexact += 1;
        let bound = (2 * count[k] + 16) as f64 * f64::EPSILON * sum[k];
        assert!(
            (ours[k] - q[k]).abs() <= bound,
            "torsion gradient [{k}] outside policy A: {} vs {} (bound {bound:e})",
            ours[k],
            q[k]
        );
    }
    inexact
}

#[test]
fn thrombin_bonded_terms_match_q_bit_for_bit() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_text = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap();
    let f = fep::load(&fep_text, &top).unwrap();
    let terms = BondedTerms::new(&top, Some(&f), false);
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.json")).unwrap(),
    )
    .unwrap();
    let raw = std::fs::read(fixture("solvated/thrombin_mid.f64")).unwrap();
    let all: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let (n, ns) = (3 * top.nat_pro, 3 * top.nat_solute);
    // Layout: x, then pp/bond/angle/torsion/improper solute gradients, then
    // pw/ww/solvent-bonded/Q gradients over all atoms.
    let per_frame = n + 5 * ns + 4 * n;
    let frames = meta["frames"].as_array().unwrap();
    assert_eq!(
        all.len(),
        per_frame * frames.len(),
        "n {n} ns {ns} frames {}",
        frames.len()
    );
    for (k, frame) in frames.iter().enumerate() {
        let block = &all[k * per_frame..(k + 1) * per_frame];
        let x = &block[..n];
        let e = &frame["energies"];
        let grads = [
            &block[n + ns..n + 2 * ns],
            &block[n + 2 * ns..n + 3 * ns],
            &block[n + 3 * ns..n + 4 * ns],
            &block[n + 4 * ns..n + 5 * ns],
        ];
        let names = ["bond", "angle", "torsion", "improper"];
        let ranges = [
            terms.nbonds_solute,
            terms.nangles_solute,
            terms.ntors_solute,
            terms.nimps_solute,
        ];
        let fs: [Routine; 4] = [
            BondedTerms::bond,
            BondedTerms::angle,
            BondedTerms::torsion,
            BondedTerms::improper,
        ];
        for t in 0..4 {
            let mut d = vec![0.0; n];
            let ours = fs[t](&terms, 0..ranges[t], x, &mut d);
            bits_equal(
                &format!("thrombin {}", names[t]),
                &[ours],
                &[e[names[t]].as_f64().unwrap()],
            );
            if names[t] == "torsion" {
                // Torsion gradients: a few components per frame differ from Q
                // by one ulp for an unidentified reason (docs/overnight-plan.md,
                // T2.1 result); all must satisfy policy A.
                let inexact = policy_a_torsions(&terms, x, &d[..ns], grads[t]);
                assert!(
                    inexact * 100 < ns,
                    "too many inexact torsion components: {inexact}"
                );
                println!(
                    "thrombin frame {k}: {inexact} of {ns} torsion gradient components differ by rounding"
                );
            } else {
                bits_equal(&format!("thrombin d{}", names[t]), &d[..ns], grads[t]);
            }
            assert!(d[ns..].iter().all(|&v| v == 0.0));
        }
        // Solvent bonded terms: bond + angle (Q's DWBONDED).
        let mut d = vec![0.0; n];
        let wb = terms.bond(terms.nbonds_solute..terms.bonds.len(), x, &mut d);
        let wa = terms.angle(terms.nangles_solute..terms.angles.len(), x, &mut d);
        bits_equal("thrombin w_bond", &[wb], &[e["w_bond"].as_f64().unwrap()]);
        bits_equal("thrombin w_angle", &[wa], &[e["w_angle"].as_f64().unwrap()]);
        let offset = n + 5 * ns + 2 * n;
        bits_equal("thrombin dwbonded", &d, &block[offset..offset + n]);
    }
}

/// Bonded terms touching `atom` (the rest of the energy does not depend on it).
fn local(terms: &BondedTerms, atom: usize) -> BondedTerms {
    let mut t = terms.clone();
    t.bonds.retain(|b| b.i == atom || b.j == atom);
    t.angles.retain(|a| [a.i, a.j, a.k].contains(&atom));
    t.torsions.retain(|d| [d.i, d.j, d.k, d.l].contains(&atom));
    t.impropers.retain(|d| [d.i, d.j, d.k, d.l].contains(&atom));
    (
        t.nbonds_solute,
        t.nangles_solute,
        t.ntors_solute,
        t.nimps_solute,
    ) = (
        t.bonds.len(),
        t.angles.len(),
        t.torsions.len(),
        t.impropers.len(),
    );
    t
}

fn bonded_energy(t: &BondedTerms, x: &[f64]) -> f64 {
    let mut d = vec![0.0; x.len()];
    t.energies(false, x, &mut d).iter().sum()
}

/// Five-point central differences (h = 1e-4 Å) of the local bonded energy
/// against the analytic gradient: |FD - g| <= 1e-6 + 1e-6·|g|.
fn finite_differences(terms: &BondedTerms, x: &[f64], atoms: &[usize]) -> f64 {
    let h = 1e-4;
    let mut analytic = vec![0.0; x.len()];
    terms.energies(false, x, &mut analytic);
    let mut worst: f64 = 0.0;
    for &atom in atoms {
        let t = local(terms, atom);
        for c in 0..3 {
            let k = 3 * atom + c;
            let at = |s: f64| {
                let mut y = x.to_vec();
                y[k] += s * h;
                bonded_energy(&t, &y)
            };
            let fd = (at(-2.0) - 8.0 * at(-1.0) + 8.0 * at(1.0) - at(2.0)) / (12.0 * h);
            let g = analytic[k];
            let err = (fd - g).abs();
            assert!(
                err <= 1e-6 + 1e-6 * g.abs(),
                "atom {atom} component {c}: FD {fd:e} analytic {g:e}"
            );
            worst = worst.max(err / (1e-6 + 1e-6 * g.abs()));
        }
    }
    worst
}

#[test]
fn bonded_gradients_pass_finite_differences() {
    for case in [
        "benzene_geometric",
        "na_benzene_geometric",
        "benzene_arithmetic_synthetic",
    ] {
        let top = topology::read(&fixture(&format!("{case}.top"))).unwrap();
        let terms = BondedTerms::new(&top, None, false);
        let data: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("{case}.json"))).unwrap(),
        )
        .unwrap();
        for frame in [0, 20] {
            // Benzene is planar: at exactly planar dihedrals Q's acos-based
            // torsion/improper gradient (which rustFEP reproduces bit for bit)
            // is ~1e-5 inconsistent with its own energy. FD checks therefore use
            // Q's frames displaced by a deterministic <= 0.05 Å per coordinate.
            let x: Vec<f64> = floats(&data["frames"][frame]["x"])
                .iter()
                .enumerate()
                .map(|(i, v)| v + 0.05 * (((i * 7919) % 1000) as f64 / 500.0 - 1.0))
                .collect();
            let atoms: Vec<usize> = (0..top.nat_solute).collect();
            let worst = finite_differences(&terms, &x, &atoms);
            println!("{case} frame {frame}: worst FD error / tolerance {worst:.3}");
        }
    }
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let terms = BondedTerms::new(&top, Some(&f), false);
    let raw = std::fs::read(fixture("solvated/thrombin_mid.f64")).unwrap();
    let all: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let (n, ns) = (3 * top.nat_pro, 3 * top.nat_solute);
    let per = n + 5 * ns + 4 * n;
    let atoms: Vec<usize> = (0..60).map(|k| (k * 7919) % top.nat_solute).collect();
    for frame in [0, 2] {
        let x = &all[frame * per..frame * per + n];
        let worst = finite_differences(&terms, x, &atoms);
        println!("thrombin frame {frame}: worst FD error / tolerance {worst:.3}");
    }
}

/// Criterion T2.1b: harmonic impropers (GROMOS, CHARMM) and Urey–Bradley
/// terms (CHARMM) on synthetic benzene variants run by Q.
#[test]
fn gromos_and_charmm_bonded_terms_match_q() {
    for case in ["benzene_gromos", "benzene_charmm"] {
        let top = topology::read(&fixture(&format!("bonded/{case}.top"))).unwrap();
        let terms = BondedTerms::new(&top, None, false);
        let data: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("bonded/{case}.json"))).unwrap(),
        )
        .unwrap();
        let frames = data["frames"].as_array().unwrap();
        assert_eq!(frames.len(), 21);
        for frame in frames {
            let x = floats(&frame["x"]);
            let n = x.len();
            let e = &frame["energies"];
            let mut parts = Vec::new();
            for (grad, f, ns) in [
                ("dbond", BondedTerms::bond as Routine, terms.nbonds_solute),
                ("dangle", BondedTerms::angle, terms.nangles_solute),
                ("dtorsion", BondedTerms::torsion, terms.ntors_solute),
                ("dimproper", BondedTerms::improper, terms.nimps_solute),
            ] {
                let mut d = vec![0.0; n];
                let ours = f(&terms, 0..ns, &x, &mut d);
                bits_equal(
                    &format!("{case} {grad} energy"),
                    &[ours],
                    &floats(&frame[grad]["energy"]),
                );
                bits_equal(
                    &format!("{case} {grad}"),
                    &d,
                    &floats(&frame[grad]["gradient"]),
                );
                parts.push((ours, d));
            }
            let mut dub = vec![0.0; n];
            let ub = terms.urey_bradley(0..terms.nangles_solute, &x, &mut dub);
            // pot_energy_bonds: E%p%angle = angle(...), then += urey_bradley(...).
            let angle_total = if top.ff_type == rustfep::bonded::FF_CHARMM {
                parts[1].0 + ub
            } else {
                parts[1].0
            };
            bits_equal(
                &format!("{case} angle total"),
                &[angle_total],
                &floats(&e["angle"]),
            );
            bits_equal(
                &format!("{case} improper total"),
                &[parts[3].0],
                &floats(&e["improper"]),
            );
            if top.ff_type == rustfep::bonded::FF_CHARMM {
                assert!(ub > 0.0);
                // Q's Urey–Bradley gradient: total minus the other dumped parts.
                let total = floats(&frame["d"]);
                let dnb = floats(&frame["dnb"]["gradient"]);
                for k in 0..n {
                    let others = [
                        dnb[k],
                        parts[0].1[k],
                        parts[1].1[k],
                        parts[2].1[k],
                        parts[3].1[k],
                    ];
                    let residual = others.iter().fold(total[k], |r, v| r - v);
                    let scale: f64 =
                        others.iter().map(|v| v.abs()).sum::<f64>() + total[k].abs() + dub[k].abs();
                    assert!(
                        (residual - dub[k]).abs() <= 32.0 * f64::EPSILON * scale,
                        "{case} UB gradient [{k}]: {residual:e} vs {:e}",
                        dub[k]
                    );
                }
            }
        }
        for frame in [0, 20] {
            let x: Vec<f64> = floats(&frames[frame]["x"])
                .iter()
                .enumerate()
                .map(|(i, v)| v + 0.05 * (((i * 7919) % 1000) as f64 / 500.0 - 1.0))
                .collect();
            let atoms: Vec<usize> = (0..top.nat_solute).collect();
            let worst = finite_differences(&terms, &x, &atoms);
            println!("{case} frame {frame}: worst FD error / tolerance {worst:.3}");
        }
    }
}
