//! Criterion T6.2 (docs/overnight-plan.md): every input restraint section
//! and the Born-corrected water polarisation against Q main
//! (scripts/reference/restraint_cases.py).

use rustfep::md::System;
use rustfep::prestrain::InputRestraints;
use rustfep::reference::fixture;
use rustfep::{fep, input, qdyn, topology};
use serde_json::Value;
use std::path::Path;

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
        &std::fs::read_to_string(fixture(&format!("restraints/{case}.json"))).unwrap(),
    )
    .unwrap();
    let raw = std::fs::read(fixture(&format!("restraints/{case}.f64"))).unwrap();
    let all = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let top = topology::read(&fixture(&format!("restraints/{case}.top"))).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("restraints/na_water.fep")).unwrap(),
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

fn frame(c: &Case, k: usize) -> (&[f64], &[f64], &[f64]) {
    let b = &c.all[k * 3 * c.n..(k + 1) * 3 * c.n];
    (&b[..c.n], &b[c.n..2 * c.n], &b[2 * c.n..])
}

/// Q's `E%restraint%protein` (with the λ-weighted states) and `EQ%restraint`.
fn restraint_energies(sys: &System, e: &rustfep::md::Energies) -> (f64, Vec<f64>) {
    (e.totals(&sys.lambdas).protein, e.restraints.states.clone())
}

#[test]
fn restraint_terms_match_q() {
    let c = load("na_water_restraints");
    let frames = c.meta["frames"].as_array().unwrap();
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    for (k, f) in frames.iter().enumerate() {
        let (x, v, dq) = frame(&c, k);
        let step = f["step"].as_u64().unwrap() as usize;
        let mut vv = v.to_vec();
        sys.temperature(&mut vv);
        sys.make_pair_lists(x);
        let (e, d) = sys.pot_energy(step, x);
        let (protein, states) = restraint_energies(&sys, &e);
        let qp = f["energies"]["r_protein"].as_f64().unwrap();
        assert!(
            same(protein, qp),
            "step {step}: r_protein {protein:e} vs {qp:e}"
        );
        for (s, eq) in f["eq"].as_array().unwrap().iter().enumerate() {
            let want = eq["restraint"].as_f64().unwrap();
            assert!(
                same(states[s], want),
                "step {step} state {s}: {:e} vs {want:e}",
                states[s]
            );
        }
        let bad: Vec<usize> = (0..c.n).filter(|&i| !same(d[i], dq[i])).collect();
        for &i in &bad {
            println!(
                "step {step}: d[{i}] (atom {}) ours {:e} Q {:e}",
                i / 3 + 1,
                d[i],
                dq[i]
            );
        }
        assert!(
            bad.is_empty(),
            "step {step}: {} gradient components differ",
            bad.len()
        );
    }
    println!(
        "restraints: energies and gradient bit-identical on {} frames",
        frames.len()
    );
}

/// Five-point FD of the restraint energy (protein + Σλ·EQ%restraint) on
/// two displaced frames, without the centre modes of sequence restraints
/// (Q's geometric-centre gradient is scaled by mass/12.010 and its
/// mass-centre gradient applies fk·dr to every atom: neither is the
/// derivative; both are checked against Q above).
#[test]
fn restraint_gradient_matches_finite_differences() {
    let c = load("na_water_restraints");
    let text = c.meta["input"]
        .as_str()
        .unwrap()
        .replace("1 6 5.0 0 1\n", "")
        .replace("1 12 2.0 1 2\n", "");
    let inp = input::parse(&text).unwrap();
    let r = InputRestraints::new(&c.top, &inp).unwrap();
    let lambdas = inp.lambdas.clone();
    let energy = |x: &[f64]| {
        let mut d = vec![0.0; x.len()];
        let e = r.energy(&lambdas, x, &mut d);
        let total = e.protein
            + e.states
                .iter()
                .zip(&lambdas)
                .map(|(a, l)| a * l)
                .sum::<f64>();
        (total, d)
    };
    let h = 1e-4;
    let mut worst: f64 = 0.0;
    for (k, shift) in [(1usize, 0.013), (3, -0.021)] {
        let (x0, _, _) = frame(&c, k);
        let x: Vec<f64> = x0
            .iter()
            .enumerate()
            .map(|(i, &v)| v + shift * ((i % 7) as f64 - 3.0))
            .collect();
        let (_, g) = energy(&x);
        // Restrained atoms: the solute and the first 300 waters' atoms.
        for i in 0..3 * (13 + 900) {
            let at = |dh: f64| {
                let mut y = x.clone();
                y[i] += dh;
                energy(&y).0
            };
            let fd = (-at(2.0 * h) + 8.0 * at(h) - 8.0 * at(-h) + at(-2.0 * h)) / (12.0 * h);
            let err = (fd - g[i]).abs();
            worst = worst.max(err / (1.0 + g[i].abs()));
            assert!(
                err <= 1e-6 + 1e-6 * g[i].abs(),
                "frame {k} component {i}: FD {fd:e} vs {:e}",
                g[i]
            );
        }
    }
    println!("restraints: FD agrees, worst relative error {worst:e}");
}

fn trajectory(case: &str) {
    let c = load(case);
    let frames = c.meta["frames"].as_array().unwrap();
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    let (x0, v0, _) = frame(&c, 0);
    let (mut x, mut v) = (x0.to_vec(), v0.to_vec());
    sys.temperature(&mut v);
    let last = frames.last().unwrap()["step"].as_u64().unwrap() as usize;
    let (mut worst_x, mut worst_e) = (0.0f64, 0.0f64);
    let mut shells_checked = 0;
    for istep in 0..last {
        let (e, _) = sys.step(istep, &mut x, &mut v).unwrap();
        if let Some(k) = frames
            .iter()
            .position(|f| f["step"].as_u64().unwrap() as usize == istep)
        {
            let qe = &frames[k]["energies"];
            let tot = e.totals(&sys.lambdas);
            for (key, val) in [
                ("r_protein", tot.protein),
                ("r_water_pol", e.water_pol),
                ("r_solvent_radial", e.radial),
                ("ww_el", e.ww_el),
            ] {
                let want = qe[key].as_f64().unwrap();
                worst_e = worst_e.max((val - want).abs() / (1.0 + want.abs()));
            }
            if let Some(ws) = frames[k]["wshell"].as_array() {
                for (s, w) in sys.restraints.shells.iter().zip(ws) {
                    let tc = w["theta_corr"].as_f64().unwrap();
                    let av = w["avtheta"].as_f64().unwrap();
                    assert!(
                        same(f64::from(s.theta_corr), tc) && same(f64::from(s.avtheta), av),
                        "{case} step {istep}: shell state {} {} vs {tc} {av}",
                        s.theta_corr,
                        s.avtheta
                    );
                    assert_eq!(s.n_insh as u64, w["n_insh"].as_u64().unwrap());
                }
                shells_checked += 1;
            }
        }
        if let Some(k) = frames
            .iter()
            .position(|f| f["step"].as_u64().unwrap() as usize == istep + 1)
        {
            let (qx, qv, _) = frame(&c, k);
            for i in 0..c.n {
                worst_x = worst_x.max((x[i] - qx[i]).abs()).max((v[i] - qv[i]).abs());
            }
        }
    }
    println!(
        "{case}: {last} steps, worst x/v {worst_x:e}, energy rel {worst_e:e}, shell states {shells_checked}"
    );
    assert!(worst_x <= 1e-9, "{case}: trajectory diverges: {worst_x:e}");
    assert!(worst_e <= 1e-9, "{case}: energies diverge: {worst_e:e}");
}

fn driver(case: &str, restart: bool) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("restraints_{case}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        fixture(&format!("restraints/{case}.top")),
        dir.join("system.top"),
    )
    .unwrap();
    std::fs::copy(fixture("restraints/na_water.fep"), dir.join("system.fep")).unwrap();
    let text = std::fs::read_to_string(fixture(&format!("restraints/{case}_driver.inp"))).unwrap();
    qdyn::run(&text, &dir, &mut std::io::sink()).unwrap();
    let pairs: Vec<(&str, String)> = if restart {
        vec![
            ("run.en", format!("{case}_driver.en")),
            ("final.re", format!("{case}_driver.re")),
        ]
    } else {
        vec![("run.en", format!("{case}_driver.en"))]
    };
    for (ours, want) in pairs {
        let a = std::fs::read(dir.join(ours)).unwrap();
        let b = std::fs::read(fixture(&format!("restraints/{want}"))).unwrap();
        assert!(a == b, "{case}: {ours} differs");
    }
    println!("{case}: driver output identical");
}

// About 15 s in release mode.
#[test]
#[ignore = "long: cargo test --release --test restraint_cases_oracle -- --ignored"]
fn restraint_and_born_dynamics_match_q() {
    trajectory("na_water_restraints");
    driver("na_water_restraints", false);
    trajectory("na_water_born");
    driver("na_water_born", true);
}
