//! Criterion T5.4, relaxed gate (docs/overnight-plan.md, refined before
//! evaluation): 5,000 relaxed thrombin steps against the 17 Q runs of
//! `thrombin_relaxed.json` (Q `ebb00769`, the exchangeability rule of
//! specifications/q-conventions.md).

use rustfep::energy_file::q_state_energies;
use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, restart, topology};
use serde_json::Value;

const BOLTZ_KT: f64 = 0.001986 * 298.0;

fn floor(obs: &str, mean: f64) -> f64 {
    match obs {
        "tfree" | "tfree_solute" | "tfree_solvent" => 3e-5 * mean.abs(),
        o if o.starts_with("shell") => 0.02,
        _ => 0.1 * BOLTZ_KT,
    }
}

// About 4 minutes in release mode.
#[test]
#[ignore = "long: cargo test --release --test relaxed_gate -- --ignored"]
fn relaxed_thrombin_is_exchangeable_with_q() {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
    )
    .unwrap();
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let mut sys = System::new(&top, Some(&fep), &inp);
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let n = sys.restraints.shells.len();
    if let Some(t) = r.theta_corr(n).unwrap() {
        for (s, t) in sys.restraints.shells.iter_mut().zip(t) {
            s.theta_corr = t;
        }
    }
    let (mut x, mut v) = (r.x.clone(), r.v.clone());
    let steps = meta["steps"].as_u64().unwrap() as usize;
    let block = meta["block"].as_u64().unwrap() as usize;
    let observables: Vec<String> = meta["observables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o.as_str().unwrap().to_string())
        .collect();
    let no = observables.len();
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    // The mode under test (the exact mode unless RUSTFEP_FAST or
    // RUSTFEP_METAL select another; T9.4 and T10 run this gate with them).
    println!(
        "mode: {}",
        if sys.metal() {
            "Metal GPU path"
        } else if sys.fast() {
            "fast"
        } else {
            "exact"
        }
    );
    let mut series = Vec::with_capacity(steps);
    for istep in 0..steps {
        let (e, t) = sys.step(istep, &mut x, &mut v).unwrap();
        let tot = e.totals(&sys.lambdas);
        let eq = q_state_energies(&e, &sys.lambdas);
        let mut row = vec![
            tot.potential,
            eq[1].total - eq[0].total,
            t.tfree,
            t.tfree_solute,
            t.tfree_solvent,
            e.lrf,
            e.water_pol,
        ];
        row.extend(sys.restraints.shells.iter().map(|s| s.n_insh as f64));
        assert_eq!(row.len(), no);
        // A NaN would pass both comparisons of the intervals below.
        assert!(
            row.iter().all(|v| v.is_finite()),
            "step {istep}: nonfinite observable {row:?}"
        );
        series.push(row);
    }
    // (b) Reported: equality with Q's unperturbed run, step by step.
    let raw = std::fs::read(fixture("solvated/thrombin_relaxed.f64")).unwrap();
    let run0: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .take(steps * no)
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let first_diff =
        (0..steps).find(|&s| (0..no).any(|o| series[s][o].to_bits() != run0[s * no + o].to_bits()));
    println!("per-step equality with Q's unperturbed run: first differing step {first_diff:?}");
    // (a) Exchangeability intervals.
    let q_blocks = meta["block_means"].as_array().unwrap();
    let q_runs = meta["run_means"].as_array().unwrap();
    let mean =
        |rows: &[Vec<f64>], o: usize| rows.iter().map(|r| r[o]).sum::<f64>() / rows.len() as f64;
    let nb = steps / block;
    let (mut checks, mut fails, mut worst) = (0, Vec::new(), 0.0f64);
    let mut check = |label: String, obs: &str, ours: f64, qs: Vec<f64>| {
        let lo = qs.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = qs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let f = floor(obs, ours);
        let half = (hi - lo) + f;
        let excursion = if ours < lo {
            (lo - ours) / half
        } else if ours > hi {
            (ours - hi) / half
        } else {
            0.0
        };
        worst = worst.max(excursion);
        checks += 1;
        let finite = ours.is_finite() && half.is_finite() && qs.iter().all(|q| q.is_finite());
        if !finite || ours < lo - half || ours > hi + half {
            fails.push(format!(
                "{label} {obs}: {ours} outside [{lo}, {hi}] ± {half}"
            ));
        }
    };
    for b in 0..nb {
        let rows = &series[b * block..(b + 1) * block];
        for (o, obs) in observables.iter().enumerate() {
            let qs: Vec<f64> = q_blocks
                .iter()
                .map(|run| run[b][o].as_f64().unwrap())
                .collect();
            check(format!("block {b}"), obs, mean(rows, o), qs);
        }
    }
    for (o, obs) in observables.iter().enumerate() {
        let qs: Vec<f64> = q_runs.iter().map(|run| run[o].as_f64().unwrap()).collect();
        check("whole run".into(), obs, mean(&series, o), qs);
    }
    let sep: Vec<f64> = q_blocks
        .iter()
        .map(|run| run[nb - 1][0].as_f64().unwrap())
        .collect();
    let spread = sep.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - sep.iter().cloned().fold(f64::INFINITY, f64::min);
    println!(
        "{checks} intervals, {} outside; largest excursion beyond Q's range {worst:.3} of the allowed margin; Q potential spread in the last block {spread:.1} kcal/mol",
        fails.len()
    );
    assert!(fails.is_empty(), "outside: {fails:#?}");
}
