//! Replay one rendered T16 protein eq1 input from stdin without writing
//! MD files. Use --fire-only for the angle at the end of minimisation,
//! not the end of MD. See docs/fire-phase2.md for the D6 matrix.
use rustfep::{input, par, qdyn};
use std::path::Path;

fn trp_angle(x: &[f64]) -> f64 {
    // CG–CD1–NE1 in TRP 95, one-based topology indices.
    let arm =
        |i: usize| std::array::from_fn::<_, 3, _>(|k| x[3 * (i - 1) + k] - x[3 * (1420 - 1) + k]);
    let (a, b) = (arm(1419), arm(1422));
    let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    (dot(a, b) / (dot(a, a) * dot(b, b)).sqrt())
        .acos()
        .to_degrees()
}

fn main() {
    let dir = std::env::args_os()
        .nth(1)
        .expect("T16 inputfiles directory");
    let mut inp = input::parse(&std::io::read_to_string(std::io::stdin()).unwrap()).unwrap();
    assert!(inp.minimize && !inp.restart && inp.nsteps == 5000 && inp.max_min_steps == Some(1000));
    assert_eq!(inp.min_method, Some(input::MinMethod::Fire));
    assert!(par::fast());
    if let Some(flag) = std::env::args().nth(2) {
        assert_eq!(flag, "--fire-only");
        inp.nsteps = 0;
    }
    let loaded = qdyn::load(&inp, Path::new(&dir)).unwrap();
    let mut log = Vec::new();
    let run = qdyn::run_loaded(
        &inp,
        &loaded,
        qdyn::Start::Topology,
        &qdyn::Outputs::default(),
        |_| {},
        &mut log,
    )
    .unwrap();
    assert!(run.system.fast());
    assert_eq!(run.system.metal(), par::metal());
    assert_eq!(run.summary.steps, inp.nsteps as usize);
    assert!(
        run.state
            .x
            .iter()
            .chain(&run.state.v)
            .all(|a| a.is_finite())
    );
    assert!(run.summary.final_tfree.is_finite());
    assert!(
        run.energies
            .totals(&run.system.lambdas)
            .potential
            .is_finite()
    );

    let log = String::from_utf8(log).unwrap();
    let phase = log
        .split_once("--- Phase 2: full force field ---")
        .unwrap()
        .1;
    let phase = phase.split_once("Pair list rebuilds").unwrap().0;
    let last = phase
        .lines()
        .find(|s| s.starts_with("Energy after"))
        .unwrap();
    let fmax: f64 = last
        .split_whitespace()
        .rev()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let rows: Vec<_> = phase
        .lines()
        .filter(|s| s.trim_start().starts_with(|c: char| c.is_ascii_digit()))
        .map(|s| s.split_whitespace().collect::<Vec<_>>())
        .collect();
    let last_row = rows.last().unwrap();
    let entry = rows[0][1].parse::<f64>().unwrap();
    let energy = last_row[1].parse::<f64>().unwrap();
    assert!(entry.is_finite() && energy.is_finite());
    let dt = |row: &[&str]| {
        // Force fields can overflow Q's fixed-width columns on the first step.
        let dt = row[row.len() - 2].parse::<f64>().unwrap();
        assert!(dt.is_finite());
        dt
    };
    let min_dt = rows.iter().map(|r| dt(r)).fold(f64::INFINITY, f64::min);
    let hot = log.matches("WARNING: hot atom ").count();
    let angle = (inp.nsteps == 0).then(|| trp_angle(&run.state.x));
    let metal = run.system.metal();
    assert_eq!(log.contains("Metal mode:"), metal);
    let residence = metal.then(|| {
        let line = log
            .lines()
            .find_map(|s| s.strip_prefix("Metal GPU-resident steps: "))
            .unwrap();
        let (steps, rollbacks) = line.split_once("; rollbacks: ").unwrap();
        let (gpu, total) = steps.split_once(" of ").unwrap();
        assert_eq!(total.parse::<usize>().unwrap(), run.summary.steps);
        (
            gpu.parse::<usize>().unwrap(),
            rollbacks.parse::<usize>().unwrap(),
        )
    });
    let rejected = log.contains("Rejecting bonded-only endpoint:");
    println!(
        "{}",
        serde_json::json!({
            "seed": inp.iseed,
            "threads": par::threads(),
            "metal": metal,
            "md_steps": run.summary.steps,
            "rejected_phase1": rejected,
            "p2_converged": phase.contains("FIRE converged after"),
            "p2_steps": last_row[0].parse::<usize>().unwrap(),
            "p2_entry_kcal_mol": entry,
            "p2_energy_kcal_mol": energy,
            "p2_fmax_kcal_mol_A": fmax,
            "p2_final_dt_fs": dt(last_row),
            "p2_min_logged_dt_fs": min_dt,
            "hot_atom_lines": hot,
            "gpu_steps": residence.map(|r| r.0),
            "rollbacks": residence.map(|r| r.1),
            "trp_angle_deg": angle,
        })
    );
    assert!(rejected && hot == 0 && (0.0..20.0).contains(&fmax) && min_dt >= 0.01);
    if let Some(counts) = residence {
        assert_eq!(counts, (run.summary.steps, 0));
    }
    if let Some(angle) = angle {
        assert!((angle - 110.0).abs() <= 10.0);
    }
}
