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
    assert_eq!(par::threads(), 1);
    assert!(!par::metal() && par::fast());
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
    assert!(run.system.fast() && !run.system.metal());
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
    let row = phase
        .lines()
        .rfind(|s| s.trim_start().starts_with(|c: char| c.is_ascii_digit()))
        .unwrap();
    let dt: f64 = row
        .split_whitespace()
        .rev()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let hot = log.matches("WARNING: hot atom ").count();
    let angle = (inp.nsteps == 0).then(|| trp_angle(&run.state.x));
    println!(
        "seed={} steps={} converged={} dt={dt} hot={hot} angle={angle:?} {last}",
        inp.iseed,
        run.summary.steps,
        phase.contains("FIRE converged after")
    );
    assert!(hot == 0 && (0.0..20.0).contains(&fmax) && dt.is_finite() && dt >= 0.01);
    if let Some(angle) = angle {
        assert!((angle - 110.0).abs() <= 10.0);
    }
}
