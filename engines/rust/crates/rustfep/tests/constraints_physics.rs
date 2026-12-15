//! Q `dev` constraint solvers: constraint satisfaction (C7) and energy
//! conservation (C8) of specifications/lincs-settle.md, on the Na+–benzene–water
//! sphere (Q test data, frozen fixture `sphere/na_water_shake_constraints.top`)
//! without an FEP file. Criteria and tolerances are fixed in the doc.
//!
//! `cargo test --release --test constraints_physics -- --ignored --nocapture`

use rustfep::input;
use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::topology::{self, Topology};

fn md(constraints: &str, steps: usize, tau: f64, polarisation: &str) -> String {
    format!(
        "[MD]
steps                     {steps}
stepsize                  1.0
temperature               300.0
bath_coupling             {tau}
random_seed               112
initial_temperature       300.0
{constraints}lrf                       off

[cut-offs]
solute_solvent            99.0
solute_solute             99.0
solvent_solvent           99.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              20

[solvent]
radial_force              60.0
polarization              {polarisation}
polarisation_force        20.0
charge_correction         off

[intervals]
output                    1
non_bond                  1

[files]
topology                  system.top
final                     final.re
"
    )
}

const STRICT: &str =
    "constraint_rules          dev\nshake_solvent             on\nshake_hydrogens           on\n";
const SETTLE: &str = "constrain_hydrogens       on\nconstraint_algorithm      SHAKE SETTLE\n";
const LINCS: &str = "constrain_hydrogens       on\n";
const LINCS_WATER: &str = "constrain_hydrogens       on\nconstraint_algorithm      LINCS LINCS\n";

fn topology() -> Topology {
    topology::read(&fixture("sphere/na_water_shake_constraints.top")).unwrap()
}

fn start(top: &Topology, text: &str) -> (System, Vec<f64>, Vec<f64>) {
    let inp = input::parse(text).unwrap();
    let mut sys = System::try_new(top, None, &inp).unwrap();
    let mut x = top.xtop.clone();
    sys.project_initial(&mut x).unwrap();
    let (mut v, _) = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap();
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    (sys, x, v)
}

fn dist2(x: &[f64], i: usize, j: usize) -> f64 {
    (0..3).map(|c| (x[3 * i + c] - x[3 * j + c]).powi(2)).sum()
}

/// Largest LINCS relative error, SETTLE relative error and strict-SHAKE
/// `|d² − d0²|/d0²` over the constraints of `sys` at `x`.
fn errors(sys: &System, x: &[f64]) -> [f64; 3] {
    let mut e = [0.0f64; 3];
    if let Some(l) = &sys.constraints.lincs {
        for k in 0..l.len() {
            let r = dist2(x, l.atom_i[k], l.atom_j[k]).sqrt();
            e[0] = e[0].max((r / l.target[k] - 1.0).abs());
        }
    }
    if let Some(s) = &sys.constraints.settle {
        for &o in &s.oxygens {
            for (i, j, d) in [
                (o, o + 1, s.distance_oh),
                (o, o + 2, s.distance_oh),
                (o + 1, o + 2, s.distance_hh),
            ] {
                e[1] = e[1].max((dist2(x, i, j).sqrt() / d - 1.0).abs());
            }
        }
    }
    for m in &sys.shake.molecules {
        for c in m {
            e[2] = e[2].max((dist2(x, c.i, c.j) - c.dist2).abs() / c.dist2);
        }
    }
    e
}

// C7
#[test]
#[ignore = "long: cargo test --release --test constraints_physics -- --ignored"]
fn constraints_hold_every_step() {
    let top = topology();
    for (name, keys) in [
        ("strict SHAKE", STRICT),
        ("SHAKE(H)/SETTLE", SETTLE),
        ("LINCS(H)/SETTLE", LINCS),
        ("LINCS/LINCS", LINCS_WATER),
    ] {
        let (mut sys, mut x, mut v) = start(&top, &md(keys, 500, 100.0, "on"));
        let mut worst = [0.0f64; 3];
        for istep in 0..500 {
            sys.step(istep, &mut x, &mut v).unwrap();
            let e = errors(&sys, &x);
            for k in 0..3 {
                worst[k] = worst[k].max(e[k]);
            }
        }
        println!(
            "{name}: max LINCS rel {:.3e}, SETTLE rel {:.3e}, SHAKE |d2-d02|/d02 {:.3e} ({} constraints)",
            worst[0],
            worst[1],
            worst[2],
            sys.constraint_count()
        );
        assert!(worst[0] <= 1.0e-6, "{name}: LINCS");
        assert!(worst[1] <= 1.0e-10, "{name}: SETTLE");
        assert!(worst[2] < 1.0e-4, "{name}: SHAKE");
    }
}

/// Linear-fit slope (kcal/mol/ps at 1 fs steps) and detrended standard
/// deviation.
fn drift(e: &[f64]) -> (f64, f64) {
    let n = e.len() as f64;
    let mx = (n - 1.0) / 2.0;
    let my = e.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (i, y) in e.iter().enumerate() {
        sxy += (i as f64 - mx) * (y - my);
        sxx += (i as f64 - mx).powi(2);
    }
    let slope = sxy / sxx;
    let var = e
        .iter()
        .enumerate()
        .map(|(i, y)| (y - my - slope * (i as f64 - mx)).powi(2))
        .sum::<f64>()
        / n;
    (slope * 1000.0, var.sqrt())
}

// C8' (docs/constraints-issues.md, replacing C8 of specifications/lincs-settle.md).
// Q reads `polarization` only; the old C8 input wrote `polarisation off`,
// which left the non-conservative water-polarisation restraint on.
#[test]
#[ignore = "long: cargo test --release --test constraints_physics -- --ignored"]
fn energy_conservation_matches_shake() {
    let top = topology();
    let mut results = Vec::new();
    for (name, keys) in [
        ("strict SHAKE", STRICT),
        ("SHAKE(H)/SETTLE", SETTLE),
        ("LINCS(H)/SETTLE", LINCS),
    ] {
        let (mut sys, mut x, mut v) = start(&top, &md(keys, 2000, 1.0e9, "off"));
        let mut kinetic_before = None;
        let mut total = Vec::new();
        for istep in 0..2000 {
            let (e, t) = sys.step(istep, &mut x, &mut v).unwrap();
            let potential = e.totals(&sys.lambdas).potential;
            // Leap-frog: kinetic energy at step n from the half steps.
            if let Some(k0) = kinetic_before {
                total.push(potential + 0.5 * (k0 + t.kinetic));
            }
            kinetic_before = Some(t.kinetic);
        }
        let (slope, sd) = drift(&total);
        println!("{name}: slope {slope:.4} kcal/mol/ps, detrended sd {sd:.4} kcal/mol");
        results.push((name, slope, sd));
    }
    // C8' (docs/constraints-issues.md): polarisation restraint off.
    let (_, s0, sd0) = results[0];
    for &(name, s, sd) in &results {
        assert!(s.abs() <= 15.0, "{name}: drift {s}");
        assert!((s - s0).abs() <= 15.0, "{name}: drift {s} vs SHAKE {s0}");
        assert!(sd <= 1.5 * sd0, "{name}: fluctuation {sd} vs SHAKE {sd0}");
    }
}
