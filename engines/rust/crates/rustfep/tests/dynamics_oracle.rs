//! Criterion T5.1 (docs/overnight-plan.md): leap-frog + Berendsen runs from
//! Q's own frame 0 track Q's trajectory (positions/velocities within 1e-9,
//! energies within 1e-9·(1+|E|)) at every dumped step.

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, topology};
use serde_json::Value;

fn floats(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(floats).collect(),
        Value::Number(n) => vec![n.as_f64().unwrap()],
        other => panic!("not numeric: {other}"),
    }
}

/// Q's first temperature() call uses the start velocities; frame k holds
/// the x entering step k and v entering step k (half-step).
fn run(top_path: &str, json: &str, fep_path: Option<&str>) -> (usize, f64, f64) {
    let top = topology::read(&fixture(top_path)).unwrap();
    let data: Value =
        serde_json::from_str(&std::fs::read_to_string(fixture(json)).unwrap()).unwrap();
    let inp = input::parse(data["input"].as_str().unwrap()).unwrap();
    let f =
        fep_path.map(|p| fep::load(&std::fs::read_to_string(fixture(p)).unwrap(), &top).unwrap());
    let mut sys = System::new(&top, f.as_ref(), &inp);
    let frames = data["frames"].as_array().unwrap();
    let mut x = floats(&frames[0]["x"]);
    let mut v = floats(&frames[0]["v"]);
    let (_, mut ts) = sys.temperature(&v);
    let (mut worst_x, mut worst_e) = (0.0f64, 0.0f64);
    for (k, frame) in frames.iter().enumerate() {
        let step = frame["step"].as_u64().unwrap() as usize;
        assert_eq!(step, k);
        let qx = floats(&frame["x"]);
        let qv = floats(&frame["v"]);
        for c in 0..x.len() {
            worst_x = worst_x.max((x[c] - qx[c]).abs()).max((v[c] - qv[c]).abs());
        }
        if k + 1 == frames.len() {
            break;
        }
        let (e, t, _) = sys.step(step, &mut x, &mut v, ts);
        ts = t;
        let qe = &frame["energies"];
        for (key, val) in [
            ("pp_el", e.pp_el),
            ("pp_vdw", e.pp_vdw),
            ("bond", e.bond),
            ("angle", e.angle),
            ("torsion", e.torsion),
            ("improper", e.improper),
        ] {
            let want = qe[key].as_f64().unwrap();
            worst_e = worst_e.max((val - want).abs() / (1.0 + want.abs()));
        }
    }
    (frames.len(), worst_x, worst_e)
}

#[test]
fn vacuum_trajectories_track_q() {
    for case in [
        "benzene_geometric",
        "benzene_arithmetic_synthetic",
        "na_benzene_geometric",
        "na_benzene_arithmetic_synthetic",
    ] {
        for suffix in ["", "_nve"] {
            let (n, wx, we) = run(
                &format!("{case}.top"),
                &format!("{case}{suffix}.json"),
                None,
            );
            println!("{case}{suffix}: {n} frames, worst x/v diff {wx:e}, worst energy rel {we:e}");
            assert!(wx <= 1e-9, "{case}{suffix} trajectory diverges: {wx:e}");
            assert!(we <= 1e-9, "{case}{suffix} energies diverge: {we:e}");
        }
    }
}

#[test]
fn fep_trajectories_track_q() {
    let cases = [
        (
            "benzene_geometric.top",
            "fep/benzene_fep_geometric_synthetic",
            "fep/benzene_fep_geometric_synthetic.fep",
        ),
        (
            "benzene_arithmetic_synthetic.top",
            "fep/benzene_bonded_arithmetic_synthetic",
            "fep/benzene_bonded_arithmetic_synthetic.fep",
        ),
        (
            "benzene_geometric.top",
            "fep/benzene_softcore_geometric_synthetic",
            "fep/benzene_softcore_geometric_synthetic.fep",
        ),
        (
            "na_benzene_arithmetic_synthetic.top",
            "fep/na_maxpot_arithmetic_synthetic",
            "fep/na_maxpot_arithmetic_synthetic.fep",
        ),
        (
            "benzene_geometric.top",
            "bonded/benzene_morse",
            "bonded/benzene_morse.fep",
        ),
        (
            "benzene_geometric.top",
            "qpairs/benzene_extras_geometric",
            "qpairs/benzene_extras_geometric.fep",
        ),
        (
            "na_benzene_geometric.top",
            "qpairs/na_exclusions_geometric",
            "qpairs/na_exclusions_geometric.fep",
        ),
    ];
    for (top, json, fep) in cases {
        for label in ["a", "b", "mid"] {
            let (n, wx, we) = run(top, &format!("{json}_{label}.json"), Some(fep));
            println!("{json}_{label}: {n} frames, worst x/v diff {wx:e}, worst energy rel {we:e}");
            assert!(wx <= 1e-9 && we <= 1e-9, "{json}_{label} diverges");
        }
    }
}
