//! T7.2: EVB in qdyn against Q ebb00769 with only the flag-1 Morse
//! gradient repaired (scripts/reference/evb_md_cases.py). Check coupled
//! angles, torsions, an improper and the off-diagonal energy records.

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, qdyn, topology};
use serde_json::Value;
use std::path::Path;

const LABELS: [&str; 3] = ["a", "b", "mid"];

fn floats(v: &Value) -> Vec<f64> {
    match v {
        Value::Array(a) => a.iter().flat_map(floats).collect(),
        Value::Number(n) => vec![n.as_f64().unwrap()],
        other => panic!("not numeric: {other}"),
    }
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

fn setup(label: &str) -> (Value, topology::Topology, fep::Fep, input::QdynInput) {
    let data: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("evb/benzene_evb_{label}.json"))).unwrap(),
    )
    .unwrap();
    let top = topology::read(&fixture("benzene_geometric.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("evb/benzene_evb.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(data["input"].as_str().unwrap()).unwrap();
    (data, top, f, inp)
}

const QB: [&str; 4] = ["q_bond", "q_angle", "q_torsion", "q_improper"];

#[test]
fn evb_terms_match_q_on_every_frame() {
    for label in LABELS {
        let (data, top, f, inp) = setup(label);
        let mut sys = System::new(&top, Some(&f), &inp);
        let frames = data["frames"].as_array().unwrap();
        for fr in frames {
            let step = fr["step"].as_u64().unwrap() as usize;
            let x = floats(&fr["x"]);
            let mut v = floats(&fr["v"]);
            sys.temperature(&mut v);
            sys.make_pair_lists(&x);
            let (e, d) = sys.pot_energy(step, &x);
            for (s, eq) in fr["eq"].as_array().unwrap().iter().enumerate() {
                for (k, key) in QB.iter().enumerate() {
                    let want = eq[*key].as_f64().unwrap();
                    assert!(
                        same(e.q_bonded[s][k], want),
                        "{label} step {step} state {s} {key}: {:e} vs {want:e}",
                        e.q_bonded[s][k]
                    );
                }
            }
            let dq = floats(&fr["d"]);
            let bad = (0..d.len()).filter(|&i| !same(d[i], dq[i])).count();
            assert_eq!(
                bad, 0,
                "{label} step {step}: {bad} gradient components differ"
            );
        }
        println!(
            "{label}: Q bonded energies and gradient bit-identical on {} frames",
            frames.len()
        );
    }
}

#[test]
fn evb_dynamics_and_energy_file_match_q() {
    for label in LABELS {
        let (data, top, f, inp) = setup(label);
        let frames = data["frames"].as_array().unwrap();
        let mut sys = System::new(&top, Some(&f), &inp);
        let mut x = floats(&frames[0]["x"]);
        let mut v = floats(&frames[0]["v"]);
        sys.temperature(&mut v);
        let (mut worst_x, mut worst_e) = (0.0f64, 0.0f64);
        for k in 0..frames.len() - 1 {
            let (e, _) = sys.step(k, &mut x, &mut v).unwrap();
            for (s, eq) in frames[k]["eq"].as_array().unwrap().iter().enumerate() {
                for (j, key) in QB.iter().enumerate() {
                    let want = eq[*key].as_f64().unwrap();
                    worst_e = worst_e.max((e.q_bonded[s][j] - want).abs() / (1.0 + want.abs()));
                }
            }
            let (qx, qv) = (floats(&frames[k + 1]["x"]), floats(&frames[k + 1]["v"]));
            for c in 0..x.len() {
                worst_x = worst_x.max((x[c] - qx[c]).abs()).max((v[c] - qv[c]).abs());
            }
        }
        assert!(
            worst_x <= 1e-9 && worst_e <= 1e-9,
            "{label}: {worst_x:e} {worst_e:e}"
        );
        // qdyn on the same input: Q's energy file, off-diagonals included.
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("evb_{label}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(fixture("benzene_geometric.top"), dir.join("system.top")).unwrap();
        std::fs::copy(fixture("evb/benzene_evb.fep"), dir.join("system.fep")).unwrap();
        qdyn::run(data["input"].as_str().unwrap(), &dir, &mut std::io::sink()).unwrap();
        let ours = std::fs::read(dir.join("run.en")).unwrap();
        let want = std::fs::read(fixture(&format!("evb/benzene_evb_{label}.en"))).unwrap();
        assert!(ours == want, "{label}: energy file differs");
        println!(
            "{label}: {} steps, worst x/v {worst_x:e}, energy rel {worst_e:e}; energy file identical",
            frames.len() - 1
        );
    }
}
