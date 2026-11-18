//! Criterion T7.3a (docs/overnight-plan.md): the energy file written by a
//! rustFEP run from the topology coordinates and the input seed is
//! byte-identical to Q's for every sampled window fixture (4,000 steps).

use rustfep::energy_file::{put_ene, q_state_energies, read_frames};
use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, topology};
use serde_json::Value;

/// Window case → base topology (`FEP_CASES` in qdyn_reference.py).
const CASES: [(&str, &str); 7] = [
    ("benzene_fep_geometric_synthetic", "benzene_geometric.top"),
    (
        "benzene_fep_arithmetic_synthetic",
        "benzene_arithmetic_synthetic.top",
    ),
    ("na_fep_geometric_synthetic", "na_benzene_geometric.top"),
    (
        "na_fep_arithmetic_synthetic",
        "na_benzene_arithmetic_synthetic.top",
    ),
    (
        "na_softcore_arithmetic_synthetic",
        "na_benzene_arithmetic_synthetic.top",
    ),
    (
        "na_maxpot_arithmetic_synthetic",
        "na_benzene_arithmetic_synthetic.top",
    ),
    ("dualtop_bundled", "dualtop_vacuum.top"),
];

/// qdyn's `md_run` energy output: after the update of step `istep`, write
/// that step's `EQ` when `mod(istep, energy) == 0` and `istep > 0`.
fn run_window(top: &topology::Topology, f: &fep::Fep, text: &str) -> Vec<u8> {
    let inp = input::parse(text).unwrap();
    let mut sys = System::new(top, Some(f), &inp);
    let mut x = top.xtop.clone();
    let (mut v, _) = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap();
    sys.temperature(&mut v);
    let cycle = inp.iene_cycle as usize;
    let mut out = Vec::new();
    for istep in 0..inp.nsteps as usize {
        let (e, _) = sys.step(istep, &mut x, &mut v).unwrap();
        if istep % cycle == 0 && istep > 0 {
            put_ene(&mut out, &q_state_energies(&e, &sys.lambdas), &[]).unwrap();
        }
    }
    out
}

#[test]
fn window_energy_files_match_q() {
    let mut checked = 0;
    for (case, top_path) in CASES {
        let top = topology::read(&fixture(top_path)).unwrap();
        let f = fep::load(
            &std::fs::read_to_string(fixture(&format!("fep/{case}.fep"))).unwrap(),
            &top,
        )
        .unwrap();
        let data: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("windows/{case}.json"))).unwrap(),
        )
        .unwrap();
        let template = data["input"].as_str().unwrap();
        let head = &template[..template.find("[lambdas]").unwrap()];
        for (k, lambdas) in data["windows"].as_array().unwrap().iter().enumerate() {
            let l: Vec<String> = lambdas
                .as_array()
                .unwrap()
                .iter()
                .map(|v| format!("{:.3}", v.as_f64().unwrap()))
                .collect();
            let text = format!("{head}[lambdas]\n{}\n", l.join(" "));
            let ours = run_window(&top, &f, &text);
            let want = std::fs::read(fixture(&format!("windows/{case}_w{k}.en"))).unwrap();
            if ours != want {
                let a = read_frames(&ours, 2, 0).unwrap();
                let b = read_frames(&want, 2, 0).unwrap();
                let first = a.iter().zip(&b).position(|(p, q)| p != q);
                panic!(
                    "{case}_w{k}: energy file differs ({} vs {} bytes, {} vs {} frames, first differing frame {first:?})",
                    ours.len(),
                    want.len(),
                    a.len(),
                    b.len()
                );
            }
            println!("{case}_w{k}: {} bytes identical", ours.len());
            checked += 1;
        }
    }
    assert_eq!(checked, 35);
}
