//! Criterion T7.7 (docs/overnight-plan.md): the qdyn driver.
//! (a) Q's own runs (scripts/reference/qdyn_cases.py): rustFEP's run.en,
//!     run.dcd and final.re are byte-identical, from a seed and from Q's
//!     restart files.
//! (b) Pipeline: `qdyn::run` on every window input, then `qfep::run`,
//!     reproduces the window fixtures' `*.qfep.out` byte for byte.

use rustfep::reference::fixture;
use rustfep::{qdyn, qfep};
use serde_json::Value;
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn copy(from: &str, to: &Path) {
    std::fs::copy(fixture(from), to).unwrap();
}

fn case(name: &str, top: &str, fep: &str, restart_from: Option<&str>) {
    let dir = scratch(&format!("qdyn_{name}"));
    copy(top, &dir.join("system.top"));
    copy(fep, &dir.join("system.fep"));
    if let Some(r) = restart_from {
        copy(&format!("qdyn/{r}/final.re"), &dir.join("restart.re"));
    }
    let text = std::fs::read_to_string(fixture(&format!("qdyn/{name}/run.inp"))).unwrap();
    let summary = qdyn::run(&text, &dir, &mut std::io::sink()).unwrap();
    for f in ["run.en", "run.dcd", "final.re"] {
        let ours = std::fs::read(dir.join(f)).unwrap();
        let want = std::fs::read(fixture(&format!("qdyn/{name}/{f}"))).unwrap();
        assert!(
            ours == want,
            "{name}/{f} differs ({} vs {} bytes, first byte {:?})",
            ours.len(),
            want.len(),
            ours.iter().zip(&want).position(|(a, b)| a != b)
        );
    }
    println!("{name}: run.en, run.dcd, final.re identical ({summary:?})");
}

#[test]
fn vacuum_runs_match_q() {
    let (top, fep) = (
        "benzene_arithmetic_synthetic.top",
        "fep/benzene_fep_arithmetic_synthetic.fep",
    );
    case("vacuum_seed", top, fep, None);
    case("vacuum_restart", top, fep, Some("vacuum_seed"));
}

// About a minute in release mode.
#[test]
#[ignore = "long: cargo test --release --test qdyn_oracle -- --ignored"]
fn thrombin_runs_match_q() {
    let (top, fep) = ("solvated/thrombin.top", "solvated/thrombin_mid.fep");
    case("thrombin_seed", top, fep, None);
    case("thrombin_restart", top, fep, Some("thrombin_seed"));
}

const WINDOWS: [(&str, &str); 7] = [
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

#[test]
fn window_pipeline_reproduces_qfep() {
    for (name, top) in WINDOWS {
        let dir = scratch(&format!("pipeline_{name}"));
        copy(top, &dir.join("system.top"));
        copy(&format!("fep/{name}.fep"), &dir.join("system.fep"));
        let data: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("windows/{name}.json"))).unwrap(),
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
            let text = format!("{head}[lambdas]\n{}\n", l.join(" "))
                .replace("run.en", &format!("{name}_w{k}.en"));
            qdyn::run(&text, &dir, &mut std::io::sink()).unwrap();
        }
        let input = std::fs::read_to_string(fixture(&format!("windows/{name}.qfep.inp"))).unwrap();
        let ours = qfep::run(&input, |f| std::fs::read(dir.join(f))).unwrap();
        let want = std::fs::read_to_string(fixture(&format!("windows/{name}.qfep.out"))).unwrap();
        let want = &want[want.find("--> Number of energy files:").unwrap()..];
        assert!(ours == want, "{name}: qfep report differs");
        println!("{name}: qdyn x5 + qfep reproduce Q's report");
    }
}
