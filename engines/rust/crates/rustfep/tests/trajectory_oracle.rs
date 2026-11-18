//! Criterion T7.3b (docs/overnight-plan.md): the trajectory written by a
//! rustFEP run (from the topology coordinates and the input seed, with
//! `[trajectory_atoms]` masks) is byte-identical to Q's DCD file.

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::trajectory::{Header, MaskAtoms, Trajectory, commit_mask};
use rustfep::{fep, input, topology};
use serde_json::Value;

fn run(top_path: &str, fep_path: Option<&str>, case: &str) -> (Vec<u8>, usize) {
    let top = topology::read(&fixture(top_path)).unwrap();
    let f =
        fep_path.map(|p| fep::load(&std::fs::read_to_string(fixture(p)).unwrap(), &top).unwrap());
    let data: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("trajectory/{case}.json"))).unwrap(),
    )
    .unwrap();
    let inp = input::parse(data["input"].as_str().unwrap()).unwrap();
    let mut sys = System::new(&top, f.as_ref(), &inp);
    let atoms = MaskAtoms::new(&top, &sys.restraints.excl, &sys.restraints.shell);
    let mask = commit_mask(&atoms, &inp.trajectory_mask);
    let included = mask.included;
    let header = Header {
        nsteps: inp.nsteps,
        interval: inp.itrj_cycle,
        ndegfree: sys.shake.ndegfree as i32,
        topology: &inp.top_file,
        rows: &inp.trajectory_mask,
    };
    let mut trj = Trajectory::create(Vec::new(), &header, mask).unwrap();
    let mut x = top.xtop.clone();
    let (mut v, _) = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap();
    sys.temperature(&mut v);
    let (nsteps, interval) = (inp.nsteps as usize, inp.itrj_cycle as usize);
    for istep in 0..nsteps {
        sys.step(istep, &mut x, &mut v).unwrap();
        if istep % interval == 0 && istep > 0 {
            trj.write(&x).unwrap();
        }
    }
    if nsteps % interval == 0 {
        trj.write(&x).unwrap();
    }
    (trj.into_inner(), included)
}

fn check(top: &str, fep: Option<&str>, case: &str, atoms: usize) {
    let (ours, included) = run(top, fep, case);
    let want = std::fs::read(fixture(&format!("trajectory/{case}.dcd"))).unwrap();
    assert_eq!(included, atoms, "{case}: mask size");
    if ours != want {
        let first = ours.iter().zip(&want).position(|(a, b)| a != b);
        panic!(
            "{case}: trajectory differs ({} vs {} bytes, first differing byte {first:?})",
            ours.len(),
            want.len()
        );
    }
    println!("{case}: {} bytes identical, {included} atoms", ours.len());
}

#[test]
fn vacuum_trajectories_match_q() {
    check("na_benzene_geometric.top", None, "na_benzene_all", 13);
    check("benzene_geometric.top", None, "benzene_masks", 8);
}

// About 10 s in release mode.
#[test]
#[ignore = "long: cargo test --release --test trajectory_oracle -- --ignored"]
fn thrombin_trajectory_matches_q() {
    check(
        "solvated/thrombin.top",
        Some("solvated/thrombin_mid.fep"),
        "thrombin_masks",
        517,
    );
}
