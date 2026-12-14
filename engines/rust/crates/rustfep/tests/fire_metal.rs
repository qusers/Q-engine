//! Metal verification of the FIRE phase-2 overlap guard and FIRE->MD handoff
//! (issue #55, docs/fire-phase2.md criteria M1-M3).
//!
//!   cargo test --release --features metal -p rustfep --test fire_metal -- --nocapture
#![cfg(all(feature = "metal", target_os = "macos"))]

use rustfep::md::{Fire, System};
use rustfep::reference::fixture;
use rustfep::{fep, input, qdyn, topology};

fn parse_phase2_summary(log: &str) -> (bool, bool, f64, f64, f64) {
    let rejected = log.contains("Rejecting bonded-only endpoint:");
    let phase = log
        .split_once("--- Phase 2: full force field ---")
        .expect("missing phase-2 header in FIRE log")
        .1;
    let phase = phase
        .split_once("Pair list rebuilds")
        .expect("missing pair-list summary in FIRE phase-2 log")
        .0;
    let converged = phase.contains("FIRE converged after");
    let last = phase
        .lines()
        .find(|s| s.starts_with("Energy after"))
        .expect("missing Energy after minimization line");
    let epot: f64 = last
        .split_whitespace()
        .nth(4)
        .unwrap()
        .parse()
        .expect("parse epot");
    let fmax: f64 = last
        .split_whitespace()
        .rev()
        .nth(1)
        .unwrap()
        .parse()
        .expect("parse fmax");
    let row = phase
        .lines()
        .rfind(|s| s.trim_start().starts_with(|c: char| c.is_ascii_digit()))
        .expect("missing FIRE table row");
    let dt: f64 = row
        .split_whitespace()
        .rev()
        .nth(1)
        .unwrap()
        .parse()
        .expect("parse dt");
    (rejected, converged, epot, fmax, dt)
}

/// M1: overlap guard under active Metal across benign, already-strained, and
/// phase-1-induced clash starts for both arithmetic and geometric LJ rules.
#[test]
fn metal_overlap_guard_both_lj_rules_m1() {
    let inp = input::parse(
        "[MD]\nsteps 0\nstepsize 0.5\ntemperature 1\nbath_coupling 1\n\
         random_seed 1\ninitial_temperature 1\nshake_hydrogens off\n\
         [files]\ntopology system.top\nfinal final.re\n",
    )
    .unwrap();
    let fire = Fire {
        max_steps: 200,
        ..Fire::default()
    };
    for rule in ["arithmetic_synthetic", "geometric"] {
        let top = topology::read(&fixture(&format!("na_benzene_{rule}.top"))).unwrap();
        let make_metal_sys = || {
            let mut sys = System::new(&top, None, &inp);
            sys.set_metal(true).unwrap();
            assert!(sys.metal(), "{rule}: expected Metal active");
            sys
        };
        let mut close = top.xtop.clone();
        close.copy_within(0..3, 36);
        close[38] += 0.35;
        let mut expanded = close.clone();
        for i in 0..18 {
            expanded[i] += close[i];
            expanded[18 + i] += close[i];
        }

        let run = |start: &[f64], expect_reject: bool| {
            let mut sys = make_metal_sys();
            let mut x = start.to_vec();
            let mut v = vec![0.125; x.len()];
            let mut lines = Vec::new();
            sys.last_tfree = 0.987;
            sys.fire_minimize(&mut x, &mut v, &fire, &mut lines)
                .unwrap();
            assert_eq!(
                lines.iter().any(|s| s.starts_with("Rejecting bonded-only")),
                expect_reject,
                "{rule}: unexpected rejection decision: {lines:?}"
            );
            assert!(x.iter().all(|a| a.is_finite()), "{rule}: non-finite coords");
            assert!(
                v.iter().all(|&a| a.to_bits() == 0.125f64.to_bits()),
                "{rule}: MD velocities not restored bit-for-bit"
            );
            assert_eq!(
                sys.last_tfree.to_bits(),
                0.987f64.to_bits(),
                "{rule}: last_tfree not preserved bit-for-bit"
            );
            x
        };

        let _ = run(&top.xtop, false);
        let _ = run(&close, false);
        let guarded = run(&expanded, true);

        let mut direct = make_metal_sys();
        let mut direct_x = expanded.clone();
        let mut direct_v = vec![0.125; expanded.len()];
        direct.last_tfree = 0.987;
        direct
            .fire_phase2_only(&mut direct_x, &mut direct_v, &fire, &mut Vec::new())
            .unwrap();
        assert_eq!(
            guarded, direct_x,
            "{rule}: guarded Metal phase-2 coordinates must match direct Metal phase-2 descent bit-for-bit"
        );
        println!(
            "M1 [{rule}]: benign/strained kept, phase-1 clash rejected and bit-identical to direct Metal phase-2"
        );
    }
}

/// M2: solvated Na-benzene-water sphere FIRE -> Metal GPU-resident MD handoff
/// for both a benign start (with FEP + water polarisation) and a phase-1-clash
/// start (ordinary solute expanded ring contracting onto Na).
#[test]
fn metal_solvated_fire_to_gpu_resident_md_handoff_m2() {
    let top = topology::read(&fixture("sphere/na_water_minimize.top")).unwrap();
    let fep_text = std::fs::read_to_string(fixture("sphere/na_water_minimize.fep")).unwrap();
    let fep_data = fep::load(&fep_text, &top).unwrap();

    // 1. Benign start with FEP + polarisation on: check shell restoration across
    //    FIRE and 200/200 GPU-resident MD steps with 0 rollbacks and 0 hot atoms.
    let benign_inp = input::parse(
        "\
[MD]
steps                     200
stepsize                  1.0
temperature               1.0
bath_coupling             10.0
random_seed               2924
initial_temperature       1.0
minimize                  on
minimize_method           FIRE
max_minimize_steps        200
constrain_solvent         on
constrain_hydrogens       on
separate_scaling          on
lrf                       on

[cut-offs]
solute_solvent            10.0
solute_solute             10.0
solvent_solvent           10.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              14.0

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0
charge_correction         off

[intervals]
output                    50
non_bond                  25
energy                    0
trajectory                0

[files]
topology                  system.top
fep                       system.fep
final                     final.re

[lambdas]
1.0 0.0
",
    )
    .unwrap();

    // Direct check of water-polarisation shell restoration across Metal FIRE.
    {
        let mut sys = System::try_new(&top, Some(&fep_data), &benign_inp).unwrap();
        sys.set_metal(true).unwrap();
        let mut x = top.xtop.clone();
        let mut v = vec![0.0; x.len()];
        sys.project_initial(&mut x).unwrap();
        v = sys
            .startup(&mut x, benign_inp.iseed, benign_inp.tmaxw)
            .unwrap()
            .0;
        sys.begin_md_run(&mut v);
        let _ = sys.temperature(&mut v);
        let shells = |s: &System| -> Vec<[u32; 3]> {
            s.restraints
                .shells
                .iter()
                .map(|sh| {
                    [
                        sh.avtheta.to_bits(),
                        sh.avn_insh.to_bits(),
                        sh.theta_corr.to_bits(),
                    ]
                })
                .collect()
        };
        let before = shells(&sys);
        assert!(sys.restraints.wpol_restr && !before.is_empty());
        let fire = Fire::from_input(&benign_inp);
        let mut lines = Vec::new();
        sys.fire_minimize(&mut x, &mut v, &fire, &mut lines)
            .unwrap();
        assert_eq!(
            shells(&sys),
            before,
            "M2 benign: water-polarisation shell state changed across Metal FIRE"
        );
    }

    let loaded_benign = qdyn::Loaded {
        top: top.clone(),
        fep: Some(fep_data),
    };
    let mut log_benign = Vec::new();
    let fin_benign = qdyn::run_loaded_configured(
        &benign_inp,
        &loaded_benign,
        qdyn::Start::Topology,
        &qdyn::Outputs::default(),
        |_| {},
        &mut log_benign,
        |sys| {
            sys.set_metal(true)?;
            Ok(())
        },
    )
    .unwrap();
    let log_benign = String::from_utf8(log_benign).unwrap();
    assert!(
        log_benign.contains("Metal mode:"),
        "M2 benign: Metal inactive"
    );
    let (rej_b, conv_b, epot_b, fmax_b, dt_b) = parse_phase2_summary(&log_benign);
    assert!(!rej_b, "M2 benign: unexpected phase-1 rejection");
    assert!(
        log_benign.contains("Metal GPU-resident steps: 200 of 200; rollbacks: 0"),
        "M2 benign: expected 200/200 GPU-resident steps with 0 rollbacks:\n{log_benign}"
    );
    assert_eq!(log_benign.matches("WARNING: hot atom ").count(), 0);
    assert!(
        fin_benign
            .state
            .x
            .iter()
            .chain(&fin_benign.state.v)
            .all(|a| a.is_finite())
    );
    assert!(fin_benign.summary.final_tfree.is_finite());
    assert!(
        fin_benign
            .energies
            .totals(&fin_benign.system.lambdas)
            .potential
            .is_finite()
    );
    println!(
        "M2 [benign]: rejected={rej_b} converged={conv_b} epot={epot_b:.2} fmax={fmax_b:.4} dt={dt_b:.4} GPU=200/200 rollbacks=0 hot=0"
    );

    // 2. Phase-1 clash start on the solvated sphere (no FEP so Na is an ordinary
    //    solute atom): expand benzene radially from its centroid while keeping
    //    each C-H vector intact, with Na placed 0.35 A above original C1.
    let mut top_clash = top;
    let mut centroid = [0.0; 3];
    for a in 0..6 {
        for k in 0..3 {
            centroid[k] += top_clash.xtop[3 * a + k] / 6.0;
        }
    }
    let orig = top_clash.xtop.clone();
    // Place Na (atom 12) 0.35 A above original C1 (atom 0).
    top_clash.xtop[36..39].copy_from_slice(&orig[..3]);
    top_clash.xtop[38] += 0.35;
    // Expand benzene carbons (0..6) and hydrogens (6..12) outward by (C_a - centroid).
    for a in 0..6 {
        for k in 0..3 {
            let dc = orig[3 * a + k] - centroid[k];
            top_clash.xtop[3 * a + k] += dc;
            top_clash.xtop[3 * (6 + a) + k] += dc;
        }
    }

    let clash_inp = input::parse(
        "\
[MD]
steps                     200
stepsize                  1.0
temperature               1.0
bath_coupling             10.0
random_seed               2924
initial_temperature       1.0
minimize                  on
minimize_method           FIRE
max_minimize_steps        200
constrain_solvent         on
constrain_hydrogens       on
separate_scaling          on
lrf                       on

[cut-offs]
solute_solvent            10.0
solute_solute             10.0
solvent_solvent           10.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              14.0

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0
charge_correction         off

[intervals]
output                    50
non_bond                  25
energy                    0
trajectory                0

[files]
topology                  system.top
final                     final.re
",
    )
    .unwrap();

    let loaded_clash = qdyn::Loaded {
        top: top_clash,
        fep: None,
    };
    let mut log_clash = Vec::new();
    let fin_clash = qdyn::run_loaded_configured(
        &clash_inp,
        &loaded_clash,
        qdyn::Start::Topology,
        &qdyn::Outputs::default(),
        |_| {},
        &mut log_clash,
        |sys| {
            sys.set_metal(true)?;
            Ok(())
        },
    )
    .unwrap();
    let log_clash = String::from_utf8(log_clash).unwrap();
    assert!(
        log_clash.contains("Metal mode:"),
        "M2 clash: Metal inactive"
    );
    let (rej_c, conv_c, epot_c, fmax_c, dt_c) = parse_phase2_summary(&log_clash);
    assert!(rej_c, "M2 clash: expected phase-1 endpoint rejection");
    assert_eq!(fin_clash.system.fire_residuals.len(), 2);
    for (g, v) in &fin_clash.system.fire_residuals {
        assert!(
            *g < 1.0e-10 && *v < 1.0e-10,
            "M2 clash: FIRE constraint residual exceeded 1e-10: g={g:e} v={v:e}"
        );
    }
    assert!(
        log_clash.contains("Metal GPU-resident steps: 200 of 200; rollbacks: 0"),
        "M2 clash: expected 200/200 GPU-resident steps with 0 rollbacks:\n{log_clash}"
    );
    assert_eq!(log_clash.matches("WARNING: hot atom ").count(), 0);
    assert!(
        fin_clash
            .state
            .x
            .iter()
            .chain(&fin_clash.state.v)
            .all(|a| a.is_finite())
    );
    assert!(fin_clash.summary.final_tfree.is_finite());
    assert!(
        fin_clash
            .energies
            .totals(&fin_clash.system.lambdas)
            .potential
            .is_finite()
    );
    println!(
        "M2 [clash]: rejected={rej_c} converged={conv_c} epot={epot_c:.2} fmax={fmax_c:.4} dt={dt_c:.4} residuals={:?} GPU=200/200 rollbacks=0 hot=0",
        fin_clash.system.fire_residuals
    );
}

fn gapsys_thrombin_fep() -> String {
    let text = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap();
    let flag = "softcore_use_max_potential on";
    assert_eq!(text.matches(flag).count(), 1);
    let text = text.replace(
        flag,
        "softcore_method GAPSYS\nsoftcore_use_max_potential off",
    );
    let (head, rest) = text.split_once("[softcore]\n").unwrap();
    let (body, tail) = rest.split_once("[change_atoms]").unwrap();
    let mut lines = Vec::new();
    for line in body.lines() {
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() == 3 {
            let on0 = usize::from(p[2].parse::<f64>().unwrap() != 0.0);
            let on1 = usize::from(p[1].parse::<f64>().unwrap() != 0.0);
            lines.push(format!("{:<12} {on0} {on1}", p[0]));
        } else {
            lines.push(line.to_string());
        }
    }
    format!(
        "{head}[softcore]\n{}\n[change_atoms]{tail}",
        lines.join("\n")
    )
}

/// M3: 7,897-atom thrombin protein sphere FIRE + Gapsys soft-core + LINCS/SETTLE
/// + 500 steps of 1 K Metal GPU-resident eq1 MD.
#[test]
fn metal_thrombin_gapsys_fire_and_eq1_m3() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_src = gapsys_thrombin_fep();
    let fep_data = fep::load(&fep_src, &top).unwrap();
    let loaded = qdyn::Loaded {
        top,
        fep: Some(fep_data),
    };

    let inp = input::parse(
        "\
[MD]
steps                     500
stepsize                  2.0
temperature               1.0
bath_coupling             10.0
random_seed               2924
initial_temperature       1.0
minimize                  on
minimize_method           FIRE
max_minimize_steps        1000
constrain_solvent         on
constrain_hydrogens       on
separate_scaling          on
lrf                       on

[cut-offs]
solute_solvent            10.0
solute_solute             10.0
solvent_solvent           10.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              20

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0
charge_correction         off

[intervals]
output                    100
non_bond                  25
energy                    0
trajectory                0

[files]
topology                  system.top
fep                       system.fep
final                     final.re

[lambdas]
0.500 0.500

[sequence_restraints]
4806   4909   10.0 0  0

[distance_restraints]
4806 4858 0.0 0.1 1.5 0
4807 4859 0.0 0.1 1.5 0
4808 4860 0.0 0.1 1.5 0
4809 4861 0.0 0.1 1.5 0
4810 4862 0.0 0.1 1.5 0
4811 4863 0.0 0.1 1.5 0
4812 4864 0.0 0.1 1.5 0
4813 4865 0.0 0.1 1.5 0
4814 4866 0.0 0.1 1.5 0
4815 4867 0.0 0.1 1.5 0
4816 4868 0.0 0.1 1.5 0
4817 4869 0.0 0.1 1.5 0
4818 4870 0.0 0.1 1.5 0
4819 4871 0.0 0.1 1.5 0
4820 4872 0.0 0.1 1.5 0
4821 4873 0.0 0.1 1.5 0
4822 4874 0.0 0.1 1.5 0
4823 4875 0.0 0.1 1.5 0
4824 4876 0.0 0.1 1.5 0
4825 4877 0.0 0.1 1.5 0
4826 4878 0.0 0.1 1.5 0
4827 4879 0.0 0.1 1.5 0
4828 4880 0.0 0.1 1.5 0
4829 4881 0.0 0.1 1.5 0
4830 4882 0.0 0.1 1.5 0
4831 4883 0.0 0.1 1.5 0
",
    )
    .unwrap();

    let mut log = Vec::new();
    let fin = qdyn::run_loaded_configured(
        &inp,
        &loaded,
        qdyn::Start::Topology,
        &qdyn::Outputs::default(),
        |_| {},
        &mut log,
        |sys| {
            sys.set_metal(true)?;
            Ok(())
        },
    )
    .unwrap();
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("Metal mode:"), "M3: Metal inactive");
    let (rejected, converged, epot, fmax, dt) = parse_phase2_summary(&log);
    let hot = log.matches("WARNING: hot atom ").count();
    assert!(
        (0.0..20.0).contains(&fmax),
        "M3: projected max force out of range: {fmax}"
    );
    assert!(dt.is_finite() && dt >= 0.01, "M3: final dt collapsed: {dt}");
    assert!(
        log.contains("Metal GPU-resident steps: 500 of 500; rollbacks: 0"),
        "M3: expected 500/500 GPU-resident steps with 0 rollbacks:\n{log}"
    );
    assert_eq!(hot, 0, "M3: unexpected hot-atom warnings ({hot})");
    assert!(
        fin.state
            .x
            .iter()
            .chain(&fin.state.v)
            .all(|a| a.is_finite())
    );
    assert!(fin.summary.final_tfree.is_finite());
    assert!(
        fin.energies
            .totals(&fin.system.lambdas)
            .potential
            .is_finite()
    );
    println!(
        "M3 [thrombin 7897 atoms]: rejected_phase1={rejected} converged={converged} p2_epot={epot:.2} p2_fmax={fmax:.4} p2_dt={dt:.4} final_tfree={:.4} final_epot={:.2} GPU=500/500 rollbacks=0 hot={hot}",
        fin.summary.final_tfree,
        fin.energies.totals(&fin.system.lambdas).potential
    );
}
