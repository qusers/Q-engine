//! Integration tests for hydrogen mass repartitioning (item G2 of
//! docs/qgpu-features.md; criteria H1, H2 and N0).
//!
//! Fixture-free: builds a small CH4 + 1 TIP3P water sphere (and periodic box)
//! in memory so every test runs without `reference/system`.

use rustfep::hmr::DEFAULT_TARGET_MASS;
use rustfep::input::{self, QdynInput};
use rustfep::md::{BOLTZ, Fire, System};
use rustfep::qdyn::{self, Loaded, Outputs, Start};
use rustfep::topology::{self, Boundary, Topology};

const METHANE_WATER_TOP: &str = "\
Q topology file
TITLE     methane-water-hmr
DATE      2026-12-09
VERSION   5.01
FF_TYPE   1
END
8 5 Total no. of atoms, no. of solute atoms
0.0000 0.0000 0.0000
0.6293 0.6293 0.6293
0.6293 -0.6293 -0.6293
-0.6293 0.6293 -0.6293
-0.6293 -0.6293 0.6293
5.0000 0.0000 0.0000
5.75695 0.58588 0.0000
4.24305 0.58588 0.0000
8 No. of integer atom codes
1 2 2 2 2 3 4 4
7 4 No. of bonds, no. of solute bonds
1 2 1  1 3 1  1 4 1  1 5 1
7 8 3  6 7 2  6 8 2
3 No. of bond codes
1 680.0 1.0900 C-H
2 900.0 0.9572 O-H
3 900.0 1.5139 H-H
1 0 No. of angles, no. of solute angles
7 6 8 1
1 No. of angle codes
1 110.0 104.52
0 0 No. of torsions, no. of solute torsions
0 No. of torsion codes
0 0 No. of impropers, no. of solute impropers
0 1 No. of improper codes, imp_type
8 No. of atomic charges
0.0 0.0 0.0 0.0 0.0 -0.834 0.417 0.417
2 1 1 No. of charge groups, solute, use_switch_atom
5 1
1 2 3 4 5
3 6
6 7 8
4 No. of atom types
2 vdW combination rule
0.5 332.0 Electrostatic 1-4 scaling factor, Coulomb constant
Masses:
12.011 1.008 15.9994 1.008
R* normal:
1.908 1.487 1.7683 0.0
epsilon normal:
0.1094 0.0157 0.1521 0.0
R* polar:
1.908 1.487 1.7683 0.0
epsilon polar:
0.1094 0.0157 0.1521 0.0
R* 1-4:
1.908 1.487 1.7683 0.0
epsilon 1-4:
0.0547 0.00785 0.07605 0.0
0 No. of type-2 vdW interactions
0 No. of 1-4 neighbours
00000000000000000000000000000000000000000000000000000000000000000000000000000000
000000000000000000000000000000000000000000000
0 No. of long 1-4 neighbours
10 No. of excluded neighbours
11110000000000000000000001110000000000000000000000110000000000000000000000010000
000000000000000000000000000000000000000000000
0 No. of long exclusions
2 1 No. of residues, solute residues
1 6
Residue names:
CH4  HOH
2 No. of molecules
1 6
Atom type names:
C        HC       OW       HW
SYBYL types:
C.3   H     O.3   H
0 Solvent type (SPC)
20.0 20.0 Exclusion radius, solvent radius
0.0 0.0 0.0 Solute centre
0.0 0.0 0.0 Solvent centre
0 0 No. of excluded atoms, excluded waters
FFFFFFFF
";

fn methane_water_top() -> Topology {
    let top = topology::parse(METHANE_WATER_TOP).expect("minimal methane+water topology");
    assert_eq!((top.nat_pro, top.nat_solute), (8, 5));
    assert_eq!(top.listex[0][..4], [true; 4]);
    assert_eq!(top.listex[1][..3], [true; 3]);
    assert_eq!(top.listex[2][..2], [true; 2]);
    assert!(top.listex[3][0]);
    assert_eq!(top.listex[4], [false; 25]);
    top
}

fn sphere_inp(extra_md: &str, extra_sections: &str) -> String {
    format!(
        "[MD]
steps                     10
stepsize                  2.0
temperature               300.0
bath_coupling             100.0
random_seed               7
initial_temperature       300.0
{extra_md}
[cut-offs]
solute_solute             10.0
solvent_solvent           10.0
solute_solvent            10.0

[sphere]
shell_radius              0.85
shell_force               10.0

[solvent]
polarization              off

[intervals]
non_bond                  5
output                    5
energy                    2

[files]
topology                  system.top
final                     final.re
energy                    run.en
{extra_sections}"
    )
}

fn parse_md(extra_md: &str) -> Result<QdynInput, String> {
    input::parse(&sphere_inp(extra_md, "")).map_err(|e| e.to_string())
}

fn strip_timing(log: &str) -> String {
    log.lines()
        .filter(|l| !l.starts_with("MD loop:"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn input_parsing_and_rejections() {
    let q = parse_md("").unwrap();
    assert!(!q.hmr);
    assert_eq!(q.hmr_target_mass, DEFAULT_TARGET_MASS);

    let q = parse_md("hmr                       on\nhmr_target_mass           2.5\n").unwrap();
    assert!(q.hmr);
    assert_eq!(q.hmr_target_mass, 2.5);

    let q = parse_md("hmr                       true\nhmr-target-mass           3.5\n").unwrap();
    assert!(q.hmr);
    assert_eq!(q.hmr_target_mass, 3.5);

    for off in ["off", "OFF", "0", "false", "no"] {
        let q = parse_md(&format!("hmr                       {off}\n")).unwrap();
        assert!(!q.hmr, "expected false for {off}");
    }

    for (bad, why) in [
        ("hmr                       maybe\n", "hmr must be on or off"),
        (
            "hmr_target_mass           3.0\nhmr-target-mass           3.0\n",
            "specify only hmr_target_mass",
        ),
        ("hmr_target_mass           0.0\n", "must be finite and > 0"),
        ("hmr-target-mass           -2.0\n", "must be finite and > 0"),
        ("hmr_target_mass           abc\n", "invalid hmr_target_mass"),
    ] {
        let err = parse_md(bad).unwrap_err();
        assert!(err.contains(why), "{bad:?}: got {err}");
    }
}

#[test]
fn hmr_rejects_metal_before_device_setup() {
    let top = methane_water_top();
    let inp = parse_md("hmr                       on\n").unwrap();
    let mut sys = System::try_new(&top, None, &inp).unwrap();
    assert!(sys.set_metal(true).unwrap_err().contains("HMR"));
    sys.set_metal(false).unwrap();
}

/// Every consumer in `System` (integrator `winv`, SHAKE, LINCS, SETTLE,
/// temperature, initial velocities + COM removal, sequence restraints and run
/// log) reads the single HMR mass vector when `hmr on`.
#[test]
fn consumers_all_use_hmr_masses() {
    let top = methane_water_top();
    let expected_mass = [3.947, 3.024, 3.024, 3.024, 3.024, 15.9994, 1.008, 1.008];

    // Q dev constraint rules (LINCS solute + SETTLE solvent) + sequence COM restraint.
    let inp_dev = input::parse(&sphere_inp(
        "constrain_solvent         on\n\
         constrain_hydrogens       on\n\
         hmr                       on\n",
        "\n[sequence_restraints]\n1 5 10.0 1 2\n",
    ))
    .unwrap();
    let mut sys = System::try_new(&top, None, &inp_dev).unwrap();

    for (i, (&got, &want)) in sys.mass.iter().zip(&expected_mass).enumerate() {
        assert!((got - want).abs() <= 1.0e-12, "mass[{i}]: {got} != {want}");
        assert_eq!(sys.shake.winv[i], (1.0 / got) as f32);
        assert_eq!(sys.restraints.mass[i], got);
    }

    // LINCS uses the HMR inverse masses (f64 promoted from f32 winv).
    let lincs = sys.constraints.lincs.as_ref().expect("LINCS active");
    for (i, &w) in sys.shake.winv.iter().enumerate() {
        assert_eq!(lincs.inverse_mass[i], f64::from(w));
    }

    // SETTLE keeps the unmodified water masses.
    let settle = sys.constraints.settle.as_ref().expect("SETTLE active");
    assert!((settle.mass_o - 1.0 / f64::from((1.0 / 15.9994f64) as f32)).abs() <= 1.0e-12);
    assert!((settle.mass_h - 1.0 / f64::from((1.0 / 1.008f64) as f32)).abs() <= 1.0e-12);

    // Temperature uses the HMR masses: v = [1, 0, 0] on solute H1 alone ->
    // Ekin = 0.5 * 3.024 = 1.512 kcal/mol (raw mass would give 0.504).
    let mut v = vec![0.0; 3 * top.nat_pro];
    v[3] = 1.0;
    let temps = sys.temperature(&mut v);
    let kin = temps.kinetic;
    assert!((kin - 1.512).abs() <= 1.0e-12, "kinetic={kin}");
    let want_tfree = 2.0 * 1.512 / f64::from(BOLTZ) / f64::from(sys.shake.ndegfree as f32);
    assert!((temps.tfree - want_tfree).abs() <= 1.0e-12);

    // Initial velocities + stop_cm_translation zero the HMR momentum.
    let mut x = top.xtop.clone();
    let (v0, _) = sys.startup(&mut x, 12345, 300.0).unwrap();
    for c in 0..3 {
        let p_hmr: f64 = (0..top.nat_pro).map(|i| sys.mass[i] * v0[3 * i + c]).sum();
        assert!(p_hmr.abs() <= 1.0e-12, "HMR COM momentum[{c}] = {p_hmr}");
    }

    // Sequence restraint (mode 2 = COM) uses HMR masses: displacing H1 by +0.5 A
    // shifts the CH4 COM by 0.5 * 3.024 / 16.043 (3x larger than raw mass).
    let mut x_disp = top.xtop.clone();
    x_disp[3] += 0.5;
    let mut d = vec![0.0; x_disp.len()];
    let re = sys.input_restraints.energy(&[], &x_disp, &mut d);
    let dr_hmr = 0.5 * 3.024 / 16.043;
    let want_e = 0.5 * 10.0 * dr_hmr * dr_hmr;
    assert!(
        (re.protein - want_e).abs() <= 1.0e-12,
        "sequence COM energy: {} vs {want_e}",
        re.protein
    );

    // Main's corrected centre gradient must distribute the spring by
    // the same HMR masses used for the centre and sum to the net force.
    for (i, &mass) in expected_mass[..5].iter().enumerate() {
        let expected = 10.0 * dr_hmr * mass / 16.043;
        assert!((d[3 * i] - expected).abs() < 1.0e-12);
    }

    // Full qdyn run with SHAKE (Q main rules) at 4 fs and HMR log echo.
    let inp_shake = input::parse(&sphere_inp(
        "stepsize                  4.0\n\
         shake_solvent             on\n\
         shake_hydrogens           on\n\
         hmr                       on\n",
        "",
    ))
    .unwrap();
    let loaded = Loaded {
        top: top.clone(),
        fep: None,
    };
    let mut log = Vec::new();
    let fin = qdyn::run_loaded(
        &inp_shake,
        &loaded,
        Start::Topology,
        &Outputs::default(),
        |_| {},
        &mut log,
    )
    .unwrap();
    let log = String::from_utf8(log).unwrap();
    assert!(
        log.contains(
            "HMR enabled! Target hydrogen mass: 3.024 amu. \
             Repartitioned solute hydrogens: 4. Heavy atoms kept heavier: 0"
        ),
        "missing HMR echo in log:\n{log}"
    );
    assert!(fin.temperatures.tfree.is_finite());
    assert!(fin.energies.totals(&[]).potential.is_finite());
}

/// N0: `hmr off` (and omitting `hmr`) produce byte-identical outputs and logs
/// with zero HMR lines, in both exact mode and fast mode.
#[test]
fn n0_hmr_off_is_byte_identical_and_silent() {
    let top = methane_water_top();
    let loaded = Loaded {
        top: top.clone(),
        fep: None,
    };
    let inp_plain = input::parse(&sphere_inp(
        "shake_solvent             on\nshake_hydrogens           on\n",
        "",
    ))
    .unwrap();
    let inp_off = input::parse(&sphere_inp(
        "shake_solvent             on\n\
         shake_hydrogens           on\n\
         hmr                       off\n\
         hmr_target_mass           2.5\n",
        "",
    ))
    .unwrap();

    let mut log_a = Vec::new();
    let mut log_b = Vec::new();
    let fin_a = qdyn::run_loaded(
        &inp_plain,
        &loaded,
        Start::Topology,
        &Outputs::default(),
        |_| {},
        &mut log_a,
    )
    .unwrap();
    let fin_b = qdyn::run_loaded(
        &inp_off,
        &loaded,
        Start::Topology,
        &Outputs::default(),
        |_| {},
        &mut log_b,
    )
    .unwrap();
    let log_a = String::from_utf8(log_a).unwrap();
    let log_b = String::from_utf8(log_b).unwrap();
    assert!(!log_a.contains("HMR"));
    assert!(!log_b.contains("HMR"));
    assert_eq!(strip_timing(&log_a), strip_timing(&log_b));
    assert_eq!(fin_a.state, fin_b.state);

    // Check both exact and fast modes bit for bit.
    for fast in [false, true] {
        let mut sys_a = System::try_new(&top, None, &inp_plain).unwrap();
        let mut sys_b = System::try_new(&top, None, &inp_off).unwrap();
        sys_a.set_fast(fast);
        sys_b.set_fast(fast);
        let (mut xa, mut xb) = (top.xtop.clone(), top.xtop.clone());
        let (mut va, _) = sys_a.startup(&mut xa, 7, 300.0).unwrap();
        let (mut vb, _) = sys_b.startup(&mut xb, 7, 300.0).unwrap();
        sys_a.temperature(&mut va);
        sys_b.temperature(&mut vb);
        for istep in 0..10 {
            let (ea, ta) = sys_a.step(istep, &mut xa, &mut va).unwrap();
            let (eb, tb) = sys_b.step(istep, &mut xb, &mut vb).unwrap();
            assert_eq!(
                ea.totals(&[]).potential.to_bits(),
                eb.totals(&[]).potential.to_bits(),
                "fast={fast} step={istep}"
            );
            assert_eq!(ta.tfree.to_bits(), tb.tfree.to_bits());
        }
        assert!(xa.iter().zip(&xb).all(|(u, v)| u.to_bits() == v.to_bits()));
        assert!(va.iter().zip(&vb).all(|(u, v)| u.to_bits() == v.to_bits()));
    }
}

/// HMR works cleanly with FIRE minimisation (using the HMR inverse masses
/// consistently with LINCS/SETTLE and the constraint projector) and with
/// periodic-boundary box routines (`put_back_in_box` / `mol_mass`).
#[test]
fn hmr_runs_with_fire_and_pbc() {
    let top = methane_water_top();
    let inp_fire = input::parse(&sphere_inp(
        "constrain_solvent         on\n\
         constrain_hydrogens       on\n\
         hmr                       on\n\
         minimize                  on\n\
         minimize_method           FIRE\n\
         max_minimize_steps        5\n",
        "",
    ))
    .unwrap();
    let mut sys = System::try_new(&top, None, &inp_fire).unwrap();
    let mut x = top.xtop.clone();
    let mut v = vec![0.0; x.len()];
    let mut lines = Vec::new();
    sys.fire_minimize(&mut x, &mut v, &Fire::from_input(&inp_fire), &mut lines)
        .unwrap();
    assert!(!lines.is_empty());
    assert!(x.iter().all(|c| c.is_finite()));

    let mut pbc_top = top;
    pbc_top.boundary = Boundary::Periodic {
        boxlength: [25.0, 25.0, 25.0],
        boxcenter: [0.0, 0.0, 0.0],
    };
    let inp_pbc = input::parse(
        "[PBC]
rigid_box_center          on
put_solute_back_in_box    on
put_solvent_back_in_box   on

[MD]
steps                     5
stepsize                  4.0
temperature               300.0
bath_coupling             100.0
random_seed               11
initial_temperature       300.0
shake_solvent             on
shake_hydrogens           on
hmr                       on

[cut-offs]
solute_solute             10.0
solvent_solvent           10.0
solute_solvent            10.0

[intervals]
non_bond                  5
output                    5

[files]
topology                  system.top
final                     final.re
",
    )
    .unwrap();
    let mut pbc_sys = System::try_new(&pbc_top, None, &inp_pbc).unwrap();
    assert!((pbc_sys.mass[0] - 3.947).abs() <= 1.0e-12);
    // With rigid_box_center on, the box x-range stays [-12.5, 12.5].
    // Shift methane to x_C = 12.44 and displace H1 by +0.5 A:
    //   raw COM_x = 12.44 + 0.5 * 1.008 / 16.043 = 12.4714 < 12.5 (no wrap)
    //   HMR COM_x = 12.44 + 0.5 * 3.024 / 16.043 = 12.5342 > 12.5 (wraps by -25 A)
    let mut x_com = pbc_top.xtop.clone();
    for i in 0..5 {
        x_com[3 * i] += 12.44;
    }
    x_com[3] += 0.5;
    pbc_sys.put_back_in_box(&mut x_com);
    let x0 = x_com[0];
    assert!((x0 - (12.44 - 25.0)).abs() <= 1.0e-12, "x0={x0}");

    let mut x = pbc_top.xtop.clone();
    // Shift methane outside the rigid box to exercise put_back_in_box inside step(0).
    for i in 0..5 {
        x[3 * i] += 26.0;
    }
    let (mut v, _) = pbc_sys.startup(&mut x, 11, 300.0).unwrap();
    pbc_sys.temperature(&mut v);
    pbc_sys.step(0, &mut x, &mut v).unwrap();
    assert!(x.iter().all(|c| c.is_finite()));
    assert!(x[0].abs() < 12.5, "wrapped x[0]={}", x[0]);
}

/// LINCS failures report both the 1-based constraint index and the 1-based atom
/// numbers of the failing bond, while remaining silent on success.
#[test]
fn lincs_failure_reports_atoms() {
    let top = methane_water_top();
    let inp = input::parse(&sphere_inp(
        "constrain_solvent         on\n\
         constrain_hydrogens       on\n\
         hmr                       on\n",
        "",
    ))
    .unwrap();
    let mut sys = System::try_new(&top, None, &inp).unwrap();
    let x_old = top.xtop.clone();
    let mut x_bad = x_old.clone();
    // Constraint 3 joins atoms 1 (C at origin) and 4 (H at (-0.6293, 0.6293, -0.6293)).
    // Displacing atom 4 by (+3, +3, 0) is orthogonal to the bond, so the linear step
    // leaves it unchanged and the rotation step fails on constraint 3.
    x_bad[9] += 3.0;
    x_bad[10] += 3.0;
    let err = sys.apply_constraints(&x_old, &mut x_bad).unwrap_err();
    assert_eq!(err, "LINCS failed for constraint 3 (atoms 1 4)");

    let lincs = sys.constraints.lincs.as_ref().unwrap();
    let with_err = lincs.failure_message(rustfep::lincs::LincsFailure {
        constraint: 2,
        error: Some(1.25e-3),
    });
    assert!(with_err.starts_with("LINCS failed for constraint 2 (atoms 1 3);"));
    assert!(with_err.contains("maximum relative error ="));

    // Q dev's oracle compares the complete error. Don't decorate failures
    // on runs that didn't ask for HMR.
    let mut plain = inp;
    plain.hmr = false;
    let mut sys = System::try_new(&top, None, &plain).unwrap();
    let mut x_bad = x_old.clone();
    x_bad[9] += 3.0;
    x_bad[10] += 3.0;
    let err = sys.apply_constraints(&x_old, &mut x_bad).unwrap_err();
    assert_eq!(err, "LINCS failed for constraint 3");
    let lincs = sys.constraints.lincs.as_ref().unwrap();
    let failure = rustfep::lincs::LincsFailure {
        constraint: 2,
        error: Some(1.25e-3),
    };
    assert_eq!(lincs.failure_message(failure), failure.message());
}
