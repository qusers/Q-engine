//! G7 I1 (docs/qgpu-features.md): QGPU `.inp` input compatibility tests.
//!
//! Fixture-free: verifies literal `.inp` inputs derived from QGPU's `Config`
//! (`cd32f09f`, `python/src/qgpu/config.py`) and `InpParser`
//! (`common/src/inp_parser.cpp`), including T14/T15 templates, hyphen and
//! underscore spellings of keys and sections, `[foreign_lambdas]` /
//! `[foreign_rest]` with `energy 0` and without the source state-2 weight,
//! and explicit rejection of `thermostat langevin` while PR #40 is parked.

use rustfep::fep;
use rustfep::input::{self, ConstraintAlgorithm, ConstraintRules, Thermostat};
use rustfep::md::System;
use rustfep::topology::{
    AtomType, Bond, BondType, Boundary, ChargeGroup, MAX_NBR_RANGE, Residue, Topology,
};

/// Literal T14-style `.inp` derived from QGPU's `Config._sections()` at `cd32f09f`.
const QGPU_T14_TEMPLATE: &str = "\
[md]
steps                     25000
stepsize                  2.0
temperature               298.0
thermostat                berendsen
bath_coupling             10.0
random_seed               2924
initial_temperature       1.0
lrf                       on
hmr                       off
hmr_target_mass           3.024
constrain_solvent         on
constrain_solute          off
constrain_hydrogens       on
separate_scaling          on
constraint_algorithm      lincs settle

[cut-offs]
solute_solute             10.0
solvent_solvent           10.0
solute_solvent            10.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_radius              0.85
exclude_bonded            off
shell_force               10.0

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0
charge_correction         on

[intervals]
non_bond                  10
output                    1000
energy                    10
trajectory                0

[files]
topology                  dualtop.top
fep                       FEP1.fep
energy                    md_0500_0500.en
final                     md_0500_0500.re

[lambdas]
0.5 0.5

[sequence_restraints]
1 42 1.0 0 1

[distance_restraints]
1 22 0.0 0.5 0.5 0
";

/// Literal T15-style `.inp` with Berendsen, HMR, REST2, and foreign targets.
const QGPU_T15_UNDERSCORE: &str = "\
[md]
steps                     500
stepsize                  2.0
temperature               298.0
thermostat                berendsen
bath_coupling             10.0
langevin_friction         10.0
langevin_seed             2924
random_seed               2924
initial_temperature       298.0
lrf                       on
hmr                       on
hmr_target_mass           3.024
rest_scale                0.8
constrain_solvent         on
constrain_solute          off
constrain_hydrogens       on
separate_scaling          on
constraint_algorithm      lincs settle

[cut-offs]
solute_solute             10.0
solvent_solvent           10.0
solute_solvent            10.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_radius              0.85
exclude_bonded            off
shell_force               10.0

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0
charge_correction         on

[intervals]
non_bond                  12
output                    100
energy                    10
trajectory                50

[trajectory_atoms]
not excluded

[files]
topology                  dualtop.top
fep                       FEP1.fep
energy                    window_0.en
trajectory                window_0.dcd
final                     window_0.re

[lambdas]
0.999999 0.000001

[foreign_lambdas]
0.000002
0.0

[foreign_rest]
0.64
1.0

[sequence_restraints]
1 42 1.0 0 1

[atom_restraints]
1 0.0 0.0 0.0 5.0 5.0 5.0 0

[distance_restraints]
1 22 0.0 0.5 0.5 0

[angle_restraints]
1 2 3 109.5 10.0 0

[wall_restraints]
1 42 15.0 2.0 1.0 1.0 0
";

/// The same T15-style input using QGPU's hyphen spellings and single-line
/// `[foreign-lambdas]` / `[foreign-rest]`.
const QGPU_T15_HYPHEN: &str = "\
[md]
steps                     500
stepsize                  2.0
temperature               298.0
thermostat                berendsen
bath-coupling             10.0
langevin-friction         10.0
langevin-seed             2924
random-seed               2924
initial-temperature       298.0
lrf                       on
hmr                       on
hmr-target-mass           3.024
rest-scale                0.8
constrain-solvent         on
constrain-solute          off
constrain-hydrogens       on
separate-scaling          on
constraint-algorithm      lincs settle

[cut_offs]
solute-solute             10.0
solvent-solvent           10.0
solute-solvent            10.0
q-atom                    99.0
lrf                       99.0

[sphere]
shell-radius              0.85
exclude-bonded            off
shell-force               10.0

[solvent]
radial-force              60.0
polarization              on
polarisation-force        20.0
charge-correction         on

[intervals]
non-bond                  12
output                    100
energy                    10
trajectory                50

[trajectory-atoms]
not excluded

[files]
topology                  dualtop.top
fep                       FEP1.fep
energy                    window_0.en
trajectory                window_0.dcd
final                     window_0.re

[lambdas]
0.999999 0.000001

[foreign-lambdas]
0.000002 0.0

[foreign-rest]
0.64 1.0

[sequence-restraints]
1 42 1.0 0 1

[atom-restraints]
1 0.0 0.0 0.0 5.0 5.0 5.0 0

[distance-restraints]
1 22 0.0 0.5 0.5 0

[angle-restraints]
1 2 3 109.5 10.0 0

[wall-restraints]
1 42 15.0 2.0 1.0 1.0 0
";

#[test]
fn qgpu_config_t14_and_t15_templates_parse_identically() {
    let t14 = input::parse(QGPU_T14_TEMPLATE).expect("T14 template should parse");
    assert_eq!(t14.nsteps, 25000);
    assert_eq!(t14.temp0, 298.0);
    assert_eq!(t14.thermostat, Thermostat::Berendsen);
    assert_eq!(t14.langevin_friction, 100.0);
    assert_eq!(t14.langevin_seed, 2924);
    assert_eq!(t14.iseed, 2924);
    assert_eq!(t14.tmaxw, 1.0);
    assert!(t14.has_initial_temperature);
    assert!(t14.use_lrf);
    assert!(!t14.hmr);
    assert_eq!(t14.hmr_target_mass, 3.024);
    assert_eq!(t14.rest_scale, None);
    assert_eq!(t14.constraint_rules, ConstraintRules::Dev);
    assert_eq!(t14.solute_constraint, ConstraintAlgorithm::Lincs);
    assert_eq!(t14.solvent_constraint, ConstraintAlgorithm::Settle);
    assert!(t14.shake_solvent && !t14.shake_solute && t14.shake_hydrogens);
    assert!(t14.separate_scaling);
    assert_eq!(t14.lambdas, vec![0.5, 0.5]);
    assert_eq!(t14.sequence_restraints.len(), 1);
    assert_eq!(t14.distance_restraints.len(), 1);
    assert_eq!(t14.fk_wsphere, Some(60.0));
    assert_eq!(t14.fkwpol, Some(20.0));

    let t15 = input::parse(QGPU_T15_UNDERSCORE).expect("T15 template should parse");
    assert_eq!(t15.thermostat, Thermostat::Berendsen);
    assert_eq!(t15.langevin_friction, 10.0);
    assert_eq!(t15.langevin_seed, 2924);
    assert!(t15.hmr);
    assert_eq!(t15.hmr_target_mass, 3.024);
    assert_eq!(t15.rest_scale, Some(0.8));
    assert_eq!(t15.foreign_lambdas, vec![0.000002, 0.0]);
    assert_eq!(t15.foreign_rest, vec![0.64, 1.0]);
    assert_eq!(t15.nb_cycle, 12);
    assert_eq!(t15.trajectory_mask, vec!["not excluded"]);

    let langevin = QGPU_T15_UNDERSCORE.replace(
        "thermostat                berendsen",
        "thermostat                langevin",
    );
    let err = input::parse(&langevin)
        .expect_err("langevin thermostat must be rejected while #40 is parked");
    assert!(err.0.contains("PR #40"), "got {:?}", err.0);

    for bad_friction in ["0.0", "-1.0"] {
        let bad = QGPU_T15_UNDERSCORE.replace(
            "langevin_friction         10.0",
            &format!("langevin_friction         {bad_friction}"),
        );
        let err = input::parse(&bad).expect_err("non-positive langevin_friction must fail");
        assert!(err.0.contains("langevin_friction"), "got {:?}", err.0);
    }

    // Explicit initial_temperature 0.0 with random_seed 0 preserves has_initial_temperature.
    let zero_init = "\
[MD]
steps 1
stepsize 1.0
temperature 300.0
random_seed 0
initial_temperature 0.0
[files]
topology sys.top
restart start.re
final final.re
";
    let q0 = input::parse(zero_init).expect("initial_temperature 0.0 with restart should parse");
    assert!(q0.has_initial_temperature);
    assert_eq!(q0.tmaxw, 0.0);
}

#[test]
fn hyphen_and_underscore_spellings_match_qgpu() {
    let under = input::parse(QGPU_T15_UNDERSCORE).expect("underscore T15 input");
    let hyphen = input::parse(QGPU_T15_HYPHEN).expect("hyphen T15 input");
    assert_eq!(hyphen, under);

    // Q main legacy shake-* hyphen spellings.
    let shake_main = "\
[MD]
steps                     10
stepsize                  1.0
temperature               300.0
bath-coupling             10.0
random-seed               7
initial-temperature       300.0
shake-solvent             off
shake-solute              on
shake-hydrogens           on

[files]
topology                  sys.top
final                     final.re
";
    let q = input::parse(shake_main).expect("shake-* hyphen input");
    assert_eq!(q.constraint_rules, ConstraintRules::Main);
    assert!(!q.shake_solvent && q.shake_solute && q.shake_hydrogens);

    // Conflicting underscore + hyphen keys/sections are rejected.
    let conflicts: &[(&str, &str)] = &[
        (
            "rest_scale                0.8\nrest-scale                0.8\n",
            "specify only rest_scale",
        ),
        (
            "constrain_solvent         on\nconstrain-solvent         on\n",
            "specify only constrain_solvent",
        ),
        (
            "constraint_algorithm      lincs settle\nconstraint-algorithm      lincs settle\n",
            "specify only constraint_algorithm",
        ),
    ];
    for (extra, expected) in conflicts {
        let txt = format!(
            "[MD]\nsteps 10\nstepsize 1.0\ntemperature 300.0\n\
             random_seed 1\ninitial_temperature 300.0\n{extra}\n\
             [files]\ntopology sys.top\nfinal final.re\n"
        );
        let err = input::parse(&txt).expect_err("conflicting spelling must fail");
        assert!(
            err.0.contains(expected),
            "got {:?}, want {expected:?}",
            err.0
        );
    }
    let dup_sections = "\
[MD]
steps 10
stepsize 1.0
temperature 300.0
random_seed 1
initial_temperature 300.0
[files]
topology sys.top
fep sys.fep
final final.re
[lambdas]
0.5 0.5
[foreign_lambdas]
0.0
[foreign-lambdas]
1.0
";
    let err = input::parse(dup_sections).expect_err("both foreign_lambdas and foreign-lambdas");
    assert!(err.0.contains("foreign_lambdas"), "got {:?}", err.0);
}

fn minimal_gapsys_system() -> (Topology, fep::Fep) {
    let atype = |name: &str, mass: f64, a: f64, b: f64| AtomType {
        mass,
        avdw: [a, a, 0.5 * a],
        bvdw: [b, b, 0.5 * b],
        name: name.into(),
        sybyl: String::new(),
    };
    let top = Topology {
        version: 5.06,
        title: String::new(),
        date: String::new(),
        pdb_file: String::new(),
        lib_files: String::new(),
        forcefield: String::new(),
        prm_file: String::new(),
        ff_type: 1,
        nat_pro: 4,
        nat_solute: 4,
        xtop: vec![0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 3.5, 1.2, 0.0, 4.9, 1.2, 0.0],
        iac: vec![1, 2, 1, 2],
        bonds: vec![Bond { i: 1, j: 2, cod: 1 }, Bond { i: 3, j: 4, cod: 1 }],
        nbonds_solute: 2,
        bond_types: vec![BondType {
            fk: 200.0,
            bnd0: 1.5,
            sybyl: String::new(),
        }],
        angles: Vec::new(),
        nangles_solute: 0,
        angle_types: Vec::new(),
        torsions: Vec::new(),
        ntors_solute: 0,
        torsion_types: Vec::new(),
        impropers: Vec::new(),
        nimps_solute: 0,
        imp_type: 1,
        improper_types: Vec::new(),
        crg: vec![0.2, -0.2, 0.1, -0.1],
        charge_groups: vec![
            ChargeGroup {
                iswitch: 1,
                first: 1,
                last: 2,
            },
            ChargeGroup {
                iswitch: 3,
                first: 3,
                last: 4,
            },
        ],
        ncgp_solute: 2,
        iuse_switch_atom: 1,
        cgpatom: vec![1, 2, 3, 4],
        ivdw_rule: 2,
        el14_scale: 0.5,
        coulomb_constant: 332.0,
        atom_types: vec![atype("C", 12.011, 1.8, 0.1), atype("H", 1.008, 1.2, 0.05)],
        lj2: vec![],
        n14nbrs: 0,
        nexnbrs: 2,
        list14: vec![[false; MAX_NBR_RANGE]; 4],
        list14long: Vec::new(),
        listex: {
            let mut ex = vec![[false; MAX_NBR_RANGE]; 4];
            ex[0][0] = true;
            ex[2][0] = true;
            ex
        },
        listexlong: Vec::new(),
        residues: vec![
            Residue {
                start: 1,
                name: "LIG".into(),
            },
            Residue {
                start: 3,
                name: "PRO".into(),
            },
        ],
        nres_solute: 2,
        istart_mol: vec![1, 3],
        solvent_type: 0,
        boundary: Boundary::Sphere {
            rexcl_i: Some(18.0),
            rexcl_o: 20.0,
            rwat: 20.0,
            xpcent: [0.0; 3],
            xwcent: [0.0; 3],
            nexats: 0,
            nexwat: 0,
            excl: vec![false; 4],
        },
        heavy: vec![true, false, true, false],
    };
    let fep_text = "\
[FEP]
states 2
softcore_method gapsys
softcore_use_max_potential off

[atoms]
1 1
2 2

[atom_types]
QC  1.8 0.1  1.8 0.1  1.8 0.1  12.011
QH  1.2 0.05 1.2 0.05 1.2 0.05  1.008
DUM 0.0 0.0  0.0 0.0  0.0 0.0   1.008

[change_atoms]
1 QC QC
2 QH DUM

[change_charges]
1  0.2  0.0
2 -0.2  0.0

[softcore]
1 0 0
2 1 0
";
    let f = fep::load(fep_text, &top).expect("minimal Gapsys FEP");
    (top, f)
}

#[test]
fn foreign_lambdas_without_source_and_with_energy_zero() {
    let (top, f) = minimal_gapsys_system();
    // 1. energy = 0 with [foreign_lambdas] and [foreign_rest], source 0.25 not listed.
    let txt_e0 = "\
[MD]
steps                     4
stepsize                  1.0
temperature               300.0
random_seed               11
initial_temperature       300.0
constrain_solvent         off
constrain_solute          off
constrain_hydrogens       off
rest_scale                0.8

[intervals]
output                    10
energy                    0

[files]
topology                  sys.top
fep                       sys.fep
final                     final.re

[lambdas]
0.75 0.25

[foreign_lambdas]
0.0 0.5

[foreign_rest]
1.0 0.64
";
    let inp0 = input::parse(txt_e0).expect("energy=0 with foreign_lambdas should parse");
    assert!(inp0.iene_cycle < 0);
    assert_eq!(inp0.foreign_lambdas, vec![0.0, 0.5]);
    assert_eq!(inp0.foreign_rest, vec![1.0, 0.64]);

    let mut sys = System::try_new(&top, Some(&f), &inp0).expect("System::try_new without source");
    let mut x = top.xtop.clone();
    let mut v = vec![0.0; x.len()];
    // Steps 0 and 1 with energy=0 must NOT compute per-step foreign work.
    let (e_step0, _) = sys.step(0, &mut x, &mut v).unwrap();
    assert!(e_step0.foreign.is_none());
    let (e_step1, _) = sys.step(1, &mut x, &mut v).unwrap();
    assert!(e_step1.foreign.is_none());

    // Final foreign_row still works and matches direct hamiltonian_at_rest.
    sys.make_pair_lists(&x);
    let (e_fin, _) = sys.pot_energy(4, &x);
    let row = sys.foreign_row(4, &x, &e_fin).unwrap();
    let src_h = e_fin.totals(&sys.lambdas).potential;
    for (k, (&tgt, &tr)) in inp0
        .foreign_lambdas
        .iter()
        .zip(&inp0.foreign_rest)
        .enumerate()
    {
        let direct = sys.hamiltonian_at_rest(4, &x, tgt, tr).unwrap() - src_h;
        assert!(
            (row.work[k] - direct).abs() < 1.0e-10,
            "target {k}: correction {:e} vs direct {:e}",
            row.work[k],
            direct
        );
    }
}
