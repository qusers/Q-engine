//! G3 (PR #146) fixture-free audit tests: FEP `[shake_constraints]`
//! semantics (offset, skipping `[change_bonds]`, `Σ λ_s d_s`, molecule
//! assignment, overwrite without duplication, bond energy kept for FEP-only
//! constraints, rebuilding with λ under SHAKE and LINCS) and improper form
//! selection by `FF_TYPE` (harmonic for GROMOS/CHARMM, periodic for AMBER,
//! Q-impropers always harmonic).

use rustfep::bonded::{BondedTerms, FF_AMBER, FF_CHARMM, FF_GROMOS};
use rustfep::fep::{self, PI_F32};
use rustfep::input;
use rustfep::md::System;
use rustfep::qbonded::{MorseState, QBonded};
use rustfep::qdyn;
use rustfep::topology;

fn two_molecule_topology(ff_type: i32) -> topology::Topology {
    // Molecule 1: atoms 1..=4 (C-H-C-H), bonds (1,2), (2,3), (3,4).
    // Molecule 2: atoms 5..=6 (C-H), bond (5,6).
    let nat_pro = 6;
    let atom_types = vec![
        topology::AtomType {
            mass: 12.011,
            avdw: [0.0; 3],
            bvdw: [0.0; 3],
            name: "C".into(),
            sybyl: "C.3".into(),
        },
        topology::AtomType {
            mass: 1.008,
            avdw: [0.0; 3],
            bvdw: [0.0; 3],
            name: "H".into(),
            sybyl: "H".into(),
        },
    ];
    let iac = vec![1, 2, 1, 2, 1, 2];
    let heavy = iac
        .iter()
        .map(|&t| atom_types[t as usize - 1].mass >= 4.0)
        .collect();
    let xtop = vec![
        0.0, 0.0, 0.0, // atom 1 (mol 1)
        1.1, 0.0, 0.0, // atom 2 (mol 1)
        2.5, 0.0, 0.0, // atom 3 (mol 1)
        3.6, 0.0, 0.0, // atom 4 (mol 1)
        0.0, 5.0, 0.0, // atom 5 (mol 2)
        1.2, 5.0, 0.0, // atom 6 (mol 2)
    ];
    let bonds: Vec<topology::Bond> = [(1, 2), (2, 3), (3, 4), (5, 6)]
        .into_iter()
        .map(|(i, j)| topology::Bond { i, j, cod: 1 })
        .collect();
    topology::Topology {
        version: 5.06,
        title: "audit".into(),
        date: String::new(),
        pdb_file: String::new(),
        lib_files: String::new(),
        forcefield: String::new(),
        prm_file: String::new(),
        ff_type,
        nat_pro,
        nat_solute: nat_pro,
        xtop,
        iac,
        nbonds_solute: bonds.len() as i32,
        bonds,
        bond_types: vec![topology::BondType {
            fk: 200.0,
            bnd0: 1.0,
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
        crg: vec![0.0; nat_pro],
        charge_groups: vec![topology::ChargeGroup {
            iswitch: 1,
            first: 1,
            last: nat_pro as i32,
        }],
        ncgp_solute: 1,
        iuse_switch_atom: 1,
        cgpatom: (1..=nat_pro as i32).collect(),
        ivdw_rule: 2,
        el14_scale: 0.5,
        coulomb_constant: 332.0,
        atom_types,
        lj2: Vec::new(),
        heavy,
        n14nbrs: 0,
        list14: vec![[false; topology::MAX_NBR_RANGE]; nat_pro],
        list14long: Vec::new(),
        nexnbrs: 0,
        listex: vec![[false; topology::MAX_NBR_RANGE]; nat_pro],
        listexlong: Vec::new(),
        residues: vec![topology::Residue {
            start: 1,
            name: "MOL".into(),
        }],
        nres_solute: 1,
        istart_mol: vec![1, 5],
        solvent_type: 0,
        boundary: topology::Boundary::Sphere {
            rexcl_o: 20.0,
            rexcl_i: None,
            rwat: 20.0,
            xpcent: [0.0; 3],
            xwcent: [0.0; 3],
            nexats: 0,
            nexwat: 0,
            excl: vec![false; nat_pro],
        },
    }
}

fn md_input(extra_md: &str, l0: f64, l1: f64) -> input::QdynInput {
    let text = format!(
        "[MD]
steps                     10
stepsize                  1.0
temperature               300.0
bath_coupling             10.0
random_seed               1
initial_temperature       300.0
{extra_md}
[files]
topology                  sys.top
fep                       sys.fep
final                     final.re
[lambdas]
{l0} {l1}
"
    );
    input::parse(&text).unwrap()
}

#[test]
fn fep_shake_constraints_parsing_offset_and_overwrite() {
    let top = two_molecule_topology(FF_GROMOS);
    // Offset = 2:
    // - Q-atoms 1..=4 map to topology atoms 3, 4, 5, 6.
    // - [change_bonds] redefines topology bond (3, 4) -> must NOT be auto-constrained.
    // - [shake_constraints]:
    //   * (4, 3) with offset 2 = topology (6, 5): coincides (reversed) with auto-constrained
    //     bond (5, 6) in molecule 2 -> overwrites without duplication, distance Σ λ_s d_s.
    //   * (1, 2) with offset 2 = topology (3, 4) in molecule 1: FEP-only constraint (because
    //     (3, 4) was redefined in [change_bonds] and skipped by auto-SHAKE).
    let fep_text = "
[FEP]
states 2
offset 2

[atoms]
1 1
2 2
3 3
4 4

[bond_types]
1 200.0 1.2

[change_bonds]
1 2 1 1

[shake_constraints]
4 3 1.0 1.6
1 2 1.1 1.5
";
    let f = fep::load(fep_text, &top).unwrap();
    assert_eq!(f.shake.len(), 2);
    assert_eq!(f.shake[0], (6, 5, vec![1.0, 1.6]));
    assert_eq!(f.shake[1], (3, 4, vec![1.1, 1.5]));

    // 1. Q main (SHAKE): shake_solute on, λ = (0.25, 0.75).
    let inp1 = md_input("shake_solute on\nshake_solvent off", 0.25, 0.75);
    let mut sys1 = System::try_new(&top, Some(&f), &inp1).unwrap();
    // Molecule 1 has auto bonds (0,1) and (1,2) plus FEP-only (2,3) -> 3 constraints.
    // (Topology bond (3,4) was redefined in [change_bonds] so auto-SHAKE skipped it.)
    // Molecule 2 has auto bond (4,5), overwritten in place by FEP (5,4) -> 1 constraint.
    assert_eq!(sys1.shake.molecules.len(), 2);
    assert_eq!(sys1.shake.molecules[0].len(), 3);
    assert_eq!(sys1.shake.molecules[1].len(), 1);
    // Molecule 1 FEP-only constraint (2, 3): target d = 0.25*1.1 + 0.75*1.5 = 1.4.
    let c_mol1 = sys1.shake.molecules[0]
        .iter()
        .find(|c| (c.i == 2 && c.j == 3) || (c.i == 3 && c.j == 2))
        .expect("FEP constraint in molecule 1");
    let d1 = 0.25 * 1.1 + 0.75 * 1.5;
    assert!((c_mol1.dist2 - d1 * d1).abs() < 1e-14);
    // Molecule 2 overwritten constraint (5, 4): target d = 0.25*1.0 + 0.75*1.6 = 1.45.
    let c_mol2 = sys1.shake.molecules[1][0];
    assert_eq!((c_mol2.i, c_mol2.j), (5, 4));
    let d2 = 0.25 * 1.0 + 0.75 * 1.6;
    assert!((c_mol2.dist2 - d2 * d2).abs() < 1e-14);
    // Automatic topology bonds (0,1), (1,2), (4,5) were removed from BondedTerms;
    // topology bond (2,3) was already removed by [change_bonds] and lives in QBonded.
    assert!(sys1.bonded.bonds.is_empty());
    // Bond energy is kept for the FEP-only constraint in QBonded: at xtop, |x3 - x2| = 1.1 != 1.2.
    let (e1, _) = sys1.pot_energy(0, &top.xtop);
    let expected_qbond = 0.5 * 200.0 * (1.1 - 1.2_f64).powi(2);
    assert!((e1.q_bonded[0][0] - expected_qbond).abs() < 1e-12);
    assert!((e1.q_bonded[1][0] - expected_qbond).abs() < 1e-12);

    // Also check FEP-only constraint on a plain topology bond (not in [change_bonds])
    // when shake_solute is off: its ordinary bond energy is kept in BondedTerms.
    let inp_off = md_input("shake_solute off\nshake_solvent off", 0.25, 0.75);
    let mut sys_off = System::try_new(&top, Some(&f), &inp_off).unwrap();
    // Auto-SHAKE is off, so only the two FEP constraints exist; bond (4, 5) stays in BondedTerms.
    assert_eq!(sys_off.shake.constraints(), 2);
    assert!(
        sys_off.bonded.bonds.iter().any(|b| b.i == 4 && b.j == 5),
        "bond energy must be kept for FEP-only constraints"
    );
    let (e_off, _) = sys_off.pot_energy(0, &top.xtop);
    assert!(e_off.bond > 0.0);

    // 2. Rebuilding with different λ updates the constraint distances (SHAKE).
    let inp2 = md_input("shake_solute on\nshake_solvent off", 0.8, 0.2);
    let sys2 = System::try_new(&top, Some(&f), &inp2).unwrap();
    let d2_new = 0.8 * 1.0 + 0.2 * 1.6;
    assert!((sys2.shake.molecules[1][0].dist2 - d2_new * d2_new).abs() < 1e-14);

    // 3. Q dev (LINCS): constrain_solute on -> same overwrite and λ-rebuilt targets.
    let inp_lincs = md_input("constrain_solute on\nconstrain_solvent off", 0.25, 0.75);
    let sys_lincs = System::try_new(&top, Some(&f), &inp_lincs).unwrap();
    let lincs = sys_lincs.constraints.lincs.as_ref().expect("LINCS active");
    assert_eq!(lincs.len(), 4);
    let pos_mol2 = (0..lincs.len())
        .find(|&k| {
            (lincs.atom_i[k] == 4 && lincs.atom_j[k] == 5)
                || (lincs.atom_i[k] == 5 && lincs.atom_j[k] == 4)
        })
        .expect("mol 2 constraint in LINCS");
    assert!((lincs.target[pos_mol2] - d2).abs() < 1e-14);
}

fn shake_row(top: &topology::Topology, row: &str) -> fep::Fep {
    // Only 3 and 4 are Q atoms. The constraints can name other topology atoms.
    let text =
        format!("[FEP]\nstates 2\noffset 2\n[atoms]\n1 1\n2 2\n[shake_constraints]\n{row}\n");
    fep::load(&text, top).unwrap()
}

fn shake_inputs() -> [input::QdynInput; 3] {
    // Main SHAKE, strict SHAKE and LINCS, without automatic solute constraints.
    [
        "shake_solvent off",
        "constraint_algorithm SHAKE SHAKE",
        "constraint_algorithm LINCS SETTLE",
    ]
    .map(|md| md_input(md, 1.0, 0.0))
}

#[test]
fn fep_shake_rejects_invalid_targets_at_build_time() {
    let top = two_molecule_topology(FF_GROMOS);
    let reject = |inp: &input::QdynInput, f: &fep::Fep, reason: &str| {
        let (i, j, _) = f.shake[0];
        let error = System::try_new(&top, Some(f), inp)
            .err()
            .expect("invalid FEP constraint accepted");
        assert!(
            error.contains("[shake_constraints]")
                && error.contains(&format!("({i}, {j})"))
                && error.contains(reason),
            "{error}"
        );
    };

    // The Q reader still accepts and dumps a malformed but readable row.
    let f = shake_row(&top, "1 5 1 -0.5");
    assert!(
        f.canonical_dump(top.atom_types.len())
            .contains("nqshake 1\nqshake 3 7 3FF0000000000000 BFE0000000000000\n")
    );
    for mut inp in shake_inputs() {
        for (row, reason) in [
            ("-2 2 1 1", "invalid atom pair"),
            ("1 -2 1 1", "invalid atom pair"),
            ("-3 2 1 1", "invalid atom pair"),
            ("1 -3 1 1", "invalid atom pair"),
            ("5 2 1 1", "invalid atom pair"),
            ("1 5 1 1", "invalid atom pair"),
            ("2 2 1 1", "invalid atom pair"),
            ("2 3 1 1", "same molecule"),
            ("3 2 1 1", "same molecule"),
            ("1 2 0 1", "state 1"),
            ("1 2 1 -1", "state 2"),
            ("1 2 1 0", "state 2"),
            ("1 2 1 NaN", "state 2"),
            ("1 2 1 Inf", "state 2"),
            ("1 2 1e200 1", "weighted distance"),
            ("1 2 1e-200 1", "weighted distance"),
        ] {
            reject(&inp, &shake_row(&top, row), reason);
        }

        let mut f = shake_row(&top, "1 2 1 2");
        for weights in [[2.0, -1.0], [3.0, -2.0], [0.0, f64::MAX], [f64::NAN, 1.0]] {
            inp.lambdas = weights.to_vec();
            reject(&inp, &f, "weighted distance");
        }
        inp.lambdas = vec![1.0];
        reject(&inp, &f, "one lambda per state");
        inp.lambdas = vec![1.0, 0.0];
        f.shake[0].2.truncate(1);
        reject(&inp, &f, "one distance");
    }
}

#[test]
fn fep_shake_preserves_valid_target_bits() {
    let top = two_molecule_topology(FF_GROMOS);
    let f = shake_row(&top, "4 3 1.1 1.6");
    for mut inp in shake_inputs() {
        for [a, b] in [[1.0, 0.0], [0.0, 1.0], [0.25, 0.75], [0.5, 0.25]] {
            inp.lambdas = vec![a, b];
            let sys = System::try_new(&top, Some(&f), &inp).unwrap();
            let d = a * 1.1 + b * 1.6;
            if inp.solute_constraint == input::ConstraintAlgorithm::Lincs {
                let lincs = sys.constraints.lincs.unwrap();
                assert_eq!((lincs.atom_i[0], lincs.atom_j[0]), (5, 4));
                assert_eq!(lincs.target[0].to_bits(), d.to_bits());
            } else {
                let c = sys.shake.molecules[0][0];
                assert_eq!((c.i, c.j), (5, 4));
                assert_eq!(c.dist2.to_bits(), (d * d).to_bits());
            }
        }
    }
}

#[test]
fn neq_refusal_names_shake_constraints() {
    let top = two_molecule_topology(FF_GROMOS);
    let fep = Some(shake_row(&top, "1 2 1.1 1.5"));
    let inp = md_input("shake_solvent off\n[lambda_scaling]", 1.0, 0.0);
    let error = qdyn::run_loaded(
        &inp,
        &qdyn::Loaded { top, fep },
        qdyn::Start::Topology,
        &qdyn::Outputs::default(),
        |_| {},
        &mut std::io::sink(),
    )
    .err()
    .expect("NEQ must refuse changing constraint lengths");
    assert!(
        error.contains("NEQ") && error.contains("[shake_constraints]"),
        "{error}"
    );
    assert!(!error.contains("[change_bonds]"), "{error}");
}

#[test]
fn improper_form_follows_ff_type_and_q_impropers_are_harmonic() {
    let phi = 0.65_f64;
    let x = [
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        1.0,
        phi.cos(),
        phi.sin(),
    ];
    let fk_deg: f32 = 12.0;
    let imp0_deg: f32 = 30.0;
    let deg2rad = f64::from(PI_F32) / 180.0;
    let imp0_rad = f64::from((f64::from(imp0_deg) * deg2rad) as f32);

    let make_top = |ff_type: i32| {
        let mut t = two_molecule_topology(ff_type);
        t.impropers = vec![topology::Dihedral {
            i: 1,
            j: 2,
            k: 3,
            l: 4,
            cod: 1,
        }];
        t.nimps_solute = 1;
        t.improper_types = vec![topology::ImproperType {
            fk: fk_deg,
            imp0: imp0_deg,
        }];
        t
    };

    let expected_harmonic = 0.5 * f64::from(fk_deg) * (phi - imp0_rad).powi(2);
    let expected_periodic = f64::from(fk_deg) * (1.0 + (2.0 * phi - imp0_rad).cos());
    assert!((expected_harmonic - expected_periodic).abs() > 1.0);

    for ff in [FF_GROMOS, FF_CHARMM] {
        let bt = BondedTerms::new(&make_top(ff), None, false);
        let mut d = [0.0; 18];
        let e = bt.improper(0..1, &x, &mut d);
        assert!(
            (e - expected_harmonic).abs() < 1e-6,
            "ff_type={ff}: got {e}, expected harmonic {expected_harmonic}"
        );
    }

    let bt_amber = BondedTerms::new(&make_top(FF_AMBER), None, false);
    let mut d = [0.0; 18];
    let e_amber = bt_amber.improper(0..1, &x, &mut d);
    assert!(
        (e_amber - expected_periodic).abs() < 1e-6,
        "FF_AMBER: got {e_amber}, expected periodic {expected_periodic}"
    );

    // Q-impropers are always harmonic, even when the topology is FF_AMBER.
    let top_amber = make_top(FF_AMBER);
    let fep_text = "
[FEP]
states 2

[atoms]
1 1
2 2
3 3
4 4

[improper_types]
1 12.0 30.0

[change_impropers]
1 2 3 4 1 1
";
    let f = fep::load(fep_text, &top_amber).unwrap();
    let qb = QBonded::new(&f, FF_AMBER);
    let mut morse = MorseState::new(qb.bonds.len());
    let mut dq = [0.0; 18];
    let eq = qb.state(0, 1.0, &x, &mut dq, &mut morse);
    let q_imp0 = f64::from(imp0_deg) * deg2rad;
    let expected_q_harmonic = 0.5 * f64::from(fk_deg) * (phi - q_imp0).powi(2);
    assert!(
        (eq[3] - expected_q_harmonic).abs() < 1e-12,
        "Q-improper under FF_AMBER must be harmonic: got {}, expected {expected_q_harmonic}",
        eq[3]
    );
}
