//! REST2 scaling (QGPU PR #144, criteria R1–R2 of docs/qgpu-features.md).
//!
//! Builds an in-memory 16-atom solvated sphere (no fixtures) that exercises
//! every REST2-scaled and unscaled term:
//! - Q–Q pairs (1-4 and nonbonded, `s`)
//! - near-Q Q–P pairs in `QPairs::qq` (`sqrt(s)`) and far Q–P pairs (`sqrt(s)`)
//! - Q–W pairs (`sqrt(s)`)
//! - 4-Q topology torsions (`s`), mixed Q/P topology torsions (`1`), P torsions (`1`)
//! - Q torsions with Morse bond coupling (`s`), Q bonds/angles/impropers (`1`)
//! - ordinary P–P, P–W, W–W, LRF, bonds, angles, impropers (`1`)
//!
//! Covers linear FEP, Gapsys, and Beutler, both LJ combination rules, and both
//! exact and fast modes.

use rustfep::fep;
use rustfep::input;
use rustfep::md::System;
use rustfep::topology::{
    Angle, AngleType, AtomType, Bond, BondType, Boundary, ChargeGroup, Dihedral, ImproperType,
    MAX_NBR_RANGE, Residue, Topology, TorsionType,
};

/// 16-atom sphere:
/// - atoms 1..=5 (0-based 0..5): Q chain 0-1-2-3-4
/// - atom 6 (0-based 5): extra unbonded Q atom (non-1-4 Q–Q pairs with 0..4)
/// - atoms 7..=10 (0-based 6..10): ordinary solute chain 4-6-7-8-9 (6, 7, 8 are
///   6 and 7 are in `QPairs::qq`; 8 (1–4) and 9 are in `qp_list`)
/// - atoms 11..=16 (0-based 10..16): 2 SPC water molecules
fn build_topology(geometric: bool) -> Topology {
    let (a_c, b_c) = if geometric {
        (450.0, 17.0)
    } else {
        (1.8, 0.12)
    };
    let (a_o, b_o) = if geometric {
        (600.0, 22.0)
    } else {
        (1.7, 0.15)
    };
    let atom_type = |name: &str, mass: f64, a: f64, b: f64| AtomType {
        mass,
        avdw: [a, a, 0.5 * a],
        bvdw: [b, b, 0.5 * b],
        name: name.into(),
        sybyl: String::new(),
    };
    let x = vec![
        // Q chain 0..5 (0-1 length = 1.53 > Morse r0 = 1.2 so Morse coupling force != 0)
        0.00, 0.00, 0.00, // 0 (Q1)
        1.53, 0.00, 0.00, // 1 (Q2)
        2.15, 1.32, 0.25, // 2 (Q3)
        3.58, 1.45, 0.68, // 3 (Q4)
        4.20, 0.25, 1.38, // 4 (Q5)
        // Extra unbonded Q atom 5 (Q6)
        1.20, -2.40, 1.90, // 5 (Q6)
        // Ordinary solute chain 6..10 bonded to atom 4 (4-6-7-8-9)
        5.55, 0.48, 2.05, // 6 (P, 1 bond from Q5)
        6.35, -0.72, 2.55, // 7 (P, 2 bonds from Q5)
        7.70, -0.50, 3.15, // 8 (P, 3 bonds from Q5)
        8.55, 0.62, 3.72, // 9 (P, >3 bonds from all Q -> qp_list)
        // Water 1 (10..13)
        -1.95, 1.85, 1.25, // 10 (OW)
        -1.20, 2.35, 1.60, // 11 (HW1)
        -2.55, 2.40, 0.72, // 12 (HW2)
        // Water 2 (13..16)
        2.80, 3.45, -1.65, // 13 (OW)
        3.45, 3.95, -1.15, // 14 (HW1)
        2.10, 4.05, -1.95, // 15 (HW2)
    ];
    let n = 16usize;
    let nat_solute = 10usize;
    let iac = vec![
        1, 1, 1, 1, 1, 1, // Q atoms
        1, 1, 1, 1, // P atoms
        2, 3, 3, // Water 1
        2, 3, 3, // Water 2
    ];
    let crg = vec![
        0.25, -0.15, 0.10, -0.15, -0.05, 0.00, // Q
        0.22, -0.31, 0.19, -0.24, // P
        -0.82, 0.41, 0.41, // W1
        -0.82, 0.41, 0.41, // W2
    ];
    // Bonds (1-based): chain 1-2-3-4-5-7-8-9-10 (skipping unbonded Q6 = atom 6)
    let bond_pairs: &[(i32, i32)] = &[
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 7),
        (7, 8),
        (8, 9),
        (9, 10),
    ];
    let bonds: Vec<Bond> = bond_pairs
        .iter()
        .map(|&(i, j)| Bond { i, j, cod: 1 })
        .collect();
    let angles = vec![
        Angle {
            i: 1,
            j: 2,
            k: 3,
            cod: 1,
        },
        Angle {
            i: 7,
            j: 8,
            k: 9,
            cod: 1,
        },
    ];
    // Torsions (1-based):
    // - (1,2,3,4): all 4 Q atoms (kept in BondedTerms -> rest_torsions = true -> scales by s)
    // - (2,3,4,5): all 4 Q atoms, overridden by FEP [change_torsions] -> Q torsion (scales by s)
    // - (3,4,5,7): 3 Q + 1 P -> mixed topology torsion (unscaled)
    // - (7,8,9,10): 0 Q + 4 P -> ordinary topology torsion (unscaled)
    let torsions = vec![
        Dihedral {
            i: 1,
            j: 2,
            k: 3,
            l: 4,
            cod: 1,
        },
        Dihedral {
            i: 2,
            j: 3,
            k: 4,
            l: 5,
            cod: 1,
        },
        Dihedral {
            i: 3,
            j: 4,
            k: 5,
            l: 7,
            cod: 1,
        },
        Dihedral {
            i: 7,
            j: 8,
            k: 9,
            l: 10,
            cod: 1,
        },
    ];
    let impropers = vec![
        Dihedral {
            i: 1,
            j: 2,
            k: 3,
            l: 4,
            cod: 1,
        },
        Dihedral {
            i: 7,
            j: 8,
            k: 9,
            l: 10,
            cod: 1,
        },
    ];
    // Exclusions and 1-4 for ordinary P-P pairs along 7-8-9-10 (0-based 6-7-8-9).
    let mut listex = vec![[false; MAX_NBR_RANGE]; n];
    let mut list14 = vec![[false; MAX_NBR_RANGE]; n];
    let mark = |table: &mut Vec<[bool; MAX_NBR_RANGE]>, a: usize, b: usize| {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        table[lo][hi - lo - 1] = true;
    };
    for &(a, b) in &[(6usize, 7usize), (7, 8), (8, 9), (6, 8), (7, 9)] {
        mark(&mut listex, a, b);
    }
    mark(&mut list14, 6, 9);

    // One group per solute atom, then one per water (oxygen as switch atom),
    // as Q topologies list them; LRF needs each water in its own group.
    let mut charge_groups: Vec<ChargeGroup> = (1..=nat_solute as i32)
        .map(|a| ChargeGroup {
            iswitch: a,
            first: a,
            last: a,
        })
        .collect();
    let ncgp_solute = charge_groups.len() as i32;
    for o in (nat_solute + 1..=n).step_by(3) {
        let o = o as i32;
        charge_groups.push(ChargeGroup {
            iswitch: o,
            first: o,
            last: o + 2,
        });
    }
    let cgpatom: Vec<i32> = (1..=n as i32).collect();

    Topology {
        version: 5.1,
        title: "rest2_synthetic".into(),
        date: String::new(),
        pdb_file: String::new(),
        lib_files: String::new(),
        forcefield: String::new(),
        prm_file: String::new(),
        ff_type: 2, // AMBER (periodic impropers)
        nat_pro: n,
        nat_solute,
        xtop: x,
        iac,
        nbonds_solute: bonds.len() as i32,
        bonds,
        bond_types: vec![BondType {
            fk: 250.0,
            bnd0: 1.50,
            sybyl: String::new(),
        }],
        nangles_solute: angles.len() as i32,
        angles,
        angle_types: vec![AngleType {
            fk: 45.0,
            ang0: 112.0,
            ureyfk: 0.0,
            ureyr0: 0.0,
        }],
        ntors_solute: torsions.len() as i32,
        torsions,
        torsion_types: vec![TorsionType {
            fk: 3.2,
            rmult: 2.0,
            deltor: 35.0,
            paths: 1.0,
        }],
        nimps_solute: impropers.len() as i32,
        impropers,
        imp_type: 2,
        improper_types: vec![ImproperType {
            fk: 4.5,
            imp0: 180.0,
        }],
        crg,
        ncgp_solute,
        charge_groups,
        iuse_switch_atom: 0,
        cgpatom,
        ivdw_rule: if geometric { 1 } else { 2 },
        el14_scale: 0.5,
        coulomb_constant: 332.0637,
        atom_types: vec![
            atom_type("C", 12.0, a_c, b_c),
            atom_type("OW", 16.0, a_o, b_o),
            atom_type("HW", 1.008, 0.0, 0.0),
        ],
        lj2: vec![],
        heavy: vec![true; n],
        n14nbrs: 1,
        list14,
        list14long: vec![],
        nexnbrs: 5,
        listex,
        listexlong: vec![],
        residues: vec![
            Residue {
                start: 1,
                name: "LIG".into(),
            },
            Residue {
                start: 11,
                name: "SPC".into(),
            },
            Residue {
                start: 14,
                name: "SPC".into(),
            },
        ],
        nres_solute: 1,
        istart_mol: vec![1, 11, 14],
        solvent_type: 0,
        boundary: Boundary::Sphere {
            rexcl_o: 20.0,
            rexcl_i: Some(18.0),
            rwat: 18.0,
            xpcent: [0.0; 3],
            xwcent: [0.0; 3],
            nexats: 0,
            nexwat: 0,
            excl: vec![false; n],
        },
    }
}

#[derive(Debug, Clone, Copy)]
enum Mode {
    Linear,
    Gapsys,
    Beutler,
}

fn build_fep(mode: Mode, geometric: bool, off_diag: bool) -> String {
    let (a1, b1, a2, b2) = if geometric {
        (420.0, 16.0, 520.0, 21.0)
    } else {
        (1.75, 0.11, 1.95, 0.16)
    };
    let method_line = match mode {
        Mode::Linear => "softcore_method standard",
        Mode::Gapsys => "softcore_method gapsys",
        Mode::Beutler => "softcore_method beutler",
    };
    let softcore_section = match mode {
        Mode::Linear => "",
        Mode::Gapsys | Mode::Beutler => "[softcore]\n1 1 0\n2 0 1\n3 0 0\n4 0 0\n5 0 0\n6 1 1\n",
    };
    let off_section = if off_diag {
        "[off_diagonals]\n1 2 1 6 5.0 1.2\n"
    } else {
        ""
    };
    // Charges sum to 0.0 in both states (charge-conserving).
    // Bond (1,2) is Morse with r0 = 1.20 < actual distance 1.53 so Morse coupling
    // force to Q torsion (2,3,4,5) is active and nonzero.
    format!(
        "[FEP]\n\
         states 2\n\
         {method_line}\n\
         [atoms]\n\
         1 1\n\
         2 2\n\
         3 3\n\
         4 4\n\
         5 5\n\
         6 6\n\
         [change_charges]\n\
         1 0.30 0.10\n\
         2 -0.20 -0.10\n\
         3 0.15 0.25\n\
         4 -0.15 -0.15\n\
         5 -0.10 -0.10\n\
         6 0.00 0.00\n\
         [atom_types]\n\
         QA {a1} {b1} 0 0 {a1} {b1} 12.0\n\
         QB {a2} {b2} 0 0 {a2} {b2} 12.0\n\
         [change_atoms]\n\
         1 QA QB\n\
         2 QB QA\n\
         3 QA QB\n\
         4 QA QA\n\
         5 QB QA\n\
         6 QA QB\n\
         [bond_types]\n\
         1 80.0 1.5 1.20\n\
         2 65.0 1.4 1.18\n\
         [change_bonds]\n\
         1 2 1 2\n\
         [angle_types]\n\
         1 50.0 109.5\n\
         2 40.0 115.0\n\
         [change_angles]\n\
         1 2 3 1 2\n\
         [torsion_types]\n\
         1 4.2 3.0 20.0\n\
         2 2.7 2.0 140.0\n\
         [change_torsions]\n\
         2 3 4 5 1 2\n\
         [torsion_couplings]\n\
         1 1\n\
         [improper_types]\n\
         1 6.0 180.0\n\
         2 3.5 170.0\n\
         [change_impropers]\n\
         1 2 3 4 1 2\n\
         {softcore_section}\
         {off_section}"
    )
}

fn build_input(
    lambdas: [f64; 2],
    rest_scale: Option<f64>,
    foreign_lambdas: &[f64],
    foreign_rest: &[f64],
    foreign_mode: &str,
) -> String {
    let rest_line = match rest_scale {
        Some(s) => format!("rest_scale {s:?}\n"),
        None => String::new(),
    };
    let fl_sec = if foreign_lambdas.is_empty() {
        String::new()
    } else {
        let body: String = foreign_lambdas.iter().map(|v| format!("{v:?}\n")).collect();
        format!("[foreign_lambdas]\n{body}")
    };
    let fr_sec = if foreign_rest.is_empty() {
        String::new()
    } else {
        let body: String = foreign_rest.iter().map(|v| format!("{v:?}\n")).collect();
        format!("[foreign_rest]\n{body}")
    };
    let fmode_line = if foreign_lambdas.is_empty() {
        String::new()
    } else {
        format!("foreign_hamiltonian_mode {foreign_mode}\n")
    };
    let ene_file = if foreign_lambdas.is_empty() {
        ""
    } else {
        "energy run.en\n"
    };
    let ene_interval = if foreign_lambdas.is_empty() { 0 } else { 1 };
    format!(
        "[MD]\n\
         steps 5\n\
         stepsize 0.5\n\
         temperature 300.0\n\
         bath_coupling 10.0\n\
         random_seed 12345\n\
         initial_temperature 300.0\n\
         shake_solvent off\n\
         shake_solute off\n\
         shake_hydrogens off\n\
         constraint_rules dev\n\
         lrf on\n\
         {rest_line}\
         {fmode_line}\
         [cut-offs]\n\
         solute_solute 6.0\n\
         solute_solvent 6.0\n\
         solvent_solvent 6.0\n\
         q_atom 18.0\n\
         lrf 18.0\n\
         [sphere]\n\
         shell_radius 0.85\n\
         shell_force 10.0\n\
         [solvent]\n\
         radial_force 10.0\n\
         polarization off\n\
         [intervals]\n\
         non_bond 1\n\
         output 10\n\
         energy {ene_interval}\n\
         [files]\n\
         topology system.top\n\
         fep system.fep\n\
         final final.re\n\
         {ene_file}\
         [lambdas]\n\
         {:?} {:?}\n\
         {fl_sec}\
         {fr_sec}",
        lambdas[0], lambdas[1]
    )
}

#[allow(clippy::too_many_arguments)]
fn make_system(
    mode: Mode,
    geometric: bool,
    lambdas: [f64; 2],
    rest_scale: Option<f64>,
    foreign_lambdas: &[f64],
    foreign_rest: &[f64],
    foreign_mode: &str,
    fast: bool,
) -> (Topology, System) {
    let top = build_topology(geometric);
    let fep_text = build_fep(mode, geometric, false);
    let f = fep::load(&fep_text, &top).unwrap();
    let inp_text = build_input(
        lambdas,
        rest_scale,
        foreign_lambdas,
        foreign_rest,
        foreign_mode,
    );
    let inp = input::parse(&inp_text).unwrap();
    let mut sys = System::try_new(&top, Some(&f), &inp).unwrap();
    sys.set_fast(fast);
    (top, sys)
}

#[test]
fn r1_scale_one_matches_no_rest_bitwise() {
    let targets = [0.0, 0.4, 1.0];
    let unit_rest = [1.0, 1.0, 1.0];
    for (mode, geometric) in [
        (Mode::Linear, false),
        (Mode::Linear, true),
        (Mode::Gapsys, false),
        (Mode::Beutler, false),
    ] {
        for fast in [false, true] {
            let fl: &[f64] = match mode {
                Mode::Linear => &[],
                Mode::Gapsys | Mode::Beutler => &targets,
            };
            let fr: &[f64] = match mode {
                Mode::Linear => &[],
                Mode::Gapsys | Mode::Beutler => &unit_rest,
            };
            let (top, mut base) = make_system(
                mode,
                geometric,
                [0.6, 0.4],
                None,
                fl,
                &[],
                "correction",
                fast,
            );
            let (_, mut one) = make_system(
                mode,
                geometric,
                [0.6, 0.4],
                Some(1.0),
                fl,
                fr,
                "correction",
                fast,
            );
            let mut x0 = top.xtop.clone();
            let mut x1 = top.xtop.clone();
            let mut v0 = vec![0.0; x0.len()];
            let mut v1 = vec![0.0; x1.len()];
            base.make_pair_lists(&x0);
            one.make_pair_lists(&x1);
            let (e0, d0) = base.pot_energy(0, &x0);
            let (e1, d1) = one.pot_energy(0, &x1);
            assert_eq!(
                e0.totals(&base.lambdas).potential.to_bits(),
                e1.totals(&one.lambdas).potential.to_bits()
            );
            assert_eq!(e0.torsion.to_bits(), e1.torsion.to_bits());
            assert!(
                d0.iter()
                    .map(|v| v.to_bits())
                    .eq(d1.iter().map(|v| v.to_bits())),
                "gradient bits differ at rest_scale=1"
            );
            // 5-step MD trajectory stays bitwise identical.
            for step in 0..5 {
                let (ea, ta) = base.step(step, &mut x0, &mut v0).unwrap();
                let (eb, tb) = one.step(step, &mut x1, &mut v1).unwrap();
                assert_eq!(
                    ea.totals(&base.lambdas).potential.to_bits(),
                    eb.totals(&one.lambdas).potential.to_bits()
                );
                assert_eq!(ta.tfree.to_bits(), tb.tfree.to_bits());
                assert!(
                    x0.iter()
                        .map(|v| v.to_bits())
                        .eq(x1.iter().map(|v| v.to_bits()))
                );
                assert!(
                    v0.iter()
                        .map(|v| v.to_bits())
                        .eq(v1.iter().map(|v| v.to_bits()))
                );
                if let (Some(fa), Some(fb)) = (&ea.foreign, &eb.foreign) {
                    assert!(
                        fa.work
                            .iter()
                            .map(|v| v.to_bits())
                            .eq(fb.work.iter().map(|v| v.to_bits()))
                    );
                }
            }
        }
    }
}

#[test]
fn r2_scaled_components_match_s_and_sqrt_s() {
    let check_rel = |tag: &str, got: f64, want: f64| {
        let scale = 1.0 + want.abs();
        assert!(
            (got - want).abs() <= 1e-12 * scale,
            "{tag}: got {got:e}, want {want:e}, diff {:e}",
            (got - want).abs()
        );
    };
    for (mode, geometric) in [
        (Mode::Linear, false),
        (Mode::Linear, true),
        (Mode::Gapsys, false),
        (Mode::Gapsys, true),
        (Mode::Beutler, false),
        (Mode::Beutler, true),
    ] {
        for lambdas in [[0.6, 0.4], [1.0, 0.0]] {
            let endpoint = lambdas[1] == 0.0 || lambdas[1] == 1.0;
            let fl: &[f64] = match mode {
                Mode::Linear => &[],
                Mode::Gapsys | Mode::Beutler if endpoint => &[0.0, 0.5, 1.0],
                Mode::Gapsys | Mode::Beutler => &[0.0, lambdas[1], 1.0],
            };
            let (top, mut sys1) =
                make_system(mode, geometric, lambdas, None, fl, &[], "correction", false);
            sys1.make_pair_lists(&top.xtop);
            let (e1, _) = sys1.pot_energy(0, &top.xtop);
            let t1 = e1.totals(&lambdas);

            for s in [0.5f64, 0.25] {
                let rs = s.sqrt();
                let fr: Vec<f64> = vec![s; fl.len()];
                let (_, mut syss) = make_system(
                    mode,
                    geometric,
                    lambdas,
                    Some(s),
                    fl,
                    &fr,
                    "correction",
                    false,
                );
                syss.make_pair_lists(&top.xtop);
                let (es, _) = syss.pot_energy(0, &top.xtop);
                let ts = es.totals(&lambdas);

                // Ensure scaled components are nonzero so checks are non-vacuous.
                assert!(
                    es.rest_tor.unwrap().abs() > 1e-3,
                    "expected nonzero 4-Q topology torsion"
                );
                assert!(t1.q[2].abs() > 1e-3, "expected nonzero Q torsion");
                assert!(
                    e1.q.iter()
                        .any(|q| q.qq_el.abs() > 1e-3 && q.qq_vdw.abs() > 1e-6),
                    "expected nonzero Q-Q nonbonded"
                );
                assert!(
                    e1.q.iter().any(|q| q.qp_el.abs() > 1e-3),
                    "expected nonzero Q-P nonbonded"
                );
                assert!(
                    e1.qw.iter().any(|w| w.0.abs() > 1e-3),
                    "expected nonzero Q-W nonbonded"
                );

                // 4-Q topology torsion scales by s; mixed and P torsions stay unscaled.
                let non_rest_tor = e1.torsion - es.rest_tor.unwrap();
                check_rel(
                    "topology torsion",
                    es.torsion,
                    non_rest_tor + s * es.rest_tor.unwrap(),
                );

                // Q bonded: bond/angle/improper unscaled, torsion scaled by s.
                check_rel("q_bond", ts.q[0], t1.q[0]);
                check_rel("q_angle", ts.q[1], t1.q[1]);
                check_rel("q_torsion", ts.q[2], s * t1.q[2]);
                check_rel("q_improper", ts.q[3], t1.q[3]);

                // Q nonbonded: Q-Q by s, Q-P and Q-W by sqrt(s).
                let want_qx_el: f64 = lambdas
                    .iter()
                    .enumerate()
                    .map(|(k, &l)| l * (s * e1.q[k].qq_el + rs * (e1.q[k].qp_el + e1.qw[k].0)))
                    .sum();
                let want_qx_vdw: f64 = lambdas
                    .iter()
                    .enumerate()
                    .map(|(k, &l)| l * (s * e1.q[k].qq_vdw + rs * (e1.q[k].qp_vdw + e1.qw[k].1)))
                    .sum();
                check_rel("qx_el", ts.qx.0, want_qx_el);
                check_rel("qx_vdw", ts.qx.1, want_qx_vdw);

                // Unscaled terms stay identical.
                check_rel("bond", es.bond, e1.bond);
                check_rel("angle", es.angle, e1.angle);
                check_rel("improper", es.improper, e1.improper);
                check_rel("pp_el", es.pp_el, e1.pp_el);
                check_rel("pp_vdw", es.pp_vdw, e1.pp_vdw);
                check_rel("pw_el", es.pw_el, e1.pw_el);
                check_rel("pw_vdw", es.pw_vdw, e1.pw_vdw);
                check_rel("ww_el", es.ww_el, e1.ww_el);
                check_rel("ww_vdw", es.ww_vdw, e1.ww_vdw);
                check_rel("lrf", es.lrf, e1.lrf);
                check_rel("restraint", ts.restraint, t1.restraint);
            }
        }
    }
}

#[test]
fn r2_forces_match_central_finite_differences() {
    let s = 0.36; // sqrt(s) = 0.6 exact
    for (mode, geometric) in [
        (Mode::Linear, false),
        (Mode::Linear, true),
        (Mode::Gapsys, false),
        (Mode::Gapsys, true),
        (Mode::Beutler, false),
        (Mode::Beutler, true),
    ] {
        for fast in [false, true] {
            let fl: &[f64] = match mode {
                Mode::Linear => &[],
                Mode::Gapsys | Mode::Beutler => &[0.0, 0.4, 1.0],
            };
            let fr: Vec<f64> = vec![s; fl.len()];
            let (top, mut sys) = make_system(
                mode,
                geometric,
                [0.6, 0.4],
                Some(s),
                fl,
                &fr,
                "correction",
                fast,
            );
            check_cartesian_gradient(&mut sys, &top, mode, geometric, fast);
        }
    }
}

fn check_cartesian_gradient(
    sys: &mut System,
    top: &Topology,
    mode: Mode,
    geometric: bool,
    fast: bool,
) {
    let h = 1.0e-6;
    // Q's frozen-field LRF is non-conservative by design (E_lrf = ½ Σ q_i φ_i
    // while F_i = -q_i ∇φ_i, missing the frozen reciprocal ½ Σ_{j≠i} q_j ∂φ_j/∂x_i),
    // and LRF skips Q atoms so it is untouched by REST2 (verified separately in
    // r2_scaled_components_match_s_and_sqrt_s). Turn LRF off for finite differences.
    sys.rc_lrf = None;
    let mut x = top.xtop.clone();
    sys.make_pair_lists(&x);
    let (_, grad) = sys.pot_energy(0, &x);
    for k in 0..x.len() {
        let x0 = x[k];
        x[k] = x0 + h;
        let up = sys.pot_energy(0, &x).0.totals(&sys.lambdas).potential;
        x[k] = x0 - h;
        let um = sys.pot_energy(0, &x).0.totals(&sys.lambdas).potential;
        x[k] = x0;
        let fd = (up - um) / (2.0 * h);
        let tol = 1.0e-7 * (1.0 + grad[k].abs());
        assert!(
            (grad[k] - fd).abs() <= tol,
            "mode={mode:?} geometric={geometric} fast={fast} coord {k} \
             (atom {} axis {}): analytic {:e}, fd {:e}, diff {:e}",
            k / 3,
            k % 3,
            grad[k],
            fd,
            (grad[k] - fd).abs()
        );
    }
}

#[test]
fn r2_mixed_changed_torsion_and_foreign_morse_state() {
    // QGPU cd32f09f cpu_bonded_force.cpp: state-indexed terms scale by s,
    // even when one atom (7) of the changed torsion is outside the Q set.
    let top = build_topology(false);
    let text = build_fep(Mode::Gapsys, false, false).replace("2 3 4 5 1 2", "3 4 5 7 1 2");
    let f = fep::load(&text, &top).unwrap();
    let scales = [1.0, 0.36, 0.49];
    for fast in [false, true] {
        let mut reference = 0.0;
        for s in [1.0, 0.36] {
            let input = build_input([0.6, 0.4], Some(s), &[0.0, 0.4, 1.0], &scales, "validate");
            let inp = input::parse(&input).unwrap();
            let mut sys = System::try_new(&top, Some(&f), &inp).unwrap();
            sys.set_fast(fast);
            let x = &top.xtop;
            sys.make_pair_lists(x);
            let (e, _) = sys.pot_energy(1, x);
            let tor = e.totals(&sys.lambdas).q[2];
            if s == 1.0 {
                assert!(tor.abs() > 1e-3);
                reference = tor;
                continue;
            }
            assert!((tor - s * reference).abs() < 1e-12);
            let before = sys.morse.clone();
            assert!(before.d_morse_i[0].iter().any(|g| g.abs() > 1e-5));
            let h = sys.hamiltonian_at_rest(1, x, 0.0, 0.64).unwrap();
            assert!(h.is_finite());
            assert_eq!(before, sys.morse);
            let row = sys.foreign_row(1, x, &e).unwrap();
            assert!(row.max_difference.unwrap() < 1e-8);
            assert_eq!(before, sys.morse);
            check_cartesian_gradient(&mut sys, &top, Mode::Gapsys, false, fast);
        }
    }
}

#[test]
fn r2_foreign_work_matches_energy_difference() {
    let targets = [0.0, 0.4, 0.7, 1.0];
    let target_rest = [1.0, 0.5, 0.36, 1.0];
    for (mode, geometric) in [
        (Mode::Linear, false),
        (Mode::Linear, true),
        (Mode::Gapsys, false),
        (Mode::Gapsys, true),
        (Mode::Beutler, false),
        (Mode::Beutler, true),
    ] {
        // Test both an interior scaled window (s=0.5) and an unscaled HREX
        // endpoint (s=1.0) evaluating work to scaled neighbours (s<1).
        for (lambdas, rest_scale, self_idx) in [([0.6, 0.4], 0.5, 1), ([1.0, 0.0], 1.0, 0)] {
            for fast in [false, true] {
                let (top, mut sys) = make_system(
                    mode,
                    geometric,
                    lambdas,
                    Some(rest_scale),
                    &targets,
                    &target_rest,
                    "validate",
                    fast,
                );
                let mut x = top.xtop.clone();
                let x_before = x.clone();
                let mut v = vec![0.0; x.len()];
                // Evaluate direct target energy differences before sys.step(1)
                // integrates (integration updates sys.last_tfree, which shifts
                // the solvent radial restraint radius in subsequent pot_energy calls).
                sys.make_pair_lists(&x_before);
                let (e0, _) = sys.pot_energy(1, &x_before);
                let source_h = e0.totals(&sys.lambdas).potential;
                let direct_diffs: Vec<f64> = targets
                    .iter()
                    .zip(&target_rest)
                    .map(|(&t, &tr)| {
                        sys.hamiltonian_at_rest(1, &x_before, t, tr).unwrap() - source_h
                    })
                    .collect();
                // Step 1 with energy=1 computes foreign_row in Validate mode
                // (checking correction vs direct internally) at x_before.
                let (e, _) = sys.step(1, &mut x, &mut v).unwrap();
                let row = e.foreign.as_ref().expect("foreign row on step 1");
                assert!(
                    row.max_difference.unwrap() < 1.0e-8,
                    "mode={mode:?} geometric={geometric} fast={fast} rest={rest_scale}: \
                     validate max_difference too large: {:?}",
                    row.max_difference
                );
                for (k, &direct_diff) in direct_diffs.iter().enumerate() {
                    assert!(
                        (row.work[k] - direct_diff).abs() < 1.0e-8,
                        "mode={mode:?} geometric={geometric} fast={fast} rest={rest_scale} \
                         target {k}: correction {:e} vs direct {:e}",
                        row.work[k],
                        direct_diff
                    );
                }
                assert!(
                    row.work[self_idx].abs() < 1.0e-12,
                    "mode={mode:?} geometric={geometric} fast={fast} rest={rest_scale}: \
                     self target work not zero: {:e}",
                    row.work[self_idx]
                );
            }
        }
    }
}

#[test]
fn r2_untracked_torsions_and_invalid_probes() {
    for fast in [false, true] {
        let build = |scales: &[f64]| {
            make_system(
                Mode::Gapsys,
                false,
                [0.6, 0.4],
                None,
                &[0.4, 0.7],
                scales,
                "correction",
                fast,
            )
        };
        let (top, mut unit) = build(&[]);
        let x = &top.xtop;
        unit.make_pair_lists(x);
        let (untracked, _) = unit.pot_energy(1, x);
        assert!(untracked.rest_tor.is_none());
        let (_, mut sys) = build(&[1., 0.5]);
        sys.make_pair_lists(x);
        let err = sys.foreign_row(1, x, &untracked).unwrap_err();
        assert!(err.contains("all-Q torsion"), "{err}");

        let (e, _) = sys.pot_energy(1, x);
        assert!(e.rest_tor.unwrap().abs() > 1e-3);
        let before = (sys.lambdas.clone(), sys.rest_scale(), sys.morse.clone());
        let work = sys.foreign_row(1, x, &e).unwrap().work[1];
        let direct = sys.hamiltonian_at_rest(1, x, 0.7, 0.5).unwrap();
        assert!((work - (direct - e.totals(&sys.lambdas).potential)).abs() < 1e-8);
        for (t, s) in [
            (-0.1, 1.),
            (1.01, 1.),
            (f64::NAN, 1.),
            (0., 0.),
            (0., 1.01),
            (0., f64::NAN),
        ] {
            assert!(sys.hamiltonian_at_rest(1, x, t, s).is_err());
        }
        assert!(sys.hamiltonian_at_rest(1, &x[1..], 0., 0.5).is_err());
        assert!(sys.foreign_row(1, &x[1..], &e).is_err());
        let mut bad = x.clone();
        bad[1] = f64::INFINITY;
        assert!(sys.foreign_row(1, &bad, &e).is_err());
        assert!(sys.hamiltonian_at_rest(1, &bad, 0., 0.5).is_err());
        sys.q.as_mut().unwrap().0.nstates = 3;
        assert!(sys.foreign_row(1, x, &e).is_err());
        assert!(sys.hamiltonian_at_rest(1, x, 0., 0.5).is_err());
        sys.q.as_mut().unwrap().0.nstates = 2;
        sys.lambdas.clear();
        assert!(sys.foreign_row(1, x, &e).is_err());
        sys.lambdas = before.0.clone();
        assert_eq!(
            (sys.lambdas.clone(), sys.rest_scale(), sys.morse.clone()),
            before
        );
    }
}

#[test]
fn r2_reject_metal_before_device_setup() {
    for (mode, source, target, msg) in [
        (Mode::Gapsys, 0.5, 1., "REST2"),
        (Mode::Beutler, 1., 0.5, "REST2"),
    ] {
        let (_, mut sys) = make_system(
            mode,
            false,
            [0.6, 0.4],
            Some(source),
            &[0.4],
            &[target],
            "correction",
            false,
        );
        let err = sys.set_metal(true).unwrap_err();
        assert!(err.contains(msg), "{err}");
        assert!(!sys.metal());
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn r2_metal_rejects_direct_scaled_probe() {
    let (top, mut sys) = make_system(
        Mode::Gapsys,
        false,
        [0.6, 0.4],
        None,
        &[],
        &[],
        "correction",
        true,
    );
    sys.set_metal(true).unwrap();
    let x = &top.xtop;
    sys.make_pair_lists(x);
    let before = (sys.lambdas.clone(), sys.rest_scale(), sys.morse.clone());
    let err = sys.hamiltonian_at_rest(0, x, 0.7, 0.5).unwrap_err();
    assert!(err.contains("Metal"), "{err}");
    assert!(sys.metal());
    assert_eq!(
        (sys.lambdas.clone(), sys.rest_scale(), sys.morse.clone()),
        before
    );
}

#[test]
fn r2_fast_mode_matches_exact() {
    let targets = [0.0, 0.4, 1.0];
    let target_rest = [1.0, 0.49, 0.81];
    for mode in [Mode::Linear, Mode::Gapsys, Mode::Beutler] {
        let (top, mut exact) = make_system(
            mode,
            false,
            [0.6, 0.4],
            Some(0.49),
            &targets,
            &target_rest,
            "correction",
            false,
        );
        let (_, mut fast) = make_system(
            mode,
            false,
            [0.6, 0.4],
            Some(0.49),
            &targets,
            &target_rest,
            "correction",
            true,
        );
        let (mut xe, mut ve) = (top.xtop.clone(), vec![0.0; top.xtop.len()]);
        let (mut xf, mut vf) = (top.xtop.clone(), vec![0.0; top.xtop.len()]);
        let (ee, _) = exact.step(1, &mut xe, &mut ve).unwrap();
        let (ef, _) = fast.step(1, &mut xf, &mut vf).unwrap();
        let pe = ee.totals(&exact.lambdas).potential;
        let pf = ef.totals(&fast.lambdas).potential;
        assert!(
            (pe - pf).abs() <= 1.0e-11 * (1.0 + pe.abs()),
            "potential mismatch: exact {pe:e}, fast {pf:e}"
        );
        let we = &ee.foreign.as_ref().unwrap().work;
        let wf = &ef.foreign.as_ref().unwrap().work;
        for (k, (a, b)) in we.iter().zip(wf).enumerate() {
            assert!(
                (a - b).abs() <= 1.0e-11 * (1.0 + a.abs()),
                "work[{k}] mismatch: exact {a:e}, fast {b:e}"
            );
        }
    }
}

#[test]
fn r2_input_validation_and_rejections() {
    let top = build_topology(false);
    let f_ok = fep::load(&build_fep(Mode::Linear, false, false), &top).unwrap();
    let f_evb = fep::load(&build_fep(Mode::Linear, false, true), &top).unwrap();

    // Invalid rest_scale values rejected by parser.
    for bad in [0.0, -0.5, 1.01, f64::NAN] {
        let txt = build_input([0.5, 0.5], Some(bad), &[], &[], "correction");
        assert!(
            input::parse(&txt).is_err(),
            "expected error for rest_scale={bad}"
        );
    }
    // Mismatched [foreign_rest] length rejected by parser.
    let txt = build_input(
        [0.5, 0.5],
        Some(0.5),
        &[0.0, 0.5, 1.0],
        &[1.0, 0.5],
        "correction",
    );
    assert!(
        input::parse(&txt).is_err(),
        "expected length mismatch error"
    );

    // Out-of-range [foreign_rest] value rejected by parser.
    let txt = build_input(
        [0.5, 0.5],
        Some(0.5),
        &[0.0, 1.0],
        &[1.0, 0.0],
        "correction",
    );
    assert!(
        input::parse(&txt).is_err(),
        "expected range error for foreign_rest=0"
    );

    // REST2 with EVB [off_diagonals] rejected by System::try_new.
    let txt = build_input([0.5, 0.5], Some(0.5), &[], &[], "correction");
    let inp = input::parse(&txt).unwrap();
    assert!(
        System::try_new(&top, Some(&f_evb), &inp).is_err(),
        "expected REST2 + EVB rejection"
    );

    // REST2 with NEQ [lambda_scaling] rejected by System::try_new.
    let txt = format!(
        "{}\n[lambda_scaling]\nscaling_parameter linear\n",
        build_input([1.0, 0.0], Some(0.5), &[], &[], "correction")
    );
    let inp = input::parse(&txt).unwrap();
    assert!(
        System::try_new(&top, Some(&f_ok), &inp).is_err(),
        "expected REST2 + NEQ rejection"
    );
}

// Add two 8x8 layers each of ordinary atoms and waters. The original Q
// atoms, bonds and exclusions keep their indices. All added sites lie in
// the Q cutoff; each default fast block contains several full Q–P runs
// and at least four waters.
fn dense_sphere() -> Topology {
    let mut t = build_topology(false);
    t.xtop.truncate(30);
    t.iac.truncate(10);
    t.crg.truncate(10);
    t.charge_groups.truncate(10);
    t.residues.truncate(1);
    t.istart_mol.truncate(1);
    for z in [-9.0, -6.0, 7.0, 10.0] {
        let water = z > 0.0;
        for i in 0..64 {
            let x = 3.0 * (f64::from(i % 8) - 3.5);
            let y = 3.0 * (f64::from(i / 8) - 3.5);
            let first = t.iac.len() as i32 + 1;
            t.xtop.extend([x, y, z]);
            if water {
                t.xtop.extend([x + 1.0, y, z, x - 0.333, y + 0.943, z]);
                t.iac.extend([2, 3, 3]);
                t.crg.extend([-0.82, 0.41, 0.41]);
                t.istart_mol.push(first);
                t.residues.push(Residue {
                    start: first,
                    name: "SPC".into(),
                });
            } else {
                t.iac.push(1);
                t.crg.push(if i % 2 == 0 { 0.1 } else { -0.1 });
                t.nat_solute += 1;
                t.ncgp_solute += 1;
            }
            t.charge_groups.push(ChargeGroup {
                iswitch: first,
                first,
                last: t.iac.len() as i32,
            });
        }
    }
    t.nat_pro = t.iac.len();
    t.heavy = t.iac.iter().map(|&kind| kind != 3).collect();
    t.cgpatom = (1..=t.nat_pro as i32).collect();
    t.listex.resize(t.nat_pro, [false; MAX_NBR_RANGE]);
    t.list14.resize(t.nat_pro, [false; MAX_NBR_RANGE]);
    if let Boundary::Sphere { excl, .. } = &mut t.boundary {
        excl.resize(t.nat_pro, false);
    }
    t
}

#[test]
fn k1_full_blocks_match_exact() {
    let top = dense_sphere();
    let x = &top.xtop;
    let text = build_input(
        [0.6, 0.4],
        Some(0.49),
        &[0.0, 0.4, 1.0],
        &[1.0, 0.49, 0.81],
        "validate",
    )
    .replace("q_atom 18.0", "q_atom 99.0");
    let inp = input::parse(&text).unwrap();
    for mode in [Mode::Linear, Mode::Gapsys, Mode::Beutler] {
        let f = fep::load(&build_fep(mode, false, false), &top).unwrap();
        let mut sys = System::try_new(&top, Some(&f), &inp).unwrap();
        sys.set_fast(false);
        sys.make_pair_lists(x);
        let (e, d) = sys.pot_energy(1, x);
        let exact = sys.foreign_row(1, x, &e).unwrap();
        sys.set_fast(true);
        sys.make_pair_lists(x);
        let kernels = sys.fast_kernels().unwrap();
        assert!(
            kernels.qp_runs.is_some_and(|(fast, _)| fast >= 128),
            "{mode:?} {kernels:?}"
        );
        assert!(kernels.qw_fast, "{mode:?} {kernels:?}");
        let [.., qp, qw] = sys.list_sizes();
        assert!(qp >= 128 * 6 && qw >= 128, "{mode:?}: {qp} {qw}");
        let (ef, df) = sys.pot_energy(1, x);
        let fast = sys.foreign_row(1, x, &ef).unwrap();
        let pe = e.totals(&sys.lambdas).potential;
        let pf = ef.totals(&sys.lambdas).potential;
        assert!(
            (pf - pe).abs() <= 1e-10 * (1.0 + pe.abs()),
            "{mode:?}: {pf} vs {pe}"
        );
        assert_eq!(d.len(), df.len());
        for (i, (a, b)) in d.iter().zip(df).enumerate() {
            assert!(
                (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                "{mode:?} d[{i}]: {a} vs {b}"
            );
        }
        for row in [&exact, &fast] {
            assert!(row.max_difference.unwrap() < 1e-8, "{mode:?}: {row:?}");
        }
        for (a, b) in exact.work.iter().zip(fast.work) {
            assert!((a - b).abs() < 1e-8, "{mode:?}: {a} vs {b}");
        }
    }
}

#[test]
fn k2_rest_does_not_mask_active_overlaps() {
    use rustfep::qnonbonded::{QEnergies, QPPair};
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let top = build_topology(false);
    // Atom six is uncharged and has LJ only in the low-weight state.
    let fep_text = build_fep(Mode::Gapsys, false, false)
        .replace("[change_atoms]", "DUM 0 0 0 0 0 0 12.0\n[change_atoms]")
        .replace("6 QA QB", "6 DUM QB")
        .replace("6 1 1\n", "6 0 1\n");
    let f = fep::load(&fep_text, &top).unwrap();
    let lambda = [1.0 - 1.5e-12, 1.5e-12];
    let inp = input::parse(&build_input(lambda, Some(0.25), &[], &[], "correction")).unwrap();
    let sys = System::try_new(&top, Some(&f), &inp).unwrap();
    let qp = &sys.q.as_ref().unwrap().0;
    let nl = qp.nonlinear.as_ref().unwrap();
    let p: Vec<_> = (0..6)
        .map(|iq| QPPair {
            iq,
            j: 9,
            ljcod: 1,
            qljcod: 1,
            cgp: 9,
        })
        .collect();
    for fast in [false, true] {
        for (j, label) in [(9, "Q-protein"), (10, "Q-water")] {
            let mut x = top.xtop.clone();
            x.copy_within(15..18, 3 * j);
            let mut d = vec![0.0; x.len()];
            let mut eq = [QEnergies::default(); 2];
            let failure = catch_unwind(AssertUnwindSafe(|| match (j, fast) {
                (9, false) => nl.qp_energy_rest(qp, &sys.sp, &p, &lambda, 0.5, &x, &mut d, &mut eq),
                (9, true) => nl.qp_energy_fast_rest(
                    qp,
                    &sys.sp,
                    &p,
                    &[false; 10],
                    &lambda,
                    0.5,
                    &x,
                    &mut d,
                    &mut eq,
                ),
                (_, false) => {
                    nl.qw_energy_rest(qp, &sys.sp, &sys.sv, &[j], &lambda, 0.5, &x, &mut d);
                }
                (_, true) => {
                    nl.qw_energy_fast_rest(qp, &sys.sp, &sys.sv, &[j], &lambda, 0.5, &x, &mut d);
                }
            }))
            .expect_err("REST2 masked an active overlap");
            let message = failure.downcast_ref::<String>().unwrap();
            assert!(
                message.contains(&format!("exact overlap in an active {label}")),
                "{message}"
            );
        }
    }
}

#[test]
fn unsupported_metal_options_fail_before_device_setup() {
    // Exercise the runtime switch, not just RUSTFEP_METAL at construction:
    // library clients can enable Metal after creating a CPU System.
    let top = build_topology(false);
    let linear = fep::load(&build_fep(Mode::Linear, false, false), &top).unwrap();
    let gapsys = fep::load(&build_fep(Mode::Gapsys, false, false), &top).unwrap();
    for (f, options, targets, scales) in [
        (&linear, "hmr on", &[][..], &[][..]),
        (&linear, "rest_scale 0.8", &[], &[]),
        (&gapsys, "", &[0.4, 0.6], &[1.0, 0.8]),
    ] {
        let text = build_input([0.6, 0.4], None, targets, scales, "correction")
            .replace("[MD]", &format!("[MD]\n{options}"));
        let inp = input::parse(&text).unwrap();
        let mut sys = System::try_new(&top, Some(f), &inp).unwrap();
        let err = sys.set_metal(true).unwrap_err();
        assert!(err.contains("Metal") && err.contains("CPU"), "{err}");
        assert!(!sys.metal());
    }
}

/// Linear FEP foreign work on Metal: the rows are the algebraic
/// recombination of the f64 state energies, so they must agree with the CPU
/// fast mode on the first step (same positions) and stay self-consistent
/// (correction equals direct probe in Validate mode) along a short run.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn linear_foreign_work_on_metal_matches_cpu() {
    let targets = [0.0, 0.4, 0.7, 1.0];
    for geometric in [false, true] {
        for foreign_mode in ["correction", "validate"] {
            let make = || {
                make_system(
                    Mode::Linear,
                    geometric,
                    [0.6, 0.4],
                    None,
                    &targets,
                    &[],
                    foreign_mode,
                    true,
                )
            };
            let (top, mut cpu) = make();
            let (_, mut gpu) = make();
            gpu.set_metal(true).unwrap();
            assert!(gpu.metal());
            let (mut xc, mut vc) = (top.xtop.clone(), vec![0.0; top.xtop.len()]);
            let (mut xg, mut vg) = (top.xtop.clone(), vec![0.0; top.xtop.len()]);
            for istep in 1..=20 {
                let (ec, _) = cpu.step(istep, &mut xc, &mut vc).unwrap();
                let (eg, _) = gpu.step(istep, &mut xg, &mut vg).unwrap();
                let rg = eg.foreign.as_ref().expect("Metal foreign row");
                let label = format!("geometric={geometric} mode={foreign_mode} step={istep}");
                assert_eq!(rg.work.len(), targets.len(), "{label}");
                assert!(rg.work.iter().all(|w| w.is_finite()), "{label}");
                if let Some(d) = rg.max_difference {
                    assert!(d < 1.0e-8, "{label}: validate max_difference {d:e}");
                }
                if istep == 1 {
                    let rc = ec.foreign.as_ref().expect("CPU foreign row");
                    for (k, (a, b)) in rc.work.iter().zip(&rg.work).enumerate() {
                        assert!(
                            (a - b).abs() <= 1.0e-6 * (1.0 + a.abs()),
                            "{label} target {k}: CPU {a:e} vs Metal {b:e}"
                        );
                    }
                }
            }
        }
    }
}
