use super::*;
use crate::solvent::Solvent;
use crate::topology::{AtomType, Boundary, MAX_NBR_RANGE, Topology};

// Two Q atoms with opposite activation flags, two ordinary partners, four
// waters. No generated Q fixtures or run-time configuration are needed.
fn system(geom: bool) -> (Nonlinear, QPairs, SolutePairs, Solvent, Vec<f64>) {
    system_with(geom, "beutler", false)
}

fn system_with(
    geom: bool,
    method: &str,
    keep_qq: bool,
) -> (Nonlinear, QPairs, SolutePairs, Solvent, Vec<f64>) {
    let _ = crate::par::threads();
    let (a, b) = if geom { (450.0, 17.0) } else { (1.6, 0.12) };
    let atom_type = |name: &str, a: f64, b: f64| AtomType {
        mass: 12.0,
        avdw: [a; 3],
        bvdw: [b; 3],
        name: name.into(),
        sybyl: String::new(),
    };
    let mut x = vec![
        0.0, 0.0, 0.0, 1.6, 0.4, -0.5, 3.8, -0.6, 0.4, -2.9, 0.2, 1.0,
    ];
    let mut iac = vec![1; 4];
    let mut crg = vec![0.3, -0.1, 0.15, -0.27];
    for i in 0..4 {
        let z = 2.8 + f64::from(i);
        x.extend([1.2, 0.4, z, 0.5, 1.0, z + 0.2, 2.0, 0.1, z - 0.2]);
        iac.extend([1, 2, 2]);
        crg.extend([-0.8, 0.4, 0.4]);
    }
    let n = iac.len();
    let top = Topology {
        version: 5.1,
        title: String::new(),
        date: String::new(),
        pdb_file: String::new(),
        lib_files: String::new(),
        forcefield: String::new(),
        prm_file: String::new(),
        ff_type: 0,
        nat_pro: n,
        nat_solute: 4,
        xtop: x,
        iac,
        bonds: vec![],
        nbonds_solute: 0,
        bond_types: vec![],
        angles: vec![],
        nangles_solute: 0,
        angle_types: vec![],
        torsions: vec![],
        ntors_solute: 0,
        torsion_types: vec![],
        impropers: vec![],
        nimps_solute: 0,
        imp_type: 1,
        improper_types: vec![],
        crg,
        charge_groups: vec![],
        ncgp_solute: 0,
        iuse_switch_atom: 0,
        cgpatom: vec![],
        ivdw_rule: if geom { 1 } else { 2 },
        el14_scale: 0.5,
        coulomb_constant: 332.0,
        // Include H LJ for the geometric case, SPC H (no LJ) for arithmetic.
        atom_types: vec![
            atom_type("C", a, b),
            atom_type(
                "H",
                if geom { 28.0 } else { 0.0 },
                if geom { 2.0 } else { 0.0 },
            ),
        ],
        lj2: vec![],
        heavy: vec![true; n],
        n14nbrs: 0,
        list14: vec![[false; MAX_NBR_RANGE]; n],
        list14long: vec![],
        nexnbrs: 0,
        listex: vec![[false; MAX_NBR_RANGE]; n],
        listexlong: vec![],
        residues: vec![],
        nres_solute: 0,
        istart_mol: vec![],
        solvent_type: i32::from(geom),
        boundary: Boundary::Sphere {
            rexcl_o: 20.0,
            rexcl_i: None,
            rwat: 18.0,
            xpcent: [0.0; 3],
            xwcent: [0.0; 3],
            nexats: 0,
            nexwat: 0,
            excl: vec![false; n],
        },
    };
    let text = format!(
        "[FEP]\nstates 2\nsoftcore_method {method}\n[atoms]\n1 1\n2 2\n\
         [atom_types]\nC {a} {b} 0 0 {a} {b} 12\n[change_atoms]\n1 C C\n2 C C\n\
         [change_charges]\n1 0.11 0.36\n2 -0.37 -0.08\n[softcore]\n1 0 1\n2 1 0\n"
    );
    let fep = crate::fep::load(&text, &top).unwrap();
    let sp = SolutePairs::new(&top, &[0, 1]);
    let mut qp = QPairs::new(&top, &fep, &sp);
    if !keep_qq {
        // Isolate foreign_shape_qp and foreign_shape_qw from the unchanged QQ term.
        qp.qq.iter_mut().for_each(Vec::clear);
    }
    let sv = Solvent::new(&top);
    let nl = Nonlinear::new(&fep, &qp, &sp, &SOURCE, top.coulomb_constant);
    (nl, qp, sp, sv, top.xtop)
}

const SOURCE: [f64; 2] = [0.625, 0.375];

fn pair(i: usize) -> QPPair {
    QPPair {
        iq: i % 2,
        j: 2 + i / 2 % 2,
        ljcod: if i % 3 == 1 { 3 } else { 1 },
        qljcod: 1,
        cgp: 0,
    }
}

#[test]
fn beutler_work_matches_exact() {
    let targets = [0.0, SOURCE[1], 0.43, 0.81, 1.0];
    let n = 5 * crate::par::blocks() + 1; // a vector tile and a tail in each block
    let pairs: Vec<_> = (0..n).map(pair).collect();
    let waters: Vec<_> = (0..n).map(|i| 4 + 3 * ((3 * i) % 4)).collect();
    for geom in [false, true] {
        let (nl, qp, sp, sv, x) = system(geom);
        for (np, nw) in [(0, 0), (1, 1), (n, 0), (0, n), (n, n)] {
            let work = |blocks| {
                nl.correction_work(
                    &qp,
                    &sp,
                    &sv,
                    &pairs[..np],
                    &waters[..nw],
                    &SOURCE,
                    &[0.0; 2],
                    &targets,
                    &x,
                    blocks,
                    None,
                )
            };
            let slow = work(false);
            let fast = work(true);
            assert_eq!(fast[1], 0.0); // target == source
            if np == n || nw == n {
                assert!(slow[0] != 0.0 && slow[4] != 0.0);
            }
            for (a, b) in fast.iter().zip(slow) {
                // O(1000) signed f64 contributions, reordered by lane and block.
                assert!((a - b).abs() <= 2e-12 * (1.0 + b.abs()), "{a} vs {b}");
            }
        }
    }
}

// NEQ near lists (Gapsys): the work from the lists equals the full scan bit for
// bit, with the lists valid (unmoved, moved within half the skin) and stale
// (moved far: full-scan fallback), serial and in blocks.
#[test]
fn gapsys_near_lists_match_full_scan() {
    let targets = [0.0, SOURCE[1], 0.43, 1.0];
    let n = 3 * crate::par::blocks() + 1;
    let pairs: Vec<_> = (0..n).map(pair).collect();
    let waters: Vec<_> = (0..n).map(|i| 4 + 3 * ((3 * i) % 4)).collect();
    for geom in [false, true] {
        let (nl, qp, sp, sv, x) = system_with(geom, "gapsys", true);
        let mut inside = false;
        for blocks in [false, true] {
            let near = nl
                .work_near(&qp, &sp, &sv, &pairs, &waters, &x, blocks)
                .expect("Gapsys near lists");
            for shift in [0.0, 0.4, 6.0] {
                let mut y = x.clone();
                y[6] += shift;
                let work = |near: Option<&WorkNear>| {
                    nl.correction_work(
                        &qp, &sp, &sv, &pairs, &waters, &SOURCE, &[0.0; 2], &targets, &y, blocks,
                        near,
                    )
                };
                let bits = |w: &[f64]| w.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                let (full, listed) = (work(None), work(Some(&near)));
                assert_eq!(bits(&full), bits(&listed));
                inside |= full.iter().any(|&v| v != 0.0);
            }
        }
        // Else the comparison would be vacuous.
        assert!(inside, "no pair inside a soft-core radius");
    }
}

// Snapshot workers evaluate the same blocks serially instead of spawning
// an inner parallel loop. Change the targets after populating the cache.
#[test]
fn serial_blocks_match_parallel_work() {
    let n = 5 * crate::par::blocks() + 1;
    let pairs: Vec<_> = (0..n).map(pair).collect();
    let waters: Vec<_> = (0..n).map(|i| 4 + 3 * (i % 4)).collect();
    for geom in [false, true] {
        for method in ["gapsys", "beutler"] {
            let (nl, qp, sp, sv, x) = system_with(geom, method, true);
            let fresh = nl.clone();
            for targets in [&[0.0, 0.3, 1.0][..], &[0.2, 0.6, 0.9], &[0.6]] {
                let serial = nl.correction_work_serial_blocks(
                    &qp, &sp, &sv, &pairs, &waters, &SOURCE, &[0.0; 2], targets, &x,
                );
                for engine in [&nl, &fresh.clone()] {
                    let parallel = engine.correction_work(
                        &qp, &sp, &sv, &pairs, &waters, &SOURCE, &[0.0; 2], targets, &x, true, None,
                    );
                    assert_eq!(serial.len(), targets.len());
                    assert!(serial.iter().all(|w| w.is_finite()));
                    assert!(serial.iter().any(|&w| w != 0.0));
                    assert_eq!(
                        serial.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
                        parallel.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
                        "{method}, geom={geom}, targets={targets:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn beutler_work_overlap_threshold() {
    let n = 4 * crate::par::blocks();
    let (nl, qp, sp, sv, x) = system(false);
    let pairs = vec![pair(0); n];
    let waters = vec![4; n];
    for j in [2, 4, 5] {
        let mut x = x.clone();
        x.copy_within(0..3, 3 * j); // Q0, enabled only in state 1
        let work = |t, blocks| {
            nl.correction_work(
                &qp,
                &sp,
                &sv,
                if j == 2 { &pairs } else { &[] },
                if j != 2 { &waters } else { &[] },
                &SOURCE,
                &[0.0; 2],
                &[t],
                &x,
                blocks,
                None,
            )[0]
        };
        for t in [0.0, 1e-12] {
            let b = work(t, false);
            assert!((work(t, true) - b).abs() <= 2e-12 * (1.0 + b.abs()));
        }
        assert!(std::panic::catch_unwind(|| work(1.1e-12, true)).is_err());
    }
}
