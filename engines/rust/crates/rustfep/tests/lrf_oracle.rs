//! Criterion T4.2 (docs/overnight-plan.md): LRF energies and gradients on
//! the thrombin LRF frames agree with Q (and the cut-off lists are Q's).

use rustfep::lrf::Lrf;
use rustfep::nonbonded::SolutePairs;
use rustfep::reference::fixture;
use rustfep::solvent::Solvent;
use rustfep::{fep, topology};
use serde_json::Value;

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0) || (a.is_nan() && b.is_nan())
}

#[test]
fn thrombin_lrf_matches_q() {
    for (case, top_file) in [
        ("thrombin_lrf", "thrombin.top"),
        ("thrombin_lrf_switch", "thrombin_lrf_switch.top"),
    ] {
        let top = topology::read(&fixture(&format!("solvated/{top_file}"))).unwrap();
        let f = fep::load(
            &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
            &top,
        )
        .unwrap();
        let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
        let mut sp = SolutePairs::new(&top, &q_atoms);
        sp.apply_special_exclusions(&f).unwrap();
        let sv = Solvent::new(&top);
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture(&format!("solvated/{case}.json"))).unwrap(),
        )
        .unwrap();
        let raw = std::fs::read(fixture(&format!("solvated/{case}.f64"))).unwrap();
        let all: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        let n = 3 * top.nat_pro;
        let per = 5 * n;
        let frames = meta["frames"].as_array().unwrap();
        assert_eq!(all.len(), per * frames.len());
        for (k, frame) in frames.iter().enumerate() {
            let b = &all[k * per..(k + 1) * per];
            let x = &b[..n];
            // Every dumped step is a list-build step (non_bond 10).
            let lrf = Lrf::build(&sp, &sv, x, 10.0, 10.0, 10.0, 99.0);
            let threaded = Lrf::build_par(&sp, &sv, x, 10.0, 10.0, 10.0, 99.0);
            for (group, (got, want)) in threaded.phi.iter().zip(&lrf.phi).enumerate() {
                assert_eq!(
                    got.map(f64::to_bits),
                    want.map(f64::to_bits),
                    "{case} frame {k}, field coefficients of group {group}"
                );
            }
            let mut d = vec![0.0; n];
            let e = lrf.energy(&sp, x, &mut d);
            let want = frame["energies"]["lrf"].as_f64().unwrap();
            let q = &b[4 * n..5 * n];
            let exact = (0..n).filter(|&c| same(d[c], q[c])).count();
            let worst = (0..n)
                .map(|c| (d[c] - q[c]).abs() / (1.0 + q[c].abs()))
                .fold(0.0, f64::max);
            println!(
                "{case} frame {k}: E {e:.15e} vs {want:.15e}; gradient {exact}/{n} identical, worst rel {worst:e}"
            );
            assert!(same(e, want), "{case} frame {k} lrf: {e:e} vs {want:e}");
            assert_eq!(exact, n, "{case} frame {k} DLRF");
            // The LRF list routines build the same pair lists as without LRF.
            let pp = sp.list(x, 10.0);
            let pw = sv.pw_list(&sp, x, 10.0);
            let ww = sv.ww_list(&sp, x, 10.0);
            let c = &frame["pair_counts"];
            assert_eq!(pp.len() as u64, c["nbpp"].as_u64().unwrap());
            assert_eq!(pw.len() as u64, c["nbpw"].as_u64().unwrap());
            assert_eq!(ww.len() as u64, c["nbww"].as_u64().unwrap());
            let mut dpw = vec![0.0; n];
            let (el, vdw) = sv.pw_energy(&sp, &pw, None, x, &mut dpw);
            let e = &frame["energies"];
            assert!(
                same(el, e["pw_el"].as_f64().unwrap()) && same(vdw, e["pw_vdw"].as_f64().unwrap())
            );
            assert!(
                (0..n).all(|c| same(dpw[c], b[2 * n + c])),
                "{case} frame {k} DPW"
            );
            let mut dww = vec![0.0; n];
            let (el, vdw) = sv.ww_energy(&sp, &ww, None, x, &mut dww);
            assert!(
                same(el, e["ww_el"].as_f64().unwrap()) && same(vdw, e["ww_vdw"].as_f64().unwrap())
            );
            assert!(
                (0..n).all(|c| same(dww[c], b[3 * n + c])),
                "{case} frame {k} DWW"
            );
        }
    }
}

#[test]
fn pruned_water_pair_uses_the_last_atom_for_the_lrf_cutoff() {
    let top = topology::read(&fixture("benzene_geometric.top")).unwrap();
    let mut sp = SolutePairs::new(&top, &[]);
    let mut sv = Solvent::new(&top);
    // One two-atom solute group and one water, with its oxygen at the origin.
    sp.switch_atoms = false;
    sp.ncgp_solute = 1;
    sp.nat_solute = 2;
    sp.groups = vec![(0, vec![0, 1]), (2, vec![2, 3, 4])];
    sp.excl[..5].fill(false);
    sp.crg[..5].fill(1.0);
    sv.nat_solute = 2;
    sv.nwat = 1;
    for (first, last, in_field) in [
        (12.0, 15.0, true),
        (12.0, 15.0_f64.next_up(), false),
        (12.0, f64::NAN, false),
        (10.0, 15.0, false),
    ] {
        let x = [
            first, 0.0, 0.0, last, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let serial = Lrf::build(&sp, &sv, &x, 10.0, 10.0, 10.0, 15.0);
        let threaded = Lrf::build_par(&sp, &sv, &x, 10.0, 10.0, 10.0, 15.0);
        assert_eq!(serial.phi[1][0] > 0.0, in_field);
        for (got, want) in threaded.phi.iter().zip(&serial.phi) {
            assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits));
        }
    }
}

#[test]
fn solute_box_pruning_preserves_the_last_pair_distance() {
    let top = topology::read(&fixture("benzene_geometric.top")).unwrap();
    let mut sp = SolutePairs::new(&top, &[]);
    let mut sv = Solvent::new(&top);
    sp.switch_atoms = false;
    sp.groups = vec![(0, vec![0, 1]), (2, vec![2, 3])];
    sp.ncgp_solute = 2;
    sp.nat_solute = 4;
    sp.excl[..4].fill(false);
    sp.crg[..4].fill(1.0);
    sv.nat_solute = 4;
    sv.nwat = 0;
    // Q visits (group 1, group 0). The spheres overlap at the cutoff,
    // but both outer atoms can be farther than 10 from group 0's box.
    for (first_y, last_y, in_field) in [
        (13.0, 15.0, true),
        (13.0, 15.0_f64.next_up(), false),
        (13.0, f64::NAN, false),
        (10.0, 15.0, false),
    ] {
        let x = [
            -6.0, 0.0, 0.0, 6.0, 0.0, 0.0, -6.0, first_y, 0.0, 6.0, last_y, 0.0,
        ];
        assert!(!SolutePairs::cgp_far(&sp.cgp_bounds(&x), 1, 0, 10.0));
        for build in [Lrf::build, Lrf::build_par] {
            let lrf = build(&sp, &sv, &x, 10.0, 10.0, 10.0, 15.0);
            for field in &lrf.phi {
                assert_eq!(field[0] > 0.0, in_field);
                if !in_field {
                    assert_eq!(field.map(f64::to_bits), [0; 40]);
                }
            }
        }
    }
}
