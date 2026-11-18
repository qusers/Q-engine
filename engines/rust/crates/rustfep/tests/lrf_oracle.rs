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
            let (el, vdw) = sv.pw_energy(&sp, &pw, x, &mut dpw);
            let e = &frame["energies"];
            assert!(
                same(el, e["pw_el"].as_f64().unwrap()) && same(vdw, e["pw_vdw"].as_f64().unwrap())
            );
            assert!(
                (0..n).all(|c| same(dpw[c], b[2 * n + c])),
                "{case} frame {k} DPW"
            );
            let mut dww = vec![0.0; n];
            let (el, vdw) = sv.ww_energy(&sp, &ww, x, &mut dww);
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
