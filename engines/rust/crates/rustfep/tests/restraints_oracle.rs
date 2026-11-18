//! Criterion T4.3 (docs/overnight-plan.md): fix/shell, solvent radial and
//! water polarisation restraints on thrombin agree with Q.

use rustfep::nonbonded::SolutePairs;
use rustfep::reference::fixture;
use rustfep::restraints::{SphereRestraints, SphereSettings};
use rustfep::{fep, input, topology};
use serde_json::Value;

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

fn binary(path: &str) -> Vec<f64> {
    let raw = std::fs::read(fixture(path)).unwrap();
    raw.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect()
}

#[test]
fn thrombin_sphere_restraints_match_q() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let q_atoms: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
    let sp = SolutePairs::new(&top, &q_atoms);
    let mid: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.json")).unwrap(),
    )
    .unwrap();
    let inp = input::parse(mid["input"].as_str().unwrap()).unwrap();
    let lambdas = &inp.lambdas;
    let mut crg_q_tot = 0.0;
    for row in &f.qcrg {
        for (s, &c) in row.iter().enumerate() {
            crg_q_tot += f64::from(c) * lambdas[s];
        }
    }
    let settings = SphereSettings {
        rexcl_i: inp.rexcl_i.unwrap(),
        fk_pshell: inp.fk_pshell.unwrap(),
        rwat_in: inp.rwat_in.unwrap(),
        fk_wsphere: inp.fk_wsphere.filter(|&v| v != -1.0),
        dwmz: inp.dwmz.filter(|&v| v != -1.0),
        awmz: inp.awmz.filter(|&v| v != -1.0),
        fkwpol: inp.fkwpol.filter(|&v| v != -1.0),
        wpol_restr: inp.wpol_restr,
        wpol_born: inp.wpol_born,
        crg_q_tot,
    };
    let mut r = SphereRestraints::new(&top, &sp, &settings);
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_restraints.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        r.shell.iter().filter(|&&s| s).count() as u64,
        meta["startup"]["nshellats"].as_u64().unwrap()
    );
    let rst = binary("solvated/thrombin_restraints.f64");
    let xs = binary("solvated/thrombin_mid.f64");
    let (n, ns) = (3 * top.nat_pro, 3 * top.nat_solute);
    let per_x = n + 5 * ns + 4 * n;
    let per = 6 * n;
    for (k, frame) in meta["frames"].as_array().unwrap().iter().enumerate() {
        let step = frame["step"].as_u64().unwrap() as usize;
        let x = &xs[k * per_x..k * per_x + n];
        let b = &rst[k * per..(k + 1) * per];
        let v = &b[..n];
        let ce = &frame["component_energies"];
        let tfree = r.tfree(v);
        // The fixture's Tfree is bendFEP's exactly rounded sum (math.fsum), not
        // Q's sequential one (policy A). Q's own Tfree enters the radial
        // restraint energy, which is checked bit for bit below.
        let want = frame["Tfree"].as_f64().unwrap();
        assert!(
            (tfree - want).abs() <= (2 * n + 16) as f64 * f64::EPSILON * want,
            "frame {k} Tfree {tfree} vs {want}"
        );
        let mut d = vec![0.0; n];
        let (fix, sh) = r.fix_shell(x, &mut d);
        assert!(
            same(fix, ce["dfixshell"][0].as_f64().unwrap())
                && same(sh, ce["dfixshell"][1].as_f64().unwrap()),
            "frame {k} fix/shell {fix} {sh} vs {}",
            ce["dfixshell"]
        );
        assert!(
            (0..n).all(|c| same(d[c], b[2 * n + c])),
            "frame {k} DFIXSHELL"
        );
        let mut d = vec![0.0; n];
        let e = r.radial(tfree, x, &mut d);
        assert!(
            same(e, ce["dradial"][0].as_f64().unwrap()),
            "frame {k} radial {e:e} vs {}",
            ce["dradial"]
        );
        assert!(
            (0..n).all(|c| same(d[c], b[3 * n + c])),
            "frame {k} DRADIAL"
        );
        let mut d = vec![0.0; n];
        let e = r.watpol(step, x, &mut d);
        assert!(
            same(e, ce["dwatpol"][0].as_f64().unwrap()),
            "frame {k} watpol {e:e} vs {}",
            ce["dwatpol"]
        );
        let bad = (0..n).filter(|&c| !same(d[c], b[4 * n + c])).count();
        assert_eq!(bad, 0, "frame {k} DWATPOL");
    }
}
