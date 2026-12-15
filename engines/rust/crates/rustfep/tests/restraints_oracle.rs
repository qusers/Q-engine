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

/// Thrombin's sphere restraints and topology (mid-point FEP input).
fn thrombin_restraints() -> (SphereRestraints, topology::Topology) {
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
        wpol_frozen: inp.wpol_frozen,
    };
    (SphereRestraints::new(&top, &sp, &settings), top)
}

#[test]
fn thrombin_sphere_restraints_match_q() {
    let (mut r, top) = thrombin_restraints();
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
        // The fixture's Tfree is the generator's exactly rounded sum (math.fsum), not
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

/// Criterion S1 (docs/watpol-minimize.md): the polarisation force on a
/// water whose dipole is almost radial stays bounded. Q divides vectors of
/// length sin θ by sin(acos(cos θ)), which is wrong below θ ≈ 1e-4 and up
/// to 1e4 times too large when cos θ rounds to 1.
#[test]
fn watpol_force_is_bounded_near_the_radial_direction() {
    let (r0, top) = thrombin_restraints();
    let n = 3 * top.nat_pro;
    let x0 = binary("solvated/thrombin_mid.f64")[..n].to_vec();
    // A water the restraint acts on, in the outermost shell.
    let mut d = vec![0.0; n];
    r0.clone().watpol(1, &x0, &mut d);
    let radius = |iw: usize| {
        let i3 = 3 * (r0.nat_solute + 3 * iw);
        (0..3)
            .map(|c| (x0[i3 + c] - r0.xwcent[c]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let iw = (0..r0.nwat)
        .filter(|&iw| {
            let i3 = 3 * (r0.nat_solute + 3 * iw);
            d[i3 + 3..i3 + 6].iter().any(|&v| v != 0.0)
        })
        .max_by(|&a, &b| radius(a).total_cmp(&radius(b)))
        .unwrap();
    let i3 = 3 * (r0.nat_solute + 3 * iw);
    let o = [x0[i3], x0[i3 + 1], x0[i3 + 2]];
    let rc = radius(iw);
    let u: Vec<f64> = (0..3).map(|c| (o[c] - r0.xwcent[c]) / rc).collect();
    // Two unit vectors perpendicular to u and to each other.
    let k = (0..3)
        .min_by(|&a, &b| u[a].abs().total_cmp(&u[b].abs()))
        .unwrap();
    let mut p: Vec<f64> = (0..3).map(|c| f64::from(c == k) - u[k] * u[c]).collect();
    let pn = p.iter().map(|v| v * v).sum::<f64>().sqrt();
    p.iter_mut().for_each(|v| *v /= pn);
    let w = [
        u[1] * p[2] - u[2] * p[1],
        u[2] * p[0] - u[0] * p[2],
        u[0] * p[1] - u[1] * p[0],
    ];
    // SPC-like geometry: dipole along m, hydrogens at ±0.8 Å across it.
    let norm = |alpha: f64| {
        let mut x = x0.clone();
        for (h, side) in [(1, 0.8), (2, -0.8)] {
            for c in 0..3 {
                let m = alpha.cos() * u[c] + alpha.sin() * p[c];
                x[i3 + 3 * h + c] = o[c] + 0.6 * m + side * w[c];
            }
        }
        let mut d = vec![0.0; n];
        r0.clone().watpol(1, &x, &mut d);
        d[i3 + 3..i3 + 6].iter().map(|v| v * v).sum::<f64>().sqrt()
    };
    let reference = norm(1.0e-5);
    assert!(reference > 0.0);
    let mut bad = Vec::new();
    for alpha in [1e-6, 1e-7, 3e-8, 2e-8, 1e-8, 3e-9, 1e-9, 1e-10, 1e-12, 0.0] {
        let ratio = norm(alpha) / reference;
        println!("alpha {alpha:e}: gradient norm {ratio} times the value at 1e-5");
        if !((0.99..=1.01).contains(&ratio) || (alpha == 0.0 && ratio == 0.0)) {
            bad.push((alpha, ratio));
        }
    }
    assert!(bad.is_empty(), "unbounded or wrong force: {bad:?}");
}

/// Criterion T6.1: sequence and distance restraints (p_restrain) on thrombin.
#[test]
fn thrombin_input_restraints_match_q() {
    use rustfep::prestrain::InputRestraints;
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let mid: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.json")).unwrap(),
    )
    .unwrap();
    let inp = input::parse(mid["input"].as_str().unwrap()).unwrap();
    assert!(!inp.sequence_restraints.is_empty() && !inp.distance_restraints.is_empty());
    let r = InputRestraints::new(&top, &inp).unwrap();
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_restraints.json")).unwrap(),
    )
    .unwrap();
    let rst = binary("solvated/thrombin_restraints.f64");
    let xs = binary("solvated/thrombin_mid.f64");
    let (n, ns) = (3 * top.nat_pro, 3 * top.nat_solute);
    let per_x = n + 5 * ns + 4 * n;
    let fep = rustfep::fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let mut sys = rustfep::md::System::new(&top, Some(&fep), &inp);
    for (k, frame) in mid["frames"].as_array().unwrap().iter().enumerate() {
        let x = &xs[k * per_x..k * per_x + n];
        let mut d = vec![0.0; n];
        let e = r.energy(&inp.lambdas, x, &mut d);
        let qe = &frame["energies"];
        // pot_energy adds Σ λ·EQ%restraint to E%restraint%protein.
        let protein = inp
            .lambdas
            .iter()
            .zip(&e.states)
            .fold(e.protein, |acc, (l, s)| acc + s * l);
        let want = qe["r_protein"].as_f64().unwrap();
        assert!(same(protein, want), "frame {k} protein {protein} vs {want}");
        for (s, st) in frame["eq"].as_array().unwrap().iter().enumerate() {
            assert!(
                same(e.states[s], st["restraint"].as_f64().unwrap()),
                "frame {k} state {s} restraint {} vs {}",
                e.states[s],
                st["restraint"]
            );
        }
        // Q's p_restrain gradient is derived (total minus every dumped part).
        // Its rounding noise is measured by the fixture on unrestrained atoms,
        // where the true value is 0: `residual_max_unrestrained`. Require the
        // difference to stay within twice that noise floor.
        let q = &rst[k * 6 * n + 5 * n..k * 6 * n + 6 * n];
        let noise = meta["frames"][k]["residual_max_unrestrained"]
            .as_f64()
            .unwrap();
        let worst = (0..n).map(|c| (d[c] - q[c]).abs()).fold(0.0, f64::max);
        let exact = (0..n).filter(|&c| same(d[c], q[c])).count();
        // The residual's rounding is the fixture's (a difference of ten
        // dumped parts). Q's total gradient D is dumped directly: rustFEP's
        // total pot_energy gradient, restraints included, equals it bit for
        // bit.
        let mut v = rst[k * 6 * n..k * 6 * n + n].to_vec();
        sys.temperature(&mut v);
        sys.make_pair_lists(x);
        let step = frame["step"].as_u64().unwrap() as usize;
        let (_, total) = sys.pot_energy(step, x);
        let qd = &rst[k * 6 * n + n..k * 6 * n + 2 * n];
        let bad_total = (0..n).filter(|&c| !same(total[c], qd[c])).count();
        assert_eq!(bad_total, 0, "frame {k}: total gradient differs from Q's D");
        println!(
            "frame {k}: {exact}/{n} identical, worst diff {worst:e}, Q noise floor {noise:e}; total gradient bit-identical to Q's D"
        );
        assert!(
            worst <= 2.0 * noise,
            "frame {k} restraint gradient {worst:e} > 2 x {noise:e}"
        );
        // FD check of rustFEP's own gradient on restrained atoms (sequence
        // restraints mode 0 and distance restraints are conservative).
        let mut worst_fd: f64 = 0.0;
        for a in (0..top.nat_pro)
            .filter(|a| d[3 * a] != 0.0)
            .step_by(97)
            .take(25)
        {
            for c in 0..3 {
                let kk = 3 * a + c;
                let at = |s: f64| {
                    let mut y = x.to_vec();
                    y[kk] += s * 1e-4;
                    let mut g = vec![0.0; n];
                    let e = r.energy(&inp.lambdas, &y, &mut g);
                    inp.lambdas
                        .iter()
                        .zip(&e.states)
                        .fold(e.protein, |acc, (l, s)| acc + s * l)
                };
                let fd = (at(-2.0) - 8.0 * at(-1.0) + 8.0 * at(1.0) - at(2.0)) / 12e-4;
                let tol = 1e-6 + 1e-6 * d[kk].abs();
                assert!(
                    (fd - d[kk]).abs() <= tol,
                    "frame {k} FD atom {a}: {fd:e} vs {:e}",
                    d[kk]
                );
                worst_fd = worst_fd.max((fd - d[kk]).abs() / tol);
            }
        }
        println!("frame {k}: worst FD error / tolerance {worst_fd:.3}");
    }
}
