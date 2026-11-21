//! The corrected FIRE (`fire_corrected on`, docs/fire-fix.md), criteria
//! C2 (exact projection), C3 (velocities), C4 (clean freeze) and C6
//! (thread-count reproducibility). Q dev's FIRE itself is checked by
//! `fire_oracle` (C1).

use rustfep::md::ConstraintProjector;
use rustfep::shake::Constraint;

/// A small deterministic generator (no external crates).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
    }
}

/// Three rigid waters (O–H, O–H, H–H), a methyl group (three C–H sharing
/// C) and a heavy–heavy bond to it: 15 atoms, 13 constraints, coupled
/// within each group.
fn geometry() -> (Vec<f64>, Vec<f64>, Vec<Constraint>) {
    let mut rng = Lcg(12345);
    let mut x = Vec::new();
    let mut winv = Vec::new();
    let mut cons = Vec::new();
    let mut bond = |x: &[f64], i: usize, j: usize| {
        let d2 = (0..3).map(|k| (x[3 * i + k] - x[3 * j + k]).powi(2)).sum();
        cons.push(Constraint { i, j, dist2: d2 });
    };
    for w in 0..3 {
        let o = [3.0 * w as f64, 0.0, 0.0];
        x.extend(o);
        x.extend([o[0] + 0.96, o[1] + 0.1 * rng.next(), o[2]]);
        x.extend([o[0] - 0.24, o[1] + 0.93, o[2] + 0.1 * rng.next()]);
        winv.extend([1.0 / 16.0, 1.0 / 1.008, 1.0 / 1.008]);
    }
    for w in 0..3 {
        bond(&x, 3 * w, 3 * w + 1);
        bond(&x, 3 * w, 3 * w + 2);
        bond(&x, 3 * w + 1, 3 * w + 2);
    }
    // Methyl carbon 9, hydrogens 10-12, heavy partner 13, spectator 14.
    x.extend([0.0, 4.0, 0.0]);
    x.extend([1.09, 4.0, 0.0]);
    x.extend([-0.36, 5.03, 0.0]);
    x.extend([-0.36, 3.49, 0.89]);
    x.extend([-0.5, 3.7, -1.4]);
    x.extend([5.0, 5.0, 5.0]);
    winv.extend([
        1.0 / 12.01,
        1.0 / 1.008,
        1.0 / 1.008,
        1.0 / 1.008,
        1.0 / 14.01,
        1.0 / 12.01,
    ]);
    for h in 10..13 {
        bond(&x, 9, h);
    }
    bond(&x, 9, 13);
    for a in x.iter_mut() {
        *a += 0.01 * rng.next();
    }
    // Targets at the perturbed geometry: the constraints hold at x.
    for c in &mut cons {
        c.dist2 = (0..3)
            .map(|k| (x[3 * c.i + k] - x[3 * c.j + k]).powi(2))
            .sum();
    }
    (x, winv, cons)
}

/// A smooth test energy: harmonic tethers plus pairwise 1/r between
/// every pair of atoms, with its analytic gradient.
fn energy(x: &[f64]) -> (f64, Vec<f64>) {
    let n = x.len() / 3;
    let mut e = 0.0;
    let mut g = vec![0.0; x.len()];
    for i in 0..n {
        for k in 0..3 {
            let a = 0.3 * (i as f64 + 1.0) * (k as f64 + 0.5);
            let d = x[3 * i + k] - a.sin();
            e += 0.7 * d * d;
            g[3 * i + k] += 1.4 * d;
        }
        for j in i + 1..n {
            let r: Vec<f64> = (0..3).map(|k| x[3 * i + k] - x[3 * j + k]).collect();
            let rr = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let q = 0.1 * (1.0 + ((i * 7 + j * 3) % 5) as f64);
            e += q / rr;
            for k in 0..3 {
                g[3 * i + k] -= q * r[k] / (rr * rr * rr);
                g[3 * j + k] += q * r[k] / (rr * rr * rr);
            }
        }
    }
    (e, g)
}

fn weighted(winv: &[f64], y: &[f64]) -> Vec<f64> {
    y.iter().enumerate().map(|(k, a)| a * winv[k / 3]).collect()
}

fn norm(y: &[f64]) -> f64 {
    y.iter().map(|a| a * a).sum::<f64>().sqrt()
}

/// C2: J·W·g_p = 0, idempotent, identity without constraints, and the
/// projected gradient gives the directional derivative along tangents.
#[test]
fn exact_projection_c2() {
    let (x, winv, cons) = geometry();
    let p = ConstraintProjector::new(cons.iter(), &winv, &x);
    let (_, g) = energy(&x);
    let before = p.residual(&weighted(&winv, &g)) / norm(&weighted(&winv, &g));
    let mut gp = g.clone();
    p.project_gradient(&mut gp);
    let after = p.residual(&weighted(&winv, &gp)) / norm(&weighted(&winv, &g));
    println!("C2: |J W g| relative {before:.3e} before, {after:.3e} after projection");
    assert!(before > 1e-3, "test gradient has no constraint component");
    assert!(after < 1e-10, "J W g_p not zero: {after:e}");
    let mut twice = gp.clone();
    p.project_gradient(&mut twice);
    let idem = norm(
        &twice
            .iter()
            .zip(&gp)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>(),
    ) / norm(&gp);
    println!("C2: idempotence {idem:.3e}");
    assert!(idem < 1e-12, "projection not idempotent: {idem:e}");
    let none = ConstraintProjector::new([].iter(), &winv, &x);
    let mut g0 = g.clone();
    none.project_gradient(&mut g0);
    assert!(
        g0 == g,
        "projection without constraints is not the identity"
    );
    // Tangent directions: random vectors projected with project_velocity
    // (J t = 0).
    let mut rng = Lcg(777);
    for trial in 0..5 {
        let mut t: Vec<f64> = (0..x.len()).map(|_| rng.next()).collect();
        p.project_velocity(&mut t);
        assert!(p.residual(&t) < 1e-12 * norm(&t));
        let h = 1e-5;
        let xp: Vec<f64> = x.iter().zip(&t).map(|(a, b)| a + h * b).collect();
        let xm: Vec<f64> = x.iter().zip(&t).map(|(a, b)| a - h * b).collect();
        let fd = (energy(&xp).0 - energy(&xm).0) / (2.0 * h);
        let an: f64 = gp.iter().zip(&t).map(|(a, b)| a * b).sum();
        let rel = (fd - an).abs() / an.abs().max(1e-300);
        println!(
            "C2: tangent {trial}: finite difference {fd:.10e}, g_p·t {an:.10e}, rel {rel:.2e}"
        );
        assert!(rel < 1e-6, "tangent derivative mismatch: {rel:e}");
    }
}

/// C3 (solver level): projected velocities satisfy the velocity
/// constraints, max |u_k·v_ij| / max|v| < 1e-10.
#[test]
fn velocity_projection_c3() {
    let (x, winv, cons) = geometry();
    let p = ConstraintProjector::new(cons.iter(), &winv, &x);
    let mut rng = Lcg(99);
    let mut v: Vec<f64> = (0..x.len()).map(|_| rng.next()).collect();
    let vmax = v.iter().fold(0.0f64, |m, a| m.max(a.abs()));
    let before = p.residual(&v) / vmax;
    p.project_velocity(&mut v);
    let vmax = v.iter().fold(0.0f64, |m, a| m.max(a.abs()));
    let after = p.residual(&v) / vmax;
    println!("C3: velocity-constraint residual {before:.3e} before, {after:.3e} after");
    assert!(after < 1e-10, "{after:e}");
    // Zero inverse mass: a frozen atom's velocity is left untouched.
    let mut wz = winv.clone();
    wz[9] = 0.0;
    let pz = ConstraintProjector::new(cons.iter(), &wz, &x);
    let mut v2: Vec<f64> = (0..x.len()).map(|_| rng.next()).collect();
    v2[27..30].fill(0.0);
    pz.project_velocity(&mut v2);
    assert!(
        v2[27..30] == [0.0; 3],
        "frozen atom moved by the projection"
    );
    assert!(pz.residual(&v2) < 1e-10 * norm(&v2));
}

/// Start and end coordinates, velocities after FIRE, start velocities and
/// the FIRE log.
type FireRun = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<String>);

/// The Na⁺–benzene–water sphere of `fire_oracle` (P2: `shake_solvent on`,
/// frozen Q-atom, 200 FIRE steps per phase) from Q dev's pre-FIRE state,
/// with `extra` added to `[MD]` (and the freeze switched off unless
/// `freeze`).
fn na_water_fire(extra: &str, freeze: bool) -> FireRun {
    use rustfep::reference::fixture;
    use rustfep::{fep, input, md, topology};
    let top = topology::read(&fixture("sphere/na_water_minimize.top")).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("sphere/na_water_minimize.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let mut text = std::fs::read_to_string(fixture("fire/na_water_fire_shake.inp")).unwrap();
    if !freeze {
        text = text.replace(
            "minimize_freeze_qatoms    on",
            "minimize_freeze_qatoms    off",
        );
    }
    let inp = input::parse(&text.replacen("[MD]\n", &format!("[MD]\n{extra}\n"), 1)).unwrap();
    assert_eq!(inp.min_freeze_qatoms, freeze);
    let n = 3 * top.nat_pro;
    let pre: Vec<f64> = std::fs::read(fixture("fire/na_water_fire_shake.pre"))
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let (mut x, mut v) = (pre[..n].to_vec(), pre[n..].to_vec());
    let mut sys = md::System::try_new(&top, Some(&fep), &inp).unwrap();
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let mut lines = Vec::new();
    let f = md::Fire::from_input(&inp);
    assert!(f.corrected && f.exact_projection && f.project_velocities);
    // I1(a): the water-polarisation shell state is restored exactly.
    let shells = |sys: &md::System| -> Vec<[u32; 3]> {
        (sys.restraints.shells.iter())
            .map(|s| {
                [
                    s.avtheta.to_bits(),
                    s.avn_insh.to_bits(),
                    s.theta_corr.to_bits(),
                ]
            })
            .collect()
    };
    let before = shells(&sys);
    assert!(sys.restraints.wpol_restr && !before.is_empty());
    sys.fire_minimize(&mut x, &mut v, &f, &mut lines).unwrap();
    assert_eq!(shells(&sys), before, "polarisation shell state changed");
    (pre[..n].to_vec(), x, v, pre[n..].to_vec(), lines)
}

/// C3 (every step) and C4: the corrected FIRE with a frozen Q-atom keeps
/// it bit for bit, restores the MD velocities, and its logged maximum
/// constraint residuals (gradient and velocity, over all steps of both
/// phases) are below 1e-10.
#[test]
fn corrected_fire_freeze_and_residuals_c3_c4() {
    let (x0, x, v, v0, lines) = na_water_fire("fire_corrected on", true);
    // Atom 13 is the fixture's only Q-atom (Na⁺).
    let q = 12;
    assert!(
        x[3 * q..3 * q + 3]
            .iter()
            .zip(&x0[3 * q..3 * q + 3])
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "frozen Q-atom moved"
    );
    let moved = x.iter().zip(&x0).filter(|(a, b)| a != b).count();
    assert!(moved > 1000, "FIRE moved only {moved} coordinates");
    assert!(v == v0, "MD velocities not restored");
    let residuals: Vec<(f64, f64)> = lines
        .iter()
        .filter(|l| l.starts_with("Constraint residuals"))
        .map(|l| {
            let nums: Vec<f64> = l
                .split('=')
                .skip(1)
                .map(|p| p.split(',').next().unwrap().trim().parse().unwrap())
                .collect();
            (nums[0], nums[1])
        })
        .collect();
    println!("{}", lines.join("\n"));
    assert_eq!(residuals.len(), 2, "one residual line per phase");
    for (g, v) in residuals {
        assert!(g < 1e-10 && v < 1e-10, "residuals {g:e} {v:e}");
    }
}

/// C6: the corrected FIRE's coordinates are bit-identical at any thread
/// count (exact mode): the suite runs this at RUSTFEP_THREADS=1 and 4
/// against one digest, recorded at RUSTFEP_THREADS=1.
#[test]
fn corrected_fire_thread_digest_c6() {
    use sha2::{Digest, Sha256};
    if rustfep::par::fast() {
        return; // the digest is of exact mode (the library default)
    }
    let (_, x, _, _, _) = na_water_fire("fire_corrected on", false);
    let bytes: Vec<u8> = x.iter().flat_map(|a| a.to_le_bytes()).collect();
    let digest: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    println!("C6: threads {} digest {digest}", rustfep::par::threads());
    assert_eq!(digest, C6_DIGEST, "corrected FIRE coordinates changed");
}

/// Recorded at RUSTFEP_THREADS=1 (exact mode) on the commit that added the
/// test; a deliberate change of the corrected FIRE updates it.
const C6_DIGEST: &str = "fada72f58b77d90f5ac1211e55a084c87c2dd9e74919ecc262e48c31255f17e0";

/// The `fire_corrected` key: default off, read only with `minimize_method
/// FIRE`, on/off checked.
#[test]
fn fire_corrected_keyword() {
    use rustfep::input::parse;
    use rustfep::reference::fixture;
    let base = std::fs::read_to_string(fixture("sphere/na_water_minimize_driver.inp")).unwrap();
    let with = |extra: &str| base.replacen("[MD]\n", &format!("[MD]\n{extra}\n"), 1);
    assert!(!parse(&with("minimize_method FIRE")).unwrap().fire_corrected);
    assert!(
        parse(&with("minimize_method FIRE\nfire_corrected on"))
            .unwrap()
            .fire_corrected
    );
    assert!(
        !parse(&with("minimize_method SD\nfire_corrected on"))
            .unwrap()
            .fire_corrected
    );
    assert!(!parse(&with("fire_corrected on")).unwrap().fire_corrected);
    let e = parse(&with("minimize_method FIRE\nfire_corrected maybe")).unwrap_err();
    assert!(e.0.contains("fire_corrected must be on or off"), "{e}");
}
