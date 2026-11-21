//! Follow-up evidence for the constraint issues #9, #10 and #11
//! (docs/constraints-issues.md). Criteria and tolerances are fixed there.

use rustfep::reference::fixture;
use rustfep::settle::Settle;

fn f64s(path: &str) -> Vec<f64> {
    std::fs::read(fixture(path))
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect()
}

fn length(x: &[f64], i: usize, j: usize) -> f64 {
    (0..3)
        .map(|c| (x[3 * i + c] - x[3 * j + c]).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn com(x: &[f64], w: usize, m: [f64; 3]) -> [f64; 3] {
    let total: f64 = m.iter().sum();
    let mut c = [0.0; 3];
    for a in 0..3 {
        for k in 0..3 {
            c[k] += m[a] * x[9 * w + 3 * a + k] / total;
        }
    }
    c
}

/// Largest relative O–H/H–H error and centre-of-mass shift (Å) over all
/// waters of `x` against the unconstrained `new`.
fn quality(x: &[f64], new: &[f64], n: usize, d_oh: f64, d_hh: f64, m: [f64; 3]) -> (f64, f64) {
    let (mut rel, mut shift) = (0.0f64, 0.0f64);
    for w in 0..n {
        let o = 3 * w;
        rel = rel
            .max((length(x, o, o + 1) / d_oh - 1.0).abs())
            .max((length(x, o, o + 2) / d_oh - 1.0).abs())
            .max((length(x, o + 1, o + 2) / d_hh - 1.0).abs());
        let (a, b) = (com(x, w, m), com(new, w, m));
        for k in 0..3 {
            shift = shift.max((a[k] - b[k]).abs());
        }
    }
    (rel, shift)
}

// I9.4 (b): rustFEP's SETTLE against QGPU's CUDA kernel compiled for the
// host (scripts/reference/qgpu_settle.py).
#[test]
fn settle_matches_qgpu_kernel() {
    let json: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("constraints-issues/qgpu_settle/cases.json")).unwrap(),
    )
    .unwrap();
    let get = |k: &str| json[k].as_f64().unwrap();
    let n = json["waters"].as_u64().unwrap() as usize;
    let (d_oh, d_hh, m_o, m_h) = (get("d_oh"), get("d_hh"), get("m_o"), get("m_h"));
    let input = f64s("constraints-issues/qgpu_settle/input.f64");
    let qgpu = f64s("constraints-issues/qgpu_settle/qgpu.f64");
    assert_eq!(input.len(), 18 * n);
    assert_eq!(qgpu.len(), 9 * n);
    let mut old = Vec::with_capacity(9 * n);
    let mut new = Vec::with_capacity(9 * n);
    for w in 0..n {
        old.extend_from_slice(&input[18 * w..18 * w + 9]);
        new.extend_from_slice(&input[18 * w + 9..18 * w + 18]);
    }
    let settle = Settle::new(d_oh, d_hh, m_o, m_h, (0..n).map(|w| 3 * w).collect()).unwrap();
    let mut x = new.clone();
    settle.positions(&old, &mut x).unwrap();

    let diff = x
        .iter()
        .zip(&qgpu)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let m = [m_o, m_h, m_h];
    let (rel_r, com_r) = quality(&x, &new, n, d_oh, d_hh, m);
    let (rel_q, com_q) = quality(&qgpu, &new, n, d_oh, d_hh, m);
    println!(
        "{n} waters: max |rustFEP - QGPU| = {diff:.3e} A; relative distance error \
         rustFEP {rel_r:.3e}, QGPU {rel_q:.3e}; COM shift rustFEP {com_r:.3e} A, QGPU {com_q:.3e} A"
    );
    assert!(diff <= 1.0e-11, "coordinates differ by {diff}");
    for (name, rel, shift) in [("rustFEP", rel_r, com_r), ("QGPU", rel_q, com_q)] {
        assert!(rel <= 1.0e-12, "{name}: relative distance error {rel}");
        assert!(shift <= 1.0e-12, "{name}: centre of mass moved {shift}");
    }
}

fn scratch(name: &str, files: &[(&str, &[u8])]) -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("issues_{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (f, data) in files {
        std::fs::write(dir.join(f), data).unwrap();
    }
    dir
}

fn water_case(f: &str) -> Vec<u8> {
    std::fs::read(fixture(&format!("constraints-issues/water_settle/{f}"))).unwrap()
}

// I9.3: water-only SETTLE (no solute, so Q dev's 1ba96fe8 cannot matter)
// against the UNPATCHED Q dev build.
#[test]
fn water_settle_matches_unpatched_q_dev() {
    let dir = scratch("water_settle", &[("system.top", &water_case("system.top"))]);
    let inp = String::from_utf8(water_case("run.inp")).unwrap();
    rustfep::qdyn::run(&inp, &dir, &mut std::io::sink()).unwrap();
    for f in ["run.dcd", "final.re"] {
        let ours = std::fs::read(dir.join(f)).unwrap();
        let want = water_case(f);
        assert!(
            ours == want,
            "water_settle/{f} differs (first byte {:?})",
            ours.iter().zip(&want).position(|(a, b)| a != b)
        );
    }
    println!(
        "water_settle: run.dcd, final.re identical to unpatched Q dev (threads {})",
        rustfep::par::threads()
    );
}

// I9.2: Q main and Q dev crash (SIGSEGV in put_ene, unallocated EQ/OFFD)
// when an energy file is requested without an FEP file. rustFEP runs and
// writes, per energy frame, no Q-state records and one empty off-diagonal
// record: a Fortran unformatted record of length 0 (two zero 4-byte
// markers), which is what Q's put_ene writes for zero-size EQ and OFFD.
#[test]
fn energy_file_without_fep_writes_empty_frames() {
    let inp = String::from_utf8(water_case("run.inp"))
        .unwrap()
        .replace(
            "steps                     60",
            "steps                     10",
        )
        .replace(
            "trajectory                10\n",
            "trajectory                10\nenergy                    5\n",
        )
        .replace(
            "trajectory                run.dcd\n",
            "trajectory                run.dcd\nenergy                    run.en\n",
        );
    assert!(inp.contains("energy                    run.en") && !inp.contains("fep "));
    let dir = scratch("energy_nofep", &[("system.top", &water_case("system.top"))]);
    rustfep::qdyn::run(&inp, &dir, &mut std::io::sink()).unwrap();
    // Energy frames at steps 5 (istep > 0, multiple of 5, below 10).
    let en = std::fs::read(dir.join("run.en")).unwrap();
    assert_eq!(en, vec![0u8; 8]);
}

// ---------------------------------------------------------------------------
// Issue #10: LINCS failure with both FEP constraints (I10.1). Diagnostic:
// reproduces Q dev's failing call (initial velocity projection of
// `constraints/default_h_hh`) and measures the coupled component of the
// failing constraint, then repeats the projection with more corrections,
// higher expansion orders and SHAKE.

use rustfep::lincs::Lincs;
use rustfep::md::System;
use rustfep::{fep, input, topology};

/// The two coordinate sets of Q dev's `initial_shaking` velocity call for
/// `default_h_hh`: `x` (reference, constrained) and `xx = x - dt*v`.
fn hh_projection() -> (System, Vec<f64>, Vec<f64>) {
    let dir = |f: &str| fixture(&format!("constraints/default_h_hh/{f}"));
    let inp = input::parse(&std::fs::read_to_string(dir("run.inp")).unwrap()).unwrap();
    let top = topology::read(&dir("system.top")).unwrap();
    let fep = fep::load(&std::fs::read_to_string(dir("system.fep")).unwrap(), &top).unwrap();
    let mut sys = System::try_new(&top, Some(&fep), &inp).unwrap();
    let mut x = top.xtop.clone();
    sys.project_initial(&mut x).unwrap();
    // `startup` up to the failing call.
    let mut rng = rustfep::md::Randm::new(inp.iseed);
    let kt = f64::from(rustfep::md::BOLTZ) * inp.tmaxw;
    let mut v = vec![0.0; x.len()];
    for i in 0..sys.natom {
        let sd = (kt / sys.mass[i]).sqrt();
        for j in 0..3 {
            v[3 * i + j] = rng.gauss(0.0, sd);
        }
    }
    let xx = x.clone();
    sys.apply_constraints(&xx, &mut x).unwrap();
    let xx: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a - sys.dt * b).collect();
    (sys, x, xx)
}

fn unit(x: &[f64], i: usize, j: usize) -> [f64; 3] {
    let l = length(x, i, j);
    [0, 1, 2].map(|c| (x[3 * i + c] - x[3 * j + c]) / l)
}

/// Largest |eigenvalue| of a small symmetric matrix (Jacobi rotations).
fn spectral_radius(mut a: Vec<Vec<f64>>) -> f64 {
    let n = a.len();
    for _ in 0..100 {
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let (c, s) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for row in a.iter_mut() {
                    let (akp, akq) = (row[p], row[q]);
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..n).map(|k| a[k][k].abs()).fold(0.0, f64::max)
}

fn relative_errors(l: &Lincs, x: &[f64]) -> f64 {
    (0..l.len())
        .map(|k| (length(x, l.atom_i[k], l.atom_j[k]) / l.target[k] - 1.0).abs())
        .fold(0.0, f64::max)
}

/// SHAKE (Q's update rule) on the LINCS constraint set to 1e-12 relative.
fn shake(l: &Lincs, x_ref: &[f64], x: &mut [f64]) -> usize {
    for it in 1..=100_000 {
        for k in 0..l.len() {
            let (i, j) = (l.atom_i[k], l.atom_j[k]);
            let (wi, wj) = (l.inverse_mass[i], l.inverse_mass[j]);
            let r: Vec<f64> = (0..3).map(|c| x[3 * i + c] - x[3 * j + c]).collect();
            let r0: Vec<f64> = (0..3)
                .map(|c| x_ref[3 * i + c] - x_ref[3 * j + c])
                .collect();
            let diff = l.target[k].powi(2) - r.iter().map(|a| a * a).sum::<f64>();
            let scp: f64 = (0..3).map(|c| r[c] * r0[c]).sum();
            let g = diff / (2.0 * scp * (wi + wj));
            for c in 0..3 {
                x[3 * i + c] += wi * g * r0[c];
                x[3 * j + c] -= wj * g * r0[c];
            }
        }
        if relative_errors(l, x) <= 1e-12 {
            return it;
        }
    }
    usize::MAX
}

// I10.1: the failure is truncation of the LINCS series on a coupled
// component with spectral radius near 1, not a defect: more expansion terms,
// more corrections or SHAKE all satisfy the same constraints.
#[test]
fn lincs_hh_failure_is_series_truncation() {
    let (sys, x, xx) = hh_projection();
    let lincs = sys.constraints.lincs.clone().unwrap();
    // Q's message: "LINCS failed for constraint 4; maximum relative error = 2.1605E-04".
    let mut probe = lincs.clone();
    let mut y = xx.clone();
    let err = probe.positions(&x, &mut y).unwrap_err();
    println!(
        "Q dev settings (order 8, 2..8 corrections): {}",
        err.message()
    );
    let k = err.constraint - 1;
    let (h7, h10) = (lincs.atom_i[k], lincs.atom_j[k]);
    println!(
        "failing constraint {}: atoms {} and {} (1-based), target {:.4} A, length at x {:.6} A, \
         topology length {:.4} A",
        k + 1,
        h7 + 1,
        h10 + 1,
        lincs.target[k],
        length(&x, h7, h10),
        length(&sys_top_x(), h7, h10)
    );
    // The connected component of constraint k (shared atoms).
    let mut comp = vec![k];
    let mut grow = true;
    while grow {
        grow = false;
        for m in 0..lincs.len() {
            if comp.contains(&m) {
                continue;
            }
            let shares = comp.iter().any(|&c| {
                [lincs.atom_i[c], lincs.atom_j[c]]
                    .iter()
                    .any(|a| *a == lincs.atom_i[m] || *a == lincs.atom_j[m])
            });
            if shares {
                comp.push(m);
                grow = true;
            }
        }
    }
    comp.sort();
    let w = &lincs.inverse_mass;
    let n = comp.len();
    let mut a = vec![vec![0.0; n]; n];
    for (r, &p) in comp.iter().enumerate() {
        for (c, &q) in comp.iter().enumerate() {
            if p == q {
                continue;
            }
            let (pi, pj, qi, qj) = (
                lincs.atom_i[p],
                lincs.atom_j[p],
                lincs.atom_i[q],
                lincs.atom_j[q],
            );
            let shared = if pi == qi || pi == qj {
                pi
            } else if pj == qi || pj == qj {
                pj
            } else {
                continue;
            };
            let sign = if (pi == shared) == (qi == shared) {
                -1.0
            } else {
                1.0
            };
            let sp = 1.0 / (w[pi] + w[pj]).sqrt();
            let sq = 1.0 / (w[qi] + w[qj]).sqrt();
            let (dp, dq) = (unit(&x, pi, pj), unit(&x, qi, qj));
            a[r][c] = sign * w[shared] * sp * sq * (dp[0] * dq[0] + dp[1] * dq[1] + dp[2] * dq[2]);
        }
    }
    let xtop = sys_top_x();
    for (r, &p) in comp.iter().enumerate() {
        println!(
            "  constraint {:>3}: atoms {:>3}-{:<3} masses {:.3}/{:.3} target {:.4} A \
             (topology {:.4} A); row of A: {:?}",
            p + 1,
            lincs.atom_i[p] + 1,
            lincs.atom_j[p] + 1,
            1.0 / w[lincs.atom_i[p]],
            1.0 / w[lincs.atom_j[p]],
            lincs.target[p],
            length(&xtop, lincs.atom_i[p], lincs.atom_j[p]),
            a[r].iter().map(|v| format!("{v:+.4}")).collect::<Vec<_>>()
        );
    }
    let rho = spectral_radius(a);
    assert!(rho > 0.95 && rho < 1.0, "spectral radius {rho}");
    println!(
        "component of {n} constraints: spectral radius of A = {rho:.5}; truncation factor rho^9 = {:.4}, \
         rho^13 = {:.4}, rho^17 = {:.4}",
        rho.powi(9),
        rho.powi(13),
        rho.powi(17)
    );
    // Error after each correction with Q's order 8.
    for order in [8usize, 12, 16, 32, 64] {
        let mut errors = Vec::new();
        for rot in 1..=8 {
            let mut l = lincs.clone();
            l.expansion_order = order;
            l.rotations = rot;
            l.max_rotations = rot;
            l.tolerance = 1.0;
            let mut y = xx.clone();
            l.positions(&x, &mut y).unwrap();
            errors.push(relative_errors(&l, &y));
        }
        let mut l = lincs.clone();
        l.expansion_order = order;
        let mut y = xx.clone();
        let outcome = match l.positions(&x, &mut y) {
            Ok(e) => format!("passes Q's 1e-6 (error {e:.3e})"),
            Err(f) => format!("fails: {}", f.message()),
        };
        assert_eq!(
            outcome.starts_with("passes"),
            order >= 32,
            "order {order}: {outcome}"
        );
        println!(
            "order {order:>2}: error after 1..8 corrections {:?}; {outcome}",
            errors
                .iter()
                .map(|e| format!("{e:.2e}"))
                .collect::<Vec<_>>()
        );
    }
    for rot in [16usize, 32, 64] {
        let mut l = lincs.clone();
        l.max_rotations = rot;
        let mut y = xx.clone();
        let outcome = match l.positions(&x, &mut y) {
            Ok(e) => format!("passes (error {e:.3e})"),
            Err(f) => format!("fails: {}", f.message()),
        };
        assert_eq!(
            outcome.starts_with("passes"),
            rot >= 32,
            "{rot} corrections: {outcome}"
        );
        println!("order 8 with up to {rot} corrections: {outcome}");
    }
    let mut y = xx.clone();
    let iterations = shake(&lincs, &x, &mut y);
    assert!(iterations < 1000);
    println!(
        "SHAKE on the same constraints: {iterations} iterations to 1e-12 (error {:.2e})",
        relative_errors(&lincs, &y)
    );
}

fn sys_top_x() -> Vec<f64> {
    topology::read(&fixture("constraints/default_h_hh/system.top"))
        .unwrap()
        .xtop
}

// ---------------------------------------------------------------------------
// Issue #11 (I11.2): is the force the gradient of the reported potential?
// Central differences of the total potential against the gradient `d` of
// pot_energy, on the C8 system (no constraints, polarisation off) after
// 201 steps of 0.5 fs, for every solute atom and a sample of water atoms.
// Polarisation restraint off: it is updated during pot_energy every 100
// steps and is not a function of x alone.

/// The C8 input; `polkey` is `polarisation` (as C8 wrote it: ignored by Q,
/// restraint on) or `polarization` (restraint off).
fn c8_input(constraints: &str, steps: usize, stepsize: f64, polkey: &str) -> String {
    format!(
        "[MD]
steps                     {steps}
stepsize                  {stepsize}
temperature               300.0
bath_coupling             1.0e9
random_seed               112
initial_temperature       300.0
{constraints}lrf                       off

[cut-offs]
solute_solvent            99.0
solute_solute             99.0
solvent_solvent           99.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              20

[solvent]
radial_force              60.0
{polkey:<26}off
polarisation_force        20.0
charge_correction         off

[intervals]
output                    1
non_bond                  1

[files]
topology                  system.top
final                     final.re
"
    )
}

#[test]
#[ignore = "diagnostic: cargo test --release --test constraints_issues -- --ignored --nocapture"]
fn drift_gradient_audit() {
    let top = topology::read(&fixture("sphere/na_water_shake_constraints.top")).unwrap();
    let inp = input::parse(&c8_input(
        "shake_solvent             off\n",
        201,
        0.5,
        "polarization",
    ))
    .unwrap();
    let mut sys = System::try_new(&top, None, &inp).unwrap();
    let mut x = top.xtop.clone();
    let (mut v, _) = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap();
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    for istep in 0..201 {
        sys.step(istep, &mut x, &mut v).unwrap();
    }
    sys.make_pair_lists(&x);
    let (e0, d) = sys.pot_energy(201, &x);
    println!(
        "nat_solute {}, natom {}; energies: pp {:.3}/{:.3} pw {:.3}/{:.3} ww {:.3}/{:.3} radial {:.3} \
         shell {:.3} pol {:.3} fix {:.3} bonded {:.3}/{:.3}/{:.3}/{:.3}",
        top.nat_solute,
        sys.natom,
        e0.pp_el,
        e0.pp_vdw,
        e0.pw_el,
        e0.pw_vdw,
        e0.ww_el,
        e0.ww_vdw,
        e0.radial,
        e0.shell,
        e0.water_pol,
        e0.fix,
        e0.bond,
        e0.angle,
        e0.torsion,
        e0.improper
    );
    let h = 1.0e-5;
    let mut atoms: Vec<usize> = (0..top.nat_solute).collect();
    // Waters sorted by distance from the origin of the sphere: innermost,
    // middle and outermost.
    let mut waters: Vec<(f64, usize)> = (top.nat_solute..sys.natom)
        .step_by(3)
        .map(|o| ((0..3).map(|c| x[3 * o + c].powi(2)).sum::<f64>().sqrt(), o))
        .collect();
    waters.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let nw = waters.len();
    for &k in &[0, 1, nw / 2, nw / 2 + 1, nw - 3, nw - 2, nw - 1] {
        let o = waters[k].1;
        atoms.extend([o, o + 1, o + 2]);
    }
    let mut worst = (0.0f64, 0usize);
    for &i in &atoms {
        let mut row = Vec::new();
        for c in 0..3 {
            let mut xp = x.clone();
            xp[3 * i + c] += h;
            let ep = sys.pot_energy(201, &xp).0.totals(&sys.lambdas).potential;
            let mut xm = x.clone();
            xm[3 * i + c] -= h;
            let em = sys.pot_energy(201, &xm).0.totals(&sys.lambdas).potential;
            let fd = (ep - em) / (2.0 * h);
            let err = (fd - d[3 * i + c]).abs();
            if err > worst.0 {
                worst = (err, i);
            }
            row.push(format!("{:+.5}/{:+.5}", fd, d[3 * i + c]));
        }
        let r = (0..3).map(|c| x[3 * i + c].powi(2)).sum::<f64>().sqrt();
        println!("atom {:>5} r {:6.2} A: FD/analytic {:?}", i + 1, r, row);
    }
    println!(
        "largest |FD - analytic| = {:.3e} kcal/mol/A at atom {}",
        worst.0,
        worst.1 + 1
    );
}
