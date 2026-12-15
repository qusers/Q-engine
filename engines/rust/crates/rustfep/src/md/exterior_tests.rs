//! Bitwise comparisons to the untouched full scalar kernels. Tests except
//! the ignored T15 diagnostic use pinned softcore-constraints inputs only.

use super::*;
use crate::fep::SoftcoreMethod;
use crate::reference::fixture;
use crate::softcore::exterior::shadow::take_counts;
use crate::{fep, input, topology};
use std::fs;

fn fixture_inputs(rule: &str, method: &str) -> (Topology, Fep, QdynInput) {
    let prefix = "softcore-constraints";
    let tag = if rule == "geometric" {
        "_geometric"
    } else {
        ""
    };
    let case = format!("{prefix}/{method}{tag}_lincs_settle_l050");
    let top = topology::read(&fixture(&format!("{prefix}/{rule}.top"))).unwrap();
    let text = |name: &str| fs::read_to_string(fixture(&format!("{case}/{name}"))).unwrap();
    let f = fep::load(&text("system.fep"), &top).unwrap();
    let inp = input::parse(&text("run.inp")).unwrap();
    (top, f, inp)
}

fn sys_at(top: &Topology, f: &Fep, inp: &QdynInput, x: &[f64]) -> System {
    let mut sys = System::new(top, Some(f), inp);
    sys.set_fast(false);
    sys.make_pair_lists(x);
    sys
}

fn grad(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| [0.03125, -0.0, 0.0, -2.75, -0.0][k % 5])
        .collect()
}

fn energies() -> Vec<QEnergies> {
    vec![
        QEnergies {
            qp_el: -0.0,
            qp_vdw: 0.09375,
            qq_el: -0.5,
            qq_vdw: 0.0,
        },
        QEnergies {
            qp_el: -1.125,
            qp_vdw: -0.0,
            qq_el: -0.0,
            qq_vdw: 0.5,
        },
    ]
}

fn bits(label: &str, candidate: &[f64], scalar: &[f64]) {
    assert_eq!(candidate.len(), scalar.len());
    for (i, (&c, &s)) in candidate.iter().zip(scalar).enumerate() {
        assert_eq!(
            c.to_bits(),
            s.to_bits(),
            "{label}[{i}]: candidate {c:e}, scalar {s:e}"
        );
    }
}

fn compare(sys: &System, x: &[f64], water: bool) -> [usize; 3] {
    compare_seeded(sys, x, water, grad(x.len()), energies())
}

fn compare_seeded(
    sys: &System,
    x: &[f64],
    water: bool,
    mut d: Vec<f64>,
    q: Vec<QEnergies>,
) -> [usize; 3] {
    let (qp, _) = sys.q.as_ref().unwrap();
    let nl = qp.nonlinear.as_ref().unwrap();
    let mut e = Energies {
        q,
        qw: vec![(0.75, -0.0), (-0.0, -0.0625)],
        ..Default::default()
    };
    let (mut ds, mut es) = (d.clone(), e.clone());
    // QP adds to the seeded Q energies. QW replaces the seeded QW
    // vector (internally, the full scalar kernel starts from zero).
    let n = if water {
        es.qw = nl.qw_energy(qp, &sys.sp, &sys.sv, &sys.qw_list, &sys.lambdas, x, &mut ds);
        sys.qw_list.len() * qp.iqseq.len() * 3
    } else {
        nl.qp_energy(
            qp,
            &sys.sp,
            &sys.qp_list,
            &sys.lambdas,
            x,
            &mut ds,
            &mut es.q,
        );
        sys.qp_list.len()
    };
    take_counts();
    sys.shadow_q_kernel(water, x, &mut d, &mut e);
    let counts = take_counts();
    let k = usize::from(water);
    assert_eq!(
        counts[k][0],
        if sys.exterior_source().is_some() {
            n
        } else {
            0
        }
    );
    assert_eq!(counts[1 - k], [0; 3]);
    bits(if water { "QW gradient" } else { "QP gradient" }, &d, &ds);
    let terms = |e: &Energies, s: usize| {
        let q = e.q[s];
        [q.qp_el, q.qp_vdw, q.qq_el, q.qq_vdw, e.qw[s].0, e.qw[s].1]
    };
    for s in 0..2 {
        bits("state energies", &terms(&e, s), &terms(&es, s));
    }
    counts[k]
}

fn compare_qp(sys: &System, x: &[f64]) -> [usize; 3] {
    compare(sys, x, false)
}

fn compare_qw(sys: &System, x: &[f64]) -> [usize; 3] {
    compare(sys, x, true)
}

fn report(label: &str, [n, e, x]: [usize; 3]) {
    assert!(
        0 < x && x <= e && e <= n,
        "{label}: {n} total, {e} eligible, {x} exterior"
    );
    println!(
        "exterior-shadow {label} total={n} eligible={e} exterior={x} fallback={}",
        n - x
    );
    println!(
        "{label}: checked both states' startup radii on {e} eligible entries; checked both states' four scalar terms on {x} exterior entries"
    );
}

fn real_lists(rule: &str) {
    let (top, f, inp) = fixture_inputs(rule, "gapsys");
    let mut sys = sys_at(&top, &f, &inp, &top.xtop);
    assert_eq!(sys.sp.geometric, rule == "geometric");
    let expected = [compare_qp(&sys, &top.xtop), compare_qw(&sys, &top.xtop)];
    report("qp", expected[0]);
    report("qw", expected[1]);
    // Prove actual entry from an exact force call, not just entry from the
    // isolated seeded oracle above. Neither lookup nor a list scan suffices.
    sys.pot_energy(0, &top.xtop);
    // A threaded exact call gives Q-solute pairs to the parallel ordered
    // replay kernel (`qp_energy_parallel`) before the exterior path is
    // tried, so only the Q-water list enters it there.
    let qp = if sys.par.on { [0; 3] } else { expected[0] };
    assert_eq!(take_counts(), [qp, expected[1]]);
}

#[test]
fn real_arithmetic_lists_match_scalar() {
    real_lists("arithmetic");
}

#[test]
fn real_geometric_lists_match_scalar() {
    real_lists("geometric");
}

#[test]
fn adjacent_radius_signed_updates_and_repeats() {
    let (top, mut f, inp) = fixture_inputs("arithmetic", "gapsys");
    // Single controlling *actual* startup radius on all atoms and both site
    // types. Duplicate both partners to test ordered sums after nonzero terms.
    f.softcore_method = SoftcoreMethod::Gapsys {
        alpha_lj: 0.01,
        alpha_q: 2.3,
        sigma_q: 0.0,
    };
    let bound = f.softcore_method.coulomb_radius(0.0, 0.0, 0.5);
    let mut sys = sys_at(&top, &f, &inp, &top.xtop);
    let p = *sys.qp_list.iter().find(|p| p.ljcod == 1).unwrap();
    let water = sys.qw_list[0];
    sys.qp_list = vec![p, p];
    sys.qw_list = vec![water, water];
    let mut x = vec![0.0; top.xtop.len()];
    for r in [bound.next_down(), bound, bound.next_up()] {
        assert_eq!((r * r).sqrt(), r);
        for a in [p.j, water, water + 1, water + 2] {
            x[3 * a..3 * a + 3].copy_from_slice(&[r, -0.0, 0.0]);
        }
        for [n, e, ext] in [compare_qp(&sys, &x), compare_qw(&sys, &x)] {
            assert!(n > 0);
            assert_eq!(e, n);
            assert_eq!(ext, if r < bound { 0 } else { n });
        }
    }
}

#[test]
fn lj_transition_uses_the_rounded_startup_radius() {
    for rule in ["arithmetic", "geometric"] {
        let (top, mut f, inp) = fixture_inputs(rule, "gapsys");
        f.softcore_method = SoftcoreMethod::Gapsys {
            alpha_lj: 0.85,
            alpha_q: 0.01,
            sigma_q: 0.0,
        };
        let mut sys = sys_at(&top, &f, &inp, &top.xtop);
        let p = *sys
            .qp_list
            .iter()
            .find(|p| p.iq == 0 && p.ljcod == 1)
            .unwrap();
        let (qp, _) = sys.q.as_ref().unwrap();
        let (i, ti, tj) = (qp.iqseq[0], qp.qiac[0][0], sys.sp.iac[p.j]);
        let (_, _, sigma) = crate::softcore::lj_pair(
            sys.sp.geometric,
            qp.qavdw[ti][0],
            qp.qbvdw[ti][0],
            sys.sp.avdw[tj][0],
            sys.sp.bvdw[tj][0],
        );
        let bound = f.softcore_method.lj_radius(sigma, 0.5);
        assert!(bound > 0.01);
        sys.qp_list = vec![p];
        let mut x = vec![0.0; top.xtop.len()];
        assert_ne!(i, p.j);
        for r in [bound.next_down(), bound, bound.next_up()] {
            x[3 * p.j] = r;
            assert_eq!(compare_qp(&sys, &x), [1, 1, usize::from(r >= bound)]);
        }
    }
}

#[test]
fn dummy_signed_zero_and_lj14_fallback() {
    let (top, f, inp) = fixture_inputs("geometric", "gapsys");
    let mut sys = sys_at(&top, &f, &inp, &top.xtop);
    let mut p = sys.qp_list[0];
    p.iq = 2; // H -> DUM: zero LJ in both states
    p.ljcod = 1;
    let (qp, _) = sys.q.as_mut().unwrap();
    qp.qcrg[p.iq] = vec![-0.0, 0.0];
    let i = qp.iqseq[p.iq];
    let mut x = top.xtop.clone();
    x[3 * i..3 * i + 3].fill(0.0);
    x[3 * p.j..3 * p.j + 3].copy_from_slice(&[64.0, -0.0, 0.0]);
    // Negative zero starting energies in energies() must become +0, even
    // though dropping a dummy would have left the same numerical value.
    sys.qp_list = vec![p, p];
    assert_eq!(compare_qp(&sys, &x), [2, 2, 2]);
    // Repeat a real charged Q atom as normal and as 1-4 with el14 scaling.
    p.iq = 0;
    sys.qp_list = vec![p, QPPair { ljcod: 3, ..p }, p];
    assert_eq!(compare_qp(&sys, &x), [3, 2, 2]);
}

#[test]
fn zero_weight_active_state_and_inactive_overlap() {
    let (top, f, mut inp) = fixture_inputs("arithmetic", "gapsys");
    inp.lambdas = vec![-0.0, 1.0];
    let mut sys = sys_at(&top, &f, &inp, &top.xtop);
    let mut p = sys.qp_list[0];
    p.iq = 2; // charged H at λ=-0; pure DUM in the state at λ=1
    sys.qp_list = vec![p];
    let mut x = top.xtop.clone();
    let i = sys.q.as_ref().unwrap().0.iqseq[p.iq];
    x[3 * i..3 * i + 3].fill(0.0);
    x[3 * p.j..3 * p.j + 3].copy_from_slice(&[80.0, 0.0, -0.0]);
    assert_eq!(compare_qp(&sys, &x), [1, 1, 1]);
    x[3 * p.j..3 * p.j + 3].fill(0.0);
    assert_eq!(compare_qp(&sys, &x), [1, 0, 0]); // inactive overlap: no panic
    sys.lambdas[0] = 0.0;
    assert!(sys.exterior_source().is_none()); // even -0 -> +0 is a different source
}

#[test]
fn fast_partial_qp_and_general_qw_keep_full_scalar_fallbacks() {
    let (top, f, inp) = fixture_inputs("geometric", "gapsys");
    let mut sys = sys_at(&top, &f, &inp, &top.xtop);
    let (sp, sv, x, lam) = (&sys.sp, &sys.sv, &top.xtop, &sys.lambdas);
    let (qp, _) = sys.q.as_mut().unwrap();
    assert!(qp.iqseq.len() > 1);
    let partial = &sys.qp_list[..1];
    // Fast also flushes zero block sums after this scalar partial run.
    let mut ds = vec![0.25; x.len()];
    let mut df = ds.clone();
    let mut es = energies();
    let mut ef = es.clone();
    let nl = qp.nonlinear.as_ref().unwrap();
    nl.qp_energy(qp, sp, partial, lam, x, &mut ds, &mut es);
    take_counts();
    qp.qp_energy_fast(sp, partial, lam, x, &mut df, &mut ef);
    assert_eq!(take_counts(), [[0; 3]; 2]);
    bits("fast partial QP gradient", &df, &ds);
    for s in 0..2 {
        bits(
            "fast partial QP energy",
            &[ef[s].qp_el, ef[s].qp_vdw],
            &[es[s].qp_el, es[s].qp_vdw],
        );
    }
    qp.nonlinear.as_mut().unwrap().general = true;
    let nl = qp.nonlinear.as_ref().unwrap();
    let es = nl.qw_energy(qp, sp, sv, &sys.qw_list, lam, x, &mut ds);
    let ef = sv.qw_energy_fast(sp, qp, &sys.qw_list, lam, x, &mut df);
    assert_eq!(take_counts(), [[0; 3]; 2]);
    bits("fast general QW gradient", &df, &ds);
    for s in 0..2 {
        bits(
            "fast general QW energy",
            &[ef[s].0, ef[s].1],
            &[es[s].0, es[s].1],
        );
    }
}

fn panics_with(f: impl FnOnce(), message: &str) {
    let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_err();
    let text = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied());
    assert_eq!(text, Some(message));
}

#[test]
fn overlap_unsupported_lj_and_nonfinite_fallbacks() {
    let (top, f, inp) = fixture_inputs("geometric", "gapsys");
    let mut sys = sys_at(&top, &f, &inp, &top.xtop);
    let mut p = sys.qp_list[0];
    p.iq = 0;
    let water = sys.qw_list[0];
    sys.qw_list = vec![water];
    let xq = sys.q.as_ref().unwrap().0.iqseq[0];
    let mut x = top.xtop.clone();
    x.copy_within(3 * xq..3 * xq + 3, 3 * p.j);
    x.copy_within(3 * xq..3 * xq + 3, 3 * water);
    let (qp, _) = sys.q.as_ref().unwrap();
    let nl = sys.exterior_source().unwrap();
    for scalar in [true, false] {
        for (code, message) in [
            (
                1,
                "nonlinear softcore encountered exact overlap in an active Q-protein pair",
            ),
            (
                2,
                "nonlinear softcore does not support exponential Q-protein pairs",
            ),
        ] {
            p.ljcod = code;
            panics_with(
                || {
                    let (mut d, mut e) = (grad(x.len()), energies());
                    if scalar {
                        nl.qp_energy(qp, &sys.sp, &[p], &sys.lambdas, &x, &mut d, &mut e);
                    } else {
                        nl.exterior_qp(qp, &sys.sp, &[p], &sys.lambdas, &x, &mut d, &mut e);
                    }
                },
                message,
            );
        }
        panics_with(
            || {
                let mut d = grad(x.len());
                if scalar {
                    nl.qw_energy(qp, &sys.sp, &sys.sv, &[water], &sys.lambdas, &x, &mut d);
                } else {
                    nl.exterior_qw(qp, &sys.sp, &sys.sv, &[water], &sys.lambdas, &x, &mut d);
                }
            },
            "nonlinear softcore encountered exact overlap in an active Q-water oxygen pair",
        );
    }
    p.ljcod = 1;
    sys.qp_list = vec![p];
    x[3 * p.j] = f64::INFINITY;
    assert_eq!(compare_qp(&sys, &x), [1, 0, 0]);
    x[3 * water] = f64::NAN;
    let [n, e, _] = compare_qw(&sys, &x);
    assert!(e < n);
    // Unlike QP, the scalar QW kernel does evaluate a non-1 site code.
    let oxygen = sys.sp.iac[sys.nat_solute];
    for &i in &qp.iqseq {
        sys.sp.ljcod[oxygen][sys.sp.iac[i]] = 2;
    }
    let [n, e, _] = compare_qw(&sys, &top.xtop);
    assert_eq!(e, 2 * n / 3); // only the two hydrogens can enter
    sys.sp.atoms[p.j].crg = f32::NAN;
    assert_eq!(compare_qp(&sys, &top.xtop), [1, 0, 0]);
}

#[test]
fn signed_nan_payload_and_incoming_sums_use_whole_scalar_call() {
    let (top, f, inp) = fixture_inputs("geometric", "gapsys");
    let mut sys = sys_at(&top, &f, &inp, &top.xtop);
    let p = *sys.qp_list.iter().find(|p| p.ljcod == 1).unwrap();
    let iqseq = &sys.q.as_ref().unwrap().0.iqseq;
    assert!(iqseq.len() >= 2 && sys.qw_list.len() >= 2);
    let later = QPPair {
        iq: (p.iq + 1) % iqseq.len(),
        ..p
    };
    sys.qp_list = vec![p, later];
    sys.qw_list.truncate(2);
    let nqw = 3 * iqseq.len() * sys.qw_list.len();
    let mut x = vec![0.0; top.xtop.len()];
    x[3 * p.j] = 64.0;
    for &j in &sys.qw_list {
        for site in 0..3 {
            x[3 * (j + site)] = 64.0;
        }
    }
    assert_eq!(compare_qp(&sys, &x), [2; 3]);
    assert_eq!(compare_qw(&sys, &x), [nqw; 3]);

    // The first QP pair / first water would still be exterior. Inject the
    // exceptional input late. Test each input on its own as well as two
    // competing NaN payloads; only the scalar call decides the result bits.
    let payload = f64::from_bits(0xfff8_0000_000a_bcde);
    for (water, atom, n) in [(false, iqseq[later.iq], 2), (true, sys.qw_list[1] + 2, nqw)] {
        for (bad_x, bad_d) in [(true, false), (false, true), (true, true)] {
            let mut xc = x.clone();
            let mut d = grad(x.len());
            if bad_x {
                xc[3 * atom + 1] = payload;
            }
            if bad_d {
                d[3 * atom + 1] = f64::from_bits(0x7ff8_0042_0000_1234);
            }
            assert_eq!(compare_seeded(&sys, &xc, water, d, energies()), [n, 0, 0]);
        }
    }
    let mut q = energies();
    q[1].qp_vdw = payload;
    assert_eq!(compare_seeded(&sys, &x, false, grad(x.len()), q), [2, 0, 0]);

    // Non-1 entries already have no shortcut. A bad coefficient on one
    // must nevertheless take even the healthy code-1 entries to scalar.
    sys.qp_list[1].ljcod = 3;
    sys.sp.el14_scale = payload;
    assert_eq!(compare_qp(&sys, &x), [2, 0, 0]);
    let oxygen = sys.sp.iac[sys.nat_solute];
    for &i in iqseq {
        sys.sp.ljcod[oxygen][sys.sp.iac[i]] = 2;
    }
    sys.sv.crg_ow = f32::from_bits(0xffc0_beef);
    assert_eq!(compare_qw(&sys, &x), [nqw, 0, 0]);
}

#[test]
fn method_mode_and_source_dispatch() {
    for method in ["beutler", "gapsys"] {
        let (top, f, inp) = fixture_inputs("arithmetic", method);
        let mut sys = sys_at(&top, &f, &inp, &top.xtop);
        let x = &top.xtop;
        let none = |sys: &mut System| {
            assert!(sys.exterior_source().is_none());
            assert_eq!(compare_qp(sys, x), [0; 3]);
            assert_eq!(compare_qw(sys, x), [0; 3]);
            sys.pot_energy(0, x);
            assert_eq!(take_counts(), [[0; 3]; 2]);
        };
        if method == "beutler" {
            none(&mut sys);
            continue;
        }
        let source = sys.lambdas.clone();
        sys.lambdas = vec![0.25, 0.75];
        none(&mut sys);
        sys.lambdas = source;
        sys.q
            .as_mut()
            .unwrap()
            .0
            .nonlinear
            .as_mut()
            .unwrap()
            .general = true;
        none(&mut sys); // direct foreign evaluation, including at source λ
        sys.q
            .as_mut()
            .unwrap()
            .0
            .nonlinear
            .as_mut()
            .unwrap()
            .general = false;
        sys.neq = Some(Neq {
            sigmoidal: false,
            l_sigmoid: 1.0,
            nsteps: 10,
            q_compat: false,
        });
        none(&mut sys); // even step 0 at the identical midpoint
        sys.neq = None;
        sys.set_fast(true);
        none(&mut sys);
        sys.set_fast(false);
        sys.pbc = Some(PbcBox::new([40.0; 3], [0.0; 3]));
        assert!(sys.exterior_source().is_none());
        sys.pbc = None;
        sys.lambdas[0] = f64::NAN;
        assert!(sys.exterior_source().is_none());
    }
}

// Needs a sealed T15 restart that only an external cluster harness (not in
// this repository) provides, so it is
// compiled only with the `sealed-t15` feature (not in `scripts/check.sh`).
#[cfg(feature = "sealed-t15")]
#[test]
#[ignore = "requires the pinned T15 midpoint and baseline fast16 sealed restart"]
fn sealed_t15_matches_scalar() {
    use crate::restart::Restart;
    use sha2::{Digest, Sha256};
    use std::path::PathBuf;

    let case =
        PathBuf::from(std::env::var_os("RUSTFEP_EXTERIOR_T15_CASE").expect("T15 case directory"));
    let restart = std::env::var_os("RUSTFEP_EXTERIOR_RESTART").expect("sealed restart fd path");
    let data = fs::read(restart).unwrap();
    let digest = |bytes: &[u8]| -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };
    assert_eq!(
        digest(&data),
        "51bc119ee624c8ae206ac9be6f20f884bdb86f9412f58bf630c3622de39e45f8"
    );
    let text = fs::read_to_string(case.join("md_0500_0500.inp")).unwrap();
    assert_eq!(
        digest(text.as_bytes()),
        "22d9247acd7d4ff6bf86613e1ff22762cc65533fc80e60835409299d61d09315"
    );
    let inp = input::parse(&text).unwrap();
    for (file, pin) in [
        (
            &inp.top_file,
            "579d78ac842931a0e027519377fb5f39cd9d909d5b54e8567258cc3bb608bc3a",
        ),
        (
            &inp.fep_file,
            "5ebb748984e73f675cb6f94b5f044ef3c4f5339966d0d9a1a4fe2347b4c64744",
        ),
    ] {
        assert_eq!(digest(&fs::read(case.join(file)).unwrap()), pin, "{file}");
    }
    assert_eq!(inp.lambdas.as_slice(), &[0.5, 0.5]);
    let loaded = crate::qdyn::load(&inp, &case).unwrap();
    let r = Restart::read(&data, loaded.top.nat_pro, inp.periodic).unwrap();
    let sys = sys_at(&loaded.top, loaded.fep.as_ref().unwrap(), &inp, &r.x);
    report("qp", compare_qp(&sys, &r.x));
    report("qw", compare_qw(&sys, &r.x));
}
