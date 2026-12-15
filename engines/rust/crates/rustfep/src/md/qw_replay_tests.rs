//! Isolated exact QW bit oracle. Only the ignored T15 test needs the sealed
//! restart; the other inputs are from the pinned softcore-constraints set.

use super::*;
use crate::reference::fixture;
use crate::softcore::qw_replay::COMPLETED;
use crate::{fep, input, topology};
use std::fs;

fn pool(n: usize, f: impl FnOnce() + Send) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
        .install(f);
}

fn case(rule: &str, method: &str, lam: [f64; 2]) -> (System, Vec<f64>) {
    let tag = if rule == "geometric" {
        "_geometric"
    } else {
        ""
    };
    let dir = format!("softcore-constraints/{method}{tag}_lincs_settle_l050");
    let text = |name: &str| fs::read_to_string(fixture(&format!("{dir}/{name}"))).unwrap();
    let top = topology::read(&fixture(&format!("softcore-constraints/{rule}.top"))).unwrap();
    let f = fep::load(&text("system.fep"), &top).unwrap();
    let mut inp = input::parse(&text("run.inp")).unwrap();
    inp.lambdas = lam.to_vec();
    let mut sys = System::new(&top, Some(&f), &inp);
    sys.set_fast(false);
    // Synthetic tests run in private pools, independent of the
    // process's configured default. Never override these in the T15 test.
    sys.par.on = true;
    let w = sys.nat_solute;
    assert!(sys.sv.nwat >= 4);
    assert_eq!(sys.q.as_ref().unwrap().0.iqseq.len(), 4);
    sys.qw_list = [w + 6, w, w + 3, w]
        .into_iter()
        .cycle()
        .take(2048)
        .collect();
    sys.qw_list.push(w + 9); // unique late water after two full replay tiles
    (sys, top.xtop)
}

/// GPU list setup bypasses the normal CPU rebuild. Swapping the two
/// waters across the cutoff changes neither the list length nor the
/// skin validity. WorkNear must still be discarded on replacement.
#[test]
fn gpu_list_setup_invalidates_neq_work_pairs() {
    let (mut sys, mut x) = case("arithmetic", "gapsys", [0.5, 0.5]);
    sys.rcq = sys.rexcl_o / 2.0;
    let mut oxygens = (sys.nat_solute..sys.natom)
        .step_by(3)
        .filter(|&i| !sys.sp.excl[i]);
    let a = oxygens.next().unwrap();
    let b = oxygens.next().unwrap();
    let [cx, cy, cz] = sys.xpcent;
    let cutoff = cx + sys.rcq;
    x[3 * a..3 * a + 3].copy_from_slice(&[cutoff - 0.1, cy, cz]);
    x[3 * b..3 * b + 3].copy_from_slice(&[cutoff + 0.1, cy, cz]);
    sys.ensure_q_lists_for_gpu(&x);
    let len = sys.qw_list.len();
    assert!(sys.qw_list.contains(&a) && !sys.qw_list.contains(&b));
    sys.neq_work_near(&x);
    assert!(sys.work_near.is_some());

    x.swap(3 * a, 3 * b);
    sys.ensure_q_lists_for_gpu(&x);
    assert_eq!(sys.qw_list.len(), len);
    assert!(!sys.qw_list.contains(&a) && sys.qw_list.contains(&b));
    assert!(sys.work_near.is_none());
}

fn seed(n: usize) -> Vec<f64> {
    (0..n)
        .map(|k| [-0.0, 0.03125, 0.0, -2.75, 17.33][k % 5])
        .collect()
}

fn bits(label: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (k, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{label}[{k}] = {a:e}, expected {b:e}"
        );
    }
}

fn scalar(sys: &System, x: &[f64], d: &mut [f64]) -> Vec<(f64, f64)> {
    let qp = &sys.q.as_ref().unwrap().0;
    qp.nonlinear
        .as_ref()
        .unwrap()
        .qw_energy(qp, &sys.sp, &sys.sv, &sys.qw_list, &sys.lambdas, x, d)
}

// Calls the production dispatch, including its whole-call fallback.
fn compare(sys: &System, x: &[f64], incoming: &[f64]) -> (Vec<f64>, (usize, usize)) {
    let (mut d, mut ds) = (incoming.to_vec(), incoming.to_vec());
    let es = scalar(sys, x, &mut ds);
    COMPLETED.take();
    let e = sys.step_qw(x, &mut d).expect("eligible ordinary step");
    bits("gradient", &d, &ds);
    assert_eq!((e.len(), es.len()), (2, 2));
    for s in 0..2 {
        bits("state (el,lj)", &[e[s].0, e[s].1], &[es[s].0, es[s].1]);
    }
    (d, COMPLETED.take())
}

// Not only equality *after* the scalar fallback: the abandoned attempt
// must not have applied any updates, even from an earlier finite tile.
fn abandoned(sys: &System, x: &[f64], incoming: &[f64]) {
    let qp = &sys.q.as_ref().unwrap().0;
    let mut d = incoming.to_vec();
    assert!(
        qp.nonlinear
            .as_ref()
            .unwrap()
            .try_qw_replay(qp, &sys.sp, &sys.sv, &sys.qw_list, &sys.lambdas, x, &mut d)
            .is_none()
    );
    bits("before scalar fallback", &d, incoming);
}

fn completed(sys: &System, (pairs, chunks): (usize, usize)) {
    let nq = sys.q.as_ref().unwrap().0.iqseq.len();
    assert_eq!(pairs, nq * sys.qw_list.len());
    assert!(pairs >= 4096 && chunks > 1);
}

fn site_counts(sys: &System, before: &[f64], after: &[f64]) -> [usize; 3] {
    std::array::from_fn(|site| {
        sys.qw_list
            .iter()
            .filter(|&&j| {
                let a = 3 * (j + site);
                (a..a + 3).any(|k| before[k] != after[k])
            })
            .count()
    })
}

// Repeated and nonmonotone water rows and Q indices, missing water rows,
// zero/disabled components, signed zeros (including equal coordinates),
// endpoint and mixed weights. The last four pairs are a short chunk.
fn ordered(rule: &str) {
    pool(4, || {
        for lam in [[-0.0, 1.0], [1.0, 0.0], [0.25, 0.75]] {
            let (mut sys, mut x) = case(rule, "gapsys", lam);
            let qp = &mut sys.q.as_mut().unwrap().0;
            qp.iqseq.swap(0, 2);
            qp.iqseq[3] = qp.iqseq[0];
            // The ignored sign of a zero product is visible in certain
            // incoming zero components. Set up a finite, nonoverlapping row.
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                x[3 * i..3 * i + 3].copy_from_slice(&[-(iq as f64), -0.0, 0.0]);
            }
            let waters = x[3 * sys.nat_solute..].as_chunks_mut::<3>().0;
            for (k, xyz) in waters.iter_mut().enumerate() {
                *xyz = [1.1 + 0.37 * k as f64, 0.0, -0.0];
            }
            // Exercise non-code-1 water parameters too (the scalar QW
            // routine does not reject code 3). Keep the O path at code 1.
            let h = sys.sp.iac[sys.nat_solute + 1];
            sys.sp.ljcod[h][sys.sp.iac[qp.iqseq[1]]] = 3;
            let incoming = seed(x.len());
            let (d, counts) = compare(&sys, &x, &incoming);
            completed(&sys, counts);
            assert!(site_counts(&sys, &incoming, &d).iter().all(|&n| n > 0));
            bits(
                "unlisted waters",
                &d[3 * (sys.nat_solute + 12)..],
                &incoming[3 * (sys.nat_solute + 12)..],
            );
        }
    });
}

#[test]
fn arithmetic_ordered_qw_bits() {
    ordered("arithmetic");
}

#[test]
fn geometric_ordered_qw_bits() {
    ordered("geometric");
}

#[test]
fn late_overlap_preserves_scalar_panic_and_prefix() {
    pool(4, || {
        let (sys, x) = case("arithmetic", "gapsys", [0.5, 0.5]);
        let i = sys.q.as_ref().unwrap().0.iqseq[0];
        let incoming = seed(x.len());
        for (site, name) in [(0, "oxygen"), (2, "hydrogen")] {
            let mut x = x.clone();
            let j = *sys.qw_list.last().unwrap() + site;
            x.copy_within(3 * i..3 * i + 3, 3 * j);
            abandoned(&sys, &x, &incoming);
            let run = |candidate| {
                let mut d = incoming.clone();
                let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if candidate {
                        sys.step_qw(&x, &mut d).unwrap()
                    } else {
                        scalar(&sys, &x, &mut d)
                    }
                }))
                .unwrap_err();
                let message = err
                    .downcast_ref::<String>()
                    .map(String::as_str)
                    .or_else(|| err.downcast_ref::<&str>().copied())
                    .unwrap();
                assert_eq!(
                    message,
                    format!(
                        "nonlinear softcore encountered exact overlap in an active Q-water {name} pair"
                    )
                );
                d
            };
            let ds = run(false);
            assert_ne!(ds, incoming); // only scalar is allowed to write that prefix
            bits("gradient at panic", &run(true), &ds);
        }
    });
}

#[test]
fn signed_nan_inputs_and_nonfinite_results_abandon_whole_call() {
    pool(4, || {
        let (mut sys, x) = case("geometric", "gapsys", [1.0, 0.0]);
        let j = *sys.qw_list.last().unwrap() + 2;
        let i = sys.q.as_ref().unwrap().0.iqseq[0];
        let incoming = seed(x.len());
        let check = |sys: &System, x: &[f64], d: &[f64]| {
            abandoned(sys, x, d);
            assert_eq!(compare(sys, x, d).1, (0, 0));
        };
        for (bad_x, bad_d) in [(true, false), (false, true), (true, true)] {
            let (mut x, mut d) = (x.clone(), incoming.clone());
            if bad_x {
                x[3 * j] = f64::from_bits(0xfff8_0000_000a_bcde);
            }
            if bad_d {
                d[3 * j] = f64::from_bits(0x7ff8_1234_0000_0001);
            }
            check(&sys, &x, &d);
        }
        let mut huge = x.clone();
        huge[3 * j] = f64::MAX; // finite inputs, squared distance overflows
        check(&sys, &huge, &incoming);
        let mut near = x.clone();
        near[3 * i..3 * i + 3].fill(0.0);
        near[3 * j..3 * j + 3].copy_from_slice(&[1.0e-120, 0.0, 0.0]);
        check(&sys, &near, &incoming); // Coulomb derivative overflows at nonzero r²
        sys.sv.crg_hw = f32::from_bits(0xffc0_beef);
        check(&sys, &x, &incoming); // nonfinite REAL water parameter
    });
}

#[test]
fn finite_terms_overflow_replayed_gradient_or_energy() {
    pool(4, || {
        for lam in [[1.0, 0.0], [0.0, 1.0]] {
            let (mut sys, mut x) = case("geometric", "gapsys", lam);
            let qp = &mut sys.q.as_mut().unwrap().0;
            // Finite ordinary LJ at r=1. With state 1 at weight zero its
            // *energy* must still be summed, and overflows on repeated rows.
            let ty = qp.qiac[0][0];
            qp.qavdw[ty][0] = 1.0e306;
            qp.qbvdw[ty][0] = 1.0;
            let o = sys.sp.iac[sys.nat_solute];
            sys.sp.avdw[o] = [1.0; 3];
            sys.sp.bvdw[o] = [1.0; 3];
            let h = sys.sp.iac[sys.nat_solute + 1];
            assert_ne!(o, h);
            sys.sp.avdw[h] = [0.0; 3];
            sys.sp.bvdw[h] = [0.0; 3];
            for flags in &mut qp.nonlinear.as_mut().unwrap().enabled {
                flags.fill(false);
            }
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                x[3 * i..3 * i + 3].copy_from_slice(&[-10.0 * iq as f64, 0.0, 0.0]);
            }
            for xyz in x[3 * sys.nat_solute..].as_chunks_mut::<3>().0 {
                *xyz = [100.0, 0.0, 0.0];
            }
            let i = qp.iqseq[0];
            let near = *sys.qw_list.last().unwrap();
            x[3 * near] = 1.0;
            let mut d = seed(x.len());
            if lam[0] == 1.0 {
                completed(&sys, compare(&sys, &x, &d).1); // terms and ordinary sums finite
                d[3 * i] = f64::MAX; // subtracting the negative LJ product overflows
            } else {
                sys.qw_list.fill(near);
            }
            abandoned(&sys, &x, &d);
            let mut ds = d.clone();
            let es = scalar(&sys, &x, &mut ds);
            if lam[0] == 1.0 {
                assert!(es.iter().all(|(el, lj)| el.is_finite() && lj.is_finite()));
                assert!(!ds[3 * i].is_finite());
            } else {
                assert!(!es[0].1.is_finite());
                assert!(ds.iter().all(|g| g.is_finite()));
            }
            assert_eq!(compare(&sys, &x, &d).1, (0, 0));
        }
    });
}

#[test]
fn zero_weight_overlap_uses_scalar_without_rejecting_the_run() {
    pool(4, || {
        let (sys, mut x) = case("geometric", "gapsys", [-0.0, 1.0]);
        let i = sys.q.as_ref().unwrap().0.iqseq[2]; // charged H -> DUM
        let j = *sys.qw_list.last().unwrap() + 2;
        x.copy_within(3 * i..3 * i + 3, 3 * j);
        let d = seed(x.len());
        abandoned(&sys, &x, &d);
        assert_eq!(compare(&sys, &x, &d).1, (0, 0));
    });
}

fn excluded(sys: &System, x: &[f64]) {
    let incoming = seed(x.len());
    let mut d = incoming.clone();
    assert!(sys.step_qw(x, &mut d).is_none());
    bits("excluded", &d, &incoming);
}

#[test]
fn ordinary_step_enters_only_at_or_above_threshold() {
    pool(4, || {
        let (mut sys, x) = case("arithmetic", "gapsys", [0.5, 0.5]);
        // Use the real Q-water list builder, then extend its listed waters
        // to the dispatch threshold. The excluded oxygen stays excluded.
        let absent = sys.nat_solute;
        sys.sp.excl[absent] = true;
        sys.make_pair_lists(&x);
        assert!(!sys.qw_list.contains(&absent));
        sys.qw_list = sys.qw_list.iter().copied().cycle().take(1024).collect();
        let last = sys.qw_list.pop().unwrap();
        excluded(&sys, &x); // 4092 entries
        sys.qw_list.push(last);
        let incoming = seed(x.len());
        let (d, counts) = compare(&sys, &x, &incoming);
        completed(&sys, counts);
        bits(
            "excluded water",
            &d[3 * absent..3 * absent + 9],
            &incoming[3 * absent..3 * absent + 9],
        );
        sys.pot_energy_for(1, &x, true);
        assert_eq!(COMPLETED.take(), counts); // the actual step's force assembly
        sys.pot_energy(0, &x); // public/diagnostic, SD and FIRE both phases
        assert_eq!(COMPLETED.take(), (0, 0));
        sys.nonbonded_gradient(&x);
        assert_eq!(COMPLETED.take(), (0, 0));
    });
}

#[test]
fn method_thread_mode_source_and_foreign_exclusions() {
    pool(1, || {
        let (sys, x) = case("arithmetic", "gapsys", [0.5, 0.5]);
        excluded(&sys, &x); // even if configured for threads, no runnable parallel pool
    });
    pool(4, || {
        let (beutler, x) = case("geometric", "beutler", [0.5, 0.5]);
        excluded(&beutler, &x);
        let (mut sys, x) = case("arithmetic", "gapsys", [-0.0, 1.0]);
        sys.par.on = false;
        excluded(&sys, &x);
        sys.par.on = true;
        sys.lambdas[0] = 0.0;
        excluded(&sys, &x); // not bitwise the startup source
        sys.lambdas[0] = -0.0;
        sys.pbc = Some(PbcBox::new([40.0; 3], [0.0; 3]));
        excluded(&sys, &x);
        sys.pbc = None;
        sys.neq = Some(Neq {
            sigmoidal: false,
            l_sigmoid: 1.0,
            nsteps: 10,
            q_compat: false,
        });
        excluded(&sys, &x);
        sys.neq = None;
        sys.par.fast = true;
        excluded(&sys, &x);
        sys.par.fast = false;
        sys.q
            .as_mut()
            .unwrap()
            .0
            .nonlinear
            .as_mut()
            .unwrap()
            .general = true;
        excluded(&sys, &x); // direct foreign, even at startup lambda
        // The fast kernel's general-radius fallback is still the scalar call.
        let qp = &sys.q.as_ref().unwrap().0;
        let mut d = seed(x.len());
        let mut ds = d.clone();
        let es = scalar(&sys, &x, &mut ds);
        COMPLETED.take();
        let e = sys
            .sv
            .qw_energy_fast(&sys.sp, qp, &sys.qw_list, &sys.lambdas, &x, &mut d);
        assert_eq!(COMPLETED.take(), (0, 0));
        bits("fast fallback", &d, &ds);
        for s in 0..2 {
            bits(
                "fast fallback energy",
                &[e[s].0, e[s].1],
                &[es[s].0, es[s].1],
            );
        }
        let qp = &mut sys.q.as_mut().unwrap().0;
        qp.nonlinear.as_mut().unwrap().general = false;
        qp.nstates = 1;
        excluded(&sys, &x);
        sys.q.as_mut().unwrap().0.nonlinear = None;
        sys.q.as_mut().unwrap().0.nstates = 2;
        excluded(&sys, &x); // linear
    });
}

// Needs a sealed T15 restart that only an external cluster harness (not in
// this repository) provides, so it is
// compiled only with the `sealed-t15` feature (not in `scripts/check.sh`).
#[cfg(feature = "sealed-t15")]
#[test]
#[ignore = "requires reconstructed T15, exact4 and the baseline-fast16 sealed restart fd"]
fn sealed_t15_matches_scalar() {
    use crate::restart::Restart;
    use sha2::{Digest, Sha256};
    use std::path::PathBuf;

    let case = PathBuf::from(std::env::var_os("RUSTFEP_QW_T15_CASE").expect("T15 case directory"));
    let path = std::env::var("RUSTFEP_QW_RESTART").expect("inherited sealed restart fd path");
    path.strip_prefix("/proc/self/fd/")
        .expect("expected fd path")
        .parse::<u32>()
        .unwrap();
    let data = fs::read(path).unwrap(); // seal and pass_fds are the launching harness's responsibility
    let digest = |bytes: &[u8]| -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };
    assert_eq!(data.len(), 375312);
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
    let mut sys = System::new(&loaded.top, loaded.fep.as_ref(), &inp);
    assert!(sys.par.on && !sys.par.fast && sys.gpu.is_none());
    assert_eq!(
        (crate::par::threads(), rayon::current_num_threads()),
        (4, 4)
    );
    sys.make_pair_lists(&r.x);
    let incoming = seed(r.x.len());
    let (d, (pairs, chunks)) = compare(&sys, &r.x, &incoming);
    completed(&sys, (pairs, chunks));
    let [o, h1, h2] = site_counts(&sys, &incoming, &d);
    assert!(o > 0 && h1 > 0 && h2 > 0);
    sys.pot_energy_for(1, &r.x, true);
    assert_eq!(COMPLETED.take(), (pairs, chunks));
    println!(
        "qw-replay-shadow waters={} q_atoms={} pairs={pairs} chunks={chunks} oxygen={o} h1={h1} h2={h2}",
        sys.qw_list.len(),
        sys.q.as_ref().unwrap().0.iqseq.len()
    );
}
