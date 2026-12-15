//! Review criterion W4 (docs/post-pr23-review.md): the CPU fast mode with
//! LRF builds its compact lists directly and leaves the legacy pair lists
//! unbuilt. Every reader of the legacy lists must still find them: the
//! read-only accessors, the serial nonbonded gradient, and a force call
//! after the mode is switched between two list builds.

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, restart, topology};
use serde_json::Value;

/// Thrombin (arithmetic rule, LRF, SPC water) from the relaxed restart.
fn thrombin() -> (System, Vec<f64>) {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
    )
    .unwrap();
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let mut sys = System::new(&top, Some(&fep), &inp);
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let n = sys.restraints.shells.len();
    if let Some(t) = r.theta_corr(n).unwrap() {
        for (s, t) in sys.restraints.shells.iter_mut().zip(t) {
            s.theta_corr = t;
        }
    }
    (sys, r.x)
}

fn built(fast: bool) -> (System, Vec<f64>) {
    let (mut sys, x) = thrombin();
    sys.set_fast(fast);
    sys.make_pair_lists(&x);
    (sys, x)
}

fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits())
}

/// The serial nonbonded gradient reads the legacy lists; in the fast mode
/// it must return what it returns in the exact mode (to rounding: the LRF
/// fields are accumulated in another order).
#[test]
#[ignore = "solvated fixture"]
fn nonbonded_gradient_in_fast_mode() {
    let (mut exact, x) = built(false);
    let (mut fast, _) = built(true);
    assert!(fast.fast_kernels().is_some_and(|k| k.pp_pairs > 0));
    let (a, b) = (exact.nonbonded_gradient(&x), fast.nonbonded_gradient(&x));
    // Same lists and kernels; only the LRF fields are accumulated in the
    // fast mode's order (rounding).
    let worst = a
        .iter()
        .zip(&b)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0, f64::max);
    assert!(
        worst <= 1e-11,
        "nonbonded_gradient differs in the fast mode: {worst:e}"
    );
    // The fast force call afterwards is unchanged by the legacy lists.
    let (mut fresh, _) = built(true);
    let (_, d1) = fast.pot_energy(0, &x);
    let (_, d2) = fresh.pot_energy(0, &x);
    assert!(same(&d1, &d2));
}

/// `pair_lists` and `list_sizes` describe the same lists in both modes.
#[test]
#[ignore = "solvated fixture"]
fn pair_lists_in_fast_mode() {
    let (mut exact, _) = built(false);
    let (mut fast, _) = built(true);
    assert_eq!(exact.list_sizes(), fast.list_sizes());
    let (pp, pw, ww) = exact.pair_lists();
    let (fpp, fpw, fww) = fast.pair_lists();
    assert!(!pp.is_empty() && !pw.is_empty() && !ww.is_empty());
    let key = |p: &rustfep::nonbonded::Pair| (p.i(), p.j());
    assert!(
        pp.iter().map(key).eq(fpp.iter().map(key)),
        "pp lists differ"
    );
    assert!(
        pw.iter().map(key).eq(fpw.iter().map(key)),
        "pw lists differ"
    );
    assert_eq!(ww, fww);
    assert_eq!(exact.list_sizes(), fast.list_sizes());
}

/// Leaving the fast mode between two list builds: the next force call is
/// the exact mode's, bit for bit.
#[test]
#[ignore = "solvated fixture"]
fn leave_fast_mode_between_builds() {
    let (mut exact, x) = built(false);
    let (mut sys, _) = built(true);
    sys.set_fast(false);
    let (ee, de) = exact.pot_energy(0, &x);
    let (es, ds) = sys.pot_energy(0, &x);
    let n = de
        .iter()
        .zip(&ds)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let worst = de
        .iter()
        .zip(&ds)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(
        n == 0,
        "{n} gradient components differ (max {worst:e}); pp_el {} vs {}",
        ee.pp_el,
        es.pp_el
    );
    assert_eq!(ee.pp_el.to_bits(), es.pp_el.to_bits());
    assert_eq!(ee.pw_el.to_bits(), es.pw_el.to_bits());
    assert_eq!(ee.ww_el.to_bits(), es.ww_el.to_bits());
}

/// Entering the fast mode between two list builds: the next force call
/// uses the current lists (the fast mode's own result on these lists).
#[test]
#[ignore = "solvated fixture"]
fn enter_fast_mode_between_builds() {
    let (mut fast, x) = built(true);
    let (mut sys, _) = built(false);
    sys.set_fast(true);
    let (ef, df) = fast.pot_energy(0, &x);
    let (es, ds) = sys.pot_energy(0, &x);
    assert!(
        same(&df, &ds),
        "gradient differs after entering the fast mode"
    );
    assert_eq!(ef.pp_el.to_bits(), es.pp_el.to_bits());
    assert_eq!(ef.ww_el.to_bits(), es.ww_el.to_bits());
}

/// As above, after an earlier fast build at other coordinates: no stale
/// compact list may be read.
#[test]
#[ignore = "solvated fixture"]
fn reenter_fast_mode_with_stale_compact_lists() {
    let (mut fast, x) = built(true);
    let (mut sys, _) = thrombin();
    // An earlier fast build on displaced coordinates.
    let moved: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(k, v)| v + 0.3 * ((k % 7) as f64 - 3.0) / 3.0)
        .collect();
    sys.set_fast(true);
    sys.make_pair_lists(&moved);
    sys.set_fast(false);
    sys.make_pair_lists(&x);
    sys.set_fast(true);
    let (_, df) = fast.pot_energy(0, &x);
    let (_, ds) = sys.pot_energy(0, &x);
    assert!(
        same(&df, &ds),
        "stale compact lists after re-entering the fast mode"
    );
}
