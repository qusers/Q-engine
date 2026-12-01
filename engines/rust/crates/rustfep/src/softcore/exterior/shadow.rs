//! Unit-test instrument only. Count at the actual decision in each kernel
//! and check its bound against both states' real scalar radii at this pair.

use super::*;
use crate::softcore::{eval_gapsys_coulomb, eval_gapsys_lj};
use std::cell::Cell;

// [QP pairs, QW sites], each [total, eligible, exterior]. No test shares
// counters with another; both exact nonlinear kernels run on the caller.
thread_local! {
    static COUNTS: Cell<[[usize; 3]; 2]> = const { Cell::new([[0; 3]; 2]) };
}

pub(crate) fn take_counts() -> [[usize; 3]; 2] {
    COUNTS.take()
}

fn count(kernel: usize, r2: f64, bound: f64, g: Option<Geometry>) {
    let mut c = COUNTS.get();
    c[kernel][0] += 1;
    c[kernel][1] += usize::from(eligible(r2, bound));
    c[kernel][2] += usize::from(g.is_some());
    COUNTS.set(c);
}

pub(super) fn ineligible_qp() {
    count(0, 0.0, f64::INFINITY, None);
}

// Called only at a preflight rejection, before the scalar whole-list call.
// No entry was eligible or exterior; count the list, not just the bad site.
pub(super) fn whole_fallback(kernel: usize, n: usize) {
    let mut c = COUNTS.get();
    c[kernel][0] += n;
    COUNTS.set(c);
}

fn check(r2: f64, bound: f64, g: Option<Geometry>, lj: (f64, f64, f64), q: (f64, f64)) {
    let (a, b, rlj) = lj;
    let (qq, rq) = q;
    assert!(
        rlj <= bound && rq <= bound,
        "scalar radii ({rlj}, {rq}) exceed {bound}"
    );
    if let Some(g) = g {
        let t = g.terms(a, b, qq);
        let (lj, dlj, ol) = eval_gapsys_lj(a, b, rlj, r2);
        let (el, del, oq) = eval_gapsys_coulomb(qq, rq, r2);
        assert!(!ol && !oq);
        assert_eq!(
            [t.lj, t.dlj, t.el, t.del].map(f64::to_bits),
            [lj, dlj, el, del].map(f64::to_bits)
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn qp(
    nl: &Nonlinear,
    qp: &QPairs,
    sp: &SolutePairs,
    p: &QPPair,
    lam: &[f64],
    r2: f64,
    bound: f64,
    g: Option<Geometry>,
) {
    count(0, r2, bound, g);
    if eligible(r2, bound) {
        let jt = sp.iac[p.j];
        let qj = sp.atoms[p.j].crg;
        for (s, &l) in lam.iter().enumerate() {
            let (a, b, sigma) = nl.qp_pair(p.iq, jt, s, p.ljcod);
            let qi = qp.qcrg[p.iq][s];
            let (rlj, rq) = if nl.enabled[p.iq][s] {
                let qi_e = f64::from(qi) / nl.sqrt_cc;
                let qj_e = f64::from(qj) / nl.sqrt_cc;
                nl.radii(p.iq, jt, s, p.ljcod, sigma, qi_e, qj_e, l)
            } else {
                (0.0, 0.0)
            };
            check(r2, bound, g, (a, b, rlj), (f64::from(qi * qj), rq));
        }
    }
}

pub(super) fn qw(states: &[[WaterSite; 2]], site: usize, r2: f64, bound: f64, g: Option<Geometry>) {
    count(1, r2, bound, g);
    if eligible(r2, bound) {
        for state in states {
            let w = state[site];
            check(r2, bound, g, (w.c12, w.c6, w.rlj), (w.qq, w.rq));
        }
    }
}

#[test]
fn rounded_transition_and_signed_zero_terms() {
    // Test r, not nextafter(r²). The returned Cartesian update can contain
    // -0 even for positive potentials; never substitute a combined dv.
    let bound = 2.375f64;
    for r in [bound.next_down(), bound, bound.next_up()] {
        let r2 = r * r;
        assert_eq!(r2.sqrt(), r);
        let g = Geometry::exterior(r2, bound);
        assert_eq!(g.is_some(), r >= bound);
        for (a, b, qq) in [
            (9.7, 3.13, -1.43),
            (-0.0, 0.0, -0.0),
            (0.0, 3.13, 0.0),
            (9.7, -0.0, -1.43),
        ] {
            check(r2, bound, g, (a, b, bound), (qq, bound));
        }
    }
    for bad in [f64::NAN, f64::INFINITY, -1.0, 0.0, -0.0] {
        assert!(Geometry::exterior(bad, 0.0).is_none());
    }
}
