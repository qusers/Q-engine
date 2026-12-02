//! Four waters against one active Q atom. Pack each listed site once per
//! block; subsequent rows need neither gathers nor gradient scatters.

use super::{Nonlinear, QPairs, QwSite1, QwTables, water_general};
use crate::fep::SoftcoreMethod;
use crate::softcore::{gapsys_lj_abc, gapsys_q_abc};
use crate::solvent::Solvent;
use std::arch::x86_64::{
    __m256d as V, _CMP_GT_OQ, _CMP_LT_OQ, _mm256_add_pd as add, _mm256_and_pd as and,
    _mm256_blendv_pd as blend, _mm256_cmp_pd as cmp, _mm256_div_pd as div,
    _mm256_movemask_pd as bits, _mm256_mul_pd as mul, _mm256_set1_pd as splat, _mm256_setr_pd,
    _mm256_sqrt_pd as sqrt, _mm256_storeu_pd, _mm256_sub_pd as sub,
};

const HARD: u8 = 0;
const SHIFT: u8 = 1; // standard soft-core: LJ denominator only
const GAPSYS: u8 = 2;
const BEUTLER: u8 = 3;

struct Tile {
    x: [V; 3],
    grad: [V; 3],
    live: V,
}

#[target_feature(enable = "avx")]
fn lanes(v: V) -> [f64; 4] {
    let mut a = [0.0; 4];
    // SAFETY: exactly four writable doubles; no vector alignment required.
    #[allow(unsafe_code)]
    unsafe {
        _mm256_storeu_pd(a.as_mut_ptr(), v);
    }
    a
}

#[target_feature(enable = "avx")]
fn pack([a, b, c, d]: [f64; 4]) -> V {
    _mm256_setr_pd(a, b, c, d)
}

#[target_feature(enable = "avx")]
fn waters(list: &[usize], x: &[[f64; 3]]) -> [Vec<Tile>; 3] {
    std::array::from_fn(|site| {
        list.chunks(4)
            .map(|w| {
                // Repeat a real position in padding lanes, so the exceptional
                // denominator/overlap checks never see a fictitious contact.
                let xyz: [_; 4] = std::array::from_fn(|m| x[w[m.min(w.len() - 1)] + site]);
                Tile {
                    x: std::array::from_fn(|k| pack(xyz.map(|p| p[k]))),
                    grad: [splat(0.0); 3],
                    live: cmp::<_CMP_LT_OQ>(_mm256_setr_pd(0., 1., 2., 3.), splat(w.len() as f64)),
                }
            })
            .collect()
    })
}

#[target_feature(enable = "avx")]
fn scatter(tiles: &[Vec<Tile>; 3], list: &[usize], d: &mut [[f64; 3]]) {
    for (site, rows) in tiles.iter().enumerate() {
        for (t, w) in rows.iter().zip(list.chunks(4)) {
            for (k, &v) in t.grad.iter().enumerate() {
                for (&j, f) in w.iter().zip(lanes(v)) {
                    d[j + site][k] += f;
                }
            }
        }
    }
}

#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
fn row<const MODE: u8, const LJ: bool>(
    tiles: &mut [Tile],
    q: [f64; 3],
    dq: &mut [f64; 3],
    p: &QwSite1,
    method: &SoftcoreMethod,
    oxygen: bool,
    lam: f64,
    energy: &mut (f64, f64),
) {
    let zero = splat(0.0);
    let one = splat(1.0);
    let mut el = zero;
    let mut vdw = zero;
    let mut g = [zero; 3];
    let q = q.map(|v| splat(v));
    for t in tiles {
        let dx: [_; 3] = std::array::from_fn(|k| sub(t.x[k], q[k]));
        let [xx, yy, zz] = dx.map(|v| mul(v, v));
        let rr = add(add(xx, yy), zz);
        let rr2 = mul(rr, rr);
        let rr3 = mul(rr2, rr);
        let den = add(rr3, splat(p.aux));
        let den_q = if MODE == BEUTLER {
            add(rr, splat(p.rq2))
        } else {
            rr
        };
        let valid = if MODE == BEUTLER && LJ {
            and(cmp::<_CMP_GT_OQ>(den, zero), cmp::<_CMP_GT_OQ>(den_q, zero))
        } else {
            cmp::<_CMP_GT_OQ>(den_q, zero)
        };
        let (ve, vl, dv) = if MODE >= GAPSYS && bits(valid) != 15 {
            // Exact contacts have special energy/overlap semantics. Don't
            // compute a singular reciprocal before the scalar decision.
            let terms = lanes(rr)
                .map(|r| water_general(method, p.c12, p.c6, p.rlj, p.qq, p.rq, r, lam, oxygen));
            (
                pack(terms.map(|t| t.0)),
                pack(terms.map(|t| t.1)),
                pack(terms.map(|t| t.2)),
            )
        } else {
            let inv = div(one, den_q);
            let mut ve = mul(splat(p.qq), sqrt(inv));
            let mut de = mul(sub(zero, ve), inv);
            if MODE >= GAPSYS && p.qq == 0.0 {
                (ve, de) = (zero, zero);
            }
            let (mut vl, mut dl) = (zero, zero);
            let has_lj = LJ && (MODE < GAPSYS || p.c12 != 0.0 || p.c6 != 0.0);
            if has_lj {
                let shifted = MODE == SHIFT || MODE == BEUTLER;
                let r6 = if shifted {
                    div(one, den)
                } else {
                    mul(mul(inv, inv), inv)
                };
                let va = mul(mul(splat(p.c12), r6), r6);
                let vb = mul(splat(p.c6), r6);
                vl = sub(va, vb);
                let base = sub(mul(splat(6.0), vb), mul(splat(12.0), va));
                dl = if MODE == BEUTLER {
                    mul(mul(base, rr2), r6)
                } else if MODE == SHIFT {
                    mul(mul(base, mul(r6, rr3)), inv)
                } else {
                    mul(base, inv)
                };
            }
            if MODE == GAPSYS && bits(cmp::<_CMP_LT_OQ>(rr, splat(p.aux))) != 0 {
                // Strict sqrt(rr) comparisons at the switch, as in eval_*.
                // Each coefficient set has one scalar radius; only evaluate
                // it when some lane selected it (the radius is then > 0).
                let r = sqrt(rr);
                let quadratic = |(a, b, c): (f64, f64, f64)| {
                    let v = add(sub(mul(splat(a), rr), mul(splat(b), r)), splat(c));
                    (v, div(sub(mul(splat(2.0 * a), r), splat(b)), r))
                };
                let ml = cmp::<_CMP_LT_OQ>(r, splat(p.rlj));
                if has_lj && bits(ml) != 0 {
                    let (v, d) = quadratic(gapsys_lj_abc(p.c12, p.c6, p.rlj));
                    vl = blend(vl, v, ml);
                    dl = blend(dl, d, ml);
                }
                let mq = cmp::<_CMP_LT_OQ>(r, splat(p.rq));
                if p.qq != 0.0 && bits(mq) != 0 {
                    let (v, d) = quadratic(gapsys_q_abc(p.qq, p.rq));
                    ve = blend(ve, v, mq);
                    de = blend(de, d, mq);
                }
            }
            (ve, vl, mul(add(dl, de), splat(lam)))
        };
        el = add(el, and(ve, t.live));
        if LJ {
            vdw = add(vdw, and(vl, t.live));
        }
        for ((gj, gi), delta) in t.grad.iter_mut().zip(&mut g).zip(dx) {
            let f = mul(dv, delta);
            *gj = add(*gj, f);
            *gi = sub(*gi, and(f, t.live));
        }
    }
    let sum = |v| {
        let [a, b, c, d] = lanes(v);
        (a + b) + (c + d)
    };
    energy.0 += sum(el);
    if LJ {
        energy.1 += sum(vdw);
    }
    for (dst, v) in dq.iter_mut().zip(g) {
        *dst += sum(v);
    }
}

#[target_feature(enable = "avx")]
fn atom<const MODE: u8, const H_LJ: bool>(
    tiles: &mut [Vec<Tile>; 3],
    pos: [f64; 3],
    dq: &mut [f64; 3],
    [o, h]: &[QwSite1; 2],
    method: &SoftcoreMethod,
    lam: f64,
    e: &mut (f64, f64),
) {
    row::<MODE, true>(&mut tiles[0], pos, dq, o, method, true, lam, e);
    for t in &mut tiles[1..] {
        row::<MODE, H_LJ>(t, pos, dq, h, method, false, lam, e);
    }
}

#[target_feature(enable = "avx")]
pub(crate) fn linear(
    sv: &Solvent,
    qp: &QPairs,
    list: &[usize],
    lambdas: &[f64],
    x: &[f64],
    d: &mut [f64],
) -> Vec<(f64, f64)> {
    let x = x.as_chunks::<3>().0;
    let d = d.as_chunks_mut::<3>().0;
    let mut tiles = waters(list, x);
    let mut eq = vec![(0.0, 0.0); lambdas.len()];
    for (s, &lam) in lambdas.iter().enumerate() {
        for (shift, group) in [(false, &qp.fast_qw_hc[s]), (true, &qp.fast_qw_sc[s])] {
            for q in group {
                let o = QwSite1 {
                    qq: f64::from(q.crg * sv.crg_ow),
                    c12: q.a_o,
                    c6: q.b_o,
                    aux: q.sc_o,
                    rlj: 0.0,
                    rq: 0.0,
                    rq2: 0.0,
                };
                let h = QwSite1 {
                    qq: f64::from(q.crg * sv.crg_hw),
                    ..o
                };
                let sites = [o, h];
                let (p, dq, m, e) = (x[q.i], &mut d[q.i], &SoftcoreMethod::Standard, &mut eq[s]);
                if shift {
                    atom::<SHIFT, false>(&mut tiles, p, dq, &sites, m, lam, e);
                } else {
                    atom::<HARD, false>(&mut tiles, p, dq, &sites, m, lam, e);
                }
            }
        }
    }
    scatter(&tiles, list, d);
    eq
}

#[target_feature(enable = "avx")]
pub(super) fn nonlinear(
    nl: &Nonlinear,
    tables: &QwTables,
    list: &[usize],
    lambdas: &[f64],
    x: &[f64],
    d: &mut [f64],
) -> Vec<(f64, f64)> {
    let x = x.as_chunks::<3>().0;
    let d = d.as_chunks_mut::<3>().0;
    let mut tiles = waters(list, x);
    let mut eq = vec![(0.0, 0.0); lambdas.len()];
    for (s, &lam) in lambdas.iter().enumerate() {
        for (i, sites) in &tables.states[s].rows {
            let (p, g, m, e) = (x[*i], &mut d[*i], &nl.method, &mut eq[s]);
            match (m.beutler(), tables.h_lj) {
                (true, true) => atom::<BEUTLER, true>(&mut tiles, p, g, sites, m, lam, e),
                (true, false) => atom::<BEUTLER, false>(&mut tiles, p, g, sites, m, lam, e),
                (false, true) => atom::<GAPSYS, true>(&mut tiles, p, g, sites, m, lam, e),
                (false, false) => atom::<GAPSYS, false>(&mut tiles, p, g, sites, m, lam, e),
            }
        }
    }
    scatter(&tiles, list, d);
    eq
}

#[cfg(test)]
mod tests;
