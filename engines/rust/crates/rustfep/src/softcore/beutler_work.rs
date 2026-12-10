//! Beutler foreign work: one listed pair or water per AVX lane. Blocks and
//! tails keep fixed boundaries regardless of which rayon worker runs them.

use super::{ForeignCache, Nonlinear, QPPair, QPairs, SolutePairs, WaterSite};
use std::arch::x86_64::{
    __m256d as V, _CMP_EQ_OQ, _CMP_GT_OQ, _mm256_add_pd as add, _mm256_andnot_pd as andnot,
    _mm256_cmp_pd as cmp, _mm256_div_pd as div, _mm256_movemask_pd as bits, _mm256_mul_pd as mul,
    _mm256_set1_pd as splat, _mm256_setr_pd, _mm256_sqrt_pd as sqrt, _mm256_storeu_pd,
    _mm256_sub_pd as sub,
};

#[derive(Clone, Copy)]
struct Radius {
    lj: f64, // multiply by the lane's sigma before taking the sixth power
    q: f64,  // Beutler charge_factor is always 1
    q2: f64,
}

impl Radius {
    fn new(lj: f64, q: f64) -> Self {
        Self { lj, q, q2: q * q }
    }
}

pub(super) struct State {
    src: Radius,
    targets: Vec<(usize, f64, Radius)>,
}

pub(super) fn states(
    targets: &[f64],
    target_rest: Option<&[crate::md::RestScale]>,
    src_lj: &[f64],
    src_q: &[f64],
    tgt_lj: &[Vec<f64>],
    tgt_q: &[Vec<f64>],
) -> Vec<State> {
    (0..src_lj.len())
        .map(|s| State {
            src: Radius::new(src_lj[s], src_q[s]),
            targets: targets
                .iter()
                .enumerate()
                .filter_map(|(k, &t)| {
                    let lam = if s == 0 { 1.0 - t } else { t };
                    if lam == 0.0 {
                        None
                    } else {
                        let w = match target_rest {
                            Some(tr) => lam * tr[k].half,
                            None => lam,
                        };
                        Some((k, w, Radius::new(tgt_lj[s][k], tgt_q[s][k])))
                    }
                })
                .collect(),
        })
        .collect()
}

#[target_feature(enable = "avx")]
fn pack([a, b, c, d]: [f64; 4]) -> V {
    _mm256_setr_pd(a, b, c, d)
}

#[target_feature(enable = "avx")]
fn xyz(v: [[f64; 3]; 4]) -> [V; 3] {
    std::array::from_fn(|k| pack(v.map(|p| p[k])))
}

#[target_feature(enable = "avx")]
fn distance(a: [V; 3], b: [V; 3]) -> Option<V> {
    let x = sub(b[0], a[0]);
    let y = sub(b[1], a[1]);
    let z = sub(b[2], a[2]);
    let r2 = add(add(mul(x, x), mul(y, y)), mul(z, z));
    // Let the scalar block handle exact contacts (including zero/tiny
    // weights and zero coefficients), unordered distances and any r2 so
    // small that the squared LJ denominator could underflow to zero.
    (bits(cmp::<_CMP_GT_OQ>(r2, splat(1e-50))) == 15).then_some(r2)
}

#[derive(Clone, Copy)]
struct Site {
    c12: V,
    c6: V,
    qq: V,
    sigma: V,
    has_lj: bool,
}

#[target_feature(enable = "avx")]
fn water(w: &WaterSite) -> Site {
    Site {
        c12: splat(w.c12),
        c6: splat(w.c6),
        qq: splat(w.qq),
        sigma: splat(w.sigma),
        has_lj: w.c12 != 0.0 || w.c6 != 0.0,
    }
}

#[target_feature(enable = "avx")]
fn sixth(x: V) -> V {
    let x3 = mul(mul(x, x), x);
    mul(x3, x3)
}

#[target_feature(enable = "avx")]
fn lj(p: Site, r6: V, soft6: V) -> V {
    let den = add(r6, soft6);
    sub(div(p.c12, mul(den, den)), div(p.c6, den))
}

#[target_feature(enable = "avx")]
fn coulomb(qq: V, r2: V, soft2: f64) -> V {
    div(qq, sqrt(add(r2, splat(soft2))))
}

#[target_feature(enable = "avx")]
fn accumulate<const N: usize>(sums: &mut [V], state: &State, p: Site, r2: [V; N]) {
    let zero = splat(0.0);
    let r6 = r2.map(|r| mul(mul(r, r), r));
    let src_l = mul(splat(state.src.lj), p.sigma);
    let src_l6 = sixth(src_l);
    let src_lj = if p.has_lj {
        r6.map(|r| lj(p, r, src_l6))
    } else {
        [zero; N]
    };
    let src_q = r2.map(|r| coulomb(p.qq, r, state.src.q2));
    for &(k, weight, t) in &state.targets {
        let mut delta = zero;
        let tl = mul(splat(t.lj), p.sigma);
        let tl6 = sixth(tl);
        for n in 0..N {
            if p.has_lj && state.src.lj != t.lj {
                let d = sub(lj(p, r6[n], tl6), src_lj[n]);
                delta = add(delta, andnot(cmp::<_CMP_EQ_OQ>(src_l, tl), d));
            }
            if state.src.q != t.q {
                delta = add(delta, sub(coulomb(p.qq, r2[n], t.q2), src_q[n]));
            }
        }
        sums[k] = add(sums[k], mul(splat(weight), delta));
    }
}

#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
pub(super) fn block(
    nl: &Nonlinear,
    qp: &QPairs,
    sp: &SolutePairs,
    cache: &ForeignCache,
    x: &[[f64; 3]],
    states: &[State],
    atoms: &[(usize, [f64; 3], f64)],
    pairs: &[[QPPair; 4]],
    waters: &[[usize; 4]],
    nt: usize,
) -> Option<Vec<f64>> {
    let mut sums = vec![splat(0.0); nt];
    for tile in pairs {
        if !tile.iter().any(|p| cache.any_enabled[p.iq]) {
            continue;
        }
        for p in tile {
            assert!(
                !cache.any_enabled[p.iq] || p.ljcod != 2,
                "nonlinear softcore does not support exponential Q-protein pairs"
            );
        }
        let a = xyz(tile.map(|p| x[qp.iqseq[p.iq]]));
        let b = xyz(tile.map(|p| x[p.j]));
        let r2 = distance(a, b)?;
        for (s, state) in states.iter().enumerate() {
            if !tile.iter().any(|p| nl.enabled[p.iq][s]) {
                continue;
            }
            let terms = tile.map(|p| {
                if !nl.enabled[p.iq][s] {
                    return [0.0; 4];
                }
                let (c12, c6, sigma) = nl.qp_pair(p.iq, sp.iac[p.j], s, p.ljcod);
                let mut qq = f64::from(qp.qcrg[p.iq][s] * sp.atoms[p.j].crg);
                if p.ljcod == 3 {
                    qq *= sp.el14_scale;
                }
                [c12, c6, qq, sigma]
            });
            let site = Site {
                c12: pack(terms.map(|p| p[0])),
                c6: pack(terms.map(|p| p[1])),
                qq: pack(terms.map(|p| p[2])),
                sigma: pack(terms.map(|p| p[3])),
                has_lj: terms.iter().any(|p| p[0] != 0.0 || p[1] != 0.0),
            };
            accumulate(&mut sums, state, site, [r2]);
        }
    }
    if !atoms.is_empty() {
        for tile in waters {
            let wo = xyz(tile.map(|j| x[j]));
            let h1 = xyz(tile.map(|j| x[j + 1]));
            let h2 = xyz(tile.map(|j| x[j + 2]));
            for &(iq, pos, _) in atoms {
                let q = pos.map(|v| splat(v));
                let o = [distance(q, wo)?];
                let h = [distance(q, h1)?, distance(q, h2)?];
                for (s, state) in states.iter().enumerate() {
                    let [ow, hw] = &cache.water_params[iq * states.len() + s];
                    if ow.on {
                        accumulate(&mut sums, state, water(ow), o);
                    }
                    if hw.on {
                        accumulate(&mut sums, state, water(hw), h);
                    }
                }
            }
        }
    }
    Some(
        sums.into_iter()
            .map(|v| {
                let mut lanes = [0.0; 4];
                // SAFETY: lanes has room for four unaligned doubles.
                #[allow(unsafe_code)]
                unsafe {
                    _mm256_storeu_pd(lanes.as_mut_ptr(), v);
                }
                lanes.into_iter().sum()
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests;
