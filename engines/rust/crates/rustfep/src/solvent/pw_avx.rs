//! Compact sphere PW rows. Each oxygen index addresses nine contiguous doubles;
//! transpose two four-double loads plus the final H2 z, rather than doing nine
//! indexed gathers. Both coordinates and existing block gradients are live data.

use super::FastPw;
use std::arch::x86_64::{
    __m256d as V, _mm256_add_pd as add, _mm256_div_pd as div, _mm256_loadu_pd,
    _mm256_mul_pd as mul, _mm256_permute2f128_pd, _mm256_set1_pd as splat, _mm256_setr_pd,
    _mm256_sqrt_pd as sqrt, _mm256_storeu_pd, _mm256_sub_pd as sub, _mm256_unpackhi_pd as hi,
    _mm256_unpacklo_pd as lo,
};

#[target_feature(enable = "avx")]
fn load(a: &[f64; 4]) -> V {
    // SAFETY: four readable doubles, no vector alignment requirement.
    #[allow(unsafe_code)]
    unsafe {
        _mm256_loadu_pd(a.as_ptr())
    }
}

#[target_feature(enable = "avx")]
fn store(a: &mut [f64; 4], v: V) {
    // SAFETY: four writable doubles, no vector alignment requirement.
    #[allow(unsafe_code)]
    unsafe {
        _mm256_storeu_pd(a.as_mut_ptr(), v)
    }
}

#[target_feature(enable = "avx")]
pub(super) fn lanes(v: V) -> [f64; 4] {
    let mut a = [0.; 4];
    store(&mut a, v);
    a
}

#[target_feature(enable = "avx")]
fn transpose([a, b, c, d]: [V; 4]) -> [V; 4] {
    let (ab0, ab1) = (lo(a, b), hi(a, b));
    let (cd0, cd1) = (lo(c, d), hi(c, d));
    [
        _mm256_permute2f128_pd::<0x20>(ab0, cd0),
        _mm256_permute2f128_pd::<0x20>(ab1, cd1),
        _mm256_permute2f128_pd::<0x31>(ab0, cd0),
        _mm256_permute2f128_pd::<0x31>(ab1, cd1),
    ]
}

#[target_feature(enable = "avx")]
#[inline]
pub(super) fn water_sites(x: &[f64], offsets: [usize; 4]) -> [[V; 3]; 3] {
    let rows = offsets.map(|j| x[j..].first_chunk::<9>().unwrap());
    let [x0, y0, z0, x1] = transpose(rows.map(|r| load(r.first_chunk().unwrap())));
    let [y1, z1, x2, y2] = transpose(rows.map(|r| load(r[4..].first_chunk().unwrap())));
    let z2 = _mm256_setr_pd(rows[0][8], rows[1][8], rows[2][8], rows[3][8]);
    [[x0, y0, z0], [x1, y1, z1], [x2, y2, z2]]
}

#[target_feature(enable = "avx")]
#[inline]
pub(super) fn add_water_gradients(d: &mut [f64], offsets: [usize; 4], forces: [[V; 3]; 3]) {
    let [[x0, y0, z0], [x1, y1, z1], [x2, y2, z2]] = forces;
    let first = transpose([x0, y0, z0, x1]);
    let next = transpose([y1, z1, x2, y2]);
    let last = lanes(z2);
    // Update one entire water before loading the next gradient, so repeated
    // oxygen indices are additive even within a tile.
    for (k, j) in offsets.into_iter().enumerate() {
        let g = d[j..].first_chunk_mut::<9>().unwrap();
        let (chunks, rest) = g.as_chunks_mut::<4>();
        let v0 = add(load(&chunks[0]), first[k]);
        let v1 = add(load(&chunks[1]), next[k]);
        store(&mut chunks[0], v0);
        store(&mut chunks[1], v1);
        rest[0] += last[k];
    }
}

#[target_feature(enable = "avx")]
#[inline(never)]
pub(super) fn energy(
    fp: &FastPw,
    x: &[f64],
    d: &mut [f64],
    params: impl Fn(usize) -> (f64, f64, f64, f64),
) -> (f64, f64) {
    let zero = splat(0.0);
    let (mut el, mut vdw) = (zero, zero);
    let (mut tail_el, mut tail_vdw) = (0., 0.);
    let reduce = |v| {
        let [a, b, c, d] = lanes(v);
        (a + b) + (c + d)
    };
    let mut start = 0;
    for &(i, end) in &fp.rows {
        let (i, end) = (i as usize, end as usize);
        let xi = x.as_chunks::<3>().0[i];
        let centre = xi.map(|a| splat(a));
        let (co, ch, a, b) = params(i);
        let (tiles, tail) = fp.waters[start..end].as_chunks::<4>();
        let mut di = [zero; 3];
        for tile in tiles {
            let offsets = tile.map(|o| 3 * o as usize);
            let sites = water_sites(x, offsets);
            let mut forces = [[zero; 3]; 3];
            for (s, xyz) in sites.into_iter().enumerate() {
                let delta: [_; 3] = std::array::from_fn(|c| sub(xyz[c], centre[c]));
                let [xx, yy, zz] = delta.map(|v| mul(v, v));
                let r2 = div(splat(1.0), add(add(xx, yy), zz));
                let vel = mul(splat(if s == 0 { co } else { ch }), sqrt(r2));
                el = add(el, vel);
                let mut deriv = sub(zero, vel);
                if s == 0 {
                    let r6 = mul(mul(r2, r2), r2);
                    let va = mul(mul(splat(a), r6), r6);
                    let vb = mul(splat(b), r6);
                    vdw = add(vdw, sub(va, vb));
                    deriv = add(sub(deriv, mul(splat(12.), va)), mul(splat(6.), vb));
                }
                let dv = mul(r2, deriv);
                let f = delta.map(|v| mul(dv, v));
                for (g, v) in di.iter_mut().zip(f) {
                    *g = sub(*g, v);
                }
                forces[s] = f;
            }
            add_water_gradients(d, offsets, forces);
        }
        let mut di = di.map(reduce);
        for &o in tail {
            for s in 0..3 {
                let j = 3 * (o as usize + s);
                let delta: [_; 3] = std::array::from_fn(|c| x[j + c] - xi[c]);
                let [xx, yy, zz] = delta.map(|v| v * v);
                let r2 = 1. / (xx + yy + zz);
                let vel = (if s == 0 { co } else { ch }) * r2.sqrt();
                tail_el += vel;
                let mut deriv = -vel;
                if s == 0 {
                    let r6 = r2 * r2 * r2;
                    let va = a * r6 * r6;
                    let vb = b * r6;
                    tail_vdw += va - vb;
                    deriv = deriv - 12. * va + 6. * vb;
                }
                for (c, v) in delta.into_iter().enumerate() {
                    let f = (r2 * deriv) * v;
                    di[c] -= f;
                    d[j + c] += f;
                }
            }
        }
        for (c, v) in di.into_iter().enumerate() {
            d[3 * i + c] += v;
        }
        start = end;
    }
    (reduce(el) + tail_el, reduce(vdw) + tail_vdw)
}

#[cfg(test)]
mod tests;
