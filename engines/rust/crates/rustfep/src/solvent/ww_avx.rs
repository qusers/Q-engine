//! Compact sphere WW rows: each lane is one partner of a common outer water.
use super::pw_avx::{add_water_gradients, lanes, water_sites};
use std::arch::x86_64::{
    __m256d as V, _mm256_add_pd as add, _mm256_div_pd as div, _mm256_mul_pd as mul,
    _mm256_set1_pd as splat, _mm256_sqrt_pd as sqrt, _mm256_sub_pd as sub,
};

type Water = [[f64; 3]; 3];

#[target_feature(enable = "avx")]
pub(super) fn row(
    xi: &Water,
    di: &mut Water,
    waters: &[Water],
    gradients: &mut [Water],
    tiles: &[[u32; 4]],
    charges: [[f64; 3]; 3],
    [a_oo, b_oo]: [f64; 2],
) -> (f64, f64) {
    let x = waters.as_flattened().as_flattened();
    let d = gradients.as_flattened_mut().as_flattened_mut();
    let centre = xi.map(|xyz| xyz.map(|v| splat(v)));
    let zero = splat(0.);
    let mut outer = [[zero; 3]; 3];
    let (mut el, mut vdw) = (zero, zero);
    for tile in tiles {
        let offsets = tile.map(|j| 9 * j as usize);
        let sites = water_sites(x, offsets);
        let mut partner = [[zero; 3]; 3];
        for (a, xyz) in centre.iter().enumerate() {
            for (b, site) in sites.iter().enumerate() {
                let delta: [_; 3] = std::array::from_fn(|c| sub(site[c], xyz[c]));
                let [xx, yy, zz] = delta.map(|v| mul(v, v));
                let r2 = div(splat(1.), add(add(xx, yy), zz));
                let vel = mul(splat(charges[a][b]), sqrt(r2));
                el = add(el, vel);
                let mut deriv = sub(zero, vel);
                if a == 0 && b == 0 {
                    let r6 = mul(mul(r2, r2), r2);
                    let va = mul(mul(splat(a_oo), r6), r6);
                    let vb = mul(splat(b_oo), r6);
                    vdw = add(vdw, sub(va, vb));
                    deriv = add(sub(deriv, mul(splat(12.), va)), mul(splat(6.), vb));
                }
                let dv = mul(r2, deriv);
                for (c, dx) in delta.into_iter().enumerate() {
                    let f = mul(dv, dx);
                    outer[a][c] = sub(outer[a][c], f);
                    partner[b][c] = add(partner[b][c], f);
                }
            }
        }
        add_water_gradients(d, offsets, partner);
    }
    let reduce = |v: V| {
        let [a, b, c, d] = lanes(v);
        (a + b) + (c + d)
    };
    for (g, v) in di.as_flattened_mut().iter_mut().zip(outer.as_flattened()) {
        *g += reduce(*v);
    }
    (reduce(el), reduce(vdw))
}

#[cfg(test)]
mod tests;
