use super::Water;
use crate::nonbonded::mixed_lj;
use crate::solvent::{FastWw, Solvent};

const N: usize = 11;

fn coordinates() -> [Water; N] {
    std::array::from_fn(|w| {
        let t = w as f64;
        let (s, c) = (t * std::f64::consts::TAU / N as f64).sin_cos();
        let [x, y, z] = [5.9 * c, 5.9 * s, 0.41 * (0.7 * t).cos()];
        [
            [x, y, z],
            [x + 0.94 * c, y + 0.94 * s, z + 0.15],
            [x - 0.25 * c - 0.91 * s, y - 0.25 * s + 0.91 * c, z - 0.13],
        ]
    })
}

fn list(n: usize) -> FastWw {
    // Nonmonotone, repeated within/across tiles, and shared across rows.
    let order = [9, 3, 5, 9, 4, 8, 2, 6, 3];
    let mut list = FastWw {
        blocks: vec![(0, 1), (1, 1), (1, N)],
        ..FastWw::default()
    };
    for i in 0..N {
        if i == 0 || i == N - 1 {
            list.partners.extend_from_slice(&order[..n]);
        } else if i == 1 {
            list.partners.extend(order[..n].iter().rev().copied());
        }
        list.row_end.push(list.partners.len() as u32);
    }
    list
}

fn eval<const SIMD: bool>(fw: &FastWw, k: usize, x: &[Water], d: &mut [Water]) -> (f64, f64) {
    let q = [-15.19_f32, 7.595, 7.595];
    let qq = q.map(|a| q.map(|b| f64::from(a * b)));
    // Geometric WW uses a different list and never enters the compact path.
    let lj = mixed_lj(false, 1.60, 1.60, 0.39, 0.39);
    Solvent::ww_compact_block::<SIMD>(fw, k, x, d, qq, lj)
}

#[test]
fn avx_matches_pairs_across_blocks_and_tails() {
    if !std::arch::is_x86_feature_detected!("avx") {
        return;
    }
    let x = coordinates();
    for n in 0..=9 {
        let fw = list(n);
        for k in 0..fw.blocks.len() {
            let mut d = x.map(|water| water.map(|site| site.map(|v| v * 0.014)));
            let mut reference = d;
            let (el, vdw) = eval::<true>(&fw, k, &x, &mut d);
            let (e, v) = eval::<false>(&fw, k, &x, &mut reference);
            let values = |g: [Water; N]| g.into_iter().flatten().flatten();
            let actual = [el, vdw].into_iter().chain(values(d));
            let expected = [e, v].into_iter().chain(values(reference));
            for (a, b) in actual.zip(expected) {
                // Allow roundoff from cancelling the signed site charges in
                // different orders (up to 162 terms in a block energy).
                assert!(
                    (a - b).abs() <= 2e-12 + 64. * f64::EPSILON * b.abs(),
                    "n={n} block={k}: {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn avx_gradient_differentiates_energy() {
    if !std::arch::is_x86_feature_detected!("avx") {
        return;
    }
    let fw = list(9);
    let mut x = coordinates();
    let mut g = [[[0.; 3]; 3]; N];
    eval::<true>(&fw, 2, &x, &mut g);
    let energy = |x: &[Water]| {
        let (el, vdw) = eval::<true>(&fw, 2, x, &mut [[[0.; 3]; 3]; N]);
        el + vdw
    };
    let h = 1e-5;
    for (c, &grad) in g.as_flattened().as_flattened().iter().enumerate() {
        let old = x[c / 9][c % 9 / 3][c % 3];
        x[c / 9][c % 9 / 3][c % 3] = old + h;
        let plus = energy(&x);
        x[c / 9][c % 9 / 3][c % 3] = old - h;
        let minus = energy(&x);
        x[c / 9][c % 9 / 3][c % 3] = old;
        let fd = (plus - minus) / (2. * h);
        // Central difference truncation O(h²), plus energy cancellation / h.
        assert!(
            (grad - fd).abs() <= 3e-8 * (1. + grad.abs()),
            "{c}: {grad} vs {fd}"
        );
    }
}
