use super::*;
use crate::nonbonded::mixed_lj;
use crate::solvent::Solvent;

fn coordinates() -> Vec<f64> {
    let mut x = vec![0.13, -0.21, 0.32, -0.86, 0.74, 0.27];
    for t in 0..8 {
        let angle = 0.81 * t as f64;
        let (y, x0) = angle.sin_cos();
        let o = [4.1 * x0, 4.1 * y, -0.7 + 0.23 * t as f64];
        x.extend(o);
        x.extend([o[0] + 0.94, o[1] - 0.12, o[2] + 0.15]);
        x.extend([o[0] - 0.26, o[1] + 0.91, o[2] - 0.13]);
    }
    x
}

fn params(geom: bool, i: usize) -> (f64, f64, f64, f64) {
    let q = [6.24781f32, -4.36191][i];
    let [a, b] = if geom {
        mixed_lj(true, [523.0, 410.0][i], 560.0, [21.0, 17.0][i], 23.0)
    } else {
        mixed_lj(false, [1.50, 1.65][i], 1.60, [0.41, 0.53][i], 0.35)
    };
    (f64::from(q * -15.19), f64::from(q * 7.595), a, b)
}

fn list(n: usize) -> FastPw {
    // Non-monotone, including a repeated water inside a tile, and shared
    // waters across centres. Vary the starting alignment of the second row.
    let os = [7, 0, 4, 7, 1, 5, 6, 3].map(|w| 2 + 3 * w);
    let mut fp = FastPw::default();
    if n > 0 {
        fp.waters.extend_from_slice(&os[..n]);
        fp.rows.push((0, n as u32));
        fp.waters.extend(os[..n - 1].iter().rev().copied());
        fp.rows.push((1, fp.waters.len() as u32));
    }
    fp
}

#[target_feature(enable = "avx")]
fn compare(geom: bool) {
    let x = coordinates();
    for n in 0..=8 {
        let fp = list(n);
        let mut d: Vec<_> = (0..x.len()).map(|c| 0.11 - c as f64 * 0.017).collect();
        let mut reference = d.clone();
        let e = energy(&fp, &x, &mut d, |i| params(geom, i));
        let r = Solvent::pw_energy_fast_scalar(&fp, &x, &mut reference, |i| params(geom, i));
        // EL cancels O against the two H terms (absolute sum below 1000 here);
        // allow rounding in the two different reductions, not force errors.
        let actual = [e.0, e.1].into_iter().chain(d);
        let expected = [r.0, r.1].into_iter().chain(reference);
        for (a, b) in actual.zip(expected) {
            assert!(
                (a - b).abs() <= 1e-12 + 32. * f64::EPSILON * b.abs(),
                "geometric={geom}, n={n}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn avx_matches_scalar_both_rules_all_tails() {
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: the CPU and OS support AVX.
        #[allow(unsafe_code)]
        unsafe {
            compare(false);
            compare(true);
        }
    }
}

#[target_feature(enable = "avx")]
fn finite_difference(geom: bool) {
    let mut x = coordinates();
    let fp = list(7);
    let mut grad = vec![0.; x.len()];
    let mut scratch = grad.clone();
    let eval = |x: &[f64], d: &mut [f64]| {
        let (el, vdw) = energy(&fp, x, d, |i| params(geom, i));
        el + vdw
    };
    eval(&x, &mut grad);
    let h = 1e-5;
    for (c, &g) in grad.iter().enumerate() {
        let old = x[c];
        x[c] = old + h;
        let plus = eval(&x, &mut scratch);
        x[c] = old - h;
        let minus = eval(&x, &mut scratch);
        x[c] = old;
        let fd = (plus - minus) / (2. * h);
        // Difference of two cancellation-prone energies divided by 2h, plus O(h²).
        assert!(
            (fd - g).abs() <= 2e-8 * (1. + g.abs()),
            "geometric={geom}, gradient[{c}]: {g} vs FD {fd}"
        );
    }
}

#[test]
fn avx_gradient_differentiates_energy() {
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: the CPU and OS support AVX.
        #[allow(unsafe_code)]
        unsafe {
            finite_difference(false);
            finite_difference(true);
        }
    }
}
