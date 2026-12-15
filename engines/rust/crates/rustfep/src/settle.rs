//! SETTLE for rigid three-site water (Q `dev` `74f4739c`, `settle.f90`;
//! Miyamoto and Kollman, J. Comput. Chem. 13, 952 (1992)).
//!
//! Each selected O–H1–H2 triplet of the unconstrained update is replaced by
//! the exact rigid geometry, preserving the unconstrained centre of mass.
//! The arithmetic follows `settle_positions` operation by operation, so the
//! result is bit-identical to Q. Waters are independent; with threads they
//! are settled in parallel (identical results).

// Index loops mirror the Fortran (and its operation order).
#![allow(clippy::needless_range_loop)]

use rayon::prelude::*;

const TOL: f64 = 1.0e-12;
/// Waters from which the threaded path is used (with threads > 1).
const PARALLEL_MIN: usize = 256;

/// Tasks of the parallel SETTLE loop (waters are independent; one task per
/// water cost more than the work, docs/perf-throughput.md T2.6). Scheduling
/// only.
const TASKS: usize = 8;

#[derive(Debug, Clone)]
pub struct Settle {
    pub mass_o: f64,
    pub mass_h: f64,
    pub distance_oh: f64,
    pub distance_hh: f64,
    radius_a: f64,
    radius_b: f64,
    radius_c: f64,
    inverse_total_mass: f64,
    /// 0-based oxygen atoms; H1 and H2 follow each.
    pub oxygens: Vec<usize>,
    /// Use the threaded loop (`None`: decide from the thread count).
    pub parallel: Option<bool>,
}

fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn unit_interval(v: f64) -> bool {
    v.abs() <= 1.0 + TOL
}

fn clamp_unit(v: f64) -> f64 {
    // Fortran max(-1, min(1, v)).
    (-1.0f64).max(1.0f64.min(v))
}

impl Settle {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn radius_a(&self) -> f64 {
        self.radius_a
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn radius_b(&self) -> f64 {
        self.radius_b
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn radius_c(&self) -> f64 {
        self.radius_c
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn inverse_total_mass(&self) -> f64 {
        self.inverse_total_mass
    }

    /// The largest relative distance error |d/d0 − 1| over the O–H1, O–H2
    /// and H1–H2 distances of every water at `x` (validation).
    pub fn max_error(&self, x: &[f64]) -> f64 {
        let at = |a: usize| [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
        let mut worst = 0.0f64;
        for &o in &self.oxygens {
            for (i, j, d0) in [
                (o, o + 1, self.distance_oh),
                (o, o + 2, self.distance_oh),
                (o + 1, o + 2, self.distance_hh),
            ] {
                let r = sub(&at(i), &at(j));
                worst = worst.max((dot(&r, &r).sqrt() / d0 - 1.0).abs());
            }
        }
        worst
    }

    /// `setup_settle`.
    pub fn new(
        d_oh: f64,
        d_hh: f64,
        m_o: f64,
        m_h: f64,
        oxygens: Vec<usize>,
    ) -> Result<Settle, String> {
        if d_oh <= 0.0 || d_hh <= 0.0 || d_hh >= 2.0 * d_oh {
            return Err("SETTLE requires a valid triangular O-H-H geometry".into());
        }
        if m_o <= 0.0 || m_h <= 0.0 {
            return Err("SETTLE requires positive oxygen and hydrogen masses".into());
        }
        let inverse_total_mass = 1.0 / (m_o + 2.0 * m_h);
        let radius_c = 0.5 * d_hh;
        let height = (d_oh * d_oh - radius_c * radius_c).sqrt();
        let radius_a = 2.0 * m_h * height * inverse_total_mass;
        Ok(Settle {
            mass_o: m_o,
            mass_h: m_h,
            distance_oh: d_oh,
            distance_hh: d_hh,
            radius_a,
            radius_b: height - radius_a,
            radius_c,
            inverse_total_mass,
            oxygens,
            parallel: None,
        })
    }

    fn par(&self) -> bool {
        self.parallel
            .unwrap_or_else(|| crate::par::threads() > 1 && self.oxygens.len() >= PARALLEL_MIN)
    }

    /// `settle_positions`: constrains every water of `x_new` (reference
    /// `x_old`). `Err` holds the 1-based oxygen atom of the first water
    /// outside SETTLE's solution domain.
    pub fn positions(&self, x_old: &[f64], x_new: &mut [f64]) -> Result<(), usize> {
        // Waters occupy increasing, disjoint atom triplets (checked by the
        // caller); split x_new so that each water owns its nine values.
        let contiguous = self.oxygens.windows(2).all(|w| w[1] >= w[0] + 3);
        if self.par() && contiguous {
            let mut parts: Vec<(usize, &mut [f64])> = Vec::with_capacity(self.oxygens.len());
            let (mut rest, mut start) = (&mut x_new[..], 0usize);
            for &o in &self.oxygens {
                let (_, tail) = rest.split_at_mut(3 * (o - start));
                let (water, tail) = tail.split_at_mut(9);
                parts.push((o, water));
                rest = tail;
                start = o + 3;
            }
            let ml = parts.len().div_ceil(TASKS).max(1);
            let failed = parts
                .into_par_iter()
                .with_min_len(ml)
                .filter_map(|(o, water)| self.water(x_old, o, water).err().map(|_| o))
                .min();
            return match failed {
                Some(o) => Err(o + 1),
                None => Ok(()),
            };
        }
        for &o in &self.oxygens {
            let water = &mut x_new[3 * o..3 * o + 9];
            if self.water(x_old, o, water).is_err() {
                return Err(o + 1);
            }
        }
        Ok(())
    }

    /// One water: `new` holds O, H1, H2 of the unconstrained update.
    #[allow(clippy::many_single_char_names)]
    pub(crate) fn water(&self, x_old: &[f64], o: usize, new: &mut [f64]) -> Result<(), ()> {
        let at = |a: usize| [x_old[3 * a], x_old[3 * a + 1], x_old[3 * a + 2]];
        let old_o = at(o);
        let old_h1 = at(o + 1);
        let old_h2 = at(o + 2);
        let n = |k: usize| [new[3 * k], new[3 * k + 1], new[3 * k + 2]];
        let d_o = sub(&n(0), &old_o);
        let d_h1 = sub(&n(1), &old_h1);
        let d_h2 = sub(&n(2), &old_h2);
        let old_oh1 = sub(&old_h1, &old_o);
        let old_oh2 = sub(&old_h2, &old_o);
        let (mo, mh, inv) = (self.mass_o, self.mass_h, self.inverse_total_mass);
        let mut center = [0.0; 3];
        for c in 0..3 {
            center[c] =
                (mo * d_o[c] + mh * (old_oh1[c] + d_h1[c]) + mh * (old_oh2[c] + d_h2[c])) * inv;
        }
        let mut a1 = [0.0; 3];
        let mut b1 = [0.0; 3];
        let mut c1 = [0.0; 3];
        for c in 0..3 {
            a1[c] = d_o[c] - center[c];
            b1[c] = old_oh1[c] + d_h1[c] - center[c];
            c1[c] = old_oh2[c] + d_h2[c] - center[c];
        }
        let mut axis_z = cross(&old_oh1, &old_oh2);
        let mut axis_x = cross(&a1, &axis_z);
        let mut axis_y = cross(&axis_z, &axis_x);
        let lx = dot(&axis_x, &axis_x).sqrt();
        let ly = dot(&axis_y, &axis_y).sqrt();
        let lz = dot(&axis_z, &axis_z).sqrt();
        if lx.min(ly).min(lz) <= f64::MIN_POSITIVE {
            return Err(());
        }
        for c in 0..3 {
            axis_x[c] /= lx;
            axis_y[c] /= ly;
            axis_z[c] /= lz;
        }
        let xb0 = dot(&axis_x, &old_oh1);
        let yb0 = dot(&axis_y, &old_oh1);
        let xc0 = dot(&axis_x, &old_oh2);
        let yc0 = dot(&axis_y, &old_oh2);
        let za1 = dot(&axis_z, &a1);
        let xb1 = dot(&axis_x, &b1);
        let yb1 = dot(&axis_y, &b1);
        let zb1 = dot(&axis_z, &b1);
        let xc1 = dot(&axis_x, &c1);
        let yc1 = dot(&axis_y, &c1);
        let zc1 = dot(&axis_z, &c1);

        let (ra, rb, rc) = (self.radius_a, self.radius_b, self.radius_c);
        let mut sin_phi = za1 / ra;
        if !unit_interval(sin_phi) {
            return Err(());
        }
        sin_phi = clamp_unit(sin_phi);
        let cos_phi = (1.0 - sin_phi * sin_phi).max(0.0).sqrt();
        if cos_phi <= TOL {
            return Err(());
        }
        let mut sin_psi = (zb1 - zc1) / (2.0 * rc * cos_phi);
        if !unit_interval(sin_psi) {
            return Err(());
        }
        sin_psi = clamp_unit(sin_psi);
        let cos_psi = (1.0 - sin_psi * sin_psi).max(0.0).sqrt();

        let ya2 = ra * cos_phi;
        let mut xb2 = -(rc * cos_psi);
        let yb2 = -(rb * cos_phi) - rc * sin_psi * sin_phi;
        let yc2 = -(rb * cos_phi) + rc * sin_psi * sin_phi;

        let dhh = self.distance_hh;
        let hh2 = 4.0 * xb2 * xb2 + (yb2 - yc2) * (yb2 - yc2) + (zb1 - zc1) * (zb1 - zc1);
        let radicand = 4.0 * xb2 * xb2 - hh2 + dhh * dhh;
        if radicand < -(TOL * dhh * dhh) {
            return Err(());
        }
        let delta_x = 2.0 * xb2 + radicand.max(0.0).sqrt();
        xb2 -= 0.5 * delta_x;

        let alpha = xb2 * (xb0 - xc0) + yb0 * yb2 + yc0 * yc2;
        let beta = xb2 * (yc0 - yb0) + xb0 * yb2 + xc0 * yc2;
        let gamma = xb0 * yb1 - xb1 * yb0 + xc0 * yc1 - xc1 * yc0;
        let ab2 = alpha * alpha + beta * beta;
        if ab2 <= f64::MIN_POSITIVE {
            return Err(());
        }
        let radicand = ab2 - gamma * gamma;
        if radicand < -(TOL * ab2) {
            return Err(());
        }
        let mut sin_theta = (alpha * gamma - beta * radicand.max(0.0).sqrt()) / ab2;
        if !unit_interval(sin_theta) {
            return Err(());
        }
        sin_theta = clamp_unit(sin_theta);
        let cos_theta = (1.0 - sin_theta * sin_theta).max(0.0).sqrt();

        let a3l = [-(ya2 * sin_theta), ya2 * cos_theta, za1];
        let b3l = [
            xb2 * cos_theta - yb2 * sin_theta,
            xb2 * sin_theta + yb2 * cos_theta,
            zb1,
        ];
        let c3l = [
            -(xb2 * cos_theta) - yc2 * sin_theta,
            -(xb2 * sin_theta) + yc2 * cos_theta,
            zc1,
        ];
        for (atom, l) in [a3l, b3l, c3l].iter().enumerate() {
            for c in 0..3 {
                let r = axis_x[c] * l[0] + axis_y[c] * l[1] + axis_z[c] * l[2];
                new[3 * atom + c] = old_o[c] + center[c] + r;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    //! Ported from Q `dev`'s `test_settle.f90` (same cases and tolerances),
    //! plus serial-versus-threaded bit equality.
    use super::*;

    const D_OH: f64 = 0.9572;
    const M_O: f64 = 15.9994;
    const M_H: f64 = 1.008;

    fn d_hh() -> f64 {
        2.0 * D_OH * (0.5 * 104.52 * std::f64::consts::PI / 180.0).sin()
    }

    fn canonical(d_oh: f64, d_hh: f64) -> [f64; 9] {
        let h = (d_oh * d_oh - 0.25 * d_hh * d_hh).sqrt();
        [0.0, 0.0, 0.0, -0.5 * d_hh, -h, 0.0, 0.5 * d_hh, -h, 0.0]
    }

    fn length(x: &[f64], i: usize, j: usize) -> f64 {
        let (a, b) = (3 * (i - 1), 3 * (j - 1));
        ((x[a] - x[b]).powi(2) + (x[a + 1] - x[b + 1]).powi(2) + (x[a + 2] - x[b + 2]).powi(2))
            .sqrt()
    }

    fn com(x: &[f64]) -> [f64; 3] {
        let t = M_O + 2.0 * M_H;
        [0, 1, 2].map(|c| (M_O * x[c] + M_H * x[3 + c] + M_H * x[6 + c]) / t)
    }

    fn rnd(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    #[test]
    fn geometry_and_center_of_mass() {
        let mut old = canonical(D_OH, d_hh());
        for (k, v) in old.iter_mut().enumerate() {
            *v += [4.0, -2.0, 7.0][k % 3];
        }
        let d = [0.03, -0.02, 0.01, -0.01, 0.02, 0.03, 0.01, -0.01, -0.02];
        let mut x: Vec<f64> = old.iter().zip(d).map(|(a, b)| a + b).collect();
        let before = com(&x);
        let s = Settle::new(D_OH, d_hh(), M_O, M_H, vec![0]).unwrap();
        s.positions(&old, &mut x).unwrap();
        assert!((length(&x, 1, 2) - D_OH).abs() <= 2.0e-14);
        assert!((length(&x, 1, 3) - D_OH).abs() <= 2.0e-14);
        assert!((length(&x, 2, 3) - d_hh()).abs() <= 2.0e-14);
        let after = com(&x);
        for c in 0..3 {
            assert!((after[c] - before[c]).abs() <= 2.0e-14);
        }
    }

    /// Q's converged reference SHAKE for one water.
    fn converged_shake(old: &[f64], new: &mut [f64], d_hh: f64) {
        let inv = [1.0 / M_O, 1.0 / M_H, 1.0 / M_H];
        let pairs = [
            (0, 1, D_OH * D_OH),
            (0, 2, D_OH * D_OH),
            (1, 2, d_hh * d_hh),
        ];
        for _ in 0..10000 {
            for &(i, j, t2) in &pairs {
                let cur: Vec<f64> = (0..3).map(|c| new[3 * i + c] - new[3 * j + c]).collect();
                let ob: Vec<f64> = (0..3).map(|c| old[3 * i + c] - old[3 * j + c]).collect();
                let diff = t2 - (cur[0] * cur[0] + cur[1] * cur[1] + cur[2] * cur[2]);
                let scp = cur[0] * ob[0] + cur[1] * ob[1] + cur[2] * ob[2];
                let corr = diff / (2.0 * scp * (inv[i] + inv[j]));
                for c in 0..3 {
                    new[3 * i + c] += ob[c] * corr * inv[i];
                    new[3 * j + c] -= ob[c] * corr * inv[j];
                }
            }
            let e = (length(new, 1, 2) - D_OH)
                .abs()
                .max((length(new, 1, 3) - D_OH).abs())
                .max((length(new, 2, 3) - d_hh).abs());
            if e < 2.0e-14 {
                return;
            }
        }
        panic!("reference SHAKE failed to converge");
    }

    #[test]
    fn matches_converged_shake() {
        let can = canonical(D_OH, d_hh());
        let s = Settle::new(D_OH, d_hh(), M_O, M_H, vec![0]).unwrap();
        let mut seed = 20260806u64;
        for _ in 0..250 {
            let r: Vec<f64> = (0..15).map(|_| rnd(&mut seed)).collect();
            let (phi, theta, psi) = (
                2.0 * std::f64::consts::PI * r[0],
                (2.0 * r[1] - 1.0).acos(),
                2.0 * std::f64::consts::PI * r[2],
            );
            let (cf, sf, ct, st, cp, sp) = (
                phi.cos(),
                phi.sin(),
                theta.cos(),
                theta.sin(),
                psi.cos(),
                psi.sin(),
            );
            let rot = [
                [cf * ct * cp - sf * sp, -cf * ct * sp - sf * cp, cf * st],
                [sf * ct * cp + cf * sp, -sf * ct * sp + cf * cp, sf * st],
                [-st * cp, st * sp, ct],
            ];
            let mut old = [0.0; 9];
            for a in 0..3 {
                for i in 0..3 {
                    old[3 * a + i] = (0..3).map(|j| rot[i][j] * can[3 * a + j]).sum::<f64>()
                        + r[3 + i] * 20.0
                        - 10.0;
                }
            }
            let mut by_settle: Vec<f64> = (0..9)
                .map(|k| old[k] + 0.02 * (2.0 * r[6 + k] - 1.0))
                .collect();
            let mut by_shake = by_settle.clone();
            s.positions(&old, &mut by_settle).unwrap();
            converged_shake(&old, &mut by_shake, d_hh());
            let diff = by_settle
                .iter()
                .zip(&by_shake)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(diff <= 2.0e-12, "{diff}");
        }
    }

    #[test]
    fn selected_water_list() {
        let (d_oh, d_hh) = (1.0, 1.6);
        let mut old = [0.0; 18];
        old[..9].copy_from_slice(&canonical(d_oh, d_hh));
        old[9..].copy_from_slice(&canonical(d_oh, d_hh));
        for k in 9..18 {
            old[k] += [5.0, 4.0, 3.0][k % 3];
        }
        let mut x = old.to_vec();
        for v in &mut x[..9] {
            *v += 0.01;
        }
        for (k, d) in [0.02, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, -0.01]
            .iter()
            .enumerate()
        {
            x[9 + k] += d;
        }
        let untouched = x[..9].to_vec();
        Settle::new(d_oh, d_hh, 16.0, 1.0, vec![3])
            .unwrap()
            .positions(&old, &mut x)
            .unwrap();
        assert_eq!(&x[..9], &untouched[..]);
        assert!((length(&x, 4, 5) - d_oh).abs() <= 2.0e-14);
        assert!((length(&x, 4, 6) - d_oh).abs() <= 2.0e-14);
        assert!((length(&x, 5, 6) - d_hh).abs() <= 2.0e-14);
    }

    #[test]
    fn impossible_displacement_is_reported() {
        let old = canonical(1.0, 1.6);
        let mut x = old.to_vec();
        x[2] += 2.0;
        let s = Settle::new(1.0, 1.6, 16.0, 1.0, vec![0]).unwrap();
        assert_eq!(s.positions(&old, &mut x), Err(1));
    }

    #[test]
    fn threaded_path_is_bit_identical() {
        let can = canonical(D_OH, d_hh());
        let mut seed = 7u64;
        let n = 2000;
        let mut old = Vec::with_capacity(9 * n + 6);
        old.extend([0.5, 0.5, 0.5, 1.5, 1.5, 1.5]); // two solute atoms first
        for _ in 0..n {
            let shift = [
                rnd(&mut seed) * 30.0,
                rnd(&mut seed) * 30.0,
                rnd(&mut seed) * 30.0,
            ];
            for k in 0..9 {
                old.push(can[k] + shift[k % 3]);
            }
        }
        let cand: Vec<f64> = old
            .iter()
            .map(|v| v + 0.02 * (rnd(&mut seed) - 0.5))
            .collect();
        let oxygens: Vec<usize> = (0..n).map(|w| 2 + 3 * w).collect();
        let mut s = Settle::new(D_OH, d_hh(), M_O, M_H, oxygens).unwrap();
        let (mut a, mut b) = (cand.clone(), cand);
        s.parallel = Some(false);
        s.positions(&old, &mut a).unwrap();
        s.parallel = Some(true);
        s.positions(&old, &mut b).unwrap();
        assert!(a.iter().zip(&b).all(|(u, v)| u.to_bits() == v.to_bits()));
    }
}
