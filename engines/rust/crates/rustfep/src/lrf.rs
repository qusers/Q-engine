//! Local reaction field (`md.f90`: `cgp_centers`, the field parts of
//! `nbpplist_lrf`/`nbpplis2_lrf`, `nbpwlist_lrf`/`nbpwlis2_lrf`,
//! `nbwwlist_lrf`, and `lrf_taylor`; simulation sphere), Q main `ebb00769`.
//!
//! At each pair-list build Q resets every charge group's Taylor
//! coefficients (`phi0`, `phi1(3)`, `phi2(9)`, `phi3(27)`) and its centre
//! (mean member position). The list routines then visit group pairs in
//! their own order: solute–solute, solute–water, then water–water. A pair
//! outside the cut-off but within `RcLRF` adds each group's non-Q atoms to
//! the other group's expansion. The distance tested is the switching-atom
//! (or oxygen) distance with switching atoms on. With them off it is the
//! *last* atom pair the inside test examined, Q atoms included. The fields
//! stay frozen until the next build. `lrf_taylor` then evaluates the
//! expansion at every non-Q, non-excluded atom with the current positions.
//! Accumulation order and the arithmetic of each expression follow Q.

// Index loops mirror Q's atom loops over parallel arrays.
#![allow(clippy::needless_range_loop)]

use crate::nonbonded::SolutePairs;
use crate::pbc::PbcBox;
use crate::solvent::Solvent;

/// One group's expansion: `[phi0, phi1(3), phi2(9), phi3(27)]`.
pub type Phi = [f64; 40];

#[derive(Debug, Clone)]
pub struct Lrf {
    pub centre: Vec<[f64; 3]>,
    pub phi: Vec<Phi>,
    /// Charge group of each atom (`iwhich_cgp`).
    pub group_of: Vec<usize>,
}

/// Add source charge `q` at `xa` to the expansion about `cent`.
fn add(phi: &mut Phi, cent: [f64; 3], xa: &[f64], q: f32, shift: [f64; 3]) {
    let dr = [
        xa[0] - cent[0] - shift[0],
        xa[1] - cent[1] - shift[1],
        xa[2] - cent[2] - shift[2],
    ];
    let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
    let field0 = f64::from(q) / (r2 * r2.sqrt());
    phi[0] += field0 * r2;
    for a in 0..3 {
        phi[1 + a] -= field0 * dr[a];
    }
    let field1 = 3.0 * field0 / r2;
    for a in 0..3 {
        for b in 0..3 {
            let k = 4 + 3 * a + b;
            phi[k] = if a == b {
                phi[k] + field1 * dr[a] * dr[b] - field0
            } else {
                phi[k] + field1 * dr[a] * dr[b]
            };
        }
    }
    let field2 = -field1 / r2;
    for a in 0..3 {
        for b in 0..3 {
            for c in 0..3 {
                let k = 13 + 9 * a + 3 * b + c;
                let cube = 5.0 * dr[a] * dr[b] * dr[c];
                let term = if a == b && b == c {
                    cube - r2 * 3.0 * dr[a]
                } else if a == b {
                    cube - r2 * dr[c]
                } else if a == c {
                    cube - r2 * dr[b]
                } else if b == c {
                    cube - r2 * dr[a]
                } else {
                    cube
                };
                phi[k] += field2 * term;
            }
        }
    }
}

impl Lrf {
    // Index loops mirror Q (positions and charges share the atom index).
    #[allow(clippy::needless_range_loop)]
    /// `cgp_centers` followed by the field accumulation of the three LRF
    /// list routines at positions `x`.
    pub fn build(
        sp: &SolutePairs,
        sv: &Solvent,
        x: &[f64],
        rcpp: f64,
        rcpw: f64,
        rcww: f64,
        rclrf: f64,
    ) -> Lrf {
        Self::build_pbc(sp, sv, x, rcpp, rcpw, rcww, rclrf, None)
    }

    /// [`Lrf::build`] (sphere) on the thread pool, bit-identical: the three
    /// list loops run as in Q but record, per target group, its source
    /// groups in visiting order; then each group's expansion is formed by
    /// one task, adding its sources' atoms in that order.
    #[allow(clippy::too_many_arguments)]
    pub fn build_par(
        sp: &SolutePairs,
        sv: &Solvent,
        x: &[f64],
        rcpp: f64,
        rcpw: f64,
        rcww: f64,
        rclrf: f64,
    ) -> Lrf {
        use rayon::prelude::*;
        let excl = |a: usize| sp.excl[a];
        let ng = sp.groups.len();
        let mut group_of = vec![0; x.len() / 3];
        let mut centre = vec![[0.0; 3]; ng];
        for (g, (_, members)) in sp.groups.iter().enumerate() {
            let mut c = [0.0; 3];
            for &a in members {
                group_of[a] = g;
                for k in 0..3 {
                    c[k] += x[3 * a + k];
                }
            }
            let n = f64::from(members.len() as f32);
            centre[g] = [c[0] / n, c[1] / n, c[2] / n];
        }
        let d2 = |a: usize, b: usize| {
            let (dx, dy, dz) = (
                x[3 * a] - x[3 * b],
                x[3 * a + 1] - x[3 * b + 1],
                x[3 * a + 2] - x[3 * b + 2],
            );
            dx * dx + dy * dy + dz * dz
        };
        let lrf2 = rclrf * rclrf;
        // Sources: a solute group (its non-Q members) or a water (its first
        // atom, flagged; all three atoms).
        const WATER: u32 = 1 << 31;
        // (target group, source) in Q's visiting order.
        let mut jobs: Vec<(u32, u32)> = Vec::new();
        let bounds = (!sp.switch_atoms).then(|| sp.cgp_bounds(x));

        let rc2 = rcpp * rcpp;
        for ig in 0..sp.ncgp_solute {
            let (si, ref mi) = sp.groups[ig];
            if excl(si) {
                continue;
            }
            for jg in 0..sp.ncgp_solute {
                let (g1, g2) = (ig + 1, jg + 1);
                if (g1 > g2 && (g1 + g2) % 2 == 0) || (g1 < g2 && (g1 + g2) % 2 == 1) {
                    continue;
                }
                let (sj, ref mj) = sp.groups[jg];
                if excl(sj) {
                    continue;
                }
                let r2 = if sp.switch_atoms {
                    d2(si, sj)
                } else if let Some(b) = &bounds
                    && SolutePairs::cgp_far(b, ig, jg, rcpp)
                {
                    // Q main's pre-filter: the last atom pair's distance.
                    d2(*mi.last().unwrap(), *mj.last().unwrap())
                } else {
                    let mut last = f64::NAN;
                    'search: for &a in mi {
                        for &b in mj {
                            last = d2(a, b);
                            if last <= rc2 {
                                break 'search;
                            }
                        }
                    }
                    last
                };
                if r2 <= rc2 || r2 > lrf2 || r2.is_nan() {
                    continue;
                }
                jobs.push((jg as u32, ig as u32));
                jobs.push((ig as u32, jg as u32));
            }
        }
        let rc2 = rcpw * rcpw;
        for ig in 0..sp.ncgp_solute {
            let (si, ref mi) = sp.groups[ig];
            if excl(si) {
                continue;
            }
            for w in 0..sv.nwat {
                let o = sv.nat_solute + 3 * w;
                if excl(o) {
                    continue;
                }
                let r2 = if sp.switch_atoms {
                    d2(si, o)
                } else {
                    let mut last = f64::NAN;
                    for &a in mi {
                        last = d2(a, o);
                        if last <= rc2 {
                            break;
                        }
                    }
                    last
                };
                if r2 <= rc2 || r2 > lrf2 || r2.is_nan() {
                    continue;
                }
                jobs.push((group_of[o] as u32, ig as u32));
                jobs.push((ig as u32, o as u32 | WATER));
            }
        }
        let rc2 = rcww * rcww;
        for iw in 0..sv.nwat {
            let is = sv.nat_solute + 3 * iw;
            if excl(is) {
                continue;
            }
            for jw in 0..sv.nwat {
                let ja = sv.nat_solute + 3 * jw;
                if excl(ja) {
                    continue;
                }
                let (a, b) = (iw + 1, jw + 1);
                if (a > b && (a + b) % 2 == 0) || (a < b && (a + b) % 2 == 1) || a == b {
                    continue;
                }
                let r2 = d2(is, ja);
                if r2 <= rc2 || r2 > lrf2 || r2.is_nan() {
                    continue;
                }
                jobs.push((group_of[ja] as u32, is as u32 | WATER));
                jobs.push((group_of[is] as u32, ja as u32 | WATER));
            }
        }
        // Stable bucket by target.
        let mut start = vec![0usize; ng + 1];
        for &(t, _) in &jobs {
            start[t as usize + 1] += 1;
        }
        for g in 0..ng {
            start[g + 1] += start[g];
        }
        let mut fill = start.clone();
        let mut sources = vec![0u32; jobs.len()];
        for &(t, src) in &jobs {
            sources[fill[t as usize]] = src;
            fill[t as usize] += 1;
        }
        drop(jobs);
        let mut phi = vec![[0.0; 40]; ng];
        phi.par_iter_mut().enumerate().for_each(|(g, ph)| {
            let c = centre[g];
            for &src in &sources[start[g]..start[g + 1]] {
                if src & WATER != 0 {
                    let o = (src & !WATER) as usize;
                    for j in o..o + 3 {
                        add(ph, c, &x[3 * j..3 * j + 3], sp.crg[j], [0.0; 3]);
                    }
                } else {
                    for &i in &sp.groups[src as usize].1 {
                        if !sp.is_q[i] {
                            add(ph, c, &x[3 * i..3 * i + 3], sp.crg[i], [0.0; 3]);
                        }
                    }
                }
            }
        });
        Lrf {
            centre,
            phi,
            group_of,
        }
    }

    /// As [`Lrf::build`], or in a periodic box (`nb*_box_lrf`, switching
    /// atoms only): minimum-image distances, no excluded atoms, and each
    /// contribution shifted by the image of the source group's reference
    /// atom (switching atom or oxygen) relative to the target group centre.
    #[allow(clippy::too_many_arguments)]
    pub fn build_pbc(
        sp: &SolutePairs,
        sv: &Solvent,
        x: &[f64],
        rcpp: f64,
        rcpw: f64,
        rcww: f64,
        rclrf: f64,
        pbc: Option<&PbcBox>,
    ) -> Lrf {
        assert!(
            pbc.is_none() || sp.switch_atoms,
            "LRF in a periodic box without switching atoms is not implemented yet"
        );
        let excl = |a: usize| pbc.is_none() && sp.excl[a];
        let ng = sp.groups.len();
        let mut group_of = vec![0; x.len() / 3];
        let mut centre = vec![[0.0; 3]; ng];
        for (g, (_, members)) in sp.groups.iter().enumerate() {
            let mut c = [0.0; 3];
            for &a in members {
                group_of[a] = g;
                for k in 0..3 {
                    c[k] += x[3 * a + k];
                }
            }
            let n = f64::from(members.len() as f32);
            centre[g] = [c[0] / n, c[1] / n, c[2] / n];
        }
        let mut lrf = Lrf {
            centre,
            phi: vec![[0.0; 40]; ng],
            group_of,
        };
        let d2 = |a: usize, b: usize| {
            if let Some(b0) = pbc {
                return b0.d2(x, a, b);
            }
            let (dx, dy, dz) = (
                x[3 * a] - x[3 * b],
                x[3 * a + 1] - x[3 * b + 1],
                x[3 * a + 2] - x[3 * b + 2],
            );
            dx * dx + dy * dy + dz * dz
        };
        let at = |a: usize| &x[3 * a..3 * a + 3];
        // Box: image of `x_ref − centre` (zero in the sphere).
        let sh = |r: usize, c: [f64; 3]| {
            pbc.map_or([0.0; 3], |b0| {
                b0.shift([x[3 * r] - c[0], x[3 * r + 1] - c[1], x[3 * r + 2] - c[2]])
            })
        };
        let lrf2 = rclrf * rclrf;

        // Solute-solute groups (Q main's bounding-sphere pre-filter in the
        // sphere `nbpplis2_lrf`).
        let bounds = (!sp.switch_atoms && pbc.is_none()).then(|| sp.cgp_bounds(x));
        let rc2 = rcpp * rcpp;
        for ig in 0..sp.ncgp_solute {
            let (si, ref mi) = sp.groups[ig];
            if excl(si) {
                continue;
            }
            for jg in 0..sp.ncgp_solute {
                let (g1, g2) = (ig + 1, jg + 1);
                if (g1 > g2 && (g1 + g2) % 2 == 0) || (g1 < g2 && (g1 + g2) % 2 == 1) {
                    continue;
                }
                let (sj, ref mj) = sp.groups[jg];
                if excl(sj) {
                    continue;
                }
                let r2 = if sp.switch_atoms {
                    d2(si, sj)
                } else if let Some(b) = &bounds
                    && SolutePairs::cgp_far(b, ig, jg, rcpp)
                {
                    // Q main's pre-filter: the last atom pair's distance.
                    d2(*mi.last().unwrap(), *mj.last().unwrap())
                } else {
                    let mut last = f64::NAN;
                    'search: for &a in mi {
                        for &b in mj {
                            last = d2(a, b);
                            if last <= rc2 {
                                break 'search;
                            }
                        }
                    }
                    last
                };
                if r2 <= rc2 || r2 > lrf2 || r2.is_nan() {
                    continue;
                }
                let s1 = sh(si, lrf.centre[jg]);
                for &i in mi {
                    if !sp.is_q[i] {
                        let c = lrf.centre[jg];
                        add(&mut lrf.phi[jg], c, at(i), sp.crg[i], s1);
                    }
                }
                let s2 = sh(sj, lrf.centre[ig]);
                for &j in mj {
                    if !sp.is_q[j] {
                        let c = lrf.centre[ig];
                        add(&mut lrf.phi[ig], c, at(j), sp.crg[j], s2);
                    }
                }
            }
        }

        // Solute groups with waters.
        let rc2 = rcpw * rcpw;
        for ig in 0..sp.ncgp_solute {
            let (si, ref mi) = sp.groups[ig];
            if excl(si) {
                continue;
            }
            for w in 0..sv.nwat {
                let o = sv.nat_solute + 3 * w;
                if excl(o) {
                    continue;
                }
                let r2 = if sp.switch_atoms {
                    d2(si, o)
                } else {
                    let mut last = f64::NAN;
                    for &a in mi {
                        last = d2(a, o);
                        if last <= rc2 {
                            break;
                        }
                    }
                    last
                };
                if r2 <= rc2 || r2 > lrf2 || r2.is_nan() {
                    continue;
                }
                let jg = lrf.group_of[o];
                let s1 = sh(si, lrf.centre[jg]);
                for &i in mi {
                    if !sp.is_q[i] {
                        let c = lrf.centre[jg];
                        add(&mut lrf.phi[jg], c, at(i), sp.crg[i], s1);
                    }
                }
                let s2 = sh(o, lrf.centre[ig]);
                for j in o..o + 3 {
                    let c = lrf.centre[ig];
                    add(&mut lrf.phi[ig], c, at(j), sp.crg[j], s2);
                }
            }
        }

        // Water-water.
        let rc2 = rcww * rcww;
        for iw in 0..sv.nwat {
            let is = sv.nat_solute + 3 * iw;
            if excl(is) {
                continue;
            }
            for jw in 0..sv.nwat {
                let ja = sv.nat_solute + 3 * jw;
                if excl(ja) {
                    continue;
                }
                let (a, b) = (iw + 1, jw + 1);
                if (a > b && (a + b) % 2 == 0) || (a < b && (a + b) % 2 == 1) || a == b {
                    continue;
                }
                let r2 = d2(is, ja);
                if r2 <= rc2 || r2 > lrf2 || r2.is_nan() {
                    continue;
                }
                let jg = lrf.group_of[ja];
                let s1 = sh(is, lrf.centre[jg]);
                for i in is..is + 3 {
                    let c = lrf.centre[jg];
                    add(&mut lrf.phi[jg], c, at(i), sp.crg[i], s1);
                }
                let ig = lrf.group_of[is];
                let s2 = sh(ja, lrf.centre[ig]);
                for j in ja..ja + 3 {
                    let c = lrf.centre[ig];
                    add(&mut lrf.phi[ig], c, at(j), sp.crg[j], s2);
                }
            }
        }
        lrf
    }

    /// `lrf_taylor`: returns `E%LRF` and adds the gradient.
    pub fn energy(&self, sp: &SolutePairs, x: &[f64], d: &mut [f64]) -> f64 {
        let mut e = 0.0;
        for i in 0..x.len() / 3 {
            if sp.excl[i] || sp.is_q[i] {
                continue;
            }
            let g = self.group_of[i];
            let p = &self.phi[g];
            let c = self.centre[g];
            let dr = [c[0] - x[3 * i], c[1] - x[3 * i + 1], c[2] - x[3 * i + 2]];
            let row2 = |a: usize| {
                p[4 + 3 * a] * dr[0] + p[4 + 3 * a + 1] * dr[1] + p[4 + 3 * a + 2] * dr[2]
            };
            let vij = p[0]
                + p[1] * dr[0]
                + p[2] * dr[1]
                + p[3] * dr[2]
                + 0.5 * row2(0) * dr[0]
                + 0.5 * row2(1) * dr[1]
                + 0.5 * row2(2) * dr[2];
            let q = sp.crg[i];
            e += f64::from(0.5f32 * q) * vij;
            for a in 0..3 {
                let row3 = |b: usize| {
                    p[13 + 9 * a + 3 * b] * dr[0]
                        + p[13 + 9 * a + 3 * b + 1] * dr[1]
                        + p[13 + 9 * a + 3 * b + 2] * dr[2]
                };
                let df = p[1 + a]
                    + p[4 + 3 * a] * dr[0]
                    + p[4 + 3 * a + 1] * dr[1]
                    + p[4 + 3 * a + 2] * dr[2]
                    + 0.5 * row3(0) * dr[0]
                    + 0.5 * row3(1) * dr[1]
                    + 0.5 * row3(2) * dr[2];
                d[3 * i + a] -= f64::from(q) * df;
            }
        }
        e
    }
}
