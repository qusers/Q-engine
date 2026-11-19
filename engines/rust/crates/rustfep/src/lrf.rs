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
use crate::solvent::{GroupBox, Solvent};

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
    accumulate(phi, &[Radial::new(dr, f64::from(q))]);
}

#[derive(Clone, Copy)]
struct Source {
    x: [f64; 3],
    q: f64,
}

/// Values shared by the different orders of a single source contribution.
#[derive(Clone, Copy, Default)]
struct Radial {
    d: [f64; 3],
    r2: f64,
    f0: f64,
    f1: f64,
    f2: f64,
}

impl Radial {
    #[inline]
    fn new(d: [f64; 3], q: f64) -> Self {
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let f0 = q / (r2 * r2.sqrt());
        let f1 = 3.0 * f0 / r2;
        Self {
            d,
            r2,
            f0,
            f1,
            f2: -f1 / r2,
        }
    }
}

/// Process a plane at a time so that its nine coefficients can stay in
/// registers across sources. Keep every product and sum in Q's order.
#[inline(always)]
fn plane<const A: usize>(phi: &mut Phi, tile: &[Radial]) {
    let mut sums: [[f64; 3]; 3] =
        std::array::from_fn(|b| std::array::from_fn(|c| phi[13 + 9 * A + 3 * b + c]));
    for &Radial { d, r2, f2, .. } in tile {
        let correction = d.map(|v| r2 * v);
        for b in 0..3 {
            let prefix = 5.0 * d[A] * d[b];
            for c in 0..3 {
                let cube = prefix * d[c];
                let term = if A == b && b == c {
                    cube - r2 * 3.0 * d[A]
                } else if A == b {
                    cube - correction[c]
                } else if A == c {
                    cube - correction[b]
                } else if b == c {
                    cube - correction[A]
                } else {
                    cube
                };
                sums[b][c] += f2 * term;
            }
        }
    }
    phi[13 + 9 * A..22 + 9 * A].copy_from_slice(sums.as_flattened());
}

#[inline(always)]
fn accumulate(phi: &mut Phi, tile: &[Radial]) {
    for &Radial { d, r2, f0, f1, .. } in tile {
        phi[0] += f0 * r2;
        for a in 0..3 {
            phi[1 + a] -= f0 * d[a];
            for b in 0..3 {
                phi[4 + 3 * a + b] += f1 * d[a] * d[b];
                if a == b {
                    phi[4 + 3 * a + b] -= f0;
                }
            }
        }
    }
    plane::<0>(phi, tile);
    plane::<1>(phi, tile);
    plane::<2>(phi, tile);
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

    /// [`Lrf::build`] (sphere) on the thread pool, bit-identical: each
    /// target group's expansion is formed by one task, which finds the
    /// group's sources itself in the order Q's three list loops reach them
    /// (no shared job list; a visited pair's distance is evaluated once per
    /// side).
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
        let bounds = (!sp.switch_atoms).then(|| sp.cgp_bounds(x));
        // Q's parity rule: which of (a, b) and (b, a) its double loops visit
        // (0-based indices; `a == b` passes, as in the solute loop).
        let owns = |a: usize, b: usize| {
            let (g1, g2) = (a + 1, b + 1);
            !((g1 > g2 && (g1 + g2) % 2 == 0) || (g1 < g2 && (g1 + g2) % 2 == 1))
        };
        let far = |r2: f64, rc2: f64| !(r2 <= rc2 || r2 > lrf2 || r2.is_nan());
        // The solute loop's distance for the visited pair (ig, jg).
        let (pp2, pw2, ww2) = (rcpp * rcpp, rcpw * rcpw, rcww * rcww);
        let r2_pp = |ig: usize, jg: usize| {
            let (si, ref mi) = sp.groups[ig];
            let (sj, ref mj) = sp.groups[jg];
            if sp.switch_atoms {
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
                        if last <= pp2 {
                            break 'search;
                        }
                    }
                }
                last
            }
        };
        // The solute–water loop's distance for group `ig` and oxygen `o`.
        let pw_bounds: Vec<_> = if sp.switch_atoms {
            Vec::new()
        } else {
            sp.groups[..sp.ncgp_solute]
                .iter()
                .map(|(_, m)| GroupBox::new(m, x))
                .collect()
        };
        let r2_pw = |ig: usize, o: usize| {
            let (si, ref mi) = sp.groups[ig];
            if sp.switch_atoms {
                d2(si, o)
            } else if pw_bounds[ig].beyond(&x[3 * o..3 * o + 3], pw2) {
                // Every inside test fails. Q compares the last member's
                // actual distance (which can be NaN) against the LRF cutoff.
                mi.last().map_or(f64::NAN, |&a| d2(a, o))
            } else {
                let mut last = f64::NAN;
                for &a in mi {
                    last = d2(a, o);
                    if last <= pw2 {
                        break;
                    }
                }
                last
            }
        };
        // Each water is its own charge group.
        let oxygen = |w: usize| sv.nat_solute + 3 * w;
        let mut water_of = vec![usize::MAX; ng];
        for w in 0..sv.nwat {
            let g = group_of[oxygen(w)];
            assert!(
                g >= sp.ncgp_solute && water_of[g] == usize::MAX,
                "LRF: a water shares a charge group"
            );
            water_of[g] = w;
        }
        // Every target group enumerates its own sources in the order Q's
        // three list loops reach them (solute pairs, solute–water, water
        // pairs; within a double loop by the outer index, where the target is
        // either the inner partner or, at its own turn, meets all its inner
        // partners), so each expansion gets Q's sequence of additions.
        let atoms: Vec<_> = x
            .as_chunks::<3>()
            .0
            .iter()
            .zip(&sp.crg)
            .map(|(&x, &q)| Source { x, q: f64::from(q) })
            .collect();
        let solute: Vec<Vec<_>> = sp.groups[..sp.ncgp_solute]
            .iter()
            .map(|(_, members)| {
                members
                    .iter()
                    .copied()
                    .filter(|&a| !sp.is_q[a])
                    .map(|i| atoms[i])
                    .collect()
            })
            .collect();
        let sources = |g: usize, out: &mut Vec<Source>| {
            let mut group = |src: usize| out.extend_from_slice(&solute[src]);
            if g < sp.ncgp_solute {
                if excl(sp.groups[g].0) {
                    return;
                }
                for ig in 0..sp.ncgp_solute {
                    if ig == g {
                        for jg in 0..sp.ncgp_solute {
                            if owns(g, jg) && !excl(sp.groups[jg].0) && far(r2_pp(g, jg), pp2) {
                                group(jg);
                            }
                        }
                    } else if owns(ig, g) && !excl(sp.groups[ig].0) && far(r2_pp(ig, g), pp2) {
                        group(ig);
                    }
                }
                for w in 0..sv.nwat {
                    let o = oxygen(w);
                    if !excl(o) && far(r2_pw(g, o), pw2) {
                        out.extend_from_slice(&atoms[o..o + 3]);
                    }
                }
                return;
            }
            let w = water_of[g];
            if w == usize::MAX || excl(oxygen(w)) {
                return;
            }
            let o = oxygen(w);
            for ig in 0..sp.ncgp_solute {
                if !excl(sp.groups[ig].0) && far(r2_pw(ig, o), pw2) {
                    group(ig);
                }
            }
            let mut water = |src: usize| {
                out.extend_from_slice(&atoms[src..src + 3]);
            };
            for iw in 0..sv.nwat {
                let is = oxygen(iw);
                if iw == w {
                    for jw in 0..sv.nwat {
                        let ja = oxygen(jw);
                        if jw != w && owns(w, jw) && !excl(ja) && far(d2(o, ja), ww2) {
                            water(ja);
                        }
                    }
                } else if owns(iw, w) && !excl(is) && far(d2(is, o), ww2) {
                    water(is);
                }
            }
        };
        let mut phi = vec![[0.0; 40]; ng];
        phi.par_iter_mut()
            .enumerate()
            .for_each_init(Vec::new, |list, (g, ph)| {
                list.clear();
                sources(g, list);
                // A tile of 32 radial records fits in 2 KiB; the three planes
                // replay it before moving on to the next sources in Q’s order.
                const TILE: usize = 32;
                let mut tile = [Radial::default(); TILE];
                for chunk in list.chunks(TILE) {
                    for (entry, src) in tile.iter_mut().zip(chunk) {
                        *entry =
                            Radial::new(std::array::from_fn(|a| src.x[a] - centre[g][a]), src.q);
                    }
                    accumulate(ph, &tile[..chunk.len()]);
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
