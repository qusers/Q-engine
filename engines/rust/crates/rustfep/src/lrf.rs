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

use crate::nonbonded::{PpShells, SolutePairs};
use crate::pbc::PbcBox;
use crate::solvent::{PwShells, Solvent, WwShells};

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

const SYM_BUF: usize = 128;

/// Fast-mode streaming LRF accumulator: exploits the symmetry of `phi2` (6
/// distinct entries) and `phi3` (10 distinct entries), stages incoming sources
/// in a 32-element L1-resident SoA stack buffer, and flushes packed 2-lane
/// pairs without materialising a per-target `Vec<Source>`.
struct SymAcc {
    cx: f64,
    cy: f64,
    cz: f64,
    p0: [f64; 2],
    p1x: [f64; 2],
    p1y: [f64; 2],
    p1z: [f64; 2],
    p2xx: [f64; 2],
    p2xy: [f64; 2],
    p2xz: [f64; 2],
    p2yy: [f64; 2],
    p2yz: [f64; 2],
    p2zz: [f64; 2],
    p000: [f64; 2],
    p111: [f64; 2],
    p222: [f64; 2],
    p001: [f64; 2],
    p002: [f64; 2],
    p110: [f64; 2],
    p112: [f64; 2],
    p220: [f64; 2],
    p221: [f64; 2],
    p012: [f64; 2],
    bx: [f64; SYM_BUF],
    by: [f64; SYM_BUF],
    bz: [f64; SYM_BUF],
    bq: [f64; SYM_BUF],
    len: usize,
}

impl SymAcc {
    #[inline]
    fn new(cent: [f64; 3]) -> Self {
        Self {
            cx: cent[0],
            cy: cent[1],
            cz: cent[2],
            p0: [0.0; 2],
            p1x: [0.0; 2],
            p1y: [0.0; 2],
            p1z: [0.0; 2],
            p2xx: [0.0; 2],
            p2xy: [0.0; 2],
            p2xz: [0.0; 2],
            p2yy: [0.0; 2],
            p2yz: [0.0; 2],
            p2zz: [0.0; 2],
            p000: [0.0; 2],
            p111: [0.0; 2],
            p222: [0.0; 2],
            p001: [0.0; 2],
            p002: [0.0; 2],
            p110: [0.0; 2],
            p112: [0.0; 2],
            p220: [0.0; 2],
            p221: [0.0; 2],
            p012: [0.0; 2],
            bx: [0.0; SYM_BUF],
            by: [0.0; SYM_BUF],
            bz: [0.0; SYM_BUF],
            bq: [0.0; SYM_BUF],
            len: 0,
        }
    }

    #[inline(always)]
    fn flush_pairs(&mut self, pairs: usize) {
        let (cx, cy, cz) = (self.cx, self.cy, self.cz);
        let mut p0 = self.p0;
        let (mut p1x, mut p1y, mut p1z) = (self.p1x, self.p1y, self.p1z);
        let (mut p2xx, mut p2xy, mut p2xz, mut p2yy, mut p2yz, mut p2zz) = (
            self.p2xx, self.p2xy, self.p2xz, self.p2yy, self.p2yz, self.p2zz,
        );
        let (mut p000, mut p111, mut p222) = (self.p000, self.p111, self.p222);
        let (mut p001, mut p002, mut p110, mut p112, mut p220, mut p221, mut p012) = (
            self.p001, self.p002, self.p110, self.p112, self.p220, self.p221, self.p012,
        );
        for p in 0..pairs {
            let idx = 2 * p;
            let mut dx = [0.0; 2];
            let mut dy = [0.0; 2];
            let mut dz = [0.0; 2];
            let mut q = [0.0; 2];
            for k in 0..2 {
                dx[k] = self.bx[idx + k] - cx;
                dy[k] = self.by[idx + k] - cy;
                dz[k] = self.bz[idx + k] - cz;
                q[k] = self.bq[idx + k];
            }
            for k in 0..2 {
                let x2 = dx[k] * dx[k];
                let y2 = dy[k] * dy[k];
                let z2 = dz[k] * dz[k];
                let r2 = x2 + y2 + z2;
                let inv_r2 = 1.0 / r2;
                let inv_r = inv_r2.sqrt();
                let f0_r2 = q[k] * inv_r;
                let f0 = f0_r2 * inv_r2;
                let f1 = 3.0 * f0 * inv_r2;
                let f2 = -f1 * inv_r2;

                p0[k] += f0_r2;
                p1x[k] -= f0 * dx[k];
                p1y[k] -= f0 * dy[k];
                p1z[k] -= f0 * dz[k];

                let f1x = f1 * dx[k];
                let f1y = f1 * dy[k];
                p2xx[k] += f1x * dx[k] - f0;
                p2xy[k] += f1x * dy[k];
                p2xz[k] += f1x * dz[k];
                p2yy[k] += f1y * dy[k] - f0;
                p2yz[k] += f1y * dz[k];
                p2zz[k] += f1 * z2 - f0;

                let sx = f2 * dx[k];
                let sy = f2 * dy[k];
                let sz = f2 * dz[k];
                let f5x2 = 5.0 * x2;
                let f5y2 = 5.0 * y2;
                let f5z2 = 5.0 * z2;
                let r2_3 = 3.0 * r2;
                p000[k] += sx * (f5x2 - r2_3);
                p111[k] += sy * (f5y2 - r2_3);
                p222[k] += sz * (f5z2 - r2_3);
                p001[k] += sy * (f5x2 - r2);
                p002[k] += sz * (f5x2 - r2);
                p110[k] += sx * (f5y2 - r2);
                p112[k] += sz * (f5y2 - r2);
                p220[k] += sx * (f5z2 - r2);
                p221[k] += sy * (f5z2 - r2);
                p012[k] += sx * (5.0 * dy[k] * dz[k]);
            }
        }
        self.p0 = p0;
        (self.p1x, self.p1y, self.p1z) = (p1x, p1y, p1z);
        (
            self.p2xx, self.p2xy, self.p2xz, self.p2yy, self.p2yz, self.p2zz,
        ) = (p2xx, p2xy, p2xz, p2yy, p2yz, p2zz);
        (self.p000, self.p111, self.p222) = (p000, p111, p222);
        (
            self.p001, self.p002, self.p110, self.p112, self.p220, self.p221, self.p012,
        ) = (p001, p002, p110, p112, p220, p221, p012);
    }

    #[inline(always)]
    fn flush_even(&mut self) {
        let pairs = self.len / 2;
        if pairs > 0 {
            self.flush_pairs(pairs);
        }
        if self.len & 1 == 1 {
            let last = self.len - 1;
            self.bx[0] = self.bx[last];
            self.by[0] = self.by[last];
            self.bz[0] = self.bz[last];
            self.bq[0] = self.bq[last];
            self.len = 1;
        } else {
            self.len = 0;
        }
    }

    #[inline(always)]
    fn push_slice(&mut self, xs: &[f64], ys: &[f64], zs: &[f64], qs: &[f64]) {
        let mut i = 0;
        let n = xs.len();
        while i < n {
            let take = (SYM_BUF - self.len).min(n - i);
            self.bx[self.len..self.len + take].copy_from_slice(&xs[i..i + take]);
            self.by[self.len..self.len + take].copy_from_slice(&ys[i..i + take]);
            self.bz[self.len..self.len + take].copy_from_slice(&zs[i..i + take]);
            self.bq[self.len..self.len + take].copy_from_slice(&qs[i..i + take]);
            self.len += take;
            i += take;
            if self.len == SYM_BUF {
                self.flush_pairs(SYM_BUF / 2);
                self.len = 0;
            }
        }
    }

    #[inline(always)]
    fn push_water(&mut self, base: usize, wx: &[f64], wy: &[f64], wz: &[f64], wq: &[f64]) {
        if self.len + 3 > SYM_BUF {
            self.flush_even();
        }
        let l = self.len;
        self.bx[l] = wx[base];
        self.bx[l + 1] = wx[base + 1];
        self.bx[l + 2] = wx[base + 2];
        self.by[l] = wy[base];
        self.by[l + 1] = wy[base + 1];
        self.by[l + 2] = wy[base + 2];
        self.bz[l] = wz[base];
        self.bz[l + 1] = wz[base + 1];
        self.bz[l + 2] = wz[base + 2];
        self.bq[l] = wq[base];
        self.bq[l + 1] = wq[base + 1];
        self.bq[l + 2] = wq[base + 2];
        self.len = l + 3;
    }

    fn finish(mut self, phi: &mut Phi) {
        self.flush_even();
        if self.len == 1 {
            let dx = self.bx[0] - self.cx;
            let dy = self.by[0] - self.cy;
            let dz = self.bz[0] - self.cz;
            let x2 = dx * dx;
            let y2 = dy * dy;
            let z2 = dz * dz;
            let r2 = x2 + y2 + z2;
            let inv_r2 = 1.0 / r2;
            let inv_r = inv_r2.sqrt();
            let f0_r2 = self.bq[0] * inv_r;
            let f0 = f0_r2 * inv_r2;
            let f1 = 3.0 * f0 * inv_r2;
            let f2 = -f1 * inv_r2;

            self.p0[0] += f0_r2;
            self.p1x[0] -= f0 * dx;
            self.p1y[0] -= f0 * dy;
            self.p1z[0] -= f0 * dz;

            let f1x = f1 * dx;
            let f1y = f1 * dy;
            self.p2xx[0] += f1x * dx - f0;
            self.p2xy[0] += f1x * dy;
            self.p2xz[0] += f1x * dz;
            self.p2yy[0] += f1y * dy - f0;
            self.p2yz[0] += f1y * dz;
            self.p2zz[0] += f1 * z2 - f0;

            let sx = f2 * dx;
            let sy = f2 * dy;
            let sz = f2 * dz;
            let f5x2 = 5.0 * x2;
            let f5y2 = 5.0 * y2;
            let f5z2 = 5.0 * z2;
            let r2_3 = 3.0 * r2;
            self.p000[0] += sx * (f5x2 - r2_3);
            self.p111[0] += sy * (f5y2 - r2_3);
            self.p222[0] += sz * (f5z2 - r2_3);
            self.p001[0] += sy * (f5x2 - r2);
            self.p002[0] += sz * (f5x2 - r2);
            self.p110[0] += sx * (f5y2 - r2);
            self.p112[0] += sz * (f5y2 - r2);
            self.p220[0] += sx * (f5z2 - r2);
            self.p221[0] += sy * (f5z2 - r2);
            self.p012[0] += sx * (5.0 * dy * dz);
        }
        let s = |v: [f64; 2]| v[0] + v[1];
        let (p0, p1x, p1y, p1z) = (s(self.p0), s(self.p1x), s(self.p1y), s(self.p1z));
        let (p2xx, p2xy, p2xz, p2yy, p2yz, p2zz) = (
            s(self.p2xx),
            s(self.p2xy),
            s(self.p2xz),
            s(self.p2yy),
            s(self.p2yz),
            s(self.p2zz),
        );
        let (p000, p111, p222) = (s(self.p000), s(self.p111), s(self.p222));
        let (p001, p002, p110, p112, p220, p221, p012) = (
            s(self.p001),
            s(self.p002),
            s(self.p110),
            s(self.p112),
            s(self.p220),
            s(self.p221),
            s(self.p012),
        );
        phi[0] = p0;
        phi[1] = p1x;
        phi[2] = p1y;
        phi[3] = p1z;
        phi[4] = p2xx;
        phi[5] = p2xy;
        phi[6] = p2xz;
        phi[7] = p2xy;
        phi[8] = p2yy;
        phi[9] = p2yz;
        phi[10] = p2xz;
        phi[11] = p2yz;
        phi[12] = p2zz;
        phi[13] = p000;
        phi[14] = p001;
        phi[15] = p002;
        phi[16] = p001;
        phi[17] = p110;
        phi[18] = p012;
        phi[19] = p002;
        phi[20] = p012;
        phi[21] = p220;
        phi[22] = p001;
        phi[23] = p110;
        phi[24] = p012;
        phi[25] = p110;
        phi[26] = p111;
        phi[27] = p112;
        phi[28] = p012;
        phi[29] = p112;
        phi[30] = p221;
        phi[31] = p002;
        phi[32] = p012;
        phi[33] = p220;
        phi[34] = p012;
        phi[35] = p112;
        phi[36] = p221;
        phi[37] = p220;
        phi[38] = p221;
        phi[39] = p222;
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

    /// [`Lrf::build`] (sphere) on the thread pool, bit-identical: each
    /// target group's expansion is formed by one task, which finds the
    /// group's sources in the order Q's three list loops reach them. Both
    /// targets of a solute–water pair use its cached cutoff decision.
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
        let pp = PpShells::new(sp, x, rcpp, rclrf);
        let pw = PwShells::new(sp, sv, x, rcpw, rclrf);
        let ww = WwShells::new(sp, sv, x, rcww, rclrf);
        Self::build_with_shells(sp, sv, x, &pp, &pw, &ww, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with_shells(
        sp: &SolutePairs,
        sv: &Solvent,
        x: &[f64],
        pp: &PpShells,
        pw: &PwShells,
        ww: &WwShells,
        fast: bool,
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
        let mut phi = vec![[0.0; 40]; ng];
        if fast {
            // Pack solute non-Q atoms and water atoms once into flat SoA
            // buffers, and transpose `pw` field bits per water so each target
            // streams sources directly into an L1-resident `SymAcc` without
            // allocating or copying a per-target `Vec<Source>`.
            let coords = x.as_chunks::<3>().0;
            let mut sol_x = Vec::with_capacity(sv.nat_solute);
            let mut sol_y = Vec::with_capacity(sv.nat_solute);
            let mut sol_z = Vec::with_capacity(sv.nat_solute);
            let mut sol_q = Vec::with_capacity(sv.nat_solute);
            let mut sol_ranges = Vec::with_capacity(sp.ncgp_solute);
            for (_, members) in &sp.groups[..sp.ncgp_solute] {
                let start = sol_x.len();
                for &a in members {
                    if !sp.is_q[a] {
                        let c = coords[a];
                        sol_x.push(c[0]);
                        sol_y.push(c[1]);
                        sol_z.push(c[2]);
                        sol_q.push(f64::from(sp.crg[a]));
                    }
                }
                sol_ranges.push((start, sol_x.len()));
            }
            let nwat_atoms = 3 * sv.nwat;
            let mut wat_x = Vec::with_capacity(nwat_atoms);
            let mut wat_y = Vec::with_capacity(nwat_atoms);
            let mut wat_z = Vec::with_capacity(nwat_atoms);
            let mut wat_q = Vec::with_capacity(nwat_atoms);
            for a in sv.nat_solute..sv.nat_solute + nwat_atoms {
                let c = coords[a];
                wat_x.push(c[0]);
                wat_y.push(c[1]);
                wat_z.push(c[2]);
                wat_q.push(f64::from(sp.crg[a]));
            }
            // Transpose `pw` solute-water field mask so each water target
            // scans its solute LRF partners via `trailing_zeros()` over a
            // contiguous bitmask row instead of striding across `pw.rows`.
            let sol_words = sp.ncgp_solute.div_ceil(64);
            let mut wat_sol_field = vec![0u64; sv.nwat * sol_words];
            for ig in 0..sp.ncgp_solute {
                let word = ig >> 6;
                let bit = 1u64 << (ig & 63);
                for w in pw.field_waters(ig) {
                    wat_sol_field[w * sol_words + word] |= bit;
                }
            }

            phi.par_iter_mut().enumerate().for_each(|(g, ph)| {
                let mut acc = SymAcc::new(centre[g]);
                if g < sp.ncgp_solute {
                    if excl(sp.groups[g].0) {
                        return;
                    }
                    for ig in 0..g {
                        if pp.has_field(ig, g) {
                            let (s, e) = sol_ranges[ig];
                            acc.push_slice(&sol_x[s..e], &sol_y[s..e], &sol_z[s..e], &sol_q[s..e]);
                        }
                    }
                    for jg in pp.field_partners(g) {
                        let (s, e) = sol_ranges[jg];
                        acc.push_slice(&sol_x[s..e], &sol_y[s..e], &sol_z[s..e], &sol_q[s..e]);
                    }
                    for ig in g + 1..sp.ncgp_solute {
                        if pp.has_field(ig, g) {
                            let (s, e) = sol_ranges[ig];
                            acc.push_slice(&sol_x[s..e], &sol_y[s..e], &sol_z[s..e], &sol_q[s..e]);
                        }
                    }
                    for w in pw.field_waters(g) {
                        acc.push_water(3 * w, &wat_x, &wat_y, &wat_z, &wat_q);
                    }
                } else {
                    let w = water_of[g];
                    if w == usize::MAX || excl(oxygen(w)) {
                        return;
                    }
                    let srow = &wat_sol_field[w * sol_words..(w + 1) * sol_words];
                    for (word, &bits0) in srow.iter().enumerate() {
                        let mut bits = bits0;
                        while bits != 0 {
                            let b = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let (s, e) = sol_ranges[word * 64 + b];
                            acc.push_slice(&sol_x[s..e], &sol_y[s..e], &sol_z[s..e], &sol_q[s..e]);
                        }
                    }
                    for (word, &bits0) in ww.field_row(w).iter().enumerate() {
                        let mut bits = bits0;
                        while bits != 0 {
                            let b = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            acc.push_water(3 * (word * 64 + b), &wat_x, &wat_y, &wat_z, &wat_q);
                        }
                    }
                }
                acc.finish(ph);
            });
            return Lrf {
                centre,
                phi,
                group_of,
            };
        }

        // Exact mode: every target group enumerates its own sources in the
        // order Q's three list loops reach them so each expansion gets Q's
        // exact sequence of additions.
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
                for ig in 0..g {
                    if pp.has_field(ig, g) {
                        group(ig);
                    }
                }
                for jg in pp.field_partners(g) {
                    group(jg);
                }
                for ig in g + 1..sp.ncgp_solute {
                    if pp.has_field(ig, g) {
                        group(ig);
                    }
                }
                for w in pw.field_waters(g) {
                    let o = oxygen(w);
                    out.extend_from_slice(&atoms[o..o + 3]);
                }
                return;
            }
            let w = water_of[g];
            if w == usize::MAX || excl(oxygen(w)) {
                return;
            }
            for ig in 0..sp.ncgp_solute {
                if pw.has_field(ig, w) {
                    group(ig);
                }
            }
            ww.for_each_field_exact(w, |jw| {
                let o = oxygen(jw);
                out.extend_from_slice(&atoms[o..o + 3]);
            });
        };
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
        let boxes = bounds.as_ref().map(|_| sp.group_boxes(x));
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
                } else if SolutePairs::first_within(
                    mi,
                    mj,
                    x,
                    boxes.as_ref().map(|b| &b[jg]),
                    rc2,
                    d2,
                )
                .is_some()
                {
                    rc2
                } else {
                    mi.last()
                        .zip(mj.last())
                        .map_or(f64::NAN, |(&a, &b)| d2(a, b))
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
        self.energy_range(sp, 0..x.len() / 3, x, d)
    }

    /// [`Self::energy`] over the atoms of `atoms` (fast-mode blocks).
    pub fn energy_range(
        &self,
        sp: &SolutePairs,
        atoms: std::ops::Range<usize>,
        x: &[f64],
        d: &mut [f64],
    ) -> f64 {
        let mut e = 0.0;
        for i in atoms {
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
