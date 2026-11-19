//! Solute–solvent, solvent–solvent and Q–solvent pairs for three-site
//! water (`md.f90`: `nbpwlist`, `nbpwlis2`, `nbwwlist`, `nbqwlist`;
//! arithmetic rule `nonbon2_pw`, `nonbon2_ww`, `nonbon2_qw`; geometric rule
//! `nonbond_pw`, `nonbond_ww_spc` and `nonbond_qw_spc` for SPC-type water,
//! `nonbond_3atomsolvent` and `nonbond_qw_3atom` for three-atom solvent;
//! simulation sphere), Q main `ebb00769`.
//!
//! Geometric kernels: the SPC ones give only the oxygen LJ (`A_OO`, `aO`)
//! and use `crg_ow`/`crg_hw`; the three-atom ones use every atom's LJ and
//! charge (`A_ab` symmetric). Distances repeat each kernel's form: the
//! water–water kernels and the SPC Q–hydrogen terms take `r = sqrt(1/r²)`
//! then `r² = r·r`, the others `1/r²` then `sqrt`. Q–water uses the
//! standard soft-core path only (Q main's Gapsys and Beutler methods are
//! refused by the FEP reader until ported).
//!
//! The lists follow Q:
//! - **Solute–solvent.** Groups are tested against each water's oxygen,
//!   using the switching atom (`nbpwlist`) or any group atom (`nbpwlis2`).
//!   `nbpwlist` drops pairs with zero charge product and zero LJ.
//! - **Solvent–solvent.** Water oxygens are paired by the parity rule; each
//!   water's partners are followed by a 0 terminator.
//! - **Q–solvent.** Waters whose oxygen is within `rcq` of the sphere centre.
//!
//! The Q–water kernel uses Q's water charges `crg_ow`
//! and `crg_hw = −crg_ow/2` (from the first solvent atom before scaling,
//! each scaled in default `REAL`), and only LJ codes 1 and 2 of the water
//! types. Arithmetic, accumulation and gradient order repeat Q's.

use crate::nonbonded::{Pair, SolutePairs};
use crate::par::{Buffers, Rows, Update};
use crate::pbc::PbcBox;
use crate::qnonbonded::QPairs;
use crate::topology::Topology;

/// Bounds for a solute charge group in a sphere without switching atoms.
/// Each component gap is bounded by that component of every finite atom
/// distance. Squaring and adding in Q's order preserves that lower bound
/// even at a rounded cut-off.
pub(crate) struct GroupBox {
    lo: [f64; 3],
    hi: [f64; 3],
}

impl GroupBox {
    pub(crate) fn new(members: &[usize], x: &[f64]) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &i in members {
            for a in 0..3 {
                lo[a] = lo[a].min(x[3 * i + a]);
                hi[a] = hi[a].max(x[3 * i + a]);
            }
        }
        Self { lo, hi }
    }

    #[inline]
    pub(crate) fn beyond(&self, o: &[f64], rc2: f64) -> bool {
        let gap = |a: usize| (self.lo[a] - o[a]).max(o[a] - self.hi[a]).max(0.);
        let (dx, dy, dz) = (gap(0), gap(1), gap(2));
        dx * dx + dy * dy + dz * dz > rc2
    }
}

/// Water data shared by the kernels.
#[derive(Debug, Clone)]
pub struct Solvent {
    pub nat_solute: usize,
    pub nwat: usize,
    /// Q's `crg_ow`, `crg_hw` (scaled, default `REAL`).
    pub crg_ow: f32,
    pub crg_hw: f32,
}

/// Ordered solute–water neighbours for a sphere rebuild. Each group has one
/// mask pair per 64 waters. The force list and both field targets share the same
/// distance decision, including Q's last-atom distance without switching.
pub(crate) struct PwShells {
    rows: Vec<Vec<PwMask>>,
}
#[derive(Clone, Copy, Default)]
struct PwMask {
    near: u64,
    field: u64,
}

impl PwShells {
    pub(crate) fn new(sp: &SolutePairs, sv: &Solvent, x: &[f64], rc: f64, lrf: f64) -> Self {
        use rayon::prelude::*;
        let rc2 = rc * rc;
        let lrf2 = lrf * lrf;
        let rows = sp.groups[..sp.ncgp_solute]
            .par_iter()
            .map(|(s, atoms)| {
                let mut row = vec![PwMask::default(); sv.nwat.div_ceil(64)];
                if sp.excl[*s] {
                    return row;
                }
                let bounds = (!sp.switch_atoms).then(|| GroupBox::new(atoms, x));
                for w in 0..sv.nwat {
                    let o = sv.nat_solute + 3 * w;
                    if sp.excl[o] {
                        continue;
                    }
                    let r2 = if sp.switch_atoms {
                        Solvent::d2(x, *s, o)
                    } else if bounds
                        .as_ref()
                        .is_some_and(|b| b.beyond(&x[3 * o..3 * o + 3], rc2))
                    {
                        atoms.last().map_or(f64::NAN, |&a| Solvent::d2(x, a, o))
                    } else {
                        let mut last = f64::NAN;
                        for &i in atoms {
                            last = Solvent::d2(x, i, o);
                            if last <= rc2 {
                                break;
                            }
                        }
                        last
                    };
                    let bit = 1 << (w % 64);
                    if r2 <= rc2 || (sp.switch_atoms && r2.is_nan()) {
                        row[w / 64].near |= bit;
                    } else if !(r2 > lrf2 || r2.is_nan()) {
                        row[w / 64].field |= bit;
                    }
                }
                row
            })
            .collect();
        Self { rows }
    }

    fn waters(&self, g: usize, field: bool) -> impl Iterator<Item = usize> + '_ {
        self.rows[g]
            .iter()
            .enumerate()
            .flat_map(move |(chunk, mask)| {
                let mut bits = if field { mask.field } else { mask.near };
                std::iter::from_fn(move || {
                    if bits == 0 {
                        return None;
                    }
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    Some(chunk * 64 + bit)
                })
            })
    }
    pub(crate) fn field_waters(&self, g: usize) -> impl Iterator<Item = usize> + '_ {
        self.waters(g, true)
    }
    pub(crate) fn has_field(&self, g: usize, w: usize) -> bool {
        self.rows[g][w / 64].field & (1 << (w % 64)) != 0
    }

    pub(crate) fn pairs(&self, sp: &SolutePairs, sv: &Solvent) -> Vec<Pair> {
        let mut pairs = Vec::new();
        let mut cgp = 0;
        for (g, (_, atoms)) in sp.groups[..sp.ncgp_solute].iter().enumerate() {
            for w in self.waters(g, false) {
                Solvent::push_pw_pairs(sp, atoms, sv.nat_solute + 3 * w, cgp, &mut pairs);
                cgp += 1;
            }
        }
        pairs
    }
}

impl Solvent {
    pub fn new(top: &Topology) -> Solvent {
        let ns = top.nat_solute;
        let nwat = (top.nat_pro - ns) / 3;
        let scale = top.coulomb_constant.sqrt();
        let (ow, hw) = if nwat > 0 {
            (top.crg[ns], -top.crg[ns] / 2.0)
        } else {
            (0.0, 0.0)
        };
        Solvent {
            nat_solute: ns,
            nwat,
            crg_ow: (f64::from(ow) * scale) as f32,
            crg_hw: (f64::from(hw) * scale) as f32,
        }
    }

    fn d2(x: &[f64], a: usize, b: usize) -> f64 {
        let (a3, b3) = (3 * a, 3 * b);
        let (dx, dy, dz) = (x[a3] - x[b3], x[a3 + 1] - x[b3 + 1], x[a3 + 2] - x[b3 + 2]);
        dx * dx + dy * dy + dz * dz
    }

    /// `nbpwlist` / `nbpwlis2`.
    pub fn pw_list(&self, sp: &SolutePairs, x: &[f64], rcpw: f64) -> Vec<Pair> {
        self.pw_list_pbc(sp, x, rcpw, None).0
    }

    /// `nbpwlist`/`nbpwlis2` or their `_box` forms, with the reference
    /// pair of each charge group and water (switching atom and oxygen, or
    /// the first group atom within the cut-off and the oxygen).
    pub fn pw_list_pbc(
        &self,
        sp: &SolutePairs,
        x: &[f64],
        rcpw: f64,
        pbc: Option<&PbcBox>,
    ) -> (Vec<Pair>, Vec<(usize, usize)>) {
        let rcut2 = rcpw * rcpw;
        let mut out = Vec::new();
        let mut cgps = Vec::new();
        let dist2 = |a: usize, b: usize| match pbc {
            Some(b0) => b0.d2(x, a, b),
            None => Self::d2(x, a, b),
        };
        for (s, members) in &sp.groups[..sp.ncgp_solute] {
            if sp.excl[*s] {
                continue;
            }
            let bounds = (!sp.switch_atoms && pbc.is_none()).then(|| GroupBox::new(members, x));
            for w in 0..self.nwat {
                let o = self.nat_solute + 3 * w;
                if sp.excl[o]
                    || bounds
                        .as_ref()
                        .is_some_and(|b| b.beyond(&x[3 * o..3 * o + 3], rcut2))
                {
                    continue;
                }
                let reference = if sp.switch_atoms {
                    let r2 = dist2(*s, o);
                    (r2 <= rcut2 || r2.is_nan()).then_some(*s)
                } else {
                    members.iter().copied().find(|&a| dist2(a, o) <= rcut2)
                };
                let Some(reference) = reference else {
                    continue;
                };
                cgps.push((reference, o));
                let cgp = cgps.len() - 1;
                Self::push_pw_pairs(sp, members, o, cgp, &mut out);
            }
        }
        (out, cgps)
    }

    fn push_pw_pairs(
        sp: &SolutePairs,
        members: &[usize],
        o: usize,
        cgp: usize,
        out: &mut Vec<Pair>,
    ) {
        for &i in members {
            if sp.is_q[i] {
                continue;
            }
            for j in o..o + 3 {
                let code = sp.ljcod[sp.iac[i]][sp.iac[j]];
                if sp.switch_atoms {
                    let c = (code - 1) as usize;
                    let (ti, tj) = (sp.iac[i], sp.iac[j]);
                    if sp.crg[i] * sp.crg[j] == 0.0
                        && sp.avdw[ti][c] * sp.avdw[tj][c] == 0.0
                        && sp.bvdw[ti][c] * sp.bvdw[tj][c] == 0.0
                    {
                        continue;
                    }
                }
                out.push(Pair::new(i, j, code, cgp));
            }
        }
    }

    /// `nbwwlist`: partner oxygens per water, each list ended by `None`.
    pub fn ww_list(&self, sp: &SolutePairs, x: &[f64], rcww: f64) -> Vec<Option<usize>> {
        self.ww_list_pbc(sp, x, rcww, None)
    }

    /// `nbwwlist`, or `nbwwlist_box` (minimum-image O–O distance).
    pub fn ww_list_pbc(
        &self,
        sp: &SolutePairs,
        x: &[f64],
        rcww: f64,
        pbc: Option<&PbcBox>,
    ) -> Vec<Option<usize>> {
        let rcut2 = rcww * rcww;
        let mut out = Vec::new();
        for iw in 0..self.nwat {
            let ia = self.nat_solute + 3 * iw;
            if !sp.excl[ia] {
                for jw in 0..self.nwat {
                    let ja = self.nat_solute + 3 * jw;
                    if sp.excl[ja] {
                        continue;
                    }
                    let (a, b) = (iw + 1, jw + 1);
                    if (a > b && (a + b) % 2 == 0) || (a < b && (a + b) % 2 == 1) || a == b {
                        continue;
                    }
                    let r2 = match pbc {
                        Some(b0) => b0.d2(x, ia, ja),
                        None => Self::d2(x, ia, ja),
                    };
                    if r2 <= rcut2 {
                        out.push(Some(ja));
                    }
                }
            }
            out.push(None);
        }
        out
    }

    /// `nbqwlist`: water oxygens within `rcq` of the sphere centre.
    pub fn qw_list(
        &self,
        sp: &SolutePairs,
        x: &[f64],
        xpcent: [f64; 3],
        rcq: f64,
        nqat: usize,
    ) -> Vec<usize> {
        if nqat == 0 {
            return Vec::new();
        }
        let rcut2 = rcq * rcq;
        (0..self.nwat)
            .map(|w| self.nat_solute + 3 * w)
            .filter(|&o| {
                if sp.excl[o] {
                    return false;
                }
                let (dx, dy, dz) = (
                    x[3 * o] - xpcent[0],
                    x[3 * o + 1] - xpcent[1],
                    x[3 * o + 2] - xpcent[2],
                );
                dx * dx + dy * dy + dz * dz <= rcut2
            })
            .collect()
    }

    /// `nbqwlist_box`: water oxygens within `rcq` of the Q switching atom
    /// (minimum image), rebuilt at every list update.
    pub fn qw_list_box(
        &self,
        x: &[f64],
        pbc: &PbcBox,
        qswitch: usize,
        rcq: f64,
        nqat: usize,
    ) -> Vec<usize> {
        if nqat == 0 {
            return Vec::new();
        }
        let rcut2 = rcq * rcq;
        (0..self.nwat)
            .map(|w| self.nat_solute + 3 * w)
            .filter(|&o| pbc.d2(x, o, qswitch) <= rcut2)
            .collect()
    }

    /// One arithmetic-rule pair (`nonbon2_pw`/`nonbon2_ww` body). The energy
    /// accumulators are passed separately to keep Q's addition order.
    /// The shift is optional at compile time (without a box `v − 0.0 == v`,
    /// so skipping it gives the same result).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn pair2_at<const SHIFT: bool>(
        sp: &SolutePairs,
        i: usize,
        j: usize,
        code: u8,
        shift: [f64; 3],
        x: &[f64],
        d: &mut [f64],
        el: &mut f64,
        vdw: &mut f64,
    ) {
        let (dx, dv, vel, va, vb) = Self::pair2_terms::<SHIFT>(sp, i, j, code, shift, x);
        let d = d.as_chunks_mut::<3>().0;
        let di = &mut d[i];
        for k in 0..3 {
            di[k] -= dv * dx[k];
        }
        let dj = &mut d[j];
        for k in 0..3 {
            dj[k] += dv * dx[k];
        }
        *el += vel;
        *vdw = *vdw + va - vb;
    }

    /// The terms of [`Self::pair2_at`]: `(dx, dv, Vel, V_a, V_b)`.
    #[inline(always)]
    fn pair2_terms<const SHIFT: bool>(
        sp: &SolutePairs,
        i: usize,
        j: usize,
        code: u8,
        shift: [f64; 3],
        x: &[f64],
    ) -> ([f64; 3], f64, f64, f64, f64) {
        // `e = [(b·a)·a, (2·b)·a, ..]` (see `SolutePairs::lj_entry`).
        let (pi, pj) = (sp.atoms[i], sp.atoms[j]);
        let e = sp.lj_entry(pi.typ, pj.typ, code);
        let x3 = x.as_chunks::<3>().0;
        let (xi, xj) = (&x3[i], &x3[j]);
        let mut dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
        if SHIFT {
            dx = [dx[0] - shift[0], dx[1] - shift[1], dx[2] - shift[2]];
        }
        let r2 = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
        let r = r2.sqrt();
        let r6 = r2 * r2 * r2;
        let r12 = r6 * r6;
        let vel = f64::from(pi.crg * pj.crg) * r;
        let va = e[0] * r12;
        let vb = e[1] * r6;
        let dv = r2 * (-vel - 12.0 * va + 6.0 * vb);
        (dx, dv, vel, va, vb)
    }

    /// Q's gradient update order for pairs handled one at a time (`i`, then
    /// `j`), as `nonbon2_pw` and `nonbon2_ww` do.
    pub fn sequential_rows(natom: usize, pairs: &[Pair]) -> Rows {
        Rows::from_pairs::<1>(natom, pairs)
    }

    /// The gradient part of `nonbon2_pw` or `nonbon2_ww` (arithmetic rule,
    /// no box) on the thread pool over a pair list in Q's loop order,
    /// bit-identical to the serial loops (`par`); the terms stay in
    /// `buf.terms` for [`Self::arith_el`] and [`Self::arith_vdw`].
    pub fn arithmetic_forces(
        sp: &SolutePairs,
        pairs: &[Pair],
        rows: &Rows,
        buf: &mut Buffers<[f64; 3]>,
        x: &[f64],
        d: &mut [f64],
    ) {
        let one = |k: usize| {
            let p = &pairs[k];
            let (_, dv, vel, va, vb) =
                Self::pair2_terms::<false>(sp, p.i(), p.j(), p.ljcod, [0.0; 3], x);
            (dv, [vel, va, vb])
        };
        // Two pairs per iteration (better instruction overlap); same values.
        let two = |k: usize| {
            let (pa, pb) = (&pairs[k], &pairs[k + 1]);
            let (_, dva, vela, vaa, vba) =
                Self::pair2_terms::<false>(sp, pa.i(), pa.j(), pa.ljcod, [0.0; 3], x);
            let (_, dvb, velb, vab, vbb) =
                Self::pair2_terms::<false>(sp, pb.i(), pb.j(), pb.ljcod, [0.0; 3], x);
            ([dva, dvb], [[vela, vaa, vba], [velb, vab, vbb]])
        };
        rows.compute2(&mut buf.terms, &mut buf.dv, one, two);
        rows.apply(&buf.dv, x, d);
        buf.terms.truncate(rows.units());
    }

    /// `(el, vdw)` of those kernels in Q's order in one pass.
    pub fn arith_sums(terms: &[[f64; 3]]) -> (f64, f64) {
        let (mut el, mut vdw) = (0.0, 0.0);
        for t in terms {
            el += t[0];
            vdw = vdw + t[1] - t[2];
        }
        (el, vdw)
    }

    /// Per state `(el, vdw)` of `nonbon2_qw` in Q's order in one pass.
    pub fn qw_sums(terms: &[[f64; 9]], ns: usize) -> Vec<(f64, f64)> {
        if ns == 2 {
            let (mut a, mut b) = ((0.0, 0.0), (0.0, 0.0));
            for t in terms.as_chunks::<2>().0 {
                a.0 = a.0 + t[0][0] + t[0][1] + t[0][2];
                a.1 = a.1 + t[0][3] + t[0][4] + t[0][5] - t[0][6] - t[0][7] - t[0][8];
                b.0 = b.0 + t[1][0] + t[1][1] + t[1][2];
                b.1 = b.1 + t[1][3] + t[1][4] + t[1][5] - t[1][6] - t[1][7] - t[1][8];
            }
            return vec![a, b];
        }
        let mut acc = vec![(0.0, 0.0); ns];
        for (k, t) in terms.iter().enumerate() {
            let a = &mut acc[k % ns];
            a.0 = a.0 + t[0] + t[1] + t[2];
            a.1 = a.1 + t[3] + t[4] + t[5] - t[6] - t[7] - t[8];
        }
        acc
    }

    /// Electrostatic sum of those kernels in Q's order.
    pub fn arith_el(terms: &[[f64; 3]]) -> f64 {
        let mut el = 0.0;
        for t in terms {
            el += t[0];
        }
        el
    }

    /// Van der Waals sum of those kernels in Q's order.
    pub fn arith_vdw(terms: &[[f64; 3]]) -> f64 {
        let mut vdw = 0.0;
        for t in terms {
            vdw = vdw + t[1] - t[2];
        }
        vdw
    }

    /// The pairs of `nonbon2_ww` in its loop order (each water's three atoms
    /// against the listed waters' three atoms), for [`Self::arithmetic_forces`].
    pub fn ww_pairs(&self, sp: &SolutePairs, list: &[Option<usize>]) -> Vec<Pair> {
        let mut out = Vec::new();
        let mut start = 0;
        for iw in 0..self.nwat {
            let mut ip = start;
            for ia in 0..3 {
                let i = self.nat_solute + 3 * iw + ia;
                ip = start;
                while let Some(o) = list[ip] {
                    for j in o..o + 3 {
                        out.push(Pair::new(i, j, sp.ljcod[sp.iac[i]][sp.iac[j]], 0));
                    }
                    ip += 1;
                }
            }
            start = ip + 1;
        }
        out
    }

    /// `nonbon2_pw`: returns `(el, vdw)`.
    pub fn pw_energy(
        &self,
        sp: &SolutePairs,
        list: &[Pair],
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        self.pw_energy_shifted(sp, list, None, x, d)
    }

    /// `nonbon2_pw`, or with group shifts `nonbon2_pw_box`.
    pub fn pw_energy_shifted(
        &self,
        sp: &SolutePairs,
        list: &[Pair],
        shifts: Option<&[[f64; 3]]>,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        let (mut el, mut vdw) = (0.0, 0.0);
        match shifts {
            None => {
                for p in list {
                    Self::pair2_at::<false>(
                        sp,
                        p.i(),
                        p.j(),
                        p.ljcod,
                        [0.0; 3],
                        x,
                        d,
                        &mut el,
                        &mut vdw,
                    );
                }
            }
            Some(sh) => {
                for p in list {
                    let s = sh[p.cgp()];
                    Self::pair2_at::<true>(sp, p.i(), p.j(), p.ljcod, s, x, d, &mut el, &mut vdw);
                }
            }
        }
        (el, vdw)
    }

    /// `nonbon2_ww`: returns `(el, vdw)`.
    pub fn ww_energy(
        &self,
        sp: &SolutePairs,
        list: &[Option<usize>],
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        self.ww_energy_pbc(sp, list, None, x, d)
    }

    /// `nonbon2_ww`, or `nonbon2_ww_box`: each partner atom is shifted by
    /// its own image of `x_j − x_O(iw)`.
    pub fn ww_energy_pbc(
        &self,
        sp: &SolutePairs,
        list: &[Option<usize>],
        pbc: Option<&PbcBox>,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        self.ww_energy_range(sp, list, pbc, (0, self.nwat, 0), x, d)
    }

    /// [`Self::ww_energy_pbc`] over waters `block.0..block.1`, whose lists
    /// start at `list[block.2]` (see [`Self::ww_blocks`]).
    pub fn ww_energy_range(
        &self,
        sp: &SolutePairs,
        list: &[Option<usize>],
        pbc: Option<&PbcBox>,
        block: (usize, usize, usize),
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        let (mut el, mut vdw) = (0.0, 0.0);
        let mut start = block.2;
        for iw in block.0..block.1 {
            let mut ip = start;
            for ia in 0..3 {
                let i = self.nat_solute + 3 * iw + ia;
                ip = start;
                while let Some(o) = list[ip] {
                    for j in o..o + 3 {
                        let code = sp.ljcod[sp.iac[i]][sp.iac[j]];
                        if let Some(b0) = pbc {
                            let ow = self.nat_solute + 3 * iw;
                            let s = b0.shift([
                                x[3 * j] - x[3 * ow],
                                x[3 * j + 1] - x[3 * ow + 1],
                                x[3 * j + 2] - x[3 * ow + 2],
                            ]);
                            Self::pair2_at::<true>(sp, i, j, code, s, x, d, &mut el, &mut vdw);
                        } else {
                            Self::pair2_at::<false>(
                                sp, i, j, code, [0.0; 3], x, d, &mut el, &mut vdw,
                            );
                        }
                    }
                    ip += 1;
                }
            }
            start = ip + 1;
        }
        (el, vdw)
    }

    /// Box shift of a water whose oxygen is `o`: image of `x_O − x_qswitch`.
    fn q_shift(qbox: Option<(&PbcBox, usize)>, x: &[f64], o: usize) -> [f64; 3] {
        qbox.map_or([0.0; 3], |(b0, qs)| {
            b0.shift([
                x[3 * o] - x[3 * qs],
                x[3 * o + 1] - x[3 * qs + 1],
                x[3 * o + 2] - x[3 * qs + 2],
            ])
        })
    }

    /// One (water, Q atom) pair of `nonbon2_qw` (no box): the three
    /// λ-summed `dv` (oxygen, H1, H2), the three atom vectors `x_w − x_i`, and
    /// per state the terms `[Vel_O, Vel_H1, Vel_H2, V_a(O), V_a(H1), V_a(H2),
    /// V_b(O), V_b(H1), V_b(H2)]`, in Q's arithmetic (as [`Self::qw_energy`]).
    #[allow(clippy::too_many_arguments)]
    fn qw_terms(
        &self,
        sp: &SolutePairs,
        qp: &QPairs,
        j: usize,
        iq: usize,
        lambdas: &[f64],
        x: &[f64],
        out: &mut [[f64; 9]],
    ) -> [f64; 3] {
        let i = qp.iqseq[iq];
        let ns = self.nat_solute;
        let (tow, thw) = (sp.iac[ns], sp.iac[ns + 1]);
        let at = |a: usize, k: usize| x[3 * a + k];
        let dv3 = |w: usize| {
            [
                at(w, 0) - at(i, 0),
                at(w, 1) - at(i, 1),
                at(w, 2) - at(i, 2),
            ]
        };
        let (do_, dh1, dh2) = (dv3(j), dv3(j + 1), dv3(j + 2));
        let inv = |v: [f64; 3]| 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        let (r2o, r2h1, r2h2) = (inv(do_), inv(dh1), inv(dh2));
        let ro = r2o.sqrt();
        let r6o_hc = r2o * r2o * r2o;
        let rh1 = r2h1.sqrt();
        let r6h1_hc = r2h1 * r2h1 * r2h1;
        let rh2 = r2h2.sqrt();
        let r6h2_hc = r2h2 * r2h2 * r2h2;
        let ti = sp.iac[i];
        let (lo, lh) = (
            sp.ljcod[tow][ti] as usize - 1,
            sp.ljcod[thw][ti] as usize - 1,
        );
        let (ao, bo, ah, bh) = (
            sp.avdw[tow][lo],
            sp.bvdw[tow][lo],
            sp.avdw[thw][lh],
            sp.bvdw[thw][lh],
        );
        let lj = |a: f64, b: f64, r6: f64| {
            let mut a = a;
            a *= a;
            a = a * a * a;
            (b * a * a * r6 * r6, 2.0 * b * a * r6)
        };
        let (mut r6o, mut r6h1, mut r6h2) = (r6o_hc, r6h1_hc, r6h2_hc);
        let mut terms = [(0.0, 0.0); 3];
        if !qp.qvdw_flag {
            terms = [
                lj(sp.avdw[ti][lo] + ao, sp.bvdw[ti][lo] * bo, r6o),
                lj(sp.avdw[ti][lh] + ah, sp.bvdw[ti][lh] * bh, r6h1),
                lj(sp.avdw[ti][lh] + ah, sp.bvdw[ti][lh] * bh, r6h2),
            ];
        }
        let (mut dvo, mut dvh1, mut dvh2) = (0.0, 0.0, 0.0);
        for (s, &lambda) in lambdas.iter().enumerate() {
            if qp.qvdw_flag {
                let sc = |col: usize| {
                    qp.sc_lookup[(iq * (qp.natyps + qp.iqseq.len()) + col) * qp.nstates + s]
                };
                r6o = 1.0 / (1.0 / r6o_hc + sc(tow));
                r6h1 = 1.0 / (1.0 / r6h1_hc + sc(thw));
                r6h2 = 1.0 / (1.0 / r6h2_hc + sc(thw));
                let qt = qp.qiac[iq][s];
                let (qa, qb) = (qp.qavdw[qt][0], qp.qbvdw[qt][0]);
                terms = [
                    lj(qa + ao, qb * bo, r6o),
                    lj(qa + ah, qb * bh, r6h1),
                    lj(qa + ah, qb * bh, r6h2),
                ];
            }
            let q = qp.qcrg[iq][s];
            let velo = f64::from(self.crg_ow * q) * ro;
            let velh1 = f64::from(self.crg_hw * q) * rh1;
            let velh2 = f64::from(self.crg_hw * q) * rh2;
            let [(vao, vbo), (vah1, vbh1), (vah2, vbh2)] = terms;
            dvo += r2o * (-velo - (12.0 * vao - 6.0 * vbo) * r6o / r6o_hc) * lambda;
            dvh1 += r2h1 * (-velh1 - (12.0 * vah1 - 6.0 * vbh1) * r6h1 / r6h1_hc) * lambda;
            dvh2 += r2h2 * (-velh2 - (12.0 * vah2 - 6.0 * vbh2) * r6h2 / r6h2_hc) * lambda;
            out[s] = [velo, velh1, velh2, vao, vah1, vah2, vbo, vbh1, vbh2];
        }
        [dvo, dvh1, dvh2]
    }

    /// Q's gradient update order in [`Self::qw_energy`] (no box): per water
    /// in the list, per Q atom, the Q atom three times (oxygen, H1, H2: Q's
    /// `d − dvO·dO − dvH1·dH1 − dvH2·dH2`), then the oxygen, H1 and H2. Units
    /// are `3·pair + k`, pairs `list index · nqat + Q index`.
    pub fn qw_rows(&self, natom: usize, qp: &QPairs, list: &[usize]) -> Rows {
        let nq = qp.iqseq.len();
        let mut serial = Vec::with_capacity(6 * nq * list.len());
        for (l, &j) in list.iter().enumerate() {
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                let base = (3 * (l * nq + iq)) as u32;
                for k in 0..3u32 {
                    serial.push(Update {
                        atom: i as u32,
                        other: (j as u32) + k,
                        unit: base + k,
                    });
                }
                for k in 0..3u32 {
                    serial.push(Update {
                        atom: j as u32 + k,
                        other: i as u32,
                        unit: base + k,
                    });
                }
            }
        }
        Rows::new(natom, 3 * nq * list.len(), &serial)
    }

    /// The gradient part of [`Self::qw_energy`] (no box) on the thread pool,
    /// bit-identical (`par`); the per-state terms stay in `buf.terms`
    /// (index `pair · nstates + s`) for [`Self::qw_sum`].
    #[allow(clippy::too_many_arguments)]
    pub fn qw_forces(
        &self,
        sp: &SolutePairs,
        qp: &QPairs,
        list: &[usize],
        rows: &Rows,
        buf: &mut Buffers<[f64; 9]>,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) {
        use rayon::prelude::*;
        let (nq, ns) = (qp.iqseq.len(), lambdas.len());
        let npairs = nq * list.len();
        buf.terms.resize(npairs * ns, [0.0; 9]);
        buf.dv.resize(3 * npairs, 0.0);
        buf.terms[..npairs * ns]
            .par_chunks_mut(ns)
            .zip(buf.dv[..3 * npairs].par_chunks_mut(3))
            .enumerate()
            .with_min_len(512)
            .for_each(|(pair, (out, dv))| {
                let (l, iq) = (pair / nq, pair % nq);
                dv.copy_from_slice(&self.qw_terms(sp, qp, list[l], iq, lambdas, x, out));
            });
        rows.apply(&buf.dv, x, d);
        buf.terms.truncate(npairs * ns);
    }

    /// `EQ(s)%qw%el` (`vdw` false) or `%vdw` (true) in Q's order over the
    /// terms of [`Self::qw_forces`].
    pub fn qw_sum(terms: &[[f64; 9]], ns: usize, s: usize, vdw: bool) -> f64 {
        let mut acc = 0.0;
        for t in terms.iter().skip(s).step_by(ns) {
            acc = if vdw {
                acc + t[3] + t[4] + t[5] - t[6] - t[7] - t[8]
            } else {
                acc + t[0] + t[1] + t[2]
            };
        }
        acc
    }

    /// `nonbon2_qw` (or `nonbon2_qw_box` with `qbox`): per-state `(el, vdw)`.
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energy(
        &self,
        sp: &SolutePairs,
        qp: &QPairs,
        list: &[usize],
        qbox: Option<(&PbcBox, usize)>,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        let mut eq = vec![(0.0, 0.0); lambdas.len()];
        let ns = self.nat_solute;
        let (tow, thw) = (sp.iac[ns], sp.iac[ns + 1]);
        for &j in list {
            let shift = Self::q_shift(qbox, x, j);
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                let at = |a: usize, k: usize| x[3 * a + k];
                let dv3 = |w: usize| {
                    [
                        at(w, 0) - at(i, 0) - shift[0],
                        at(w, 1) - at(i, 1) - shift[1],
                        at(w, 2) - at(i, 2) - shift[2],
                    ]
                };
                let (do_, dh1, dh2) = (dv3(j), dv3(j + 1), dv3(j + 2));
                let inv = |v: [f64; 3]| 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                let (r2o, r2h1, r2h2) = (inv(do_), inv(dh1), inv(dh2));
                let ro = r2o.sqrt();
                let r6o_hc = r2o * r2o * r2o;
                let rh1 = r2h1.sqrt();
                let r6h1_hc = r2h1 * r2h1 * r2h1;
                let rh2 = r2h2.sqrt();
                let r6h2_hc = r2h2 * r2h2 * r2h2;
                let ti = sp.iac[i];
                let (lo, lh) = (
                    sp.ljcod[tow][ti] as usize - 1,
                    sp.ljcod[thw][ti] as usize - 1,
                );
                let (ao, bo, ah, bh) = (
                    sp.avdw[tow][lo],
                    sp.bvdw[tow][lo],
                    sp.avdw[thw][lh],
                    sp.bvdw[thw][lh],
                );
                let lj = |a: f64, b: f64, r6: f64| {
                    let mut a = a;
                    a *= a;
                    a = a * a * a;
                    (b * a * a * r6 * r6, 2.0 * b * a * r6)
                };
                let (mut r6o, mut r6h1, mut r6h2) = (r6o_hc, r6h1_hc, r6h2_hc);
                let mut terms = [(0.0, 0.0); 3];
                if !qp.qvdw_flag {
                    terms = [
                        lj(sp.avdw[ti][lo] + ao, sp.bvdw[ti][lo] * bo, r6o),
                        lj(sp.avdw[ti][lh] + ah, sp.bvdw[ti][lh] * bh, r6h1),
                        lj(sp.avdw[ti][lh] + ah, sp.bvdw[ti][lh] * bh, r6h2),
                    ];
                }
                let (mut dvo, mut dvh1, mut dvh2) = (0.0, 0.0, 0.0);
                for (s, &lambda) in lambdas.iter().enumerate() {
                    if qp.qvdw_flag {
                        let sc = |col: usize| {
                            qp.sc_lookup[(iq * (qp.natyps + qp.iqseq.len()) + col) * qp.nstates + s]
                        };
                        r6o = 1.0 / (1.0 / r6o_hc + sc(tow));
                        r6h1 = 1.0 / (1.0 / r6h1_hc + sc(thw));
                        r6h2 = 1.0 / (1.0 / r6h2_hc + sc(thw));
                        let qt = qp.qiac[iq][s];
                        let (qa, qb) = (qp.qavdw[qt][0], qp.qbvdw[qt][0]);
                        terms = [
                            lj(qa + ao, qb * bo, r6o),
                            lj(qa + ah, qb * bh, r6h1),
                            lj(qa + ah, qb * bh, r6h2),
                        ];
                    }
                    let q = qp.qcrg[iq][s];
                    let velo = f64::from(self.crg_ow * q) * ro;
                    let velh1 = f64::from(self.crg_hw * q) * rh1;
                    let velh2 = f64::from(self.crg_hw * q) * rh2;
                    let [(vao, vbo), (vah1, vbh1), (vah2, vbh2)] = terms;
                    dvo += r2o * (-velo - (12.0 * vao - 6.0 * vbo) * r6o / r6o_hc) * lambda;
                    dvh1 += r2h1 * (-velh1 - (12.0 * vah1 - 6.0 * vbh1) * r6h1 / r6h1_hc) * lambda;
                    dvh2 += r2h2 * (-velh2 - (12.0 * vah2 - 6.0 * vbh2) * r6h2 / r6h2_hc) * lambda;
                    eq[s].0 = eq[s].0 + velo + velh1 + velh2;
                    eq[s].1 = eq[s].1 + vao + vah1 + vah2 - vbo - vbh1 - vbh2;
                }
                for k in 0..3 {
                    d[3 * i + k] = d[3 * i + k] - dvo * do_[k] - dvh1 * dh1[k] - dvh2 * dh2[k];
                }
                for k in 0..3 {
                    d[3 * j + k] += dvo * do_[k];
                }
                for k in 0..3 {
                    d[3 * j + 3 + k] += dvh1 * dh1[k];
                }
                for k in 0..3 {
                    d[3 * j + 6 + k] += dvh2 * dh2[k];
                }
            }
        }
        eq
    }

    /// `nonbond_pw` (geometric rule): returns `(el, vdw)`.
    pub fn pw_energy_geometric(
        &self,
        sp: &SolutePairs,
        list: &[Pair],
        shifts: Option<&[[f64; 3]]>,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        let (mut el, mut vdw) = (0.0, 0.0);
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        for p in list {
            let (i, j) = (p.i(), p.j());
            let (pi, pj) = (sp.atoms[i], sp.atoms[j]);
            let [alj, blj] = sp.geometric_lj(pi.typ, pj.typ, p.ljcod);
            let (xi, xj) = (x[i], x[j]);
            let mut dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
            if let Some(sh) = shifts {
                let s = sh[p.cgp()];
                dx = [dx[0] - s[0], dx[1] - s[1], dx[2] - s[2]];
            }
            let mut r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            r2 = 1.0 / r2;
            let r = r2.sqrt();
            let r6 = r2 * r2 * r2;
            let r12 = r6 * r6;
            let vel = f64::from(pi.crg * pj.crg) * r;
            let va = alj * r12;
            let vb = blj * r6;
            let dv = r2 * (-vel - 12.0 * va + 6.0 * vb);
            for k in 0..3 {
                d[i][k] -= dv * dx[k];
            }
            for k in 0..3 {
                d[j][k] += dv * dx[k];
            }
            el += vel;
            vdw = vdw + va - vb;
        }
        (el, vdw)
    }

    /// One site against three partner sites, in Q's order. SPC uses LJ
    /// for the O–O interaction only. Three-atom solvent uses LJ for all nine.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn ww_atom<const LJ_SITES: usize>(
        xi: [f64; 3],
        water: &[[f64; 3]; 3],
        shift: [f64; 3],
        charges: &[f64; 3],
        lj: &[[f64; 2]; 3],
        di: &mut [f64; 3],
        dj: &mut [[f64; 3]; 3],
        el: &mut f64,
        vdw: &mut f64,
    ) {
        for b in 0..3 {
            let xj = water[b];
            let dx = [
                xj[0] - xi[0] - shift[0],
                xj[1] - xi[1] - shift[1],
                xj[2] - xi[2] - shift[2],
            ];
            let rr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            let r = (1.0 / rr).sqrt();
            let r2 = r * r;
            let vel = charges[b] * r;
            *el += vel;
            let dv = if b < LJ_SITES {
                let [a, bb] = lj[b];
                let r6 = r2 * r2 * r2;
                let va = a * r6 * r6;
                let vb = bb * r6;
                *vdw = *vdw + va - vb;
                r2 * (-vel - 12.0 * va + 6.0 * vb)
            } else {
                r2 * (-vel)
            };
            for k in 0..3 {
                di[k] -= dv * dx[k];
                dj[b][k] += dv * dx[k];
            }
        }
    }

    /// `nonbond_ww_spc` (`three_atom` false) or `nonbond_3atomsolvent`
    /// (true): returns `(el, vdw)`.
    pub fn ww_energy_geometric(
        &self,
        sp: &SolutePairs,
        list: &[Option<usize>],
        three_atom: bool,
        pbc: Option<&PbcBox>,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        self.ww_geometric_range(sp, list, three_atom, pbc, (0, self.nwat, 0), x, d)
    }

    /// The water blocks of the fast threaded mode for a `nbwwlist`: block
    /// `b` is `(first water, end water, list offset of the first water)`,
    /// with about equal numbers of listed partners per block.
    pub fn ww_blocks(&self, list: &[Option<usize>]) -> Vec<(usize, usize, usize)> {
        let nb = crate::par::blocks();
        let total = list.len() - self.nwat.min(list.len());
        let mut out = Vec::with_capacity(nb);
        let (mut iw, mut ip, mut seen) = (0, 0, 0);
        for b in 0..nb {
            let (first, offset) = (iw, ip);
            let target = (b + 1) * total / nb;
            while iw < self.nwat && (seen < target || b + 1 == nb) {
                while list[ip].is_some() {
                    ip += 1;
                    seen += 1;
                }
                ip += 1;
                iw += 1;
            }
            out.push((first, iw, offset));
        }
        out
    }

    /// [`Self::ww_energy_geometric`] over the waters of one block (as
    /// [`Self::ww_energy_range`]).
    #[allow(clippy::too_many_arguments)]
    pub fn ww_geometric_range(
        &self,
        sp: &SolutePairs,
        list: &[Option<usize>],
        three_atom: bool,
        pbc: Option<&PbcBox>,
        block: (usize, usize, usize),
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        let ns = self.nat_solute;
        let t = [sp.iac[ns], sp.iac[ns + 1], sp.iac[ns + 2]];
        let q = if three_atom {
            [sp.crg[ns], sp.crg[ns + 1], sp.crg[ns + 2]]
        } else {
            [self.crg_ow, self.crg_hw, self.crg_hw]
        };
        // Q multiplies the charges in default REAL before widening.
        let charges = q.map(|qi| q.map(|qj| f64::from(qi * qj)));
        let lj = std::array::from_fn::<_, 3, _>(|a: usize| {
            std::array::from_fn(|b| {
                // Q uses A12 for (2,1) too, even for asymmetric code tables.
                let (ti, tj) = (t[a.min(b)], t[a.max(b)]);
                sp.geometric_lj(ti as u32, tj as u32, sp.ljcod[ti][tj])
            })
        });
        let waters = x.as_chunks::<3>().0[ns..].as_chunks::<3>().0;
        let gradients = d.as_chunks_mut::<3>().0[ns..].as_chunks_mut::<3>().0;
        let (mut el, mut vdw) = (0.0, 0.0);
        let mut ip = block.2;
        for iw in block.0..block.1 {
            let xi = &waters[iw];
            // Every listed neighbour is a different water. Carry the row's
            // incoming gradients through each update, then store them once.
            let mut di = gradients[iw];
            while let Some(o) = list[ip] {
                let jw = (o - ns) / 3;
                let xj = &waters[jw];
                let dj = &mut gradients[jw];
                let shift = pbc.map_or([0.0; 3], |b0| {
                    b0.shift([
                        xj[0][0] - xi[0][0],
                        xj[0][1] - xi[0][1],
                        xj[0][2] - xi[0][2],
                    ])
                });
                if three_atom {
                    for a in 0..3 {
                        Self::ww_atom::<3>(
                            xi[a],
                            xj,
                            shift,
                            &charges[a],
                            &lj[a],
                            &mut di[a],
                            dj,
                            &mut el,
                            &mut vdw,
                        );
                    }
                } else {
                    Self::ww_atom::<1>(
                        xi[0],
                        xj,
                        shift,
                        &charges[0],
                        &lj[0],
                        &mut di[0],
                        dj,
                        &mut el,
                        &mut vdw,
                    );
                    for a in 1..3 {
                        Self::ww_atom::<0>(
                            xi[a],
                            xj,
                            shift,
                            &charges[a],
                            &lj[a],
                            &mut di[a],
                            dj,
                            &mut el,
                            &mut vdw,
                        );
                    }
                }
                ip += 1;
            }
            gradients[iw] = di;
            ip += 1;
        }
        (el, vdw)
    }

    /// `nonbond_qw_spc` (`three_atom` false) or `nonbond_qw_3atom` (true),
    /// standard soft-core path: per-state `(el, vdw)` (Q's `EQ%qw`).
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energy_geometric(
        &self,
        sp: &SolutePairs,
        qp: &QPairs,
        list: &[usize],
        three_atom: bool,
        qbox: Option<(&PbcBox, usize)>,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        let mut eq = vec![(0.0, 0.0); lambdas.len()];
        let ns = self.nat_solute;
        let t = [sp.iac[ns], sp.iac[ns + 1], sp.iac[ns + 2]];
        // SPC: only the oxygen carries LJ (aO, bO); three-atom: a1..a3.
        let nlj = if three_atom { 3 } else { 1 };
        let q = if three_atom {
            [sp.crg[ns], sp.crg[ns + 1], sp.crg[ns + 2]]
        } else {
            [self.crg_ow, self.crg_hw, self.crg_hw]
        };
        for &j in list {
            let shift = Self::q_shift(qbox, x, j);
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                let mut dx = [[0.0; 3]; 3];
                for b in 0..3 {
                    for k in 0..3 {
                        dx[b][k] = x[3 * (j + b) + k] - x[3 * i + k] - shift[k];
                    }
                }
                let sum = |v: [f64; 3]| v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                // Distances in each kernel's own form.
                let mut r = [0.0; 3];
                let mut r2 = [0.0; 3];
                let mut r6_hc = [0.0; 3];
                for b in 0..3 {
                    if b < nlj {
                        let s2 = sum(dx[b]);
                        r6_hc[b] = s2 * s2 * s2;
                        r2[b] = 1.0 / s2;
                        r[b] = r2[b].sqrt();
                    } else {
                        r[b] = (1.0 / sum(dx[b])).sqrt();
                        r2[b] = r[b] * r[b];
                    }
                }
                let ti = sp.iac[i];
                let mut lcode = [0usize; 3];
                for b in 0..nlj {
                    lcode[b] = (sp.ljcod[t[b]][ti] - 1) as usize;
                }
                let mut va = [0.0; 3];
                let mut vb = [0.0; 3];
                if !qp.qvdw_flag {
                    for b in 0..nlj {
                        let r6 = 1.0 / r6_hc[b];
                        let c = lcode[b];
                        va[b] = sp.avdw[ti][c] * sp.avdw[t[b]][c] * r6 * r6;
                        vb[b] = sp.bvdw[ti][c] * sp.bvdw[t[b]][c] * r6;
                    }
                }
                let mut dv = [0.0; 3];
                for (s, &lambda) in lambdas.iter().enumerate() {
                    let mut r6_sc = r6_hc;
                    if qp.qvdw_flag {
                        let qt = qp.qiac[iq][s];
                        for b in 0..nlj {
                            let c = lcode[b];
                            r6_sc[b] = r6_hc[b] + qp.sc(iq, t[b], s);
                            va[b] = qp.qavdw[qt][0] * sp.avdw[t[b]][c] / (r6_sc[b] * r6_sc[b]);
                            vb[b] = qp.qbvdw[qt][0] * sp.bvdw[t[b]][c] / r6_sc[b];
                        }
                    }
                    let qs = qp.qcrg[iq][s];
                    let mut vel = [0.0; 3];
                    for b in 0..3 {
                        vel[b] = f64::from(q[b] * qs) * r[b];
                        if b < nlj {
                            dv[b] += r2[b]
                                * (-vel[b]
                                    - ((12.0 * va[b] - 6.0 * vb[b]) * (r6_hc[b] / r6_sc[b])))
                                * lambda;
                        } else {
                            dv[b] -= r2[b] * vel[b] * lambda;
                        }
                    }
                    eq[s].0 = eq[s].0 + vel[0] + vel[1] + vel[2];
                    eq[s].1 = if three_atom {
                        eq[s].1 + va[0] - vb[0] + va[1] - vb[1] + va[2] - vb[2]
                    } else {
                        eq[s].1 + va[0] - vb[0]
                    };
                }
                for k in 0..3 {
                    d[3 * i + k] =
                        d[3 * i + k] - dv[0] * dx[0][k] - dv[1] * dx[1][k] - dv[2] * dx[2][k];
                }
                for b in 0..3 {
                    for k in 0..3 {
                        d[3 * (j + b) + k] += dv[b] * dx[b][k];
                    }
                }
            }
        }
        eq
    }
}

#[cfg(test)]
mod group_box_tests {
    use super::GroupBox;

    #[test]
    fn pruning_preserves_inclusive_atom_cutoff() {
        let x = [f64::NAN, 1.0, 0.0, 2.0, 1.0, 0.0, -2.0, -1.0, 0.0];
        let bounds = GroupBox::new(&[0, 1, 2], &x);
        let oxygen = [5.0, 5.0, 0.0];
        // The nearest atom lies on the box corner at exactly distance 5.
        assert!(!bounds.beyond(&oxygen, 25.0));
        assert!(bounds.beyond(&oxygen, 25.0_f64.next_down()));
        assert!(!bounds.beyond(&[2.0, 1.0, 0.0], 0.0));
        // Q compares squared distances. Both can underflow to zero or
        // overflow to infinity even for distinct coordinates.
        let point = GroupBox::new(&[0], &[0.0; 3]);
        assert!(!point.beyond(&[1e-200, 0.0, 0.0], 0.0));
        assert!(!point.beyond(&[1e200, 0.0, 0.0], f64::INFINITY));
    }
}

#[cfg(test)]
mod pw_shell_tests {
    use super::*;
    use crate::{reference::fixture, topology};

    #[test]
    fn cached_force_pairs_match_the_ordered_solute_water_list() {
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let mut sp = SolutePairs::new(&top, &[0]);
        let sv = Solvent::new(&top);
        let mut x = top.xtop;
        // A NaN switching distance belongs to the force list only in
        // switching mode. Cross a 64-water mask boundary in both modes.
        assert!(sv.nwat > 64);
        let o = sv.nat_solute + 3 * 64;
        x[3 * o] = f64::NAN;
        sp.excl[o] = false;
        for switching in [false, true] {
            sp.switch_atoms = switching;
            let shells = PwShells::new(&sp, &sv, &x, 10., 99.);
            assert_eq!(shells.pairs(&sp, &sv), sv.pw_list(&sp, &x, 10.));
            assert!((0..sp.ncgp_solute).all(|g| !shells.has_field(g, 64)));
        }
    }
}
