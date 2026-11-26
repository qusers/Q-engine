//! Solute–solute nonbonded pairs (`md.f90`: `nbpplist`, `nbpplis2`,
//! `nonbond_pp`, `nonbon2_pp`; simulation sphere without LRF), Q main
//! `ebb00769`.
//!
//! The pair list is built by charge group, as Q does:
//! - groups are paired by a parity rule, so each pair appears once;
//! - the cut-off applies to the switching atoms (`nbpplist`), or to any
//!   atom pair of the two groups (`nbpplis2`, when the topology disables
//!   switching atoms);
//! - Q atoms and excluded pairs are skipped, and so (in `nbpplist` only)
//!   are pairs with zero charge product and zero LJ parameters;
//! - 1-4 pairs get LJ code 3.
//!
//! The kernels repeat Q's arithmetic: charges are default `REAL` scaled in
//! place by `sqrt(coulomb_constant)` (`prep_sim`), and `crg(i)*crg(j)` is
//! an f32 product. Pairs are processed two at a time with the gradient
//! updates interleaved as in Q, and the energies accumulate in Q's order
//! (which differs between the geometric and arithmetic kernels).

use crate::par::{Buffers, Rows};
use crate::pbc::PbcBox;
use crate::topology::{Boundary, MAX_NBR_RANGE, Topology};

/// LJ code of a pair: 1 normal, 2 type-2 pair (`[lj2]`), 3 1-4 pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pair {
    /// 0-based atoms (u32 keeps the record at 16 bytes, as Q's `nb_type`
    /// is compact; use [`Pair::i`] and [`Pair::j`]).
    pub ai: u32,
    pub aj: u32,
    pub ljcod: u8,
    /// Periodic box: index of the pair's charge-group pair (`cgp_pair`).
    pub cgp: u32,
}

impl Pair {
    #[inline(always)]
    pub fn new(i: usize, j: usize, ljcod: u8, cgp: usize) -> Pair {
        Pair {
            ai: i as u32,
            aj: j as u32,
            ljcod,
            cgp: cgp as u32,
        }
    }
    #[inline(always)]
    pub fn i(&self) -> usize {
        self.ai as usize
    }
    #[inline(always)]
    pub fn j(&self) -> usize {
        self.aj as usize
    }
    #[inline(always)]
    pub fn cgp(&self) -> usize {
        self.cgp as usize
    }
}

/// An atom's charge and type side by side (one load in the pair kernels).
#[derive(Debug, Clone, Copy)]
pub(crate) struct AtomParams {
    pub crg: f32,
    pub typ: u32,
}

/// The mixed LJ factors `[a, b]` (`V_a = a·r⁻¹²`, `V_b = b·r⁻⁶`) as Q's
/// kernels form them. Geometric: `[A_i·A_j, B_i·B_j]`. Arithmetic: Q's
/// `b*a*a*r6*r6` is `((b·a)·a)·r6·r6` and `2*b*a*r6` is `((2·b)·a)·r6`,
/// with `a = ((A_i + A_j)²)³` and `b = B_i·B_j`, so `(b·a)·a` and `(2·b)·a`
/// are the same intermediate values.
pub(crate) fn mixed_lj(geometric: bool, ai: f64, aj: f64, bi: f64, bj: f64) -> [f64; 2] {
    let b = bi * bj;
    if geometric {
        [ai * aj, b]
    } else {
        let mut a = ai + aj;
        a *= a;
        a = a * a * a;
        [b * a * a, 2.0 * b * a]
    }
}

/// Static data for solute–solute pairs after qdyn's preparation.
#[derive(Debug, Clone)]
pub struct SolutePairs {
    /// Charges scaled by `sqrt(coulomb_constant)`, default `REAL`.
    pub crg: Vec<f32>,
    /// 0-based atom type of each atom.
    pub iac: Vec<usize>,
    /// Per type: `avdw[code-1]`, `bvdw[code-1]` (arithmetic: `bvdw` is
    /// `sqrt(|ε|)`, as `md.f90::topology` sets it).
    pub avdw: Vec<[f64; 3]>,
    pub bvdw: Vec<[f64; 3]>,
    /// `ljcod[ti][tj]`: 1 or 2.
    pub ljcod: Vec<Vec<u8>>,
    pub el14_scale: f64,
    pub geometric: bool,
    pub switch_atoms: bool,
    pub nat_solute: usize,
    /// Charge groups: switching atom and member atoms (0-based).
    pub groups: Vec<(usize, Vec<usize>)>,
    pub ncgp_solute: usize,
    pub excl: Vec<bool>,
    /// Q atoms are excluded from these lists.
    pub is_q: Vec<bool>,
    /// Kernel tables derived from the fields above at construction (see
    /// [`Self::mixed`], [`Self::factors`] and [`AtomParams`]).
    pub(crate) atoms: Vec<AtomParams>,
    /// Per (type, type, LJ code): the pair's mixed LJ factors (both rules).
    mixed: Vec<[f64; 2]>,
    /// Identifies the derived tables `atoms` and `mixed`: a new number at
    /// every construction (a clone carries equal tables and the same
    /// number). Nothing changes those tables afterwards, so an equal
    /// number means equal tables (the Metal path's parameter check).
    tables_id: u64,
    /// Geometric rule only: the four per-atom factors (see [`Self::factors`]).
    factors: Vec<[f64; 4]>,
    list14: Vec<[bool; MAX_NBR_RANGE]>,
    listex: Vec<[bool; MAX_NBR_RANGE]>,
    /// Long-range 1-4 and exclusion pairs, normalised to `(lo, hi)` and
    /// sorted for binary search (Q main uses a CSR lookup; same answers as
    /// a scan of the topology lists), with per-atom flags for a quick skip.
    list14long: LongPairs,
    listexlong: LongPairs,
}

/// A set of atom pairs `(lo, hi)`, sorted, with a flag per atom that has any.
#[derive(Debug, Clone, Default)]
struct LongPairs {
    pairs: Vec<(usize, usize)>,
    has: Vec<bool>,
}

impl LongPairs {
    fn new(natom: usize, pairs: impl IntoIterator<Item = (usize, usize)>) -> LongPairs {
        let mut l = LongPairs {
            pairs: Vec::new(),
            has: vec![false; natom],
        };
        for (i, j) in pairs {
            l.insert(i, j);
        }
        l
    }

    fn insert(&mut self, i: usize, j: usize) {
        let key = (i.min(j), i.max(j));
        if let Err(k) = self.pairs.binary_search(&key) {
            self.pairs.insert(k, key);
        }
        if key.0 >= self.has.len() {
            self.has.resize(key.0 + 1, false);
        }
        self.has[key.0] = true;
    }

    #[inline]
    fn contains(&self, lo: usize, hi: usize) -> bool {
        self.has.get(lo).copied().unwrap_or(false) && self.pairs.binary_search(&(lo, hi)).is_ok()
    }
}

impl SolutePairs {
    /// `q_atoms` are 0-based topology atoms of the FEP file (empty without
    /// one).
    pub fn new(top: &Topology, q_atoms: &[usize]) -> SolutePairs {
        let geometric = top.ivdw_rule == 1;
        let scale = top.coulomb_constant.sqrt();
        let ntypes = top.atom_types.len();
        let mut ljcod = vec![vec![1u8; ntypes]; ntypes];
        for &(i, j) in &top.lj2 {
            let (i, j) = (i as usize - 1, j as usize - 1);
            ljcod[i][j] = 2;
            ljcod[j][i] = 2;
        }
        let excl = match &top.boundary {
            Boundary::Sphere { excl, .. } => excl.clone(),
            Boundary::Periodic { .. } => vec![false; top.nat_pro],
        };
        let mut is_q = vec![false; top.nat_pro];
        for &a in q_atoms {
            is_q[a] = true;
        }
        let mut sp = SolutePairs {
            atoms: Vec::new(),
            mixed: Vec::new(),
            tables_id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            factors: Vec::new(),
            crg: top
                .crg
                .iter()
                .map(|&c| (f64::from(c) * scale) as f32)
                .collect(),
            iac: top.iac.iter().map(|&t| t as usize - 1).collect(),
            avdw: top.atom_types.iter().map(|t| t.avdw).collect(),
            bvdw: top
                .atom_types
                .iter()
                .map(|t| {
                    if geometric {
                        t.bvdw
                    } else {
                        t.bvdw.map(|b| b.abs().sqrt())
                    }
                })
                .collect(),
            ljcod,
            el14_scale: top.el14_scale,
            geometric,
            switch_atoms: top.iuse_switch_atom == 1,
            nat_solute: top.nat_solute,
            groups: top
                .charge_groups
                .iter()
                .map(|g| {
                    let members = (g.first..=g.last)
                        .map(|k| top.cgpatom[k as usize - 1] as usize - 1)
                        .collect();
                    (g.iswitch as usize - 1, members)
                })
                .collect(),
            ncgp_solute: top.ncgp_solute as usize,
            excl,
            is_q,
            list14: top.list14.clone(),
            listex: top.listex.clone(),
            list14long: LongPairs::new(
                top.nat_pro,
                top.list14long
                    .iter()
                    .map(|&(a, b)| (a as usize - 1, b as usize - 1)),
            ),
            listexlong: LongPairs::new(
                top.nat_pro,
                top.listexlong
                    .iter()
                    .map(|&(a, b)| (a as usize - 1, b as usize - 1)),
            ),
        };
        sp.atoms = (sp.crg.iter().zip(&sp.iac))
            .map(|(&crg, &t)| AtomParams { crg, typ: t as u32 })
            .collect();
        // Per (type, type, LJ code) in Q's operation order (see
        // [`mixed_lj`]); the geometric `nonbond_pp` also needs the factors.
        for ti in 0..ntypes {
            for tj in 0..ntypes {
                for c in 0..3 {
                    let (ai, aj) = (sp.avdw[ti][c], sp.avdw[tj][c]);
                    let (bi, bj) = (sp.bvdw[ti][c], sp.bvdw[tj][c]);
                    sp.mixed.push(mixed_lj(geometric, ai, aj, bi, bj));
                    if geometric {
                        sp.factors.push([ai, aj, bi, bj]);
                    }
                }
            }
        }
        sp
    }

    /// See the field: equal numbers mean equal `atoms` and `mixed` tables.
    #[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
    pub(crate) fn tables_id(&self) -> u64 {
        self.tables_id
    }

    #[inline(always)]
    fn lj_index(&self, ti: u32, tj: u32, code: u8) -> usize {
        (ti as usize * self.avdw.len() + tj as usize) * 3 + usize::from(code - 1)
    }

    /// The mixed LJ factors `[a, b]` of atom types `ti`, `tj` and LJ code
    /// `code` (1 to 3), with `V_a = a·r⁻¹²` and `V_b = b·r⁻⁶`: geometric
    /// rule `[A_i·A_j, B_i·B_j]`, arithmetic rule `[(b·a)·a, (2·b)·a]` with
    /// `a = (A_i + A_j)⁶`, `b = B_i·B_j` (Q's intermediate values).
    #[inline(always)]
    pub(crate) fn mixed(&self, ti: u32, tj: u32, code: u8) -> [f64; 2] {
        self.mixed[self.lj_index(ti, tj, code)]
    }

    /// Geometric rule: `[A_i, A_j, B_i, B_j]`. Q's `nonbond_pp` multiplies
    /// the distance first (`r6*r6*A_i*A_j`), which rounds differently from
    /// the mixed factors.
    #[inline(always)]
    fn factors(&self, ti: u32, tj: u32, code: u8) -> &[f64; 4] {
        &self.factors[self.lj_index(ti, tj, code)]
    }

    /// `get_fep`'s special exclusions: a FEP `[excluded_pairs]` entry
    /// involving an ordinary atom must be on in all states or none. If on, it
    /// is added to the ordinary exclusion lists. Pairs of two Q atoms act
    /// through the Q connectivity instead.
    pub fn apply_special_exclusions(&mut self, fep: &crate::fep::Fep) -> Result<(), String> {
        for (k, (i, j, flags)) in fep.excluded_pairs.iter().enumerate() {
            let (i, j) = (*i as usize, *j as usize);
            if i < 1 || j < 1 || i > self.is_q.len() || j > self.is_q.len() {
                return Err(format!(
                    "special exclusion pair {} ({i} {j}) is invalid",
                    k + 1
                ));
            }
            let (i, j) = (i - 1, j - 1);
            if self.is_q[i] && self.is_q[j] {
                continue;
            }
            if !flags.iter().any(|&f| f) {
                continue;
            }
            if !flags.iter().all(|&f| f) {
                return Err(format!(
                    "non-Q-atom special exclusion pair {} must be on in all or no states",
                    k + 1
                ));
            }
            let (lo, hi) = (i.min(j), i.max(j));
            if hi - lo <= MAX_NBR_RANGE {
                self.listex[lo][hi - lo - 1] = true;
            } else {
                self.listexlong.insert(i, j);
            }
        }
        Ok(())
    }

    /// Q's neighbour bit lists for 0-based atoms `i != j`.
    fn neighbour(
        &self,
        bits: &[[bool; MAX_NBR_RANGE]],
        long: &LongPairs,
        i: usize,
        j: usize,
    ) -> bool {
        let (lo, hi) = (i.min(j), i.max(j));
        if hi - lo <= MAX_NBR_RANGE {
            bits[lo][hi - lo - 1]
        } else {
            long.contains(lo, hi)
        }
    }

    fn excluded(&self, i: usize, j: usize) -> bool {
        self.neighbour(&self.listex, &self.listexlong, i, j)
    }

    fn one_four(&self, i: usize, j: usize) -> bool {
        self.neighbour(&self.list14, &self.list14long, i, j)
    }

    /// Q main's `compute_cgp_bounds` (used without switching atoms): per
    /// solute group the centroid (sum over members, divided by the
    /// default-`REAL` member count) and the largest member distance from it.
    pub fn cgp_bounds(&self, x: &[f64]) -> Vec<([f64; 3], f64)> {
        self.groups[..self.ncgp_solute]
            .iter()
            .map(|(_, m)| {
                let mut c = [0.0; 3];
                for &a in m {
                    for k in 0..3 {
                        c[k] += x[3 * a + k];
                    }
                }
                let n = f64::from(m.len() as f32);
                let c = [c[0] / n, c[1] / n, c[2] / n];
                let mut max_dr2 = 0.0;
                for &a in m {
                    let (dx, dy, dz) = (x[3 * a] - c[0], x[3 * a + 1] - c[1], x[3 * a + 2] - c[2]);
                    let dr2 = dx * dx + dy * dy + dz * dz;
                    if dr2 > max_dr2 {
                        max_dr2 = dr2;
                    }
                }
                (c, f64::sqrt(max_dr2))
            })
            .collect()
    }

    /// Q main's pre-filter: `true` when the bounding spheres of groups `ig`
    /// and `jg` are farther apart than `rc` (no atom pair can be inside).
    #[inline]
    pub fn cgp_far(bounds: &[([f64; 3], f64)], ig: usize, jg: usize, rc: f64) -> bool {
        let ((ci, ri), (cj, rj)) = (bounds[ig], bounds[jg]);
        let (dx, dy, dz) = (ci[0] - cj[0], ci[1] - cj[1], ci[2] - cj[2]);
        let r2 = dx * dx + dy * dy + dz * dz;
        let lim = rc + ri + rj;
        r2 > lim * lim
    }

    pub(crate) fn group_boxes(&self, x: &[f64]) -> Vec<crate::solvent::GroupBox> {
        self.groups[..self.ncgp_solute]
            .iter()
            .map(|(_, members)| crate::solvent::GroupBox::new(members, x))
            .collect()
    }

    /// First in-range pair in Q's nested atom order. A point beyond the
    /// partner's box cannot pass any of the inner squared-distance tests.
    pub(crate) fn first_within(
        mi: &[usize],
        mj: &[usize],
        x: &[f64],
        partner: Option<&crate::solvent::GroupBox>,
        rc2: f64,
        d2: impl Fn(usize, usize) -> f64,
    ) -> Option<(usize, usize)> {
        for &a in mi {
            if partner.is_some_and(|b| b.beyond(&x[3 * a..3 * a + 3], rc2)) {
                continue;
            }
            if let Some(&b) = mj.iter().find(|&&b| d2(a, b) <= rc2) {
                return Some((a, b));
            }
        }
        None
    }

    /// `nbpplist` / `nbpplis2` with cut-off `rcpp` at positions `x`.
    pub fn list(&self, x: &[f64], rcpp: f64) -> Vec<Pair> {
        self.list_pbc(x, rcpp, None).0
    }

    /// `nbpplist`/`nbpplis2`, or in a periodic box `nbpplist_box`/
    /// `nbpplis2_box`: minimum-image distances, and per charge-group pair
    /// the two reference atoms (`nbpp_cgp`: the switching atoms, or the
    /// first atom pair within the cut-off) that the kernel's shift uses.
    pub fn list_pbc(
        &self,
        x: &[f64],
        rcpp: f64,
        pbc: Option<&PbcBox>,
    ) -> (Vec<Pair>, Vec<(usize, usize)>) {
        let rcut2 = rcpp * rcpp;
        let d2 = |a: usize, b: usize| {
            if let Some(b0) = pbc {
                return b0.d2(x, a, b);
            }
            let (a3, b3) = (3 * a, 3 * b);
            let (dx, dy, dz) = (x[a3] - x[b3], x[a3 + 1] - x[b3 + 1], x[a3 + 2] - x[b3 + 2]);
            dx * dx + dy * dy + dz * dz
        };
        // Q main's bounding-sphere pre-filter (sphere `nbpplis2`).
        let bounds = (!self.switch_atoms && pbc.is_none()).then(|| self.cgp_bounds(x));
        let boxes = bounds.as_ref().map(|_| self.group_boxes(x));
        // The outer groups `igs` of Q's loop; `cgp` indices count from the
        // range's first group pair.
        let range = |igs: std::ops::Range<usize>| {
            let mut pairs = Vec::new();
            let mut cgps = Vec::new();
            self.list_groups(
                igs, rcut2, rcpp, &bounds, &boxes, x, &d2, &mut pairs, &mut cgps,
            );
            (pairs, cgps)
        };
        // Sphere with threads: chunks of outer groups on the pool, joined in
        // Q's order (the lists are the serial loop's).
        if pbc.is_none() && crate::par::threads() > 1 && self.ncgp_solute >= 256 {
            use rayon::prelude::*;
            const CHUNK: usize = 16;
            let parts: Vec<_> = (0..self.ncgp_solute.div_ceil(CHUNK))
                .into_par_iter()
                .map(|c| range(c * CHUNK..((c + 1) * CHUNK).min(self.ncgp_solute)))
                .collect();
            let mut pairs = Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum());
            let mut cgps = Vec::with_capacity(parts.iter().map(|p| p.1.len()).sum());
            for (ps, cs) in parts {
                let base = cgps.len() as u32;
                pairs.extend(ps.into_iter().map(|mut p| {
                    p.cgp += base;
                    p
                }));
                cgps.extend(cs);
            }
            return (pairs, cgps);
        }
        range(0..self.ncgp_solute)
    }

    /// The body of [`Self::list_pbc`] for the outer groups `igs`.
    #[allow(clippy::too_many_arguments)]
    fn list_groups(
        &self,
        igs: std::ops::Range<usize>,
        rcut2: f64,
        rcpp: f64,
        bounds: &Option<Vec<([f64; 3], f64)>>,
        boxes: &Option<Vec<crate::solvent::GroupBox>>,
        x: &[f64],
        d2: &impl Fn(usize, usize) -> f64,
        pairs: &mut Vec<Pair>,
        cgps: &mut Vec<(usize, usize)>,
    ) {
        for ig in igs {
            let (si, ref mi) = self.groups[ig];
            if self.excl[si] {
                continue;
            }
            for jg in 0..self.ncgp_solute {
                // Q's 1-based parity rule (the parity of ig+jg is unchanged).
                let (g1, g2) = (ig + 1, jg + 1);
                if (g1 > g2 && (g1 + g2) % 2 == 0) || (g1 < g2 && (g1 + g2) % 2 == 1) {
                    continue;
                }
                let (sj, ref mj) = self.groups[jg];
                if self.excl[sj] {
                    continue;
                }
                // nbpplist skips when `r2 > rcut2` (a NaN distance is kept);
                // nbpplis2 accepts when `r2 <= rcut2` (a NaN distance is not).
                if let Some(b) = bounds
                    && Self::cgp_far(b, ig, jg, rcpp)
                {
                    continue;
                }
                let reference = if self.switch_atoms {
                    let r2 = d2(si, sj);
                    (r2 <= rcut2 || r2.is_nan()).then_some((si, sj))
                } else {
                    Self::first_within(mi, mj, x, boxes.as_ref().map(|b| &b[jg]), rcut2, d2)
                };
                let Some(reference) = reference else {
                    continue;
                };
                cgps.push(reference);
                let cgp = cgps.len() - 1;
                self.push_group_pairs(ig, jg, cgp, pairs);
            }
        }
    }

    /// Emit the nonbonded pairs for charge-group pair `(ig, jg)` in Q's order.
    fn push_group_pairs(&self, ig: usize, jg: usize, cgp: usize, pairs: &mut Vec<Pair>) {
        let mi = &self.groups[ig].1;
        let mj = &self.groups[jg].1;
        for &i in mi {
            if self.is_q[i] {
                continue;
            }
            for &j in mj {
                if ig == jg && i >= j {
                    continue;
                }
                if self.is_q[j] {
                    continue;
                }
                let code = self.ljcod[self.iac[i]][self.iac[j]];
                if self.switch_atoms {
                    let c = (code - 1) as usize;
                    let (ti, tj) = (self.iac[i], self.iac[j]);
                    if self.crg[i] * self.crg[j] == 0.0
                        && self.avdw[ti][c] * self.avdw[tj][c] == 0.0
                        && self.bvdw[ti][c] * self.bvdw[tj][c] == 0.0
                    {
                        continue;
                    }
                }
                if self.excluded(i, j) {
                    continue;
                }
                let ljcod = if self.one_four(i, j) { 3 } else { code };
                pairs.push(Pair::new(i, j, ljcod, cgp));
            }
        }
    }

    /// One pair's terms `(dx, Vel, V_a, V_b, dv)` in Q's arithmetic, for
    /// either combination rule and with or without the box shift (without
    /// a box no shift is subtracted; `v − 0.0 == v` exactly, so the result
    /// is the same).
    #[inline(always)]
    fn pair_at<const GEOMETRIC: bool, const SHIFT: bool>(
        &self,
        p: &Pair,
        x: &[f64],
        shifts: &[[f64; 3]],
    ) -> ([f64; 3], f64, f64, f64, f64) {
        let x3 = x.as_chunks::<3>().0;
        let (xi, xj) = (&x3[p.i()], &x3[p.j()]);
        let (pi, pj) = (self.atoms[p.i()], self.atoms[p.j()]);
        let mut dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
        if SHIFT {
            let s = shifts[p.cgp()];
            dx = [dx[0] - s[0], dx[1] - s[1], dx[2] - s[2]];
        }
        let r2 = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
        let r = r2.sqrt();
        let r6 = r2 * r2 * r2;
        let mut vel = f64::from(pi.crg * pj.crg) * r;
        if p.ljcod == 3 {
            vel *= self.el14_scale;
        }
        let (va, vb) = if GEOMETRIC {
            let e = self.factors(pi.typ, pj.typ, p.ljcod);
            (r6 * r6 * e[0] * e[1], r6 * e[2] * e[3])
        } else {
            let [a, b] = self.mixed(pi.typ, pj.typ, p.ljcod);
            (a * r6 * r6, b * r6)
        };
        let dv = r2 * (-vel - 12.0 * va + 6.0 * vb);
        (dx, vel, va, vb, dv)
    }

    /// Per gradient component: the sum of absolute pair contributions and
    /// their number (for error bounds such as policy A).
    pub fn gradient_magnitudes(&self, pairs: &[Pair], x: &[f64]) -> (Vec<f64>, Vec<usize>) {
        let mut sum = vec![0.0; x.len()];
        let mut count = vec![0; x.len()];
        for p in pairs {
            let (dx, _, _, _, dv) = if self.geometric {
                self.pair_at::<true, false>(p, x, &[])
            } else {
                self.pair_at::<false, false>(p, x, &[])
            };
            for c in 0..3 {
                for a in [p.i(), p.j()] {
                    sum[3 * a + c] += (dv * dx[c]).abs();
                    count[3 * a + c] += 1;
                }
            }
        }
        (sum, count)
    }

    /// `nonbond_pp` / `nonbon2_pp`, or with group shifts their `_box`
    /// forms: returns `(el, vdw)` and adds the gradient to `d`.
    pub fn energy(
        &self,
        pairs: &[Pair],
        shifts: Option<&[[f64; 3]]>,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        match (self.geometric, shifts) {
            (true, None) => self.energy_at::<true, false>(pairs, &[], x, d),
            (true, Some(sh)) => self.energy_at::<true, true>(pairs, sh, x, d),
            (false, None) => self.energy_at::<false, false>(pairs, &[], x, d),
            (false, Some(sh)) => self.energy_at::<false, true>(pairs, sh, x, d),
        }
    }

    /// Q's gradient update order in [`Self::energy`]: per block of
    /// two pairs, the two `i` atoms, then the two `j` atoms.
    pub fn rows(&self, pairs: &[Pair]) -> Rows {
        Rows::from_pairs::<2>(self.iac.len(), pairs)
    }

    /// The gradient part of [`Self::energy`] without a box shift on the
    /// thread pool, bit-identical to the serial loop (`par`); the terms
    /// `(Vel, V_a, V_b)` stay in `buf.terms` for [`Self::pp_sums`].
    pub fn forces_par(
        &self,
        pairs: &[Pair],
        rows: &Rows,
        buf: &mut Buffers<[f64; 3]>,
        x: &[f64],
        d: &mut [f64],
    ) {
        if self.geometric {
            self.forces_par_at::<true>(pairs, rows, buf, x, d)
        } else {
            self.forces_par_at::<false>(pairs, rows, buf, x, d)
        }
    }

    fn forces_par_at<const GEOMETRIC: bool>(
        &self,
        pairs: &[Pair],
        rows: &Rows,
        buf: &mut Buffers<[f64; 3]>,
        x: &[f64],
        d: &mut [f64],
    ) {
        let one = |k: usize| {
            let (_, vel, va, vb, dv) = self.pair_at::<GEOMETRIC, false>(&pairs[k], x, &[]);
            (dv, [vel, va, vb])
        };
        // Two pairs per iteration, as Q's loop (better instruction overlap).
        let two = |k: usize| {
            let (_, vela, vaa, vba, dva) = self.pair_at::<GEOMETRIC, false>(&pairs[k], x, &[]);
            let (_, velb, vab, vbb, dvb) = self.pair_at::<GEOMETRIC, false>(&pairs[k + 1], x, &[]);
            ([dva, dvb], [[vela, vaa, vba], [velb, vab, vbb]])
        };
        rows.compute2(&mut buf.terms, &mut buf.dv, one, two);
        rows.apply(&buf.dv, x, d);
        buf.terms.truncate(rows.units());
    }

    /// `(E%pp%el, E%pp%vdw)` in Q's order in one pass (two independent
    /// dependency chains, which one core runs side by side).
    pub fn pp_sums(&self, terms: &[[f64; 3]]) -> (f64, f64) {
        let (mut el, mut vdw) = (0.0, 0.0);
        let (twos, rest) = terms.as_chunks::<2>();
        for [a, b] in twos {
            el = el + a[0] + b[0];
            vdw = if self.geometric {
                vdw + a[1] + b[1] - a[2] - b[2]
            } else {
                vdw + a[1] - a[2] + b[1] - b[2]
            };
        }
        if let [a] = rest {
            el += a[0];
            vdw = vdw + a[1] - a[2];
        }
        (el, vdw)
    }

    fn energy_at<const GEOMETRIC: bool, const SHIFT: bool>(
        &self,
        pairs: &[Pair],
        shifts: &[[f64; 3]],
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        let (mut el, mut vdw) = (0.0, 0.0);
        let (twos, rest) = pairs.as_chunks::<2>();
        // Whole atoms at a time (one bounds check each). Per component an
        // atom still receives pair a's update before pair b's, and the `i`
        // updates before the `j` updates, as in Q's loop.
        let d = d.as_chunks_mut::<3>().0;
        let sub = |d: &mut [f64; 3], dv: f64, dx: &[f64; 3]| {
            for c in 0..3 {
                d[c] -= dv * dx[c];
            }
        };
        let add = |d: &mut [f64; 3], dv: f64, dx: &[f64; 3]| {
            for c in 0..3 {
                d[c] += dv * dx[c];
            }
        };
        for [pa, pb] in twos {
            let (dxa, vela, vaa, vba, dva) = self.pair_at::<GEOMETRIC, SHIFT>(pa, x, shifts);
            let (dxb, velb, vab, vbb, dvb) = self.pair_at::<GEOMETRIC, SHIFT>(pb, x, shifts);
            sub(&mut d[pa.i()], dva, &dxa);
            sub(&mut d[pb.i()], dvb, &dxb);
            add(&mut d[pa.j()], dva, &dxa);
            add(&mut d[pb.j()], dvb, &dxb);
            el = el + vela + velb;
            vdw = if GEOMETRIC {
                vdw + vaa + vab - vba - vbb
            } else {
                vdw + vaa - vba + vab - vbb
            };
        }
        if let [pa] = rest {
            let (dxa, vela, vaa, vba, dva) = self.pair_at::<GEOMETRIC, SHIFT>(pa, x, shifts);
            sub(&mut d[pa.i()], dva, &dxa);
            add(&mut d[pa.j()], dva, &dxa);
            el += vela;
            vdw = vdw + vaa - vba;
        }
        (el, vdw)
    }

    /// Fast-mode pair kernel over compact `i`-runs ([`FastPairs`]): keeps
    /// `x[i]`, `atoms[i]`, atom `i`'s LJ row and `d[i]` in registers across
    /// all partners of `i`, and processes two partners per iteration so LLVM
    /// emits packed 2-lane `f64` NEON (`fdiv.2d` / `fsqrt.2d`).
    pub(crate) fn energy_fast<const HAS_14: bool>(
        &self,
        fp: &FastPairs,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        let x3 = x.as_chunks::<3>().0;
        let d3 = d.as_chunks_mut::<3>().0;
        let atoms = &self.atoms;
        let mixed = &self.mixed;
        let natyps = self.avdw.len();
        let el14 = self.el14_scale;
        let entries = &fp.entries;
        let mut el2 = [0.0; 2];
        let mut vdw2 = [0.0; 2];
        let (mut el_rem, mut vdw_rem) = (0.0, 0.0);
        let mut start = 0usize;
        for &(i_u32, end_u32) in &fp.rows {
            let i = i_u32 as usize;
            let end = end_u32 as usize;
            let xi = x3[i];
            let pi = atoms[i];
            let ci = pi.crg;
            let ti_base = (pi.typ as usize) * natyps * 3;
            let mixed_i = &mixed[ti_base..ti_base + natyps * 3];
            let mut dix2 = [0.0; 2];
            let mut diy2 = [0.0; 2];
            let mut diz2 = [0.0; 2];

            let (chunks, rem) = entries[start..end].as_chunks::<2>();
            for &[e0, e1] in chunks {
                let j0 = (e0 >> 2) as usize;
                let j1 = (e1 >> 2) as usize;
                let c0 = (e0 & 3) as usize;
                let c1 = (e1 & 3) as usize;
                let xj0 = x3[j0];
                let xj1 = x3[j1];
                let pj0 = atoms[j0];
                let pj1 = atoms[j1];
                let [a0, b0] = mixed_i[(pj0.typ as usize) * 3 + c0];
                let [a1, b1] = mixed_i[(pj1.typ as usize) * 3 + c1];
                let mut q0 = f64::from(ci * pj0.crg);
                let mut q1 = f64::from(ci * pj1.crg);
                if HAS_14 {
                    if c0 == 2 {
                        q0 *= el14;
                    }
                    if c1 == 2 {
                        q1 *= el14;
                    }
                }
                let dx = [xj0[0] - xi[0], xj1[0] - xi[0]];
                let dy = [xj0[1] - xi[1], xj1[1] - xi[1]];
                let dz = [xj0[2] - xi[2], xj1[2] - xi[2]];
                let qq = [q0, q1];
                let aa = [a0, a1];
                let bb = [b0, b1];
                let mut fx = [0.0; 2];
                let mut fy = [0.0; 2];
                let mut fz = [0.0; 2];
                for k in 0..2 {
                    let r2 = 1.0 / (dx[k] * dx[k] + dy[k] * dy[k] + dz[k] * dz[k]);
                    let r = r2.sqrt();
                    let r6 = r2 * r2 * r2;
                    let vel = qq[k] * r;
                    let va = aa[k] * r6 * r6;
                    let vb = bb[k] * r6;
                    let dv = r2 * (-vel - 12.0 * va + 6.0 * vb);
                    el2[k] += vel;
                    vdw2[k] += va - vb;
                    fx[k] = dv * dx[k];
                    fy[k] = dv * dy[k];
                    fz[k] = dv * dz[k];
                    dix2[k] -= fx[k];
                    diy2[k] -= fy[k];
                    diz2[k] -= fz[k];
                }
                d3[j0][0] += fx[0];
                d3[j0][1] += fy[0];
                d3[j0][2] += fz[0];
                d3[j1][0] += fx[1];
                d3[j1][1] += fy[1];
                d3[j1][2] += fz[1];
            }
            if let &[e0] = rem {
                let j = (e0 >> 2) as usize;
                let c = (e0 & 3) as usize;
                let xj = x3[j];
                let dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
                let r2 = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                let r = r2.sqrt();
                let r6 = r2 * r2 * r2;
                let pj = atoms[j];
                let mut vel = f64::from(ci * pj.crg) * r;
                if HAS_14 && c == 2 {
                    vel *= el14;
                }
                let [a, b] = mixed_i[(pj.typ as usize) * 3 + c];
                let va = a * r6 * r6;
                let vb = b * r6;
                let dv = r2 * (-vel - 12.0 * va + 6.0 * vb);
                el_rem += vel;
                vdw_rem += va - vb;
                let fx = dv * dx[0];
                let fy = dv * dx[1];
                let fz = dv * dx[2];
                dix2[0] -= fx;
                diy2[0] -= fy;
                diz2[0] -= fz;
                d3[j][0] += fx;
                d3[j][1] += fy;
                d3[j][2] += fz;
            }
            d3[i][0] += dix2[0] + dix2[1];
            d3[i][1] += diy2[0] + diy2[1];
            d3[i][2] += diz2[0] + diz2[1];
            start = end;
        }
        (el2[0] + el2[1] + el_rem, vdw2[0] + vdw2[1] + vdw_rem)
    }
}

/// Compact `i`-grouped pair list for one fast-mode block: 4 bytes per pair
/// (`(j << 2) | (ljcod - 1)`) instead of 16 bytes, sorted into contiguous
/// runs per atom `i` so `x[i]` and `d[i]` stay in registers.
#[derive(Debug, Default)]
pub(crate) struct FastPairs {
    pub(crate) rows: Vec<(u32, u32)>,
    pub(crate) entries: Vec<u32>,
}

impl FastPairs {
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn add_counts(&self, count: &mut [usize]) {
        let mut start = 0usize;
        for &(i_u32, end_u32) in &self.rows {
            let i = i_u32 as usize;
            let end = end_u32 as usize;
            count[i] += end - start;
            for &e in &self.entries[start..end] {
                count[(e >> 2) as usize] += 1;
            }
            start = end;
        }
    }

    pub(crate) fn from_slice(pairs: &[Pair]) -> Self {
        if pairs.is_empty() {
            return Self::default();
        }
        let (mut min_i, mut max_i) = (u32::MAX, 0u32);
        for p in pairs {
            let i = p.i() as u32;
            min_i = min_i.min(i);
            max_i = max_i.max(i);
        }
        let span = (max_i - min_i + 1) as usize;
        let mut counts = vec![0u32; span];
        for p in pairs {
            counts[(p.i() as u32 - min_i) as usize] += 1;
        }
        let mut rows = Vec::new();
        let mut offsets = vec![0u32; span];
        let mut total = 0u32;
        for (idx, &cnt) in counts.iter().enumerate() {
            if cnt > 0 {
                offsets[idx] = total;
                total += cnt;
                rows.push((min_i + idx as u32, total));
            }
        }
        let mut entries = vec![0u32; pairs.len()];
        for p in pairs {
            let slot = (p.i() as u32 - min_i) as usize;
            let pos = offsets[slot] as usize;
            offsets[slot] += 1;
            entries[pos] = ((p.j() as u32) << 2) | u32::from(p.ljcod - 1);
        }
        Self { rows, entries }
    }
}

/// Ordered solute–solute charge-group neighbours for a sphere rebuild.
/// Each outer group `ig` has one mask pair per 64 partner groups `jg` that
/// pass Q's parity rule (`owns(ig, jg)`). The force list and both LRF field
/// targets share the same cutoff decision, including Q's last-atom distance
/// without switching atoms.
pub(crate) struct PpShells {
    rows: Vec<Vec<PpMask>>,
}

#[derive(Clone, Copy, Default)]
struct PpMask {
    near: u64,
    field: u64,
}

impl PpShells {
    pub(crate) fn new(sp: &SolutePairs, x: &[f64], rcpp: f64, rclrf: f64) -> Self {
        use rayon::prelude::*;
        let ng = sp.ncgp_solute;
        let pp2 = rcpp * rcpp;
        let lrf2 = rclrf * rclrf;
        let bounds = (!sp.switch_atoms).then(|| sp.cgp_bounds(x));
        let boxes = bounds.as_ref().map(|_| sp.group_boxes(x));
        let d2 = |a: usize, b: usize| {
            let (dx, dy, dz) = (
                x[3 * a] - x[3 * b],
                x[3 * a + 1] - x[3 * b + 1],
                x[3 * a + 2] - x[3 * b + 2],
            );
            dx * dx + dy * dy + dz * dz
        };
        let rows = (0..ng)
            .into_par_iter()
            .map(|ig| {
                let mut row = vec![PpMask::default(); ng.div_ceil(64)];
                let (si, ref mi) = sp.groups[ig];
                if sp.excl[si] {
                    return row;
                }
                let g1 = ig + 1;
                for jg in 0..ng {
                    let g2 = jg + 1;
                    if (g1 > g2 && (g1 + g2) % 2 == 0) || (g1 < g2 && (g1 + g2) % 2 == 1) {
                        continue;
                    }
                    let (sj, ref mj) = sp.groups[jg];
                    if sp.excl[sj] {
                        continue;
                    }
                    let bit = 1u64 << (jg % 64);
                    if sp.switch_atoms {
                        let r2 = d2(si, sj);
                        if r2 <= pp2 || r2.is_nan() {
                            row[jg / 64].near |= bit;
                        } else if !(r2 > lrf2 || r2.is_nan()) {
                            row[jg / 64].field |= bit;
                        }
                    } else if let Some(b) = &bounds
                        && SolutePairs::cgp_far(b, ig, jg, rcpp)
                    {
                        let r2 = d2(*mi.last().unwrap(), *mj.last().unwrap());
                        if !(r2 <= pp2 || r2 > lrf2 || r2.is_nan()) {
                            row[jg / 64].field |= bit;
                        }
                    } else if SolutePairs::first_within(
                        mi,
                        mj,
                        x,
                        boxes.as_ref().map(|b| &b[jg]),
                        pp2,
                        d2,
                    )
                    .is_some()
                    {
                        row[jg / 64].near |= bit;
                    } else {
                        let r2 = mi
                            .last()
                            .zip(mj.last())
                            .map_or(f64::NAN, |(&a, &b)| d2(a, b));
                        if !(r2 <= pp2 || r2 > lrf2 || r2.is_nan()) {
                            row[jg / 64].field |= bit;
                        }
                    }
                }
                row
            })
            .collect();
        Self { rows }
    }

    fn partners(&self, ig: usize, field: bool) -> impl Iterator<Item = usize> + '_ {
        self.rows[ig]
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

    pub(crate) fn field_partners(&self, ig: usize) -> impl Iterator<Item = usize> + '_ {
        self.partners(ig, true)
    }

    pub(crate) fn has_field(&self, ig: usize, jg: usize) -> bool {
        self.rows[ig][jg / 64].field & (1u64 << (jg % 64)) != 0
    }

    pub(crate) fn pairs(&self, sp: &SolutePairs) -> Vec<Pair> {
        let range = |igs: std::ops::Range<usize>| {
            let mut pairs = Vec::new();
            let mut cgp = 0usize;
            for ig in igs {
                for jg in self.partners(ig, false) {
                    sp.push_group_pairs(ig, jg, cgp, &mut pairs);
                    cgp += 1;
                }
            }
            (pairs, cgp)
        };
        if crate::par::threads() > 1 && sp.ncgp_solute >= 256 {
            use rayon::prelude::*;
            const CHUNK: usize = 16;
            let parts: Vec<_> = (0..sp.ncgp_solute.div_ceil(CHUNK))
                .into_par_iter()
                .map(|c| range(c * CHUNK..((c + 1) * CHUNK).min(sp.ncgp_solute)))
                .collect();
            let mut pairs = Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum());
            let mut base = 0u32;
            for (ps, count) in parts {
                pairs.extend(ps.into_iter().map(|mut p| {
                    p.cgp += base;
                    p
                }));
                base += count as u32;
            }
            return pairs;
        }
        range(0..sp.ncgp_solute).0
    }

    /// Build `nb` balanced [`FastPairs`] blocks directly from the cached
    /// solute–solute shell masks without materialising an intermediate
    /// `Vec<Pair>` or counting-sorting. Deterministic and independent of
    /// thread count.
    pub(crate) fn fast_pairs_blocks(&self, sp: &SolutePairs, nb: usize) -> Vec<FastPairs> {
        let ng = sp.ncgp_solute;
        if ng == 0 || nb == 0 {
            return (0..nb).map(|_| FastPairs::default()).collect();
        }
        // Estimate work per outer group `ig` from its atom count × near partner count.
        let mut weights = Vec::with_capacity(ng);
        let mut total_w = 0usize;
        for ig in 0..ng {
            let n_near: usize = self.rows[ig]
                .iter()
                .map(|m| m.near.count_ones() as usize)
                .sum();
            let w = sp.groups[ig].1.len() * n_near;
            total_w += w;
            weights.push(w);
        }
        let mut ranges = Vec::with_capacity(nb);
        let mut cur = 0usize;
        let mut acc = 0usize;
        for k in 0..nb {
            let target = ((k + 1) * total_w) / nb;
            let start = cur;
            while cur < ng && (acc < target || k + 1 == nb) {
                acc += weights[cur];
                cur += 1;
            }
            ranges.push(start..cur);
        }
        let build_block = |r: std::ops::Range<usize>| -> FastPairs {
            let mut rows = Vec::new();
            let mut entries = Vec::new();
            let mut near_jgs = Vec::new();
            for ig in r {
                near_jgs.clear();
                near_jgs.extend(self.partners(ig, false));
                if near_jgs.is_empty() {
                    continue;
                }
                let mi = &sp.groups[ig].1;
                for &i in mi {
                    if sp.is_q[i] {
                        continue;
                    }
                    let start = entries.len();
                    let ti = sp.iac[i];
                    let ci = sp.crg[i];
                    for &jg in &near_jgs {
                        let same = ig == jg;
                        let mj = &sp.groups[jg].1;
                        for &j in mj {
                            if (same && i >= j) || sp.is_q[j] {
                                continue;
                            }
                            let code = sp.ljcod[ti][sp.iac[j]];
                            if sp.switch_atoms {
                                let c = (code - 1) as usize;
                                let tj = sp.iac[j];
                                if ci * sp.crg[j] == 0.0
                                    && sp.avdw[ti][c] * sp.avdw[tj][c] == 0.0
                                    && sp.bvdw[ti][c] * sp.bvdw[tj][c] == 0.0
                                {
                                    continue;
                                }
                            }
                            if sp.excluded(i, j) {
                                continue;
                            }
                            let ljcod = if sp.one_four(i, j) { 3 } else { code };
                            entries.push(((j as u32) << 2) | u32::from(ljcod - 1));
                        }
                    }
                    if entries.len() > start {
                        rows.push((i as u32, entries.len() as u32));
                    }
                }
            }
            FastPairs { rows, entries }
        };
        if crate::par::threads() > 1 {
            use rayon::prelude::*;
            ranges.into_par_iter().map(build_block).collect()
        } else {
            ranges.into_iter().map(build_block).collect()
        }
    }
}
