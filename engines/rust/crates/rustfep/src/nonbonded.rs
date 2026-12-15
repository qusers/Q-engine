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

/// Solute-atom exclusion and 1-4 lookup tables packed for GPU pair-list rebuilds.
#[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
pub(crate) struct GpuPairMasks {
    pub excl_near: Vec<[u32; 2]>,
    pub excl_long_offsets: Vec<u32>,
    pub excl_long_partners: Vec<u32>,
    pub p14_near: Vec<[u32; 2]>,
    pub p14_long_offsets: Vec<u32>,
    pub p14_long_partners: Vec<u32>,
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

/// A number no other set of derived tables carries
/// ([`SolutePairs::tables_id`]).
fn next_tables_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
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
            tables_id: next_tables_id(),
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
        if !fep.excluded_pairs.is_empty() {
            self.tables_id = next_tables_id();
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

    pub(crate) fn excluded(&self, i: usize, j: usize) -> bool {
        self.neighbour(&self.listex, &self.listexlong, i, j)
    }

    pub(crate) fn one_four(&self, i: usize, j: usize) -> bool {
        self.neighbour(&self.list14, &self.list14long, i, j)
    }

    /// Packs solute-atom exclusions and 1-4 partners into O(1) +/-32 bitmasks
    /// (`[lo_mask, hi_mask]`) plus sorted CSR arrays for `|j - i| > 32`, for
    /// GPU pair-list construction (`metal.rs`).
    #[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
    pub(crate) fn gpu_excl_and_14(&self) -> GpuPairMasks {
        let pack = |bits: &[[bool; MAX_NBR_RANGE]],
                    long: &LongPairs|
         -> (Vec<[u32; 2]>, Vec<u32>, Vec<u32>) {
            let ns = self.nat_solute;
            let mut near = vec![[0u32; 2]; ns];
            let mut long_adj: Vec<Vec<u32>> = vec![Vec::new(); ns];
            let mut add = |a: usize, b: usize| {
                if a >= ns || b >= ns || a == b {
                    return;
                }
                if b > a {
                    let d = b - a;
                    if d <= 32 {
                        near[a][1] |= 1u32 << (d - 1);
                    } else {
                        long_adj[a].push(b as u32);
                    }
                } else {
                    let d = a - b;
                    if d <= 32 {
                        near[a][0] |= 1u32 << (d - 1);
                    } else {
                        long_adj[a].push(b as u32);
                    }
                }
            };
            for (lo, row) in bits.iter().enumerate().take(ns) {
                for (off, &flag) in row.iter().enumerate() {
                    if flag {
                        let hi = lo + off + 1;
                        if hi < ns {
                            add(lo, hi);
                            add(hi, lo);
                        }
                    }
                }
            }
            for &(lo, hi) in &long.pairs {
                if lo < ns && hi < ns && lo != hi {
                    add(lo, hi);
                    add(hi, lo);
                }
            }
            let mut offsets = Vec::with_capacity(ns + 1);
            let mut partners = Vec::new();
            offsets.push(0u32);
            for adj in &mut long_adj {
                adj.sort_unstable();
                adj.dedup();
                partners.extend_from_slice(adj);
                offsets.push(partners.len() as u32);
            }
            (near, offsets, partners)
        };
        let (excl_near, excl_long_offsets, excl_long_partners) =
            pack(&self.listex, &self.listexlong);
        let (p14_near, p14_long_offsets, p14_long_partners) = pack(&self.list14, &self.list14long);
        GpuPairMasks {
            excl_near,
            excl_long_offsets,
            excl_long_partners,
            p14_near,
            p14_long_offsets,
            p14_long_partners,
        }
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

    /// Largest ordinary solute LJ repulsive term (kcal/mol) on a fresh
    /// list. Use the same exclusions, special pairs and group images as
    /// the force kernel, without touching the dynamics lists or forces.
    pub(crate) fn peak_repulsion(&self, x: &[f64], rcpp: f64, pbc: Option<&PbcBox>) -> f64 {
        let (pairs, refs) = self.list_pbc(x, rcpp, pbc);
        let shifts = pbc.map(|b| b.group_shifts(x, &refs));
        let mut peak = 0.0_f64;
        for p in &pairs {
            let va = match (self.geometric, &shifts) {
                (false, None) => self.pair_at::<false, false>(p, x, &[]).2,
                (true, None) => self.pair_at::<true, false>(p, x, &[]).2,
                (false, Some(s)) => self.pair_at::<false, true>(p, x, s).2,
                (true, Some(s)) => self.pair_at::<true, true>(p, x, s).2,
            };
            // A coincident pair (including 0 * infinity) is not a safe start.
            if !va.is_finite() {
                return f64::INFINITY;
            }
            peak = peak.max(va);
        }
        peak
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
        self.forces_par_with::<true>(pairs, rows, buf, x, d);
    }

    pub(crate) fn forces_par_with<const RECORD: bool>(
        &self,
        pairs: &[Pair],
        rows: &Rows,
        buf: &mut Buffers<[f64; 3]>,
        x: &[f64],
        d: &mut [f64],
    ) {
        if self.geometric {
            self.forces_par_at::<true, RECORD>(pairs, rows, buf, x, d)
        } else {
            self.forces_par_at::<false, RECORD>(pairs, rows, buf, x, d)
        }
    }

    fn forces_par_at<const GEOMETRIC: bool, const RECORD: bool>(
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
        if RECORD {
            rows.compute2(&mut buf.terms, &mut buf.dv, one, two);
        } else {
            rows.compute2_dv(&mut buf.dv, one, two);
        }
        rows.apply(&buf.dv, x, d);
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
        #[cfg(target_arch = "x86_64")]
        if pairs.len() >= 4 && std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: the CPU and OS support AVX at this call site.
            #[allow(unsafe_code)]
            return unsafe { self.energy_exact_avx4::<GEOMETRIC, SHIFT>(pairs, shifts, x, d) };
        }
        self.energy_scalar_at::<GEOMETRIC, SHIFT>(pairs, shifts, x, d, (0.0, 0.0))
    }

    fn energy_scalar_at<const GEOMETRIC: bool, const SHIFT: bool>(
        &self,
        pairs: &[Pair],
        shifts: &[[f64; 3]],
        x: &[f64],
        d: &mut [f64],
        (mut el, mut vdw): (f64, f64),
    ) -> (f64, f64) {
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

    /// Four independent evaluations of `pair_at`, followed by two ordinary Q
    /// doublets. In particular neither the energy sums nor conflicting gradient
    /// writes are lane reductions.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    fn energy_exact_avx4<const GEOMETRIC: bool, const SHIFT: bool>(
        &self,
        pairs: &[Pair],
        shifts: &[[f64; 3]],
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        use std::arch::x86_64::*;

        let pack = |[a, b, c, d]: [f64; 4]| _mm256_setr_pd(a, b, c, d);
        let unpack = |v: __m256d| {
            let mut out = [0.0; 4];
            // SAFETY: the unaligned store writes exactly these four f64s.
            #[allow(unsafe_code)]
            unsafe {
                _mm256_storeu_pd(out.as_mut_ptr(), v);
            }
            out
        };
        let x3 = x.as_chunks::<3>().0;
        let d3 = d.as_chunks_mut::<3>().0;
        let (tiles, tail) = pairs.as_chunks::<4>();
        let (mut el, mut vdw) = (0.0, 0.0);
        for tile in tiles {
            let xi = tile.map(|p| x3[p.i()]);
            let xj = tile.map(|p| x3[p.j()]);
            let pi = tile.map(|p| self.atoms[p.i()]);
            let pj = tile.map(|p| self.atoms[p.j()]);
            let delta: [_; 3] = std::array::from_fn(|c| {
                let dx = _mm256_sub_pd(pack(xj.map(|v| v[c])), pack(xi.map(|v| v[c])));
                if SHIFT {
                    _mm256_sub_pd(dx, pack(tile.map(|p| shifts[p.cgp()][c])))
                } else {
                    dx
                }
            });
            let [xx, yy, zz] = delta.map(|v| _mm256_mul_pd(v, v));
            let rr = _mm256_add_pd(_mm256_add_pd(xx, yy), zz);
            let r2 = _mm256_div_pd(_mm256_set1_pd(1.0), rr);
            let r6 = _mm256_mul_pd(_mm256_mul_pd(r2, r2), r2);
            let qq = pack(std::array::from_fn(|k| f64::from(pi[k].crg * pj[k].crg)));
            let mut vel = _mm256_mul_pd(qq, _mm256_sqrt_pd(r2));
            if tile.iter().any(|p| p.ljcod == 3) {
                let mask = pack(tile.map(|p| if p.ljcod == 3 { -0.0 } else { 0.0 }));
                let scaled = _mm256_mul_pd(vel, _mm256_set1_pd(self.el14_scale));
                vel = _mm256_blendv_pd(vel, scaled, mask);
            }
            let (va, vb) = if GEOMETRIC {
                let lj: [_; 4] =
                    std::array::from_fn(|k| self.factors(pi[k].typ, pj[k].typ, tile[k].ljcod));
                let prod = _mm256_mul_pd(_mm256_mul_pd(r6, r6), pack(lj.map(|v| v[0])));
                let attr = _mm256_mul_pd(r6, pack(lj.map(|v| v[2])));
                (
                    _mm256_mul_pd(prod, pack(lj.map(|v| v[1]))),
                    _mm256_mul_pd(attr, pack(lj.map(|v| v[3]))),
                )
            } else {
                let lj: [_; 4] =
                    std::array::from_fn(|k| self.mixed(pi[k].typ, pj[k].typ, tile[k].ljcod));
                (
                    _mm256_mul_pd(_mm256_mul_pd(pack(lj.map(|v| v[0])), r6), r6),
                    _mm256_mul_pd(pack(lj.map(|v| v[1])), r6),
                )
            };
            let neg_vel = _mm256_xor_pd(vel, _mm256_set1_pd(-0.0));
            let rep = _mm256_sub_pd(neg_vel, _mm256_mul_pd(_mm256_set1_pd(12.0), va));
            let attr = _mm256_mul_pd(_mm256_set1_pd(6.0), vb);
            let dv = _mm256_mul_pd(r2, _mm256_add_pd(rep, attr));
            let force = delta.map(|dx| unpack(_mm256_mul_pd(dv, dx)));
            let (vel, va, vb) = (unpack(vel), unpack(va), unpack(vb));
            for a in [0, 2] {
                let b = a + 1;
                for k in [a, b] {
                    for (dst, f) in d3[tile[k].i()].iter_mut().zip(&force) {
                        *dst -= f[k];
                    }
                }
                for k in [a, b] {
                    for (dst, f) in d3[tile[k].j()].iter_mut().zip(&force) {
                        *dst += f[k];
                    }
                }
                el = el + vel[a] + vel[b];
                vdw = if GEOMETRIC {
                    vdw + va[a] + va[b] - vb[a] - vb[b]
                } else {
                    vdw + va[a] - vb[a] + va[b] - vb[b]
                };
            }
        }
        self.energy_scalar_at::<GEOMETRIC, SHIFT>(tail, shifts, x, d, (el, vdw))
    }

    /// Fast sphere pp (`HAS_14`) or general pw over compact `i`-runs.
    /// Only CPU pp uses the four-lane AVX reduction. Elsewhere keep the
    /// original two-partner kernel (including the packed f64 NEON path).
    pub(crate) fn energy_fast<const HAS_14: bool>(
        &self,
        fp: &FastPairs,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        #[cfg(target_arch = "x86_64")]
        if HAS_14 && std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: the CPU and OS support AVX at this call site.
            #[allow(unsafe_code)]
            return unsafe { self.energy_fast_pp_avx4(fp, x, d) };
        }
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

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx")]
    #[inline(never)] // Keep the candidate identifiable in the release disassembly.
    fn energy_fast_pp_avx4(&self, fp: &FastPairs, x: &[f64], d: &mut [f64]) -> (f64, f64) {
        use std::arch::x86_64::*;

        let pack = |v: [f64; 4]| _mm256_setr_pd(v[0], v[1], v[2], v[3]);
        let unpack = |v: __m256d| {
            let mut out = [0.0; 4];
            // SAFETY: exactly four initialized, writable f64 slots. The
            // unaligned store has no alignment requirement beyond f64's.
            #[allow(unsafe_code)]
            unsafe {
                _mm256_storeu_pd(out.as_mut_ptr(), v);
            }
            out
        };
        let reduce = |[a, b, c, d]: [f64; 4]| (a + b) + (c + d);
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        let stride = self.avdw.len() * 3;
        let zero = _mm256_setzero_pd();
        let mut el = zero;
        let mut vdw = zero;
        let mut start = 0;
        for &(i, end) in &fp.rows {
            let (i, end) = (i as usize, end as usize);
            let xi = x[i];
            let pi = self.atoms[i];
            let base = pi.typ as usize * stride;
            let mixed = &self.mixed[base..base + stride];
            let mut di = [zero; 3];
            let (tiles, tail) = fp.entries[start..end].as_chunks::<4>();
            for tile in tiles {
                let js = tile.map(|e| (e >> 2) as usize);
                let xj = js.map(|j| x[j]);
                let pj = js.map(|j| self.atoms[j]);
                let code = tile.map(|e| (e & 3) as usize);
                let lj: [_; 4] = std::array::from_fn(|k| mixed[pj[k].typ as usize * 3 + code[k]]);
                let qq = pack(std::array::from_fn(|k| {
                    let q = f64::from(pi.crg * pj[k].crg);
                    if code[k] == 2 { q * self.el14_scale } else { q }
                }));
                let delta: [_; 3] = std::array::from_fn(|c| {
                    _mm256_sub_pd(pack(xj.map(|v| v[c])), _mm256_set1_pd(xi[c]))
                });
                let [xx, yy, zz] = delta.map(|v| _mm256_mul_pd(v, v));
                let rr = _mm256_add_pd(_mm256_add_pd(xx, yy), zz);
                let r2 = _mm256_div_pd(_mm256_set1_pd(1.0), rr);
                let r6 = _mm256_mul_pd(_mm256_mul_pd(r2, r2), r2);
                let vel = _mm256_mul_pd(qq, _mm256_sqrt_pd(r2));
                let va = _mm256_mul_pd(_mm256_mul_pd(pack(lj.map(|v| v[0])), r6), r6);
                let vb = _mm256_mul_pd(pack(lj.map(|v| v[1])), r6);
                // Unary minus, including the sign bit of zero; no contraction.
                let neg_vel = _mm256_xor_pd(vel, _mm256_set1_pd(-0.0));
                let rep = _mm256_sub_pd(neg_vel, _mm256_mul_pd(_mm256_set1_pd(12.0), va));
                let attr = _mm256_mul_pd(_mm256_set1_pd(6.0), vb);
                let dv = _mm256_mul_pd(r2, _mm256_add_pd(rep, attr));
                el = _mm256_add_pd(el, vel);
                vdw = _mm256_add_pd(vdw, _mm256_sub_pd(va, vb));
                // Each atom/component still sees every addition in list
                // order, including multiple occurrences in the same tile.
                for c in 0..3 {
                    let f = _mm256_mul_pd(dv, delta[c]);
                    di[c] = _mm256_sub_pd(di[c], f);
                    let f = unpack(f);
                    for k in 0..4 {
                        d[js[k]][c] += f[k];
                    }
                }
            }
            let mut centre = di.map(unpack);
            if !tail.is_empty() {
                let (mut e, mut v) = (unpack(el), unpack(vdw));
                for (k, &entry) in tail.iter().enumerate() {
                    let j = (entry >> 2) as usize;
                    let code = (entry & 3) as usize;
                    let pj = self.atoms[j];
                    let [a, b] = mixed[pj.typ as usize * 3 + code];
                    let dx = [x[j][0] - xi[0], x[j][1] - xi[1], x[j][2] - xi[2]];
                    let r2 = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                    let r6 = r2 * r2 * r2;
                    let q = f64::from(pi.crg * pj.crg);
                    let r = r2.sqrt();
                    // The old kernel scales q before multiplying by r in
                    // pairs, but scales vel afterwards for its lone partner.
                    let vel = if code != 2 {
                        q * r
                    } else if tail.len() % 2 == 1 && k + 1 == tail.len() {
                        (q * r) * self.el14_scale
                    } else {
                        (q * self.el14_scale) * r
                    };
                    let va = a * r6 * r6;
                    let vb = b * r6;
                    let dv = r2 * (-vel - 12.0 * va + 6.0 * vb);
                    e[k] += vel;
                    v[k] += va - vb;
                    for c in 0..3 {
                        let f = dv * dx[c];
                        centre[c][k] -= f;
                        d[j][c] += f;
                    }
                }
                el = pack(e);
                vdw = pack(v);
            }
            for (dc, lanes) in d[i].iter_mut().zip(centre) {
                *dc += reduce(lanes);
            }
            start = end;
        }
        (reduce(unpack(el)), reduce(unpack(vdw)))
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

#[cfg(test)]
pub(crate) mod fast_pp_lanes {
    use super::*;

    // Small, non-collinear sphere rows; no external Q fixtures needed.
    const X: [[f64; 3]; 7] = [
        [0.31, -0.12, 0.47],
        [1.74, 1.28, -0.36],
        [-1.70, 0.41, 1.83],
        [1.03, -2.12, 0.13],
        [0.23, 1.64, -2.08],
        [-2.31, -1.11, -0.63],
        [2.15, -1.62, 1.70],
    ];

    pub(crate) fn model(geometric: bool) -> SolutePairs {
        let avdw = vec![[0.81, 0.64, 0.59], [0.72, 0.89, 0.54]];
        let bvdw = vec![[0.41, 0.53, 0.39], [0.31, 0.62, 0.47]];
        let crg = vec![1.234567, -2.345678, -0.654321, 0.479, -0.231, 1.21, 0.67];
        let iac = vec![0, 1, 1, 0, 1, 0, 0];
        let atoms = crg
            .iter()
            .zip(&iac)
            .map(|(&crg, &t)| AtomParams { crg, typ: t as u32 })
            .collect();
        let mut mixed = Vec::new();
        let mut factors = Vec::new();
        for ti in 0..avdw.len() {
            for tj in 0..avdw.len() {
                for code in 0..3 {
                    let (ai, aj) = (avdw[ti][code], avdw[tj][code]);
                    let (bi, bj) = (bvdw[ti][code], bvdw[tj][code]);
                    mixed.push(mixed_lj(geometric, ai, aj, bi, bj));
                    factors.push([ai, aj, bi, bj]);
                }
            }
        }
        SolutePairs {
            crg,
            iac,
            avdw,
            bvdw,
            ljcod: vec![vec![1, 2], vec![2, 1]],
            el14_scale: 0.713,
            geometric,
            switch_atoms: true,
            nat_solute: X.len(),
            groups: vec![],
            ncgp_solute: 0,
            excl: vec![false; X.len()],
            is_q: vec![false; X.len()],
            atoms,
            mixed,
            tables_id: next_tables_id(),
            factors,
            list14: vec![],
            listex: vec![],
            list14long: LongPairs::default(),
            listexlong: LongPairs::default(),
        }
    }

    // Repeats within/across tiles and between rows. The other row's centre
    // also occurs as a partner. Changing the length rotates all tail cases.
    const PARTNERS: [usize; 11] = [2, 3, 2, 2, 5, 4, 0, 5, 2, 4, 3];

    fn ordered_pairs(n0: usize, n1: usize) -> Vec<Pair> {
        let mut pairs = Vec::new();
        for (i, n) in [n0, n1].into_iter().enumerate() {
            for (k, &j) in PARTNERS[..n].iter().enumerate() {
                let j = if j == 0 { 1 - i } else { j };
                let code = 1 + ((k + i + 2) % 3) as u8;
                pairs.push(Pair::new(i, j, code, 0));
            }
        }
        pairs
    }

    #[test]
    fn exact_pp_doublets_match_scalar_bits() {
        fn check<const GEOMETRIC: bool, const SHIFT: bool>() {
            let sp = model(GEOMETRIC);
            let mut coords = X;
            coords[0][0] = 0.0;
            coords[1][0] = -0.0;
            let x = coords.as_flattened();
            let shifts = [[0.0, -0.0, 0.0], [1.73, -2.49, 0.81]];
            // Atom 1 is j then i in a doublet: a pair-by-pair scatter
            // instead of Q's i,i,j,j would change its rounding history.
            let pattern = [(0, 1), (1, 3), (0, 2), (0, 2), (4, 1), (2, 1), (3, 5)];
            let pairs: Vec<_> = (0..33)
                .map(|k| {
                    let (i, j) = pattern[k % pattern.len()];
                    Pair::new(i, j, 1 + (k % 3) as u8, k % 2)
                })
                .collect();
            let incoming: Vec<_> = (0..x.len())
                .map(|c| if c % 3 == 0 { -0.0 } else { c as f64 * -0.17 })
                .collect();
            for n in (0..=9).chain(31..=33) {
                let mut want = incoming.clone();
                let mut got = incoming.clone();
                let (ee, ve) = sp.energy_scalar_at::<GEOMETRIC, SHIFT>(
                    &pairs[..n],
                    &shifts,
                    x,
                    &mut want,
                    (0.0, 0.0),
                );
                let (el, vdw) = sp.energy(&pairs[..n], SHIFT.then_some(&shifts[..]), x, &mut got);
                let case = format!("geometric={GEOMETRIC} shift={SHIFT} pairs={n}");
                assert_eq!(el.to_bits(), ee.to_bits(), "{case} el");
                assert_eq!(vdw.to_bits(), ve.to_bits(), "{case} vdw");
                for (c, (a, b)) in got.iter().zip(want).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "{case} gradient[{c}]");
                }
            }
        }
        check::<false, false>();
        check::<false, true>();
        check::<true, false>();
        check::<true, true>();
    }

    fn policy_a(actual: f64, exact: f64, n: usize, abs_sum: f64, label: std::fmt::Arguments<'_>) {
        let bound = (2 * n + 16) as f64 * f64::EPSILON * abs_sum;
        assert!(
            actual.is_finite()
                && exact.is_finite()
                && bound.is_finite()
                && (actual - exact).abs() <= bound,
            "{label}: {actual:e} vs scalar {exact:e}, bound {bound:e}"
        );
    }

    #[test]
    fn mixed_rows_match_scalar_policy_a() {
        let x = X.as_flattened();
        let incoming: Vec<_> = (0..x.len())
            .map(|c| (1 + c) as f64 * if c % 2 == 0 { -0.13 } else { 0.21 })
            .collect();
        for geometric in [false, true] {
            let sp = model(geometric);
            for n0 in 0..=PARTNERS.len() {
                for n1 in 0..=PARTNERS.len() {
                    let pairs = ordered_pairs(n0, n1);
                    let mut fp = FastPairs::from_slice(&pairs);
                    if !pairs.is_empty() {
                        fp.rows.insert(0, (6, 0)); // explicit empty row, too
                    }
                    let mut exact = incoming.clone();
                    let mut actual = incoming.clone();
                    let (ee, ve) = sp.energy(&pairs, None, x, &mut exact);
                    let (ea, va) = sp.energy_fast::<true>(&fp, x, &mut actual);
                    let (mut abs_el, mut abs_vdw) = (0.0, 0.0);
                    for p in &pairs {
                        let (_, el, rep, att, _) = if geometric {
                            sp.pair_at::<true, false>(p, x, &[])
                        } else {
                            sp.pair_at::<false, false>(p, x, &[])
                        };
                        abs_el += el.abs();
                        abs_vdw += rep.abs() + att.abs();
                    }
                    let case = format!("geometric={geometric}, row lengths {n0}/{n1}");
                    policy_a(ea, ee, pairs.len(), abs_el, format_args!("{case} pp_el"));
                    policy_a(
                        va,
                        ve,
                        2 * pairs.len(),
                        abs_vdw,
                        format_args!("{case} pp_vdw"),
                    );
                    let (abs, count) = sp.gradient_magnitudes(&pairs, x);
                    for c in 0..x.len() {
                        policy_a(
                            actual[c],
                            exact[c],
                            count[c] + 1,
                            abs[c] + incoming[c].abs(),
                            format_args!("{case} gradient[{c}]"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn mixed_rows_pass_five_point_fd() {
        const H: f64 = 1e-4;
        let x = X.as_flattened();
        let fp = FastPairs::from_slice(&ordered_pairs(11, 6));
        for geometric in [false, true] {
            let sp = model(geometric);
            let mut g = vec![0.0; x.len()];
            sp.energy_fast::<true>(&fp, x, &mut g);
            for (c, &g) in g.iter().enumerate() {
                let energy = |shift: f64| {
                    let mut y = x.to_vec();
                    y[c] += shift * H;
                    let (el, vdw) = sp.energy_fast::<true>(&fp, &y, &mut vec![0.0; y.len()]);
                    el + vdw
                };
                let fd = (energy(-2.0) - 8.0 * energy(-1.0) + 8.0 * energy(1.0) - energy(2.0))
                    / (12.0 * H);
                assert!(
                    fd.is_finite() && g.is_finite() && (fd - g).abs() <= 1e-6 + 1e-6 * g.abs(),
                    "geometric={geometric} gradient[{c}]: FD {fd:e} vs analytic {g:e}"
                );
            }
        }
    }

    #[test]
    fn one_four_tail_scaling_order() {
        let mut sp = model(false);
        sp.atoms[0].crg = 1.0;
        sp.atoms[1].crg = 3.0;
        sp.atoms[2].crg = 0.0;
        sp.el14_scale = 1.0 + f64::EPSILON;
        let x = [0.0, 0.0, 0.0, 1.0 / 3.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let paired = (3.0 * sp.el14_scale) * 3.0;
        let lone = 9.0 * sp.el14_scale;
        assert_ne!(paired, lone);
        for n in 1..=11 {
            for active in 0..n {
                let mut pairs = vec![Pair::new(0, 2, 1, 0); n];
                pairs[active] = Pair::new(0, 1, 3, 0);
                let fp = FastPairs::from_slice(&pairs);
                let (el, _) = sp.energy_fast::<true>(&fp, &x, &mut [0.0; 9]);
                let is_lone = n % 2 == 1 && active + 1 == n;
                let expected = if is_lone { lone } else { paired };
                assert_eq!(el, expected, "row length {n}, 1-4 at {active}");
            }
        }
    }

    #[test]
    fn runtime_dispatch_uses_four_independent_lanes() {
        #[cfg(target_arch = "x86_64")]
        let avx = std::arch::is_x86_feature_detected!("avx");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        assert!(
            avx || std::env::var_os("RUSTFEP_REQUIRE_AVX_TEST").is_none(),
            "the Slurm candidate gate requires runtime AVX on x86-64"
        );

        // Contributions A,0,1,0,-A,0,1,0 at unit distance: two chains
        // lose the first 1; four chains cancel A before reducing 1 + 1.
        let expected = if avx { 2.0 } else { 1.0 };
        let a = (1_u64 << 60) as f64;
        let mut sp = model(false);
        sp.el14_scale = 1.0;
        sp.mixed.fill([0.0; 2]);
        for (p, q) in sp.atoms.iter_mut().zip([1.0, a, 0.0, 1.0, -a]) {
            *p = AtomParams {
                crg: q as f32,
                typ: u32::from(q == 0.0),
            };
        }
        let entries = [
            (1, 1),
            (2, 1),
            (3, 2),
            (2, 1),
            (4, 3),
            (2, 1),
            (3, 2),
            (2, 1),
        ];
        let pairs = entries.map(|(j, code)| Pair::new(0, j, code, 0));
        let fp = FastPairs::from_slice(&pairs);
        for axis in 0..3 {
            let mut x = [[0.0; 3]; 5];
            for partner in &mut x[1..] {
                partner[axis] = 1.0;
            }
            let mut d = [0.0; 15];
            let (el, _) = sp.energy_fast::<true>(&fp, x.as_flattened(), &mut d);
            assert_eq!(el, expected);
            assert_eq!(d[axis], expected);
            // The same list in the general pw specialization stays two-lane.
            let (el, _) = sp.energy_fast::<false>(&fp, x.as_flattened(), &mut [0.0; 15]);
            assert_eq!(el, 1.0);
        }
        // Give the LJ codes the same cancellation pattern independently.
        sp.mixed[..3].copy_from_slice(&[[a, 0.0], [1.0, 0.0], [0.0, a]]);
        let mut x = [[1.0, 0.0, 0.0]; 5];
        x[0] = [0.0; 3];
        let (_, vdw) = sp.energy_fast::<true>(&fp, x.as_flattened(), &mut [0.0; 15]);
        assert_eq!(vdw, expected);
    }
}
