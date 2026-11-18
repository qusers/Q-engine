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

/// Reusable buffers of the threaded pair kernels: per pair the gradient
/// increment `dv·dx` and the energy terms `(Vel, V_a, V_b)`.
#[derive(Debug, Clone, Default)]
pub struct PairBuffers {
    pub dv: crate::par::Scalars,
    pub e: Vec<[f64; 3]>,
}

/// Flag in [`Entry::pair`]: the row's atom is the pair's `i` atom.
const I_SIDE: u32 = 1 << 31;

/// One gradient update of an atom's row: the partner atom and the pair
/// index (with [`I_SIDE`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct Entry {
    pub other: u32,
    pub pair: u32,
}

/// Accumulation order of a pair list: per-atom rows of [`Entry`] in Q's
/// order.
#[derive(Debug, Clone, Default)]
pub struct PairScatter {
    pub rows: crate::par::Scatter,
    pub entries: Vec<Entry>,
    /// Per pair, the row positions of its `i` and `j` updates.
    pub at: Vec<[u32; 2]>,
}

impl PairScatter {
    /// Adds to each atom's gradient, in row order, `−dv·dx` (its pair's `i`
    /// side; Q's `d = d − dv·dx`, the same IEEE operation) or `+dv·dx`,
    /// with `dx = x_j − x_i`. Rows run in parallel.
    pub fn apply(&self, dv: &crate::par::Scalars, x: &[f64], d: &mut [f64]) {
        use rayon::prelude::*;
        const BLOCK: usize = 64;
        let start = self.rows.start();
        let natom = start.len() - 1;
        d[..3 * natom]
            .par_chunks_mut(3 * BLOCK)
            .enumerate()
            .for_each(|(b, chunk)| {
                for (k, dout) in chunk.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let a = b * BLOCK + k;
                    let xa = [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
                    // The running sum stays in registers (one store per atom).
                    let mut da = [dout[0], dout[1], dout[2]];
                    // Q's `i` side is `d − v·(x_o − x_a)` and its `j` side
                    // `d + v·(x_a − x_o)`. Since `x_a − x_o` is exactly
                    // `−(x_o − x_a)` and `d − p` is by definition `d + (−p)`,
                    // both are `d + v·(x_a − x_o)` bit for bit (only a NaN's
                    // sign could differ), so the loop has no branch.
                    let rows = start[a] as usize..start[a + 1] as usize;
                    for (k, e) in rows.clone().zip(&self.entries[rows]) {
                        let v = dv.get(k);
                        let o = e.other as usize;
                        let xo: &[f64; 3] = x[3 * o..3 * o + 3].try_into().unwrap();
                        da[0] += v * (xa[0] - xo[0]);
                        da[1] += v * (xa[1] - xo[1]);
                        da[2] += v * (xa[2] - xo[2]);
                    }
                    dout.copy_from_slice(&da);
                }
            });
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
        SolutePairs {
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
        }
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
        let mut pairs = Vec::new();
        let mut cgps = Vec::new();
        for ig in 0..self.ncgp_solute {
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
                let reference = if self.switch_atoms {
                    let r2 = d2(si, sj);
                    (r2 <= rcut2 || r2.is_nan()).then_some((si, sj))
                } else {
                    mi.iter()
                        .find_map(|&a| mj.iter().find(|&&b| d2(a, b) <= rcut2).map(|&b| (a, b)))
                };
                let Some(reference) = reference else {
                    continue;
                };
                cgps.push(reference);
                let cgp = cgps.len() - 1;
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
        }
        (pairs, cgps)
    }

    /// One pair's terms: `(dx, Vel, V_a, V_b, dv)` in Q's arithmetic.
    #[inline]
    fn pair(
        &self,
        p: &Pair,
        x: &[f64],
        shifts: Option<&[[f64; 3]]>,
    ) -> ([f64; 3], f64, f64, f64, f64) {
        match (self.geometric, shifts) {
            (true, None) => self.pair_at::<true, false>(p, x, &[]),
            (true, Some(sh)) => self.pair_at::<true, true>(p, x, sh),
            (false, None) => self.pair_at::<false, false>(p, x, &[]),
            (false, Some(sh)) => self.pair_at::<false, true>(p, x, sh),
        }
    }

    /// [`Self::pair`] specialised on the combination rule and on the box
    /// shift (without a box no shift is subtracted; `v − 0.0 == v` exactly,
    /// so the result is the same).
    #[inline(always)]
    fn pair_at<const GEOMETRIC: bool, const SHIFT: bool>(
        &self,
        p: &Pair,
        x: &[f64],
        shifts: &[[f64; 3]],
    ) -> ([f64; 3], f64, f64, f64, f64) {
        let xi: &[f64; 3] = x[3 * p.i()..3 * p.i() + 3].try_into().unwrap();
        let xj: &[f64; 3] = x[3 * p.j()..3 * p.j() + 3].try_into().unwrap();
        let mut dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
        if SHIFT {
            let s = shifts[p.cgp()];
            dx = [dx[0] - s[0], dx[1] - s[1], dx[2] - s[2]];
        }
        let r2 = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
        let r = r2.sqrt();
        let r6 = r2 * r2 * r2;
        let mut vel = f64::from(self.crg[p.i()] * self.crg[p.j()]) * r;
        if p.ljcod == 3 {
            vel *= self.el14_scale;
        }
        let c = (p.ljcod - 1) as usize;
        let (ti, tj) = (self.iac[p.i()], self.iac[p.j()]);
        let (va, vb) = if GEOMETRIC {
            (
                r6 * r6 * self.avdw[ti][c] * self.avdw[tj][c],
                r6 * self.bvdw[ti][c] * self.bvdw[tj][c],
            )
        } else {
            let mut a = self.avdw[ti][c] + self.avdw[tj][c];
            let b = self.bvdw[ti][c] * self.bvdw[tj][c];
            a *= a;
            a = a * a * a;
            (b * a * a * r6 * r6, 2.0 * b * a * r6)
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
            let (dx, _, _, _, dv) = self.pair(p, x, None);
            for c in 0..3 {
                for a in [p.i(), p.j()] {
                    sum[3 * a + c] += (dv * dx[c]).abs();
                    count[3 * a + c] += 1;
                }
            }
        }
        (sum, count)
    }

    /// `nonbond_pp` / `nonbon2_pp`: returns `(el, vdw)` and adds the
    /// gradient to `d`.
    pub fn energy(&self, pairs: &[Pair], x: &[f64], d: &mut [f64]) -> (f64, f64) {
        self.energy_shifted(pairs, None, x, d)
    }

    /// `nonbond_pp`/`nonbon2_pp`, or with group shifts their `_box` forms.
    pub fn energy_shifted(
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

    /// Accumulation order of [`Self::energy_shifted`]: per block of two
    /// pairs, the two `i` atoms lose their increments, then the two `j`
    /// atoms gain them. Each row entry names the partner atom and the pair
    /// (its `i` side flagged).
    pub fn scatter(&self, pairs: &[Pair]) -> PairScatter {
        let mut atoms = Vec::with_capacity(2 * pairs.len());
        let mut entries = Vec::with_capacity(2 * pairs.len());
        let n2 = pairs.len() / 2 * 2;
        let mut push = |k: usize, i_side: bool| {
            let p = &pairs[k];
            if i_side {
                atoms.push(p.ai);
                entries.push(Entry {
                    other: p.aj,
                    pair: k as u32 | I_SIDE,
                });
            } else {
                atoms.push(p.aj);
                entries.push(Entry {
                    other: p.ai,
                    pair: k as u32,
                });
            }
        };
        for k in (0..n2).step_by(2) {
            push(k, true);
            push(k + 1, true);
            push(k, false);
            push(k + 1, false);
        }
        if n2 < pairs.len() {
            push(n2, true);
            push(n2, false);
        }
        let rows = crate::par::Scatter::new(self.iac.len(), &atoms);
        let mut ordered = vec![Entry::default(); entries.len()];
        let mut at = vec![[0u32; 2]; pairs.len()];
        for (k, e) in entries.into_iter().enumerate() {
            let pos = rows.pos[k];
            ordered[pos as usize] = e;
            let side = usize::from(e.pair & I_SIDE == 0);
            at[(e.pair & !I_SIDE) as usize][side] = pos;
        }
        PairScatter {
            rows,
            entries: ordered,
            at,
        }
    }

    /// [`Self::energy_shifted`] without a box shift on the thread pool,
    /// bit-identical to the serial loop: the pair terms in parallel, then
    /// every atom's gradient in Q's order (each increment `dv·dx` formed
    /// again from the stored `dv`, the same product) with atoms in
    /// parallel, while the energies are summed in Q's order.
    pub fn energy_par(
        &self,
        pairs: &[Pair],
        scatter: &PairScatter,
        buf: &mut PairBuffers,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        if self.geometric {
            self.par_at::<true>(pairs, scatter, buf, x, d)
        } else {
            self.par_at::<false>(pairs, scatter, buf, x, d)
        }
    }

    fn par_at<const GEOMETRIC: bool>(
        &self,
        pairs: &[Pair],
        scatter: &PairScatter,
        buf: &mut PairBuffers,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        use rayon::prelude::*;
        let n = pairs.len();
        buf.e.resize(n, [0.0; 3]);
        buf.dv.resize(2 * n);
        let dvs = &buf.dv;
        const CHUNK: usize = 2048;
        buf.e[..n]
            .par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(c, ec)| {
                for (k, slot) in ec.iter_mut().enumerate() {
                    let ip = c * CHUNK + k;
                    let (_, vel, va, vb, dv) = self.pair_at::<GEOMETRIC, false>(&pairs[ip], x, &[]);
                    *slot = [vel, va, vb];
                    let [pi, pj] = scatter.at[ip];
                    dvs.set(pi as usize, dv);
                    dvs.set(pj as usize, dv);
                }
            });
        let e = &buf.e[..n];
        let ((el, vdw), ()) = rayon::join(
            || {
                let (mut el, mut vdw) = (0.0, 0.0);
                let (twos, rest) = e.as_chunks::<2>();
                for [a, b] in twos {
                    el = el + a[0] + b[0];
                    vdw = if GEOMETRIC {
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
            },
            || scatter.apply(dvs, x, d),
        );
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
        for [pa, pb] in twos {
            let (dxa, vela, vaa, vba, dva) = self.pair_at::<GEOMETRIC, SHIFT>(pa, x, shifts);
            let (dxb, velb, vab, vbb, dvb) = self.pair_at::<GEOMETRIC, SHIFT>(pb, x, shifts);
            for c in 0..3 {
                d[3 * pa.i() + c] -= dva * dxa[c];
                d[3 * pb.i() + c] -= dvb * dxb[c];
            }
            for c in 0..3 {
                d[3 * pa.j() + c] += dva * dxa[c];
                d[3 * pb.j() + c] += dvb * dxb[c];
            }
            el = el + vela + velb;
            vdw = if GEOMETRIC {
                vdw + vaa + vab - vba - vbb
            } else {
                vdw + vaa - vba + vab - vbb
            };
        }
        if let [pa] = rest {
            let (dxa, vela, vaa, vba, dva) = self.pair_at::<GEOMETRIC, SHIFT>(pa, x, shifts);
            for c in 0..3 {
                d[3 * pa.i() + c] -= dva * dxa[c];
            }
            for c in 0..3 {
                d[3 * pa.j() + c] += dva * dxa[c];
            }
            el += vela;
            vdw = vdw + vaa - vba;
        }
        (el, vdw)
    }
}
