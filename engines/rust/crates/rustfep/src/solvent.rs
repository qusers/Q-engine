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

#[cfg(target_arch = "x86_64")]
mod pw_avx;
#[cfg(target_arch = "x86_64")]
mod ww_avx;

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
    /// Topology `solvent_type 1`: three-atom solvent (geometric rule:
    /// `nonbond_3atomsolvent`, `nonbond_qw_3atom`); otherwise SPC-type.
    pub three_atom: bool,
    /// Every water has the first water's atom types and charges, with both
    /// hydrogens at minus half the oxygen charge. The SPC fast kernels take
    /// the first water's parameters for all waters, so they run only then
    /// (the exact arithmetic kernels use every atom's own).
    pub uniform: bool,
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

    /// Build `nb` balanced [`FastPw`] blocks directly from the cached
    /// solute–water shell masks without materialising an intermediate
    /// `Vec<Pair>`, when every active non-Q solute atom emits all 3 water
    /// sites (SPC/TIP3P zero-H-LJ and no charge-zero-but-O-LJ atoms under
    /// `switch_atoms`). Returns `None` if the general path is needed.
    pub(crate) fn fast_pw_blocks(
        &self,
        sp: &SolutePairs,
        sv: &Solvent,
        nb: usize,
    ) -> Option<Vec<FastPw>> {
        if !sv.pw_spc_zero_h_lj(sp) || sv.nwat == 0 || nb == 0 {
            return None;
        }
        let o0 = sv.nat_solute;
        let to = sp.iac[o0];
        let th = sp.iac[o0 + 1];
        let (q_o, q_h) = (sp.crg[o0], sp.crg[o0 + 1]);
        // Verify that under `switch_atoms`, every non-Q solute atom either
        // emits all 3 water sites or emits 0 (skipped completely).
        let mut atom_emits = vec![false; sv.nat_solute];
        for (_, atoms) in &sp.groups[..sp.ncgp_solute] {
            for &i in atoms {
                if sp.is_q[i] {
                    continue;
                }
                if !sp.switch_atoms {
                    atom_emits[i] = true;
                    continue;
                }
                let ti = sp.iac[i];
                let ci = sp.crg[i];
                let co = (sp.ljcod[ti][to] - 1) as usize;
                let ch = (sp.ljcod[ti][th] - 1) as usize;
                let skip_o = ci * q_o == 0.0
                    && sp.avdw[ti][co] * sp.avdw[to][co] == 0.0
                    && sp.bvdw[ti][co] * sp.bvdw[to][co] == 0.0;
                let skip_h = ci * q_h == 0.0
                    && sp.avdw[ti][ch] * sp.avdw[th][ch] == 0.0
                    && sp.bvdw[ti][ch] * sp.bvdw[th][ch] == 0.0;
                if skip_o != skip_h {
                    return None;
                }
                atom_emits[i] = !skip_o;
            }
        }
        let ng = sp.ncgp_solute;
        let mut weights = Vec::with_capacity(ng);
        let mut total_w = 0usize;
        for g in 0..ng {
            let n_atoms = sp.groups[g].1.iter().filter(|&&i| atom_emits[i]).count();
            let n_near: usize = self.rows[g]
                .iter()
                .map(|m| m.near.count_ones() as usize)
                .sum();
            let w = n_atoms * n_near;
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
        let build_block = |r: std::ops::Range<usize>| -> FastPw {
            let mut rows = Vec::new();
            let mut waters = Vec::new();
            let mut near_os = Vec::new();
            for g in r {
                near_os.clear();
                near_os.extend(self.waters(g, false).map(|w| (o0 + 3 * w) as u32));
                if near_os.is_empty() {
                    continue;
                }
                for &i in &sp.groups[g].1 {
                    if !atom_emits[i] {
                        continue;
                    }
                    waters.extend_from_slice(&near_os);
                    rows.push((i as u32, waters.len() as u32));
                }
            }
            FastPw { rows, waters }
        };
        let blocks = if crate::par::threads() > 1 {
            use rayon::prelude::*;
            ranges.into_par_iter().map(build_block).collect()
        } else {
            ranges.into_iter().map(build_block).collect()
        };
        Some(blocks)
    }
}

/// Water–water cut-off and LRF-shell classification computed once per rebuild
/// and shared between [`Solvent::ww_list`] and [`crate::lrf::Lrf`].
pub(crate) struct WwShells {
    nwat: usize,
    words: usize,
    /// Per water `w`: active partners `jw > w` with `r2 <= rcww^2` (sorted).
    near_upper: Vec<Vec<u32>>,
    /// Symmetric `nwat × words` bitmask: bit `jw` of row `w` is set iff
    /// `w != jw`, neither is excluded, and `rcww^2 < r2 <= rclrf^2`.
    field: Vec<u64>,
}

impl WwShells {
    pub(crate) fn new(sp: &SolutePairs, sv: &Solvent, x: &[f64], rc: f64, lrf: f64) -> Self {
        use rayon::prelude::*;
        let nwat = sv.nwat;
        let words = nwat.div_ceil(64);
        if nwat == 0 {
            return Self {
                nwat,
                words,
                near_upper: Vec::new(),
                field: Vec::new(),
            };
        }
        let rc2 = rc * rc;
        let lrf2 = lrf * lrf;
        let coords = x.as_chunks::<3>().0;
        let mut act_w = Vec::with_capacity(nwat);
        let mut ax = Vec::with_capacity(nwat);
        let mut ay = Vec::with_capacity(nwat);
        let mut az = Vec::with_capacity(nwat);
        for w in 0..nwat {
            let o = sv.nat_solute + 3 * w;
            if !sp.excl[o] {
                let c = coords[o];
                act_w.push(w);
                ax.push(c[0]);
                ay.push(c[1]);
                az.push(c[2]);
            }
        }
        let mut active_pos = vec![usize::MAX; nwat];
        for (pos, &w) in act_w.iter().enumerate() {
            active_pos[w] = pos;
        }

        // Upper triangle in parallel: each water `w` scans active `jw > w`.
        let mut field_upper = vec![0u64; nwat * words];
        let mut near_upper = vec![Vec::new(); nwat];
        let par = crate::par::threads() > 1 && nwat >= 64;
        let fill_row = |(w, (row, near)): (usize, (&mut [u64], &mut Vec<u32>))| {
            let pos = active_pos[w];
            if pos == usize::MAX {
                return;
            }
            let (xi, yi, zi) = (ax[pos], ay[pos], az[pos]);
            let rest_w = &act_w[pos + 1..];
            let rest_x = &ax[pos + 1..];
            let rest_y = &ay[pos + 1..];
            let rest_z = &az[pos + 1..];
            for k in 0..rest_w.len() {
                let dx = rest_x[k] - xi;
                let dy = rest_y[k] - yi;
                let dz = rest_z[k] - zi;
                let r2 = dx * dx + dy * dy + dz * dz;
                let jw = rest_w[k];
                if r2 <= rc2 {
                    near.push(jw as u32);
                } else if !(r2 > lrf2 || r2.is_nan()) {
                    row[jw >> 6] |= 1u64 << (jw & 63);
                }
            }
        };
        if par {
            field_upper
                .par_chunks_mut(words)
                .zip(near_upper.par_iter_mut())
                .enumerate()
                .for_each(fill_row);
        } else {
            field_upper
                .chunks_mut(words)
                .zip(near_upper.iter_mut())
                .enumerate()
                .for_each(fill_row);
        }

        // Symmetrise `field` so each target water has a contiguous bitmask row.
        let mut field = field_upper.clone();
        let sym_row = |(w, row): (usize, &mut [u64])| {
            let w_word = w >> 6;
            let w_bit = 1u64 << (w & 63);
            for iw in 0..w {
                if field_upper[iw * words + w_word] & w_bit != 0 {
                    row[iw >> 6] |= 1u64 << (iw & 63);
                }
            }
        };
        if par {
            field.par_chunks_mut(words).enumerate().for_each(sym_row);
        } else {
            field.chunks_mut(words).enumerate().for_each(sym_row);
        }

        Self {
            nwat,
            words,
            near_upper,
            field,
        }
    }

    /// Build `nbwwlist` in Q's exact order from the cached near pairs.
    pub(crate) fn ww_list(&self, sv: &Solvent) -> Vec<Option<usize>> {
        let mut near_lower = vec![Vec::<u32>::new(); self.nwat];
        for (w, upper) in self.near_upper.iter().enumerate() {
            for &jw in upper {
                let jw = jw as usize;
                if (w + jw) % 2 == 1 {
                    near_lower[jw].push(w as u32);
                }
            }
        }
        let mut out = Vec::with_capacity(self.nwat * 32);
        for w in 0..self.nwat {
            for &jw in &near_lower[w] {
                out.push(Some(sv.nat_solute + 3 * jw as usize));
            }
            for &jw in &self.near_upper[w] {
                let jw = jw as usize;
                if (w + jw).is_multiple_of(2) {
                    out.push(Some(sv.nat_solute + 3 * jw));
                }
            }
            out.push(None);
        }
        out
    }

    /// Raw bitmask row of all LRF water partners of water `w`.
    #[inline]
    pub(crate) fn field_row(&self, w: usize) -> &[u64] {
        &self.field[w * self.words..(w + 1) * self.words]
    }

    /// Exact-mode LRF water partners of water `w` in Q's exact `nbwwlist_lrf`
    /// visit order:
    /// 1. `iw < w` with `owns(iw, w)` (same parity as `w`)
    /// 2. `jw < w` with `owns(w, jw)` (opposite parity)
    /// 3. `jw > w` with `owns(w, jw)` (same parity)
    /// 4. `iw > w` with `owns(iw, w)` (opposite parity)
    pub(crate) fn for_each_field_exact(&self, w: usize, mut f: impl FnMut(usize)) {
        const EVEN: u64 = 0x5555_5555_5555_5555;
        const ODD: u64 = 0xAAAA_AAAA_AAAA_AAAA;
        let same_mask = if w.is_multiple_of(2) { EVEN } else { ODD };
        let opp_mask = !same_mask;
        let row = self.field_row(w);
        let w_word = w >> 6;
        let below_mask = (1u64 << (w & 63)) - 1;
        let above_mask = !((1u64 << (w & 63)) | below_mask);

        let emit_below = |parity: u64, f: &mut dyn FnMut(usize)| {
            for (word, &bits0) in row[..w_word].iter().enumerate() {
                let mut bits = bits0 & parity;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    f(word * 64 + b);
                }
            }
            let mut bits = row[w_word] & below_mask & parity;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                f(w_word * 64 + b);
            }
        };
        let emit_above = |parity: u64, f: &mut dyn FnMut(usize)| {
            let mut bits = row[w_word] & above_mask & parity;
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                f(w_word * 64 + b);
            }
            for (k, &bits0) in row[w_word + 1..].iter().enumerate() {
                let word = w_word + 1 + k;
                let mut bits = bits0 & parity;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    f(word * 64 + b);
                }
            }
        };

        emit_below(same_mask, &mut f);
        emit_below(opp_mask, &mut f);
        emit_above(same_mask, &mut f);
        emit_above(opp_mask, &mut f);
    }

    /// Build compact [`FastWw`] directly from the cached near water pairs,
    /// skipping `Vec<Option<usize>>`.
    pub(crate) fn fast_ww(&self, nb: usize) -> FastWw {
        let mut near_lower = vec![Vec::<u32>::new(); self.nwat];
        for (w, upper) in self.near_upper.iter().enumerate() {
            for &jw in upper {
                let jw = jw as usize;
                if (w + jw) % 2 == 1 {
                    near_lower[jw].push(w as u32);
                }
            }
        }
        let mut row_end = Vec::with_capacity(self.nwat);
        let mut partners = Vec::with_capacity(self.nwat * 32);
        for w in 0..self.nwat {
            partners.extend_from_slice(&near_lower[w]);
            for &jw in &self.near_upper[w] {
                if (w + jw as usize).is_multiple_of(2) {
                    partners.push(jw);
                }
            }
            row_end.push(partners.len() as u32);
        }
        FastWw::partition(row_end, partners, nb)
    }
}

/// Compact fast-mode water–water partner list: 4-byte `u32` partner water
/// indices (`jw`, not atom indices) partitioned into `nb` balanced blocks.
#[derive(Debug, Default)]
pub(crate) struct FastWw {
    pub(crate) row_end: Vec<u32>,
    pub(crate) partners: Vec<u32>,
    pub(crate) blocks: Vec<(usize, usize)>,
}

impl FastWw {
    fn partition(row_end: Vec<u32>, partners: Vec<u32>, nb: usize) -> Self {
        let nwat = row_end.len();
        let total = partners.len();
        let mut blocks = Vec::with_capacity(nb);
        let mut cur = 0usize;
        for k in 0..nb {
            let target = ((k + 1) * total) / nb;
            let start = cur;
            while cur < nwat && ((row_end[cur] as usize) < target || k + 1 == nb) {
                cur += 1;
            }
            blocks.push((start, cur));
        }
        Self {
            row_end,
            partners,
            blocks,
        }
    }

    pub(crate) fn from_ww_list(
        ww: &[Option<usize>],
        nat_solute: usize,
        nwat: usize,
        nb: usize,
    ) -> Self {
        let mut row_end = Vec::with_capacity(nwat);
        let mut partners = Vec::with_capacity(ww.len().saturating_sub(nwat));
        for entry in ww {
            match entry {
                Some(o) => partners.push(((o - nat_solute) / 3) as u32),
                None => row_end.push(partners.len() as u32),
            }
        }
        Self::partition(row_end, partners, nb)
    }

    pub(crate) fn pair_count(&self) -> usize {
        self.partners.len()
    }

    pub(crate) fn add_counts(&self, nat_solute: usize, count: &mut [usize]) {
        let mut start = 0usize;
        for (iw, &end_u32) in self.row_end.iter().enumerate() {
            let end = end_u32 as usize;
            let n = end - start;
            for a in 0..3 {
                count[nat_solute + 3 * iw + a] += 3 * n;
            }
            for &jw in &self.partners[start..end] {
                let o = nat_solute + 3 * jw as usize;
                for a in 0..3 {
                    count[o + a] += 3;
                }
            }
            start = end;
        }
    }
}

/// Compact `i`-grouped solute–water list for one fast-mode block of SPC/TIP3P
/// water: stores one `u32` water oxygen index per 3 solute–water atom pairs.
#[derive(Debug, Default)]
pub(crate) struct FastPw {
    pub(crate) rows: Vec<(u32, u32)>,
    pub(crate) waters: Vec<u32>,
}

impl FastPw {
    pub(crate) fn pair_count(&self) -> usize {
        3 * self.waters.len()
    }

    pub(crate) fn add_counts(&self, count: &mut [usize]) {
        let mut start = 0usize;
        for &(i_u32, end_u32) in &self.rows {
            let i = i_u32 as usize;
            let end = end_u32 as usize;
            count[i] += 3 * (end - start);
            for &o_u32 in &self.waters[start..end] {
                let o = o_u32 as usize;
                count[o] += 1;
                count[o + 1] += 1;
                count[o + 2] += 1;
            }
            start = end;
        }
    }

    pub(crate) fn from_pw_triples(pairs: &[Pair]) -> Self {
        let n = pairs.len() / 3;
        if n == 0 {
            return Self::default();
        }
        let (mut min_i, mut max_i) = (u32::MAX, 0u32);
        let triples = pairs.as_chunks::<3>().0;
        for chunk in triples {
            let i = chunk[0].i() as u32;
            min_i = min_i.min(i);
            max_i = max_i.max(i);
        }
        let span = (max_i - min_i + 1) as usize;
        let mut counts = vec![0u32; span];
        for chunk in triples {
            counts[(chunk[0].i() as u32 - min_i) as usize] += 1;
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
        let mut waters = vec![0u32; n];
        for chunk in triples {
            let slot = (chunk[0].i() as u32 - min_i) as usize;
            let pos = offsets[slot] as usize;
            offsets[slot] += 1;
            waters[pos] = chunk[0].j() as u32;
        }
        Self { rows, waters }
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
        let uniform = (0..nwat).all(|w| {
            let o = ns + 3 * w;
            (0..3).all(|k| top.iac[o + k] == top.iac[ns + k])
                && top.crg[o] == ow
                && top.crg[o + 1] == hw
                && top.crg[o + 2] == hw
        });
        Solvent {
            nat_solute: ns,
            nwat,
            crg_ow: (f64::from(ow) * scale) as f32,
            crg_hw: (f64::from(hw) * scale) as f32,
            three_atom: top.solvent_type == 1,
            uniform,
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
        // Waters `iws` of Q's outer loop. Q's parity rule admits, in
        // increasing order, the lower waters of the other parity and the
        // higher waters of the same parity; only those are visited.
        let range = |iws: std::ops::Range<usize>| {
            let mut out = Vec::new();
            for iw in iws {
                let ia = self.nat_solute + 3 * iw;
                if !sp.excl[ia] {
                    let lower = ((iw + 1) % 2..iw).step_by(2);
                    let higher = (iw + 2..self.nwat).step_by(2);
                    for jw in lower.chain(higher) {
                        let ja = self.nat_solute + 3 * jw;
                        if sp.excl[ja] {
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
        };
        // In a sphere, pack the active oxygens once per rebuild. Q visits
        // lower partners of the opposite parity, then higher ones of the
        // same parity, in increasing atom order within each slice.
        if pbc.is_none() && self.nwat >= 256 {
            use rayon::prelude::*;
            let coords = x.as_chunks::<3>().0;
            let mut active = [Vec::new(), Vec::new()];
            for w in 0..self.nwat {
                let o = self.nat_solute + 3 * w;
                if !sp.excl[o] {
                    active[w % 2].push((o, coords[o]));
                }
            }
            const CHUNK: usize = 32;
            let build = |c: usize| {
                let mut out = Vec::new();
                for w in c * CHUNK..((c + 1) * CHUNK).min(self.nwat) {
                    let o = self.nat_solute + 3 * w;
                    if !sp.excl[o] {
                        let other = &active[(w + 1) % 2];
                        let same = &active[w % 2];
                        let lower = &other[..other.partition_point(|p| p.0 < o)];
                        let upper = &same[same.partition_point(|p| p.0 <= o)..];
                        let [x, y, z] = coords[o];
                        for partners in [lower, upper] {
                            for &(j, [jx, jy, jz]) in partners {
                                let (dx, dy, dz) = (x - jx, y - jy, z - jz);
                                if dx * dx + dy * dy + dz * dz <= rcut2 {
                                    out.push(Some(j));
                                }
                            }
                        }
                    }
                    out.push(None);
                }
                out
            };
            let chunks = 0..self.nwat.div_ceil(CHUNK);
            let parts: Vec<_> = if crate::par::threads() > 1 {
                chunks.into_par_iter().map(build).collect()
            } else {
                chunks.map(build).collect()
            };
            return parts.concat();
        }
        range(0..self.nwat)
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

    /// One pair of `nonbond_pw` / `nonbon2_pw` (both rules: the same
    /// operations on the mixed LJ factors) or `nonbon2_ww`. The energy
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
        let (pi, pj) = (sp.atoms[i], sp.atoms[j]);
        let e = sp.mixed(pi.typ, pj.typ, code);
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

    /// The gradient part of [`Self::pw_energy`] or of the arithmetic
    /// `nonbon2_ww` (no box) on the thread pool over a pair list in Q's loop
    /// order, bit-identical to the serial loops (`par`); the terms stay in
    /// `buf.terms` for [`Self::pair_sums`].
    pub fn pair_forces(
        sp: &SolutePairs,
        pairs: &[Pair],
        rows: &Rows,
        buf: &mut Buffers<[f64; 3]>,
        x: &[f64],
        d: &mut [f64],
    ) {
        Self::pair_forces_with::<true>(sp, pairs, rows, buf, x, d);
    }

    pub(crate) fn pair_forces_with<const RECORD: bool>(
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
        if RECORD {
            rows.compute2(&mut buf.terms, &mut buf.dv, one, two);
        } else {
            rows.compute2_dv(&mut buf.dv, one, two);
        }
        rows.apply(&buf.dv, x, d);
    }

    /// `(el, vdw)` of [`Self::pair_forces`] in Q's order in one pass.
    pub fn pair_sums(terms: &[[f64; 3]]) -> (f64, f64) {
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

    /// The pairs of `nonbon2_ww` in its loop order (each water's three atoms
    /// against the listed waters' three atoms), for [`Self::pair_forces`].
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

    /// Whether every solute–water hydrogen pair has zero LJ (SPC/TIP3P).
    pub(crate) fn pw_spc_zero_h_lj(&self, sp: &SolutePairs) -> bool {
        if self.nwat == 0 || self.three_atom || sp.switch_atoms || !self.uniform {
            return false;
        }
        let th1 = sp.iac[self.nat_solute + 1];
        let th2 = sp.iac[self.nat_solute + 2];
        for ti in 0..sp.avdw.len() {
            for th in [th1, th2] {
                let code = sp.ljcod[ti][th];
                let [a, b] = sp.mixed(ti as u32, th as u32, code);
                if a != 0.0 || b != 0.0 {
                    return false;
                }
            }
        }
        true
    }

    /// Fast-mode SPC/TIP3P solute–water kernel over compact `i`-grouped water
    /// oxygen indices ([`FastPw`]): hoists `x[i]`, `d[i]`, charge products and
    /// oxygen LJ `[a_o, b_o]` per solute atom `i`, evaluates electrostatics
    /// only on water hydrogens, and processes four waters per AVX tile.
    pub(crate) fn pw_energy_fast(
        &self,
        sp: &SolutePairs,
        fp: &FastPw,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        let to = sp.iac[self.nat_solute];
        let params = |i: usize| {
            let pi = sp.atoms[i];
            let code = sp.ljcod[pi.typ as usize][to];
            let [a, b] = sp.mixed(pi.typ, to as u32, code);
            let co = f64::from(pi.crg * self.crg_ow);
            let ch = f64::from(pi.crg * self.crg_hw);
            (co, ch, a, b)
        };
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: the CPU and OS support AVX at this call site.
            #[allow(unsafe_code)]
            return unsafe { pw_avx::energy(fp, x, d, params) };
        }
        Self::pw_energy_fast_scalar(fp, x, d, params)
    }

    fn pw_energy_fast_scalar(
        fp: &FastPw,
        x: &[f64],
        d: &mut [f64],
        params: impl Fn(usize) -> (f64, f64, f64, f64),
    ) -> (f64, f64) {
        let x3 = x.as_chunks::<3>().0;
        let d3 = d.as_chunks_mut::<3>().0;
        let waters = &fp.waters;
        let mut el2 = [0.0; 2];
        let mut vdw2 = [0.0; 2];
        let (mut el_rem, mut vdw_rem) = (0.0, 0.0);
        let mut start = 0usize;
        for &(i_u32, end_u32) in &fp.rows {
            let i = i_u32 as usize;
            let end = end_u32 as usize;
            let xi = x3[i];
            let (co, ch, a_o, b_o) = params(i);
            let mut dix2 = [0.0; 2];
            let mut diy2 = [0.0; 2];
            let mut diz2 = [0.0; 2];

            let (chunks, rem) = waters[start..end].as_chunks::<2>();
            for &[o0_u32, o1_u32] in chunks {
                let o0 = o0_u32 as usize;
                let o1 = o1_u32 as usize;
                // Oxygen (electrostatics + LJ, packed 2-lane).
                let xo0 = x3[o0];
                let xo1 = x3[o1];
                let dx = [xo0[0] - xi[0], xo1[0] - xi[0]];
                let dy = [xo0[1] - xi[1], xo1[1] - xi[1]];
                let dz = [xo0[2] - xi[2], xo1[2] - xi[2]];
                let (mut fx, mut fy, mut fz) = ([0.0; 2], [0.0; 2], [0.0; 2]);
                for k in 0..2 {
                    let r2 = 1.0 / (dx[k] * dx[k] + dy[k] * dy[k] + dz[k] * dz[k]);
                    let r = r2.sqrt();
                    let vel = co * r;
                    let r6 = r2 * r2 * r2;
                    let va = a_o * r6 * r6;
                    let vb = b_o * r6;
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
                d3[o0][0] += fx[0];
                d3[o0][1] += fy[0];
                d3[o0][2] += fz[0];
                d3[o1][0] += fx[1];
                d3[o1][1] += fy[1];
                d3[o1][2] += fz[1];

                // Hydrogen 1 (electrostatics only, packed 2-lane).
                let xh0 = x3[o0 + 1];
                let xh1 = x3[o1 + 1];
                let dx = [xh0[0] - xi[0], xh1[0] - xi[0]];
                let dy = [xh0[1] - xi[1], xh1[1] - xi[1]];
                let dz = [xh0[2] - xi[2], xh1[2] - xi[2]];
                for k in 0..2 {
                    let r2 = 1.0 / (dx[k] * dx[k] + dy[k] * dy[k] + dz[k] * dz[k]);
                    let r = r2.sqrt();
                    let vel = ch * r;
                    let dv = r2 * (-vel);
                    el2[k] += vel;
                    fx[k] = dv * dx[k];
                    fy[k] = dv * dy[k];
                    fz[k] = dv * dz[k];
                    dix2[k] -= fx[k];
                    diy2[k] -= fy[k];
                    diz2[k] -= fz[k];
                }
                d3[o0 + 1][0] += fx[0];
                d3[o0 + 1][1] += fy[0];
                d3[o0 + 1][2] += fz[0];
                d3[o1 + 1][0] += fx[1];
                d3[o1 + 1][1] += fy[1];
                d3[o1 + 1][2] += fz[1];

                // Hydrogen 2 (electrostatics only, packed 2-lane).
                let xh0 = x3[o0 + 2];
                let xh1 = x3[o1 + 2];
                let dx = [xh0[0] - xi[0], xh1[0] - xi[0]];
                let dy = [xh0[1] - xi[1], xh1[1] - xi[1]];
                let dz = [xh0[2] - xi[2], xh1[2] - xi[2]];
                for k in 0..2 {
                    let r2 = 1.0 / (dx[k] * dx[k] + dy[k] * dy[k] + dz[k] * dz[k]);
                    let r = r2.sqrt();
                    let vel = ch * r;
                    let dv = r2 * (-vel);
                    el2[k] += vel;
                    fx[k] = dv * dx[k];
                    fy[k] = dv * dy[k];
                    fz[k] = dv * dz[k];
                    dix2[k] -= fx[k];
                    diy2[k] -= fy[k];
                    diz2[k] -= fz[k];
                }
                d3[o0 + 2][0] += fx[0];
                d3[o0 + 2][1] += fy[0];
                d3[o0 + 2][2] += fz[0];
                d3[o1 + 2][0] += fx[1];
                d3[o1 + 2][1] += fy[1];
                d3[o1 + 2][2] += fz[1];
            }
            if let &[o_u32] = rem {
                let o = o_u32 as usize;
                let mut dx = [[0.0; 3]; 3];
                let mut r2 = [0.0; 3];
                let mut r = [0.0; 3];
                for b in 0..3 {
                    let xj = x3[o + b];
                    dx[b] = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
                    r2[b] = 1.0 / (dx[b][0] * dx[b][0] + dx[b][1] * dx[b][1] + dx[b][2] * dx[b][2]);
                    r[b] = r2[b].sqrt();
                }
                let vel0 = co * r[0];
                let r6 = r2[0] * r2[0] * r2[0];
                let va = a_o * r6 * r6;
                let vb = b_o * r6;
                let dv0 = r2[0] * (-vel0 - 12.0 * va + 6.0 * vb);
                let vel1 = ch * r[1];
                let dv1 = r2[1] * (-vel1);
                let vel2 = ch * r[2];
                let dv2 = r2[2] * (-vel2);
                el_rem += vel0 + vel1 + vel2;
                vdw_rem += va - vb;
                for c in 0..3 {
                    let f0 = dv0 * dx[0][c];
                    let f1 = dv1 * dx[1][c];
                    let f2 = dv2 * dx[2][c];
                    match c {
                        0 => dix2[0] -= f0 + f1 + f2,
                        1 => diy2[0] -= f0 + f1 + f2,
                        _ => diz2[0] -= f0 + f1 + f2,
                    }
                    d3[o][c] += f0;
                    d3[o + 1][c] += f1;
                    d3[o + 2][c] += f2;
                }
            }
            d3[i][0] += dix2[0] + dix2[1];
            d3[i][1] += diy2[0] + diy2[1];
            d3[i][2] += diz2[0] + diz2[1];
            start = end;
        }
        (el2[0] + el2[1] + el_rem, vdw2[0] + vdw2[1] + vdw_rem)
    }

    /// Fast-mode sphere water–water kernel over compact [`FastWw`] partner
    /// water indices (4 bytes/pair, no `Option<usize>` scanning or `/ 3`).
    #[inline(never)]
    pub(crate) fn ww_energy_fast_compact(
        &self,
        sp: &SolutePairs,
        fw: &FastWw,
        block_idx: usize,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        let ns = self.nat_solute;
        let to = sp.iac[ns];
        let [a_oo, b_oo] = sp.mixed(to as u32, to as u32, sp.ljcod[to][to]);
        let q = [sp.crg[ns], sp.crg[ns + 1], sp.crg[ns + 2]];
        let qoo = f64::from(q[0] * q[0]);
        let qoh = f64::from(q[0] * q[1]);
        let qhh = f64::from(q[1] * q[1]);
        let charges = [[qoo, qoh, qoh], [qoh, qhh, qhh], [qoh, qhh, qhh]];

        let waters = x.as_chunks::<3>().0[ns..].as_chunks::<3>().0;
        let gradients = d.as_chunks_mut::<3>().0[ns..].as_chunks_mut::<3>().0;
        Self::ww_compact_block::<true>(fw, block_idx, waters, gradients, charges, [a_oo, b_oo])
    }

    fn ww_compact_block<const SIMD: bool>(
        fw: &FastWw,
        block_idx: usize,
        waters: &[[[f64; 3]; 3]],
        gradients: &mut [[[f64; 3]; 3]],
        charges: [[f64; 3]; 3],
        [a_oo, b_oo]: [f64; 2],
    ) -> (f64, f64) {
        #[cfg(target_arch = "x86_64")]
        let avx = SIMD && std::arch::is_x86_feature_detected!("avx");
        let (mut el, mut vdw) = (0.0, 0.0);
        let (iw_start, iw_end) = fw.blocks[block_idx];
        let mut start = if iw_start == 0 {
            0
        } else {
            fw.row_end[iw_start - 1] as usize
        };
        for iw in iw_start..iw_end {
            let end = fw.row_end[iw] as usize;
            let xi = waters[iw];
            let mut di = gradients[iw];
            let slice = &fw.partners[start..end];
            #[cfg(target_arch = "x86_64")]
            let slice = if avx && slice.len() >= 4 {
                let (tiles, tail) = slice.as_chunks::<4>();
                // SAFETY: the CPU and OS support AVX, checked above.
                #[allow(unsafe_code)]
                let (ee, vv) = unsafe {
                    ww_avx::row(
                        &xi,
                        &mut di,
                        waters,
                        gradients,
                        tiles,
                        charges,
                        [a_oo, b_oo],
                    )
                };
                el += ee;
                vdw += vv;
                tail
            } else {
                slice
            };
            let (chunks, rem) = slice.as_chunks::<2>();
            for &[jw0_u32, jw1_u32] in chunks {
                let jw0 = jw0_u32 as usize;
                let jw1 = jw1_u32 as usize;
                let xj = [waters[jw0], waters[jw1]];
                let mut dj = [[[0.0; 3]; 3]; 2];
                for a in 0..3 {
                    for b in 0..3 {
                        let mut dx = [[0.0; 3]; 2];
                        let mut rr = [0.0; 2];
                        for k in 0..2 {
                            dx[k] = [
                                xj[k][b][0] - xi[a][0],
                                xj[k][b][1] - xi[a][1],
                                xj[k][b][2] - xi[a][2],
                            ];
                            rr[k] = dx[k][0] * dx[k][0] + dx[k][1] * dx[k][1] + dx[k][2] * dx[k][2];
                        }
                        let mut r2 = [0.0; 2];
                        let mut r = [0.0; 2];
                        for k in 0..2 {
                            r2[k] = 1.0 / rr[k];
                            r[k] = r2[k].sqrt();
                        }
                        let qab = charges[a][b];
                        if a == 0 && b == 0 {
                            for k in 0..2 {
                                let vel = qab * r[k];
                                let r6 = r2[k] * r2[k] * r2[k];
                                let va = a_oo * r6 * r6;
                                let vb = b_oo * r6;
                                let dv = r2[k] * (-vel - 12.0 * va + 6.0 * vb);
                                el += vel;
                                vdw += va - vb;
                                for c in 0..3 {
                                    let f = dv * dx[k][c];
                                    di[0][c] -= f;
                                    dj[k][0][c] += f;
                                }
                            }
                        } else {
                            for k in 0..2 {
                                let vel = qab * r[k];
                                let dv = r2[k] * (-vel);
                                el += vel;
                                for c in 0..3 {
                                    let f = dv * dx[k][c];
                                    di[a][c] -= f;
                                    dj[k][b][c] += f;
                                }
                            }
                        }
                    }
                }
                for b in 0..3 {
                    for c in 0..3 {
                        gradients[jw0][b][c] += dj[0][b][c];
                        gradients[jw1][b][c] += dj[1][b][c];
                    }
                }
            }
            if let &[jw_u32] = rem {
                let jw = jw_u32 as usize;
                let xj = waters[jw];
                let dj = &mut gradients[jw];
                for a in 0..3 {
                    for b in 0..3 {
                        let dx = [
                            xj[b][0] - xi[a][0],
                            xj[b][1] - xi[a][1],
                            xj[b][2] - xi[a][2],
                        ];
                        let r2 = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                        let r = r2.sqrt();
                        let vel = charges[a][b] * r;
                        el += vel;
                        let dv = if a == 0 && b == 0 {
                            let r6 = r2 * r2 * r2;
                            let va = a_oo * r6 * r6;
                            let vb = b_oo * r6;
                            vdw += va - vb;
                            r2 * (-vel - 12.0 * va + 6.0 * vb)
                        } else {
                            r2 * (-vel)
                        };
                        for c in 0..3 {
                            let f = dv * dx[c];
                            di[a][c] -= f;
                            dj[b][c] += f;
                        }
                    }
                }
            }
            gradients[iw] = di;
            start = end;
        }
        (el, vdw)
    }

    /// Whether the SPC water–water fast kernels apply: [`Self::ww_energy_fast`]
    /// and the compact [`Self::ww_energy_fast_compact`] over [`FastWw`]
    /// (arithmetic rule, SPC-type and uniform solvent, zero O–H and H–H LJ).
    /// Otherwise the lists and kernel of [`Self::ww_energy_range`] are used.
    /// The one predicate for both, so that the list that is built and the
    /// kernel that reads it cannot disagree (docs/post-pr23-review.md, W0).
    pub(crate) fn ww_fast_applies(&self, sp: &SolutePairs) -> bool {
        if sp.geometric || self.three_atom || self.nwat == 0 || !self.uniform {
            return false;
        }
        let ns = self.nat_solute;
        let to = sp.iac[ns];
        let th1 = sp.iac[ns + 1];
        let th2 = sp.iac[ns + 2];
        let [a_oh1, b_oh1] = sp.mixed(to as u32, th1 as u32, sp.ljcod[to][th1]);
        let [a_oh2, b_oh2] = sp.mixed(to as u32, th2 as u32, sp.ljcod[to][th2]);
        let [a_hh, b_hh] = sp.mixed(th1 as u32, th2 as u32, sp.ljcod[th1][th2]);
        [a_oh1, b_oh1, a_oh2, b_oh2, a_hh, b_hh]
            .iter()
            .all(|&v| v == 0.0)
    }

    /// Fast-mode sphere water–water kernel: for arithmetic SPC/TIP3P water
    /// (zero H LJ), hoists charges and O–O LJ once, keeps `x[iw]` and `d[iw]`
    /// in registers, and evaluates O–O with LJ + 8 remaining site pairs
    /// electrostatics-only, two partner waters at a time.
    #[inline(never)]
    pub(crate) fn ww_energy_fast(
        &self,
        sp: &SolutePairs,
        list: &[Option<usize>],
        block: (usize, usize, usize),
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        if !self.ww_fast_applies(sp) {
            return self.ww_energy_range(sp, list, None, block, x, d);
        }
        let ns = self.nat_solute;
        let to = sp.iac[ns];
        let [a_oo, b_oo] = sp.mixed(to as u32, to as u32, sp.ljcod[to][to]);
        let q = [sp.crg[ns], sp.crg[ns + 1], sp.crg[ns + 2]];
        let qoo = f64::from(q[0] * q[0]);
        let qoh = f64::from(q[0] * q[1]);
        let qhh = f64::from(q[1] * q[1]);
        let charges = [[qoo, qoh, qoh], [qoh, qhh, qhh], [qoh, qhh, qhh]];

        let waters = x.as_chunks::<3>().0[ns..].as_chunks::<3>().0;
        let gradients = d.as_chunks_mut::<3>().0[ns..].as_chunks_mut::<3>().0;
        let (mut el, mut vdw) = (0.0, 0.0);
        let mut ip = block.2;
        for iw in block.0..block.1 {
            let xi = waters[iw];
            let mut di = gradients[iw];
            let mut partners = ip;
            while list[partners].is_some() {
                partners += 1;
            }
            let slice = &list[ip..partners];
            let (chunks, rem) = slice.as_chunks::<2>();
            for &[o0_opt, o1_opt] in chunks {
                let jw0 = (o0_opt.unwrap() - ns) / 3;
                let jw1 = (o1_opt.unwrap() - ns) / 3;
                let xj = [waters[jw0], waters[jw1]];
                let mut dj = [[[0.0; 3]; 3]; 2];
                for a in 0..3 {
                    for b in 0..3 {
                        let mut dx = [[0.0; 3]; 2];
                        let mut rr = [0.0; 2];
                        for k in 0..2 {
                            dx[k] = [
                                xj[k][b][0] - xi[a][0],
                                xj[k][b][1] - xi[a][1],
                                xj[k][b][2] - xi[a][2],
                            ];
                            rr[k] = dx[k][0] * dx[k][0] + dx[k][1] * dx[k][1] + dx[k][2] * dx[k][2];
                        }
                        let mut r2 = [0.0; 2];
                        let mut r = [0.0; 2];
                        for k in 0..2 {
                            r2[k] = 1.0 / rr[k];
                            r[k] = r2[k].sqrt();
                        }
                        let qab = charges[a][b];
                        if a == 0 && b == 0 {
                            for k in 0..2 {
                                let vel = qab * r[k];
                                let r6 = r2[k] * r2[k] * r2[k];
                                let va = a_oo * r6 * r6;
                                let vb = b_oo * r6;
                                let dv = r2[k] * (-vel - 12.0 * va + 6.0 * vb);
                                el += vel;
                                vdw += va - vb;
                                for c in 0..3 {
                                    let f = dv * dx[k][c];
                                    di[0][c] -= f;
                                    dj[k][0][c] += f;
                                }
                            }
                        } else {
                            for k in 0..2 {
                                let vel = qab * r[k];
                                let dv = r2[k] * (-vel);
                                el += vel;
                                for c in 0..3 {
                                    let f = dv * dx[k][c];
                                    di[a][c] -= f;
                                    dj[k][b][c] += f;
                                }
                            }
                        }
                    }
                }
                for b in 0..3 {
                    for c in 0..3 {
                        gradients[jw0][b][c] += dj[0][b][c];
                        gradients[jw1][b][c] += dj[1][b][c];
                    }
                }
            }
            if let &[o0_opt] = rem {
                let jw = (o0_opt.unwrap() - ns) / 3;
                let xj = waters[jw];
                let dj = &mut gradients[jw];
                for a in 0..3 {
                    for b in 0..3 {
                        let dx = [
                            xj[b][0] - xi[a][0],
                            xj[b][1] - xi[a][1],
                            xj[b][2] - xi[a][2],
                        ];
                        let r2 = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                        let r = r2.sqrt();
                        let vel = charges[a][b] * r;
                        el += vel;
                        let dv = if a == 0 && b == 0 {
                            let r6 = r2 * r2 * r2;
                            let va = a_oo * r6 * r6;
                            let vb = b_oo * r6;
                            vdw += va - vb;
                            r2 * (-vel - 12.0 * va + 6.0 * vb)
                        } else {
                            r2 * (-vel)
                        };
                        for c in 0..3 {
                            let f = dv * dx[c];
                            di[a][c] -= f;
                            dj[b][c] += f;
                        }
                    }
                }
            }
            gradients[iw] = di;
            ip = partners + 1;
        }
        (el, vdw)
    }

    /// `nonbond_pw` / `nonbon2_pw`, or with group shifts their `_box`
    /// forms: returns `(el, vdw)`.
    pub fn pw_energy(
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

    /// Solvent–solvent pairs, or in a box their `_box` forms: returns
    /// `(el, vdw)`. Arithmetic rule `nonbon2_ww`; geometric rule
    /// `nonbond_ww_spc` or `nonbond_3atomsolvent`.
    pub fn ww_energy(
        &self,
        sp: &SolutePairs,
        list: &[Option<usize>],
        pbc: Option<&PbcBox>,
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        self.ww_energy_range(sp, list, pbc, (0, self.nwat, 0), x, d)
    }

    /// [`Self::ww_energy`] over waters `block.0..block.1`, whose lists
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
        if sp.geometric {
            self.ww_geometric_range(sp, list, pbc, block, x, d)
        } else {
            self.ww_arithmetic_range(sp, list, pbc, block, x, d)
        }
    }

    /// `nonbon2_ww` (each partner atom is shifted by its own image of
    /// `x_j − x_O(iw)` in a box).
    fn ww_arithmetic_range(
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

    /// Periodic image of the oxygen relative to the Q switching atom.
    fn q_shift(qbox: Option<(&PbcBox, usize)>, x: &[[f64; 3]], o: usize) -> [f64; 3] {
        qbox.map_or([0.0; 3], |(b0, qs)| {
            let (xo, xs) = (x[o], x[qs]);
            b0.shift([xo[0] - xs[0], xo[1] - xs[1], xo[2] - xs[2]])
        })
    }

    #[inline]
    fn qw_vectors(x: &[[f64; 3]], i: usize, j: usize, shift: [f64; 3]) -> [[f64; 3]; 3] {
        let xi = x[i];
        std::array::from_fn(|b| {
            let xj = x[j + b];
            [
                xj[0] - xi[0] - shift[0],
                xj[1] - xi[1] - shift[1],
                xj[2] - xi[2] - shift[2],
            ]
        })
    }

    /// Q's three successive subtractions on the Q atom precede the water updates.
    fn qw_gradient(d: &mut [[f64; 3]], i: usize, j: usize, dv: [f64; 3], dx: &[[f64; 3]; 3]) {
        for k in 0..3 {
            d[i][k] = d[i][k] - dv[0] * dx[0][k] - dv[1] * dx[1][k] - dv[2] * dx[2][k];
        }
        for b in 0..3 {
            for k in 0..3 {
                d[j + b][k] += dv[b] * dx[b][k];
            }
        }
    }

    /// Arithmetic Q–water terms, delivered to either Q's serial sum or the
    /// exact threaded replay buffer in the same order.
    #[inline]
    fn qw_terms(
        &self,
        qp: &QPairs,
        iq: usize,
        lambdas: &[f64],
        dx: &[[f64; 3]; 3],
        mut record: impl FnMut(usize, [f64; 9]),
    ) -> [f64; 3] {
        let r2 = dx.map(|v| 1.0 / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
        let r = r2.map(f64::sqrt);
        let hc = r2.map(|v| v * v * v);
        let mut dv = [0.0; 3];
        for (s, &lambda) in lambdas.iter().enumerate() {
            let params = qp.water_params(iq, s);
            let q = qp.state(iq, s).crg;
            let charges = [self.crg_ow * q, self.crg_hw * q, self.crg_hw * q];
            let mut terms = [0.0; 9];
            for b in 0..3 {
                // nonbon2_qw uses the first hydrogen type for both hydrogens.
                let [a, bb, sc] = params[b.min(1)];
                let vel = f64::from(charges[b]) * r[b];
                let (va, vb, dv_vdw) = if a == 0.0 && bb == 0.0 {
                    (0.0, 0.0, 0.0)
                } else {
                    let r6 = if qp.qvdw_flag {
                        1.0 / (1.0 / hc[b] + sc)
                    } else {
                        hc[b]
                    };
                    let va = a * r6 * r6;
                    let vb = bb * r6;
                    (va, vb, (12.0 * va - 6.0 * vb) * r6 / hc[b])
                };
                dv[b] += r2[b] * (-vel - dv_vdw) * lambda;
                terms[b] = vel;
                terms[3 + b] = va;
                terms[6 + b] = vb;
            }
            record(s, terms);
        }
        dv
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
    /// (index `pair · nstates + s`) for [`Self::qw_sums`].
    #[allow(clippy::too_many_arguments)]
    pub fn qw_forces(
        &self,
        qp: &QPairs,
        list: &[usize],
        rows: &Rows,
        buf: &mut Buffers<[f64; 9]>,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) {
        self.qw_forces_with::<true>(qp, list, rows, buf, lambdas, x, d);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qw_forces_with<const RECORD: bool>(
        &self,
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
        buf.dv.resize(3 * npairs, 0.0);
        let x3 = x.as_chunks::<3>().0;
        let compute = |pair: usize, out: &mut [[f64; 9]], dv: &mut [f64]| {
            let (l, iq) = (pair / nq, pair % nq);
            let dx = Self::qw_vectors(x3, qp.iqseq[iq], list[l], [0.0; 3]);
            dv.copy_from_slice(&self.qw_terms(qp, iq, lambdas, &dx, |s, t| {
                if RECORD {
                    out[s] = t;
                }
            }));
        };
        if RECORD {
            buf.terms.resize(npairs * ns, [0.0; 9]);
            buf.terms
                .par_chunks_mut(ns)
                .zip(buf.dv.par_chunks_mut(3))
                .enumerate()
                .with_min_len(512)
                .for_each(|(pair, (out, dv))| compute(pair, out, dv));
        } else {
            buf.dv
                .par_chunks_mut(3)
                .enumerate()
                .with_min_len(512)
                .for_each(|(pair, dv)| compute(pair, &mut [], dv));
        }
        rows.apply(&buf.dv, x, d);
    }

    /// REST2-aware [`Self::qw_energy_fast`]: scales Q–W forces by `rest_half`
    /// while leaving returned per-state energies raw.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qw_energy_fast_rest(
        &self,
        sp: &SolutePairs,
        qp: &QPairs,
        list: &[usize],
        lambdas: &[f64],
        rest_half: f64,
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        if rest_half == 1.0 {
            return self.qw_energy_fast(sp, qp, list, lambdas, x, d);
        }
        if let Some(nl) = &qp.nonlinear {
            return if !nl.general {
                nl.qw_energy_fast_rest(qp, sp, self, list, lambdas, rest_half, x, d)
            } else {
                nl.qw_energy_rest(qp, sp, self, list, lambdas, rest_half, x, d)
            };
        }
        let eff: Vec<f64> = lambdas.iter().map(|&l| l * rest_half).collect();
        self.qw_energy_fast(sp, qp, list, &eff, x, d)
    }

    /// REST2-aware [`Self::qw_energy`]: scales Q–W forces by `rest_half` while
    /// leaving returned per-state energies raw.
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energy_rest(
        &self,
        sp: &SolutePairs,
        qp: &QPairs,
        list: &[usize],
        qbox: Option<(&PbcBox, usize)>,
        lambdas: &[f64],
        rest_half: f64,
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        if rest_half == 1.0 {
            return self.qw_energy(sp, qp, list, qbox, lambdas, x, d);
        }
        if let Some(nl) = &qp.nonlinear {
            assert!(qbox.is_none(), "nonlinear softcore is sphere-only");
            return nl.qw_energy_rest(qp, sp, self, list, lambdas, rest_half, x, d);
        }
        let eff: Vec<f64> = lambdas.iter().map(|&l| l * rest_half).collect();
        self.qw_energy(sp, qp, list, qbox, &eff, x, d)
    }

    /// Q–solvent pairs, or with `qbox` their `_box` forms: per-state
    /// `(el, vdw)` (Q's `EQ%qw`). Arithmetic rule `nonbon2_qw`; geometric
    /// rule `nonbond_qw_spc` or `nonbond_qw_3atom`.
    /// Fast-mode sphere kernel: four waters per AVX vector, or the portable
    /// two-Q-atom path. Linear SPC/TIP3P hydrogens have Coulomb terms only.
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energy_fast(
        &self,
        sp: &SolutePairs,
        qp: &QPairs,
        list: &[usize],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        if let Some(nl) = &qp.nonlinear
            && !nl.general
        {
            return nl.qw_energy_fast(qp, sp, self, list, lambdas, x, d);
        }
        if qp.nonlinear.is_some() || sp.geometric || !qp.fast_qw_spc {
            return self.qw_energy(sp, qp, list, None, lambdas, x, d);
        }
        #[cfg(target_arch = "x86_64")]
        if list.len() >= 4 && std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: CPU and OS support the AVX instructions in qw_linear_avx().
            #[allow(unsafe_code)]
            return unsafe { crate::softcore::qw_linear_avx(self, qp, list, lambdas, x, d) };
        }
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        let (ow, hw) = (self.crg_ow, self.crg_hw);
        let ns = lambdas.len();
        let mut eq = vec![(0.0, 0.0); ns];
        if list.is_empty() {
            return eq;
        }

        struct QwHc2 {
            qx: [f64; 2],
            qy: [f64; 2],
            qz: [f64; 2],
            co: [f64; 2],
            ch: [f64; 2],
            neg_ch_lam: [f64; 2],
            ao: [f64; 2],
            bo: [f64; 2],
        }
        struct QwSc2 {
            qx: [f64; 2],
            qy: [f64; 2],
            qz: [f64; 2],
            co: [f64; 2],
            ch: [f64; 2],
            neg_ch_lam: [f64; 2],
            ao: [f64; 2],
            bo: [f64; 2],
            so: [f64; 2],
        }
        struct QwTail {
            i: usize,
            qx: f64,
            qy: f64,
            qz: f64,
            co: f64,
            ch: f64,
            neg_ch_lam: f64,
            ao: f64,
            bo: f64,
            so: f64,
        }

        let mut hc_pairs: Vec<Vec<QwHc2>> = Vec::with_capacity(ns);
        let mut hc_atoms: Vec<Vec<[usize; 2]>> = Vec::with_capacity(ns);
        let mut hc_dq: Vec<Vec<[[f64; 2]; 3]>> = Vec::with_capacity(ns);
        let mut hc_tail: Vec<Option<QwTail>> = Vec::with_capacity(ns);
        let mut hc_tail_dq: Vec<[f64; 3]> = vec![[0.0; 3]; ns];

        let mut sc_pairs: Vec<Vec<QwSc2>> = Vec::with_capacity(ns);
        let mut sc_atoms: Vec<Vec<[usize; 2]>> = Vec::with_capacity(ns);
        let mut sc_dq: Vec<Vec<[[f64; 2]; 3]>> = Vec::with_capacity(ns);
        let mut sc_tail: Vec<Option<QwTail>> = Vec::with_capacity(ns);
        let mut sc_tail_dq: Vec<[f64; 3]> = vec![[0.0; 3]; ns];

        for (s, &lam) in lambdas.iter().enumerate() {
            let (chunks, rem) = qp.fast_qw_hc[s].as_chunks::<2>();
            let mut ps = Vec::with_capacity(chunks.len());
            let mut ats = Vec::with_capacity(chunks.len());
            for [a, b] in chunks {
                let (xa, xb) = (x[a.i], x[b.i]);
                let cha = f64::from(hw * a.crg);
                let chb = f64::from(hw * b.crg);
                ps.push(QwHc2 {
                    qx: [xa[0], xb[0]],
                    qy: [xa[1], xb[1]],
                    qz: [xa[2], xb[2]],
                    co: [f64::from(ow * a.crg), f64::from(ow * b.crg)],
                    ch: [cha, chb],
                    neg_ch_lam: [-cha * lam, -chb * lam],
                    ao: [a.a_o, b.a_o],
                    bo: [a.b_o, b.b_o],
                });
                ats.push([a.i, b.i]);
            }
            hc_dq.push(vec![[[0.0; 2]; 3]; chunks.len()]);
            hc_pairs.push(ps);
            hc_atoms.push(ats);
            hc_tail.push(rem.first().map(|q| {
                let xq = x[q.i];
                let ch = f64::from(hw * q.crg);
                QwTail {
                    i: q.i,
                    qx: xq[0],
                    qy: xq[1],
                    qz: xq[2],
                    co: f64::from(ow * q.crg),
                    ch,
                    neg_ch_lam: -ch * lam,
                    ao: q.a_o,
                    bo: q.b_o,
                    so: 0.0,
                }
            }));

            let (chunks, rem) = qp.fast_qw_sc[s].as_chunks::<2>();
            let mut ps = Vec::with_capacity(chunks.len());
            let mut ats = Vec::with_capacity(chunks.len());
            for [a, b] in chunks {
                let (xa, xb) = (x[a.i], x[b.i]);
                let cha = f64::from(hw * a.crg);
                let chb = f64::from(hw * b.crg);
                ps.push(QwSc2 {
                    qx: [xa[0], xb[0]],
                    qy: [xa[1], xb[1]],
                    qz: [xa[2], xb[2]],
                    co: [f64::from(ow * a.crg), f64::from(ow * b.crg)],
                    ch: [cha, chb],
                    neg_ch_lam: [-cha * lam, -chb * lam],
                    ao: [a.a_o, b.a_o],
                    bo: [a.b_o, b.b_o],
                    so: [a.sc_o, b.sc_o],
                });
                ats.push([a.i, b.i]);
            }
            sc_dq.push(vec![[[0.0; 2]; 3]; chunks.len()]);
            sc_pairs.push(ps);
            sc_atoms.push(ats);
            sc_tail.push(rem.first().map(|q| {
                let xq = x[q.i];
                let ch = f64::from(hw * q.crg);
                QwTail {
                    i: q.i,
                    qx: xq[0],
                    qy: xq[1],
                    qz: xq[2],
                    co: f64::from(ow * q.crg),
                    ch,
                    neg_ch_lam: -ch * lam,
                    ao: q.a_o,
                    bo: q.b_o,
                    so: q.sc_o,
                }
            }));
        }

        let mut el2 = vec![[0.0; 2]; ns];
        let mut vdw2 = vec![[0.0; 2]; ns];
        let mut el_rem = vec![0.0; ns];
        let mut vdw_rem = vec![0.0; ns];

        for &j in list {
            let xw0 = x[j];
            let xw1 = x[j + 1];
            let xw2 = x[j + 2];
            let mut djx0 = [0.0; 2];
            let mut djy0 = [0.0; 2];
            let mut djz0 = [0.0; 2];
            let mut djx1 = [0.0; 2];
            let mut djy1 = [0.0; 2];
            let mut djz1 = [0.0; 2];
            let mut djx2 = [0.0; 2];
            let mut djy2 = [0.0; 2];
            let mut djz2 = [0.0; 2];

            for (s, &lam) in lambdas.iter().enumerate() {
                let mut els = el2[s];
                let mut vdws = vdw2[s];

                for (q, dq) in hc_pairs[s].iter().zip(hc_dq[s].iter_mut()) {
                    let mut fx_sum = [0.0; 2];
                    let mut fy_sum = [0.0; 2];
                    let mut fz_sum = [0.0; 2];
                    for m in 0..2 {
                        let dx = xw0[0] - q.qx[m];
                        let dy = xw0[1] - q.qy[m];
                        let dz = xw0[2] - q.qz[m];
                        let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                        let r = r2.sqrt();
                        let vel = q.co[m] * r;
                        let r6 = r2 * r2 * r2;
                        let va = q.ao[m] * r6 * r6;
                        let vb = q.bo[m] * r6;
                        let dv = r2 * (-vel - (12.0 * va - 6.0 * vb)) * lam;
                        els[m] += vel;
                        vdws[m] += va - vb;
                        let fx = dv * dx;
                        let fy = dv * dy;
                        let fz = dv * dz;
                        fx_sum[m] = fx;
                        fy_sum[m] = fy;
                        fz_sum[m] = fz;
                        djx0[m] += fx;
                        djy0[m] += fy;
                        djz0[m] += fz;
                    }
                    for m in 0..2 {
                        let dx = xw1[0] - q.qx[m];
                        let dy = xw1[1] - q.qy[m];
                        let dz = xw1[2] - q.qz[m];
                        let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                        let r = r2.sqrt();
                        els[m] += q.ch[m] * r;
                        let dv = q.neg_ch_lam[m] * r * r2;
                        let fx = dv * dx;
                        let fy = dv * dy;
                        let fz = dv * dz;
                        fx_sum[m] += fx;
                        fy_sum[m] += fy;
                        fz_sum[m] += fz;
                        djx1[m] += fx;
                        djy1[m] += fy;
                        djz1[m] += fz;
                    }
                    for m in 0..2 {
                        let dx = xw2[0] - q.qx[m];
                        let dy = xw2[1] - q.qy[m];
                        let dz = xw2[2] - q.qz[m];
                        let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                        let r = r2.sqrt();
                        els[m] += q.ch[m] * r;
                        let dv = q.neg_ch_lam[m] * r * r2;
                        let fx = dv * dx;
                        let fy = dv * dy;
                        let fz = dv * dz;
                        fx_sum[m] += fx;
                        fy_sum[m] += fy;
                        fz_sum[m] += fz;
                        djx2[m] += fx;
                        djy2[m] += fy;
                        djz2[m] += fz;
                    }
                    for m in 0..2 {
                        dq[0][m] -= fx_sum[m];
                        dq[1][m] -= fy_sum[m];
                        dq[2][m] -= fz_sum[m];
                    }
                }
                if let Some(q) = &hc_tail[s] {
                    let (dx0, dy0, dz0) = (xw0[0] - q.qx, xw0[1] - q.qy, xw0[2] - q.qz);
                    let (dx1, dy1, dz1) = (xw1[0] - q.qx, xw1[1] - q.qy, xw1[2] - q.qz);
                    let (dx2, dy2, dz2) = (xw2[0] - q.qx, xw2[1] - q.qy, xw2[2] - q.qz);
                    let r2_0 = 1.0 / (dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
                    let r_0 = r2_0.sqrt();
                    let r2_1 = 1.0 / (dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
                    let r_1 = r2_1.sqrt();
                    let r2_2 = 1.0 / (dx2 * dx2 + dy2 * dy2 + dz2 * dz2);
                    let r_2 = r2_2.sqrt();
                    let vel0 = q.co * r_0;
                    let r6 = r2_0 * r2_0 * r2_0;
                    let va = q.ao * r6 * r6;
                    let vb = q.bo * r6;
                    let dv0 = r2_0 * (-vel0 - (12.0 * va - 6.0 * vb)) * lam;
                    let dv1 = q.neg_ch_lam * r_1 * r2_1;
                    let dv2 = q.neg_ch_lam * r_2 * r2_2;
                    el_rem[s] += vel0 + q.ch * (r_1 + r_2);
                    vdw_rem[s] += va - vb;
                    let (f0x, f0y, f0z) = (dv0 * dx0, dv0 * dy0, dv0 * dz0);
                    let (f1x, f1y, f1z) = (dv1 * dx1, dv1 * dy1, dv1 * dz1);
                    let (f2x, f2y, f2z) = (dv2 * dx2, dv2 * dy2, dv2 * dz2);
                    hc_tail_dq[s][0] -= f0x + f1x + f2x;
                    hc_tail_dq[s][1] -= f0y + f1y + f2y;
                    hc_tail_dq[s][2] -= f0z + f1z + f2z;
                    djx0[0] += f0x;
                    djy0[0] += f0y;
                    djz0[0] += f0z;
                    djx1[0] += f1x;
                    djy1[0] += f1y;
                    djz1[0] += f1z;
                    djx2[0] += f2x;
                    djy2[0] += f2y;
                    djz2[0] += f2z;
                }

                for (q, dq) in sc_pairs[s].iter().zip(sc_dq[s].iter_mut()) {
                    let mut fx_sum = [0.0; 2];
                    let mut fy_sum = [0.0; 2];
                    let mut fz_sum = [0.0; 2];
                    for m in 0..2 {
                        let dx = xw0[0] - q.qx[m];
                        let dy = xw0[1] - q.qy[m];
                        let dz = xw0[2] - q.qz[m];
                        let rr = dx * dx + dy * dy + dz * dz;
                        let r2 = 1.0 / rr;
                        let r = r2.sqrt();
                        let rr3 = rr * rr * rr;
                        let r6 = 1.0 / (rr3 + q.so[m]);
                        let vel = q.co[m] * r;
                        let va = q.ao[m] * r6 * r6;
                        let vb = q.bo[m] * r6;
                        let dv = r2 * (-vel - (12.0 * va - 6.0 * vb) * (r6 * rr3)) * lam;
                        els[m] += vel;
                        vdws[m] += va - vb;
                        let fx = dv * dx;
                        let fy = dv * dy;
                        let fz = dv * dz;
                        fx_sum[m] = fx;
                        fy_sum[m] = fy;
                        fz_sum[m] = fz;
                        djx0[m] += fx;
                        djy0[m] += fy;
                        djz0[m] += fz;
                    }
                    for m in 0..2 {
                        let dx = xw1[0] - q.qx[m];
                        let dy = xw1[1] - q.qy[m];
                        let dz = xw1[2] - q.qz[m];
                        let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                        let r = r2.sqrt();
                        els[m] += q.ch[m] * r;
                        let dv = q.neg_ch_lam[m] * r * r2;
                        let fx = dv * dx;
                        let fy = dv * dy;
                        let fz = dv * dz;
                        fx_sum[m] += fx;
                        fy_sum[m] += fy;
                        fz_sum[m] += fz;
                        djx1[m] += fx;
                        djy1[m] += fy;
                        djz1[m] += fz;
                    }
                    for m in 0..2 {
                        let dx = xw2[0] - q.qx[m];
                        let dy = xw2[1] - q.qy[m];
                        let dz = xw2[2] - q.qz[m];
                        let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                        let r = r2.sqrt();
                        els[m] += q.ch[m] * r;
                        let dv = q.neg_ch_lam[m] * r * r2;
                        let fx = dv * dx;
                        let fy = dv * dy;
                        let fz = dv * dz;
                        fx_sum[m] += fx;
                        fy_sum[m] += fy;
                        fz_sum[m] += fz;
                        djx2[m] += fx;
                        djy2[m] += fy;
                        djz2[m] += fz;
                    }
                    for m in 0..2 {
                        dq[0][m] -= fx_sum[m];
                        dq[1][m] -= fy_sum[m];
                        dq[2][m] -= fz_sum[m];
                    }
                }
                if let Some(q) = &sc_tail[s] {
                    let (dx0, dy0, dz0) = (xw0[0] - q.qx, xw0[1] - q.qy, xw0[2] - q.qz);
                    let (dx1, dy1, dz1) = (xw1[0] - q.qx, xw1[1] - q.qy, xw1[2] - q.qz);
                    let (dx2, dy2, dz2) = (xw2[0] - q.qx, xw2[1] - q.qy, xw2[2] - q.qz);
                    let rr0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                    let r2_0 = 1.0 / rr0;
                    let r_0 = r2_0.sqrt();
                    let r2_1 = 1.0 / (dx1 * dx1 + dy1 * dy1 + dz1 * dz1);
                    let r_1 = r2_1.sqrt();
                    let r2_2 = 1.0 / (dx2 * dx2 + dy2 * dy2 + dz2 * dz2);
                    let r_2 = r2_2.sqrt();
                    let rr3 = rr0 * rr0 * rr0;
                    let r6 = 1.0 / (rr3 + q.so);
                    let vel0 = q.co * r_0;
                    let va = q.ao * r6 * r6;
                    let vb = q.bo * r6;
                    let dv0 = r2_0 * (-vel0 - (12.0 * va - 6.0 * vb) * (r6 * rr3)) * lam;
                    let dv1 = q.neg_ch_lam * r_1 * r2_1;
                    let dv2 = q.neg_ch_lam * r_2 * r2_2;
                    el_rem[s] += vel0 + q.ch * (r_1 + r_2);
                    vdw_rem[s] += va - vb;
                    let (f0x, f0y, f0z) = (dv0 * dx0, dv0 * dy0, dv0 * dz0);
                    let (f1x, f1y, f1z) = (dv1 * dx1, dv1 * dy1, dv1 * dz1);
                    let (f2x, f2y, f2z) = (dv2 * dx2, dv2 * dy2, dv2 * dz2);
                    sc_tail_dq[s][0] -= f0x + f1x + f2x;
                    sc_tail_dq[s][1] -= f0y + f1y + f2y;
                    sc_tail_dq[s][2] -= f0z + f1z + f2z;
                    djx0[0] += f0x;
                    djy0[0] += f0y;
                    djz0[0] += f0z;
                    djx1[0] += f1x;
                    djy1[0] += f1y;
                    djz1[0] += f1z;
                    djx2[0] += f2x;
                    djy2[0] += f2y;
                    djz2[0] += f2z;
                }

                el2[s] = els;
                vdw2[s] = vdws;
            }

            d[j][0] += djx0[0] + djx0[1];
            d[j][1] += djy0[0] + djy0[1];
            d[j][2] += djz0[0] + djz0[1];
            d[j + 1][0] += djx1[0] + djx1[1];
            d[j + 1][1] += djy1[0] + djy1[1];
            d[j + 1][2] += djz1[0] + djz1[1];
            d[j + 2][0] += djx2[0] + djx2[1];
            d[j + 2][1] += djy2[0] + djy2[1];
            d[j + 2][2] += djz2[0] + djz2[1];
        }

        for s in 0..ns {
            eq[s] = (
                el2[s][0] + el2[s][1] + el_rem[s],
                vdw2[s][0] + vdw2[s][1] + vdw_rem[s],
            );
            for (ats, dq) in hc_atoms[s].iter().zip(hc_dq[s].iter()) {
                for m in 0..2 {
                    d[ats[m]][0] += dq[0][m];
                    d[ats[m]][1] += dq[1][m];
                    d[ats[m]][2] += dq[2][m];
                }
            }
            if let Some(q) = &hc_tail[s] {
                d[q.i][0] += hc_tail_dq[s][0];
                d[q.i][1] += hc_tail_dq[s][1];
                d[q.i][2] += hc_tail_dq[s][2];
            }
            for (ats, dq) in sc_atoms[s].iter().zip(sc_dq[s].iter()) {
                for m in 0..2 {
                    d[ats[m]][0] += dq[0][m];
                    d[ats[m]][1] += dq[1][m];
                    d[ats[m]][2] += dq[2][m];
                }
            }
            if let Some(q) = &sc_tail[s] {
                d[q.i][0] += sc_tail_dq[s][0];
                d[q.i][1] += sc_tail_dq[s][1];
                d[q.i][2] += sc_tail_dq[s][2];
            }
        }
        eq
    }

    /// Energy-only fast-mode linear Q–water evaluation across all `nb` parallel
    /// blocks: hoists 2-wide Q-atom packing once per step and skips all gradient
    /// calculations and writes while preserving exact bit-identical per-block
    /// summation order with [`Self::qw_energy_fast`].
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energies_only_fast_blocks(
        &self,
        sp: &SolutePairs,
        qp: &QPairs,
        full_list: &[usize],
        nb: usize,
        lambdas: &[f64],
        x: &[f64],
    ) -> Vec<(f64, f64)> {
        let ns = lambdas.len();
        let mut tot = vec![(0.0, 0.0); ns];
        if full_list.is_empty() {
            return tot;
        }
        #[cfg(target_arch = "x86_64")]
        let avx = std::arch::is_x86_feature_detected!("avx");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        if avx || qp.nonlinear.is_some() || sp.geometric || !qp.fast_qw_spc {
            let mut scratch_d = vec![0.0; x.len()];
            for k in 0..nb {
                let range = crate::par::block_range(full_list.len(), k);
                let o_qw =
                    self.qw_energy_fast(sp, qp, &full_list[range], lambdas, x, &mut scratch_d);
                for s in 0..ns {
                    tot[s].0 += o_qw[s].0;
                    tot[s].1 += o_qw[s].1;
                }
            }
            return tot;
        }
        let x = x.as_chunks::<3>().0;
        let (ow, hw) = (self.crg_ow, self.crg_hw);

        struct QwHcE2 {
            qx: [f64; 2],
            qy: [f64; 2],
            qz: [f64; 2],
            co: [f64; 2],
            ch: [f64; 2],
            ao: [f64; 2],
            bo: [f64; 2],
        }
        struct QwScE2 {
            qx: [f64; 2],
            qy: [f64; 2],
            qz: [f64; 2],
            co: [f64; 2],
            ch: [f64; 2],
            ao: [f64; 2],
            bo: [f64; 2],
            so: [f64; 2],
        }
        struct QwTailE {
            qx: f64,
            qy: f64,
            qz: f64,
            co: f64,
            ch: f64,
            ao: f64,
            bo: f64,
            so: f64,
        }

        let mut hc_pairs: Vec<Vec<QwHcE2>> = Vec::with_capacity(ns);
        let mut hc_tail: Vec<Option<QwTailE>> = Vec::with_capacity(ns);
        let mut sc_pairs: Vec<Vec<QwScE2>> = Vec::with_capacity(ns);
        let mut sc_tail: Vec<Option<QwTailE>> = Vec::with_capacity(ns);

        for s in 0..ns {
            let (chunks, rem) = qp.fast_qw_hc[s].as_chunks::<2>();
            let mut ps = Vec::with_capacity(chunks.len());
            for [a, b] in chunks {
                let (xa, xb) = (x[a.i], x[b.i]);
                ps.push(QwHcE2 {
                    qx: [xa[0], xb[0]],
                    qy: [xa[1], xb[1]],
                    qz: [xa[2], xb[2]],
                    co: [f64::from(ow * a.crg), f64::from(ow * b.crg)],
                    ch: [f64::from(hw * a.crg), f64::from(hw * b.crg)],
                    ao: [a.a_o, b.a_o],
                    bo: [a.b_o, b.b_o],
                });
            }
            hc_pairs.push(ps);
            hc_tail.push(rem.first().map(|q| {
                let xq = x[q.i];
                QwTailE {
                    qx: xq[0],
                    qy: xq[1],
                    qz: xq[2],
                    co: f64::from(ow * q.crg),
                    ch: f64::from(hw * q.crg),
                    ao: q.a_o,
                    bo: q.b_o,
                    so: 0.0,
                }
            }));

            let (chunks, rem) = qp.fast_qw_sc[s].as_chunks::<2>();
            let mut ps = Vec::with_capacity(chunks.len());
            for [a, b] in chunks {
                let (xa, xb) = (x[a.i], x[b.i]);
                ps.push(QwScE2 {
                    qx: [xa[0], xb[0]],
                    qy: [xa[1], xb[1]],
                    qz: [xa[2], xb[2]],
                    co: [f64::from(ow * a.crg), f64::from(ow * b.crg)],
                    ch: [f64::from(hw * a.crg), f64::from(hw * b.crg)],
                    ao: [a.a_o, b.a_o],
                    bo: [a.b_o, b.b_o],
                    so: [a.sc_o, b.sc_o],
                });
            }
            sc_pairs.push(ps);
            sc_tail.push(rem.first().map(|q| {
                let xq = x[q.i];
                QwTailE {
                    qx: xq[0],
                    qy: xq[1],
                    qz: xq[2],
                    co: f64::from(ow * q.crg),
                    ch: f64::from(hw * q.crg),
                    ao: q.a_o,
                    bo: q.b_o,
                    so: q.sc_o,
                }
            }));
        }

        for k in 0..nb {
            let list = &full_list[crate::par::block_range(full_list.len(), k)];
            if list.is_empty() {
                continue;
            }
            let mut el2 = vec![[0.0; 2]; ns];
            let mut vdw2 = vec![[0.0; 2]; ns];
            let mut el_rem = vec![0.0; ns];
            let mut vdw_rem = vec![0.0; ns];

            for &j in list {
                let xw0 = x[j];
                let xw1 = x[j + 1];
                let xw2 = x[j + 2];
                for s in 0..ns {
                    let mut els = el2[s];
                    let mut vdws = vdw2[s];

                    for q in &hc_pairs[s] {
                        for m in 0..2 {
                            let dx = xw0[0] - q.qx[m];
                            let dy = xw0[1] - q.qy[m];
                            let dz = xw0[2] - q.qz[m];
                            let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                            let r = r2.sqrt();
                            let vel = q.co[m] * r;
                            let r6 = r2 * r2 * r2;
                            let va = q.ao[m] * r6 * r6;
                            let vb = q.bo[m] * r6;
                            els[m] += vel;
                            vdws[m] += va - vb;
                        }
                        for m in 0..2 {
                            let dx = xw1[0] - q.qx[m];
                            let dy = xw1[1] - q.qy[m];
                            let dz = xw1[2] - q.qz[m];
                            let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                            els[m] += q.ch[m] * r2.sqrt();
                        }
                        for m in 0..2 {
                            let dx = xw2[0] - q.qx[m];
                            let dy = xw2[1] - q.qy[m];
                            let dz = xw2[2] - q.qz[m];
                            let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                            els[m] += q.ch[m] * r2.sqrt();
                        }
                    }
                    if let Some(q) = &hc_tail[s] {
                        let (dx0, dy0, dz0) = (xw0[0] - q.qx, xw0[1] - q.qy, xw0[2] - q.qz);
                        let (dx1, dy1, dz1) = (xw1[0] - q.qx, xw1[1] - q.qy, xw1[2] - q.qz);
                        let (dx2, dy2, dz2) = (xw2[0] - q.qx, xw2[1] - q.qy, xw2[2] - q.qz);
                        let r2_0 = 1.0 / (dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
                        let r_0 = r2_0.sqrt();
                        let r_1 = (1.0 / (dx1 * dx1 + dy1 * dy1 + dz1 * dz1)).sqrt();
                        let r_2 = (1.0 / (dx2 * dx2 + dy2 * dy2 + dz2 * dz2)).sqrt();
                        let vel0 = q.co * r_0;
                        let r6 = r2_0 * r2_0 * r2_0;
                        let va = q.ao * r6 * r6;
                        let vb = q.bo * r6;
                        el_rem[s] += vel0 + q.ch * (r_1 + r_2);
                        vdw_rem[s] += va - vb;
                    }

                    for q in &sc_pairs[s] {
                        for m in 0..2 {
                            let dx = xw0[0] - q.qx[m];
                            let dy = xw0[1] - q.qy[m];
                            let dz = xw0[2] - q.qz[m];
                            let rr = dx * dx + dy * dy + dz * dz;
                            let r2 = 1.0 / rr;
                            let r = r2.sqrt();
                            let rr3 = rr * rr * rr;
                            let r6 = 1.0 / (rr3 + q.so[m]);
                            let vel = q.co[m] * r;
                            let va = q.ao[m] * r6 * r6;
                            let vb = q.bo[m] * r6;
                            els[m] += vel;
                            vdws[m] += va - vb;
                        }
                        for m in 0..2 {
                            let dx = xw1[0] - q.qx[m];
                            let dy = xw1[1] - q.qy[m];
                            let dz = xw1[2] - q.qz[m];
                            let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                            els[m] += q.ch[m] * r2.sqrt();
                        }
                        for m in 0..2 {
                            let dx = xw2[0] - q.qx[m];
                            let dy = xw2[1] - q.qy[m];
                            let dz = xw2[2] - q.qz[m];
                            let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                            els[m] += q.ch[m] * r2.sqrt();
                        }
                    }
                    if let Some(q) = &sc_tail[s] {
                        let (dx0, dy0, dz0) = (xw0[0] - q.qx, xw0[1] - q.qy, xw0[2] - q.qz);
                        let (dx1, dy1, dz1) = (xw1[0] - q.qx, xw1[1] - q.qy, xw1[2] - q.qz);
                        let (dx2, dy2, dz2) = (xw2[0] - q.qx, xw2[1] - q.qy, xw2[2] - q.qz);
                        let rr0 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                        let r_0 = (1.0 / rr0).sqrt();
                        let r_1 = (1.0 / (dx1 * dx1 + dy1 * dy1 + dz1 * dz1)).sqrt();
                        let r_2 = (1.0 / (dx2 * dx2 + dy2 * dy2 + dz2 * dz2)).sqrt();
                        let rr3 = rr0 * rr0 * rr0;
                        let r6 = 1.0 / (rr3 + q.so);
                        let vel0 = q.co * r_0;
                        let va = q.ao * r6 * r6;
                        let vb = q.bo * r6;
                        el_rem[s] += vel0 + q.ch * (r_1 + r_2);
                        vdw_rem[s] += va - vb;
                    }

                    el2[s] = els;
                    vdw2[s] = vdws;
                }
            }

            for s in 0..ns {
                tot[s].0 += el2[s][0] + el2[s][1] + el_rem[s];
                tot[s].1 += vdw2[s][0] + vdw2[s][1] + vdw_rem[s];
            }
        }
        tot
    }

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
        if let Some(nl) = &qp.nonlinear {
            assert!(qbox.is_none(), "nonlinear softcore is sphere-only");
            return nl.qw_energy(qp, sp, self, list, lambdas, x, d);
        }
        if sp.geometric {
            self.qw_geometric(sp, qp, list, qbox, lambdas, x, d)
        } else {
            self.qw_arithmetic(qp, list, qbox, lambdas, x, d)
        }
    }

    /// `nonbon2_qw`.
    fn qw_arithmetic(
        &self,
        qp: &QPairs,
        list: &[usize],
        qbox: Option<(&PbcBox, usize)>,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        let mut eq = vec![(0.0, 0.0); lambdas.len()];
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        for &j in list {
            let shift = Self::q_shift(qbox, x, j);
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                let dx = Self::qw_vectors(x, i, j, shift);
                let dv = self.qw_terms(qp, iq, lambdas, &dx, |s, t| {
                    eq[s].0 = eq[s].0 + t[0] + t[1] + t[2];
                    eq[s].1 = eq[s].1 + t[3] + t[4] + t[5] - t[6] - t[7] - t[8];
                });
                Self::qw_gradient(d, i, j, dv, &dx);
            }
        }
        eq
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

    /// `nonbond_ww_spc` or `nonbond_3atomsolvent`.
    // Kept out of line: inlined into `ww_energy_range` the hot loop costs
    // about 4% more instructions (docs/refactor-simplify.md, S3).
    #[inline(never)]
    fn ww_geometric_range(
        &self,
        sp: &SolutePairs,
        list: &[Option<usize>],
        pbc: Option<&PbcBox>,
        block: (usize, usize, usize),
        x: &[f64],
        d: &mut [f64],
    ) -> (f64, f64) {
        let ns = self.nat_solute;
        let three_atom = self.three_atom;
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
                sp.mixed(ti as u32, tj as u32, sp.ljcod[ti][tj])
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

    /// `nonbond_qw_spc` or `nonbond_qw_3atom`, standard soft-core path.
    #[allow(clippy::too_many_arguments)]
    fn qw_geometric(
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
        let three_atom = self.three_atom;
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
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
                let dx = Self::qw_vectors(x, i, j, shift);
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
                let mut va = [0.0; 3];
                let mut vb = [0.0; 3];
                if !qp.qvdw_flag {
                    for b in 0..nlj {
                        let r6 = 1.0 / r6_hc[b];
                        let [a, bb, _] = qp.water_params(iq, 0)[b];
                        va[b] = a * r6 * r6;
                        vb[b] = bb * r6;
                    }
                }
                let mut dv = [0.0; 3];
                for (s, &lambda) in lambdas.iter().enumerate() {
                    let mut r6_sc = r6_hc;
                    if qp.qvdw_flag {
                        let params = qp.water_params(iq, s);
                        for b in 0..nlj {
                            let [a, bb, sc] = params[b];
                            r6_sc[b] = r6_hc[b] + sc;
                            va[b] = a / (r6_sc[b] * r6_sc[b]);
                            vb[b] = bb / r6_sc[b];
                        }
                    }
                    let qs = qp.state(iq, s).crg;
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
                Self::qw_gradient(d, i, j, dv, &dx);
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
