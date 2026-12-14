//! Fast-mode nonlinear soft-core kernels (docs/perf-softcore.md, S3/S4).
//!
//! The exact kernels in the parent module evaluate every Q atom in every
//! state, pair by pair, through the general soft-core functions. These
//! kernels compute the same terms with three changes that only alter the
//! rounding and the order of the sums:
//!
//! - Q atoms that are dummies in a state (no charge, no LJ) are not
//!   visited in that state (their terms are exactly zero).
//! - Four Q atoms at a time for solute (two for O/H1/H2 on the scalar
//!   water path), with local gradients in lane order and the partner shared
//!   across lanes. AVX Q–water instead broadcasts each Q atom across four
//!   waters and reuses their packed sites.
//! - Gapsys: outside both soft radii only plain LJ and Coulomb are needed;
//!   AVX solute tiles blend the interior quadratic potentials per lane.
//!   Beutler uses positive softened denominators throughout. Singular
//!   tiles use the scalar overlap and contact-energy handling.
//!
//! The radii are the exact kernels' table path (`general == false`); the
//! direct foreign evaluation (`general`) keeps the exact kernels.

#[cfg(target_arch = "x86_64")]
pub(super) mod qw_avx;

use super::{Nonlinear, SoftcoreMethod, overlap_die, pow6};
use crate::nonbonded::SolutePairs;
use crate::qnonbonded::{QEnergies, QPPair, QPairs};

/// A Q atom that is not a dummy in one state.
#[derive(Debug, Clone, Copy)]
pub(super) struct QpAtom {
    /// Atom index.
    i: usize,
    /// Charge (single precision, as the exact kernel multiplies it).
    crg: f32,
    /// `|q_i| / sqrt(cc)`, for the Gapsys Coulomb radius.
    qi_abs: f64,
    /// Coulomb radius factor: `q_factor` if soft-core is enabled for the
    /// atom in this state, else 0 (no soft core).
    qf: f64,
}

/// Four non-dummy Q atoms, repacked once per force block.
struct Q4 {
    x: [[f64; 4]; 3],
    crg: [f32; 4],
    qi_abs: [f64; 4],
    qf: [f64; 4],
}

impl Q4 {
    fn new(q: &[QpAtom; 4], xc: &[[f64; 3]]) -> Self {
        Self {
            x: std::array::from_fn(|k| q.map(|a| xc[a.i][k])),
            crg: q.map(|a| a.crg),
            qi_abs: q.map(|a| a.qi_abs),
            qf: q.map(|a| a.qf),
        }
    }
}

#[derive(Clone, Copy)]
struct Partner {
    xj: [f64; 3],
    cj: f32,
    qj_abs: f64,
    sigma_q: f64,
}

/// Per state: the Q atoms that are not dummies and, per topology type of
/// the partner, `[c12, c6, r_lj, aux]` for each of them (`aux` = `r_lj²`
/// for Gapsys, `r_lj⁶` for Beutler), indexed `jt * n + p`.
#[derive(Debug, Clone, Default)]
pub(super) struct QpState {
    atoms: Vec<QpAtom>,
    /// Q-atom index (`iq`) of each entry of `atoms` (NEQ refresh only).
    active: Vec<usize>,
    lj: Vec<[f64; 4]>,
    /// The same, four Q atoms per entry, lanes contiguous (quartets of
    /// `atoms`, without the tail), indexed `jt * (n / 4) + c`.
    lj4: Vec<Lj4>,
    max_rlj: f64,
    max_qf: f64,
    max_qi_abs: f64,
}

/// `[c12, c6, r_lj, aux]` of four Q atoms, one array per field.
#[derive(Debug, Clone, Copy, Default)]
struct Lj4 {
    c12: [f64; 4],
    c6: [f64; 4],
    rlj: [f64; 4],
    aux: [f64; 4],
}

impl Lj4 {
    fn new(tile: &[[f64; 4]; 4]) -> Self {
        Self {
            c12: tile.map(|v| v[0]),
            c6: tile.map(|v| v[1]),
            rlj: tile.map(|v| v[2]),
            aux: tile.map(|v| v[3]),
        }
    }
}

/// Fast-mode Q–ordinary tables, built once with the start-up radii.
#[derive(Debug, Clone, Default)]
pub(super) struct FastQp {
    states: Vec<QpState>,
    /// Partner types whose LJ code with every Q atom is 1 (others, code 2,
    /// go to the exact kernel, which refuses them).
    type_ok: Vec<bool>,
}

impl FastQp {
    pub(super) fn new(nl: &Nonlinear, qp: &QPairs, sp: &SolutePairs) -> FastQp {
        let nqat = qp.iqseq.len();
        let natyps = nl.natyps;
        let beutler = nl.method.beutler();
        let mut states = Vec::with_capacity(nl.nstates);
        for s in 0..nl.nstates {
            let dummy = |iq: usize| {
                qp.qcrg[iq][s] == 0.0
                    && (0..natyps).all(|jt| {
                        let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                        c12 == 0.0 && c6 == 0.0
                    })
            };
            let active: Vec<usize> = (0..nqat).filter(|&iq| !dummy(iq)).collect();
            let atoms: Vec<QpAtom> = active
                .iter()
                .map(|&iq| QpAtom {
                    i: qp.iqseq[iq],
                    crg: qp.qcrg[iq][s],
                    qi_abs: (f64::from(qp.qcrg[iq][s]) / nl.sqrt_cc).abs(),
                    qf: if nl.enabled[iq][s] {
                        nl.q_factor(iq, s)
                    } else {
                        0.0
                    },
                })
                .collect();
            let mut max_qf = 0.0f64;
            let mut max_qi_abs = 0.0f64;
            for a in &atoms {
                max_qf = max_qf.max(a.qf);
                max_qi_abs = max_qi_abs.max(a.qi_abs);
            }
            let mut max_rlj = 0.0f64;
            let mut lj = Vec::with_capacity(natyps * active.len());
            for jt in 0..natyps {
                for &iq in &active {
                    let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                    let rlj = if nl.enabled[iq][s] {
                        nl.rsc_table(iq, jt, s)
                    } else {
                        0.0
                    };
                    max_rlj = max_rlj.max(rlj);
                    let aux = if beutler { pow6(rlj) } else { rlj * rlj };
                    lj.push([c12, c6, rlj, aux]);
                }
            }
            let n = active.len();
            let mut lj4 = Vec::with_capacity(natyps * (n / 4));
            for jt in 0..natyps {
                for tile in lj[jt * n..(jt + 1) * n].as_chunks::<4>().0 {
                    lj4.push(Lj4::new(tile));
                }
            }
            states.push(QpState {
                atoms,
                active,
                lj,
                lj4,
                max_rlj,
                max_qf,
                max_qi_abs,
            });
        }
        let type_ok = (0..natyps)
            .map(|jt| (0..nqat).all(|iq| sp.ljcod[jt][sp.iac[qp.iqseq[iq]]] == 1))
            .collect();
        FastQp { states, type_ok }
    }
}

impl FastQp {
    /// NEQ: the radii (`qf`, `r_lj`, `aux`) from `nl`'s current tables, in
    /// place; the rest (atoms, `c12`, `c6`, layout) does not depend on λ.
    /// The values equal those [`FastQp::new`] would build from the same
    /// tables.
    pub(super) fn refresh(&mut self, nl: &Nonlinear) {
        let beutler = nl.method.beutler();
        let natyps = nl.natyps;
        for (s, st) in self.states.iter_mut().enumerate() {
            let n = st.atoms.len();
            let mut max_qf = 0.0f64;
            let mut max_rlj = 0.0f64;
            for (p, &iq) in st.active.iter().enumerate() {
                let on = nl.enabled[iq][s];
                let qf = if on { nl.q_factor(iq, s) } else { 0.0 };
                st.atoms[p].qf = qf;
                max_qf = max_qf.max(qf);
                for jt in 0..natyps {
                    let rlj = if on { nl.rsc_table(iq, jt, s) } else { 0.0 };
                    max_rlj = max_rlj.max(rlj);
                    let e = &mut st.lj[jt * n + p];
                    e[2] = rlj;
                    e[3] = if beutler { pow6(rlj) } else { rlj * rlj };
                }
            }
            st.max_qf = max_qf;
            st.max_rlj = max_rlj;
            let nc = n / 4;
            for jt in 0..natyps {
                for (c, tile) in st.lj[jt * n..(jt + 1) * n]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .enumerate()
                {
                    st.lj4[jt * nc + c] = Lj4::new(tile);
                }
            }
        }
    }
}

/// One pair through the general soft-core functions, with the exact
/// kernel's overlap check: `(V_el, V_lj, dv)`, `dv` already λ-weighted.
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn pair_general(
    method: &SoftcoreMethod,
    c12: f64,
    c6: f64,
    rlj: f64,
    qq: f64,
    rq: f64,
    rr: f64,
    lam: f64,
) -> (f64, f64, f64) {
    let (va, dv_lj, ov_lj) = method.eval_lj(c12, c6, rlj, rr);
    let (vel, dv_el, ov_q) = method.eval_coulomb(qq, rq, rr);
    if (ov_lj || ov_q) && lam > 1.0e-12 && (c12 != 0.0 || c6 != 0.0 || qq != 0.0) {
        overlap_die("Q-protein");
    }
    (vel, va, (dv_lj + dv_el) * lam)
}

// The fast inner kernels use a single weight for both forces and exact
// overlap checks. If REST2 would move an active state across the overlap
// threshold, keep the physical lambda and the force scale separate in the
// general kernel. This only happens at near-zero state weights.
fn needs_unscaled_overlap_check(lambdas: &[f64], rest_half: f64) -> bool {
    rest_half != 1.0 && lambdas.iter().any(|&l| l > 1e-12 && l * rest_half <= 1e-12)
}

impl Nonlinear {
    /// Whether the fast Q–ordinary kernel takes partner type `jt`.
    pub(crate) fn fast_qp_type_ok(&self, jt: usize) -> bool {
        self.fast_qp.type_ok[jt]
    }

    /// Fast-mode `nonbon2_qp_nonlinear` for the ordinary force call
    /// (`general == false`; the caller checks). Full non-1-4 runs of
    /// `list` (one solute atom against all Q atoms, in order) are computed
    /// here; partial runs at block edges, 1-4 partners and partner types
    /// with another LJ code go to the exact kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energy_fast(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        list: &[QPPair],
        has_q14: &[bool],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        self.qp_energy_fast_rest(qp, sp, list, has_q14, lambdas, 1.0, x, d, eq);
    }

    /// REST2-aware [`Self::qp_energy_fast`]: scales Q–P forces by `rest_half`
    /// (per-state energies stay raw).
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energy_fast_rest(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        list: &[QPPair],
        has_q14: &[bool],
        lambdas: &[f64],
        rest_half: f64,
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        if needs_unscaled_overlap_check(lambdas, rest_half) {
            return self.qp_energy_rest(qp, sp, list, lambdas, rest_half, x, d, eq);
        }
        if self.method.beutler() {
            self.qp_fast_impl::<true, true>(qp, sp, list, has_q14, lambdas, rest_half, x, d, eq);
        } else {
            self.qp_fast_impl::<false, true>(qp, sp, list, has_q14, lambdas, rest_half, x, d, eq);
        }
    }

    /// Energy-only fast-mode `nonbon2_qp_nonlinear`: skips all gradient
    /// calculation and writes while keeping the exact energy summation order
    /// (bit-identical to [`Self::qp_energy_fast`]).
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energies_only_fast(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        list: &[QPPair],
        has_q14: &[bool],
        lambdas: &[f64],
        x: &[f64],
        eq: &mut [QEnergies],
    ) {
        let mut empty = [];
        if self.method.beutler() {
            self.qp_fast_impl::<true, false>(
                qp, sp, list, has_q14, lambdas, 1.0, x, &mut empty, eq,
            );
        } else {
            self.qp_fast_impl::<false, false>(
                qp, sp, list, has_q14, lambdas, 1.0, x, &mut empty, eq,
            );
        }
    }

    /// Energy-only fast-mode `nonbon2_qp_nonlinear` across all `nb` parallel
    /// blocks, hoisting Q-atom AoSoA packing and per-state AABB bounds once per
    /// step while preserving the exact per-block summation order (bit-identical
    /// to calling [`Self::qp_energies_only_fast`] on each block `0..nb`).
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energies_only_fast_blocks(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        full_list: &[QPPair],
        nb: usize,
        has_q14: &[bool],
        lambdas: &[f64],
        x: &[f64],
        eq: &mut [QEnergies],
    ) {
        if self.method.beutler() {
            for k in 0..nb {
                let mut o_q = [QEnergies::default(); 2];
                let range = crate::par::block_range(full_list.len(), k);
                self.qp_energies_only_fast(
                    qp,
                    sp,
                    &full_list[range],
                    has_q14,
                    lambdas,
                    x,
                    &mut o_q[..self.nstates],
                );
                for st in 0..self.nstates {
                    eq[st].qp_el += o_q[st].qp_el;
                    eq[st].qp_vdw += o_q[st].qp_vdw;
                }
            }
            return;
        }
        let nqat = qp.iqseq.len();
        if nqat == 0 || full_list.is_empty() {
            return;
        }
        let ns = self.nstates;
        let sigma_q = match self.method {
            crate::fep::SoftcoreMethod::Gapsys { sigma_q, .. } => sigma_q,
            _ => 0.0,
        };
        let fq = &self.fast_qp;
        let xc = x.as_chunks::<3>().0;
        let packed: Vec<Vec<Q4>> = fq
            .states
            .iter()
            .map(|st| {
                st.atoms
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|q| Q4::new(q, xc))
                    .collect()
            })
            .collect();
        let aabbs: Vec<([f64; 3], [f64; 3])> = fq
            .states
            .iter()
            .map(|st| {
                let mut lo = [f64::INFINITY; 3];
                let mut hi = [f64::NEG_INFINITY; 3];
                for a in &st.atoms {
                    let p = xc[a.i];
                    for c in 0..3 {
                        lo[c] = lo[c].min(p[c]);
                        hi[c] = hi[c].max(p[c]);
                    }
                }
                (lo, hi)
            })
            .collect();
        let mut fallback_d = Vec::new();
        let mut empty_dq: Vec<Vec<[[f64; 4]; 3]>> = vec![Vec::new(); ns];
        let mut dq_tail = vec![[[0.0f64; 3]; 3]; ns];
        for k in 0..nb {
            let list = &full_list[crate::par::block_range(full_list.len(), k)];
            if list.is_empty() {
                continue;
            }
            let mut o_q = [QEnergies::default(); 2];
            let mut el4 = vec![[0.0f64; 4]; ns];
            let mut vdw4 = vec![[0.0f64; 4]; ns];
            let mut idx = 0;
            while idx < list.len() {
                let j = list[idx].j;
                let jt = sp.iac[j];
                let full = idx + nqat <= list.len()
                    && list[idx].iq == 0
                    && list[idx + nqat - 1].j == j
                    && list[idx + nqat - 1].iq == nqat - 1
                    && !has_q14[j]
                    && fq.type_ok[jt];
                if !full {
                    let mut end = idx + 1;
                    while end < list.len() && list[end].j == j {
                        end += 1;
                    }
                    if fallback_d.len() < x.len() {
                        fallback_d.resize(x.len(), 0.0);
                    }
                    self.qp_energy(
                        qp,
                        sp,
                        &list[idx..end],
                        lambdas,
                        x,
                        &mut fallback_d,
                        &mut o_q[..ns],
                    );
                    idx = end;
                    continue;
                }
                let xj = xc[j];
                let cj = sp.atoms[j].crg;
                let qj_abs = (f64::from(cj) / self.sqrt_cc).abs();
                let partner = Partner {
                    xj,
                    cj,
                    qj_abs,
                    sigma_q,
                };
                let mut dj = [[0.0f64; 4]; 3];
                for s in 0..ns {
                    let st = &fq.states[s];
                    let nc = packed[s].len();
                    let rows = &st.lj4[jt * nc..(jt + 1) * nc];
                    let start = 4 * nc;
                    let n = st.atoms.len();
                    let (lo, hi) = aabbs[s];
                    let dx = (lo[0] - xj[0]).max(0.0).max(xj[0] - hi[0]);
                    let dy = (lo[1] - xj[1]).max(0.0).max(xj[1] - hi[1]);
                    let dz = (lo[2] - xj[2]).max(0.0).max(xj[2] - hi[2]);
                    let d2_box = dx * dx + dy * dy + dz * dz;
                    let max_rq = st.max_qf * (1.0 + sigma_q * (st.max_qi_abs * qj_abs));
                    let bound = st.max_rlj.max(max_rq);
                    let safe_bound2 = (bound * bound) * (1.0 + 1.0e-6);
                    if d2_box > 1.0e-12 && d2_box >= safe_bound2 {
                        qp_row_gapsys_plain_energy(
                            &packed[s],
                            rows,
                            &st.atoms[start..],
                            &st.lj[jt * n + start..(jt + 1) * n],
                            xc,
                            xj,
                            cj,
                            &mut el4[s],
                            &mut vdw4[s],
                        );
                    } else {
                        qp_row::<false, false>(
                            &self.method,
                            &packed[s],
                            rows,
                            &mut empty_dq[s],
                            &st.atoms[start..],
                            &st.lj[jt * n + start..(jt + 1) * n],
                            xc,
                            &mut dq_tail[s],
                            partner,
                            lambdas[s],
                            &mut el4[s],
                            &mut vdw4[s],
                            &mut dj,
                        );
                    }
                }
                idx += nqat;
            }
            for s in 0..ns {
                o_q[s].qp_el += el4[s].iter().sum::<f64>();
                o_q[s].qp_vdw += vdw4[s].iter().sum::<f64>();
                eq[s].qp_el += o_q[s].qp_el;
                eq[s].qp_vdw += o_q[s].qp_vdw;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn qp_fast_impl<const BEUTLER: bool, const GRAD: bool>(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        list: &[QPPair],
        has_q14: &[bool],
        lambdas: &[f64],
        rest_half: f64,
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        let nqat = qp.iqseq.len();
        if nqat == 0 || list.is_empty() {
            return;
        }
        let ns = self.nstates;
        let sigma_q = match self.method {
            crate::fep::SoftcoreMethod::Gapsys { sigma_q, .. } => sigma_q,
            _ => 0.0,
        };
        let fq = &self.fast_qp;
        let xc = x.as_chunks::<3>().0;
        let packed: Vec<Vec<Q4>> = fq
            .states
            .iter()
            .map(|st| {
                st.atoms
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|q| Q4::new(q, xc))
                    .collect()
            })
            .collect();
        let mut dq: Vec<Vec<[[f64; 4]; 3]>> = if GRAD {
            packed
                .iter()
                .map(|p| vec![[[0.0; 4]; 3]; p.len()])
                .collect()
        } else {
            vec![Vec::new(); ns]
        };
        let mut dq_tail = vec![[[0.0f64; 3]; 3]; ns];
        let mut el4 = vec![[0.0f64; 4]; ns];
        let mut vdw4 = vec![[0.0f64; 4]; ns];
        let mut fallback_d = Vec::new();
        let mut idx = 0;
        while idx < list.len() {
            let j = list[idx].j;
            let jt = sp.iac[j];
            let full = idx + nqat <= list.len()
                && list[idx].iq == 0
                && list[idx + nqat - 1].j == j
                && list[idx + nqat - 1].iq == nqat - 1
                && !has_q14[j]
                && fq.type_ok[jt];
            if !full {
                let mut end = idx + 1;
                while end < list.len() && list[end].j == j {
                    end += 1;
                }
                if GRAD {
                    self.qp_energy_rest(qp, sp, &list[idx..end], lambdas, rest_half, x, d, eq);
                } else {
                    if fallback_d.len() < x.len() {
                        fallback_d.resize(x.len(), 0.0);
                    }
                    self.qp_energy(qp, sp, &list[idx..end], lambdas, x, &mut fallback_d, eq);
                }
                idx = end;
                continue;
            }
            let xj = xc[j];
            let cj = sp.atoms[j].crg;
            let qj_abs = (f64::from(cj) / self.sqrt_cc).abs();
            let partner = Partner {
                xj,
                cj,
                qj_abs,
                sigma_q,
            };
            let mut dj = [[0.0f64; 4]; 3];
            for s in 0..ns {
                let lam = if rest_half == 1.0 {
                    lambdas[s]
                } else {
                    lambdas[s] * rest_half
                };
                let st = &fq.states[s];
                let nc = packed[s].len();
                let rows = &st.lj4[jt * nc..(jt + 1) * nc];
                let start = 4 * nc;
                let n = st.atoms.len();
                qp_row::<BEUTLER, GRAD>(
                    &self.method,
                    &packed[s],
                    rows,
                    &mut dq[s],
                    &st.atoms[start..],
                    &st.lj[jt * n + start..(jt + 1) * n],
                    xc,
                    &mut dq_tail[s],
                    partner,
                    lam,
                    &mut el4[s],
                    &mut vdw4[s],
                    &mut dj,
                );
            }
            if GRAD {
                let dc = d.as_chunks_mut::<3>().0;
                for k in 0..3 {
                    dc[j][k] += dj[k].iter().sum::<f64>();
                }
            }
            idx += nqat;
        }
        for (s, st) in fq.states.iter().enumerate() {
            if GRAD {
                let dc = d.as_chunks_mut::<3>().0;
                for (tile, g) in st.atoms.as_chunks::<4>().0.iter().zip(&dq[s]) {
                    for (m, a) in tile.iter().enumerate() {
                        for (dst, v) in dc[a.i].iter_mut().zip(g) {
                            *dst += v[m];
                        }
                    }
                }
                for (m, a) in st.atoms.as_chunks::<4>().1.iter().enumerate() {
                    for (dst, v) in dc[a.i].iter_mut().zip(dq_tail[s][m]) {
                        *dst += v;
                    }
                }
            }
            eq[s].qp_el += el4[s].iter().sum::<f64>();
            eq[s].qp_vdw += vdw4[s].iter().sum::<f64>();
        }
    }
}

/// Branchless plain energy-only Gapsys Q–ordinary row for a solute partner
/// provably outside every Q atom's LJ and Coulomb soft-core radius in state `s`
/// (verified via Q-region AABB). Preserves exact bit-identical arithmetic and
/// 4-lane summation order with `qp_row::<false, false>`.
#[allow(clippy::too_many_arguments)]
fn qp_row_gapsys_plain_energy(
    packed: &[Q4],
    rows: &[Lj4],
    tail: &[QpAtom],
    tail_lj: &[[f64; 4]],
    xc: &[[f64; 3]],
    xj: [f64; 3],
    cj: f32,
    els: &mut [f64; 4],
    vdws: &mut [f64; 4],
) {
    for (q, l) in packed.iter().zip(rows) {
        for m in 0..4 {
            let dx0 = xj[0] - q.x[0][m];
            let dx1 = xj[1] - q.x[1][m];
            let dx2 = xj[2] - q.x[2][m];
            let rr = dx0 * dx0 + dx1 * dx1 + dx2 * dx2;
            let r2 = 1.0 / rr;
            let r = r2.sqrt();
            let vel = f64::from(q.crg[m] * cj) * r;
            let r6 = r2 * r2 * r2;
            let va = l.c12[m] * r6 * r6;
            let vb = l.c6[m] * r6;
            els[m] += vel;
            vdws[m] += va - vb;
        }
    }
    for (a, l) in tail.iter().zip(tail_lj) {
        let dx0 = xj[0] - xc[a.i][0];
        let dx1 = xj[1] - xc[a.i][1];
        let dx2 = xj[2] - xc[a.i][2];
        let rr = dx0 * dx0 + dx1 * dx1 + dx2 * dx2;
        let r2 = 1.0 / rr;
        let r = r2.sqrt();
        let vel = f64::from(a.crg * cj) * r;
        let r6 = r2 * r2 * r2;
        let va = l[0] * r6 * r6;
        let vb = l[1] * r6;
        els[0] += vel;
        vdws[0] += va - vb;
    }
}

#[allow(clippy::too_many_arguments)]
fn qp_row<const BEUTLER: bool, const GRAD: bool>(
    method: &SoftcoreMethod,
    packed: &[Q4],
    rows: &[Lj4],
    dq: &mut [[[f64; 4]; 3]],
    tail: &[QpAtom],
    tail_lj: &[[f64; 4]],
    xc: &[[f64; 3]],
    dq_tail: &mut [[f64; 3]; 3],
    partner: Partner,
    lam: f64,
    els: &mut [f64; 4],
    vdws: &mut [f64; 4],
    dj: &mut [[f64; 4]; 3],
) {
    if !packed.is_empty() {
        qp_tiles::<BEUTLER, GRAD>(method, packed, rows, dq, partner, lam, els, vdws, dj);
    }
    let Partner {
        xj,
        cj,
        qj_abs,
        sigma_q,
    } = partner;
    for ((a, l), g) in tail.iter().zip(tail_lj).zip(dq_tail) {
        let dx: [_; 3] = std::array::from_fn(|k| xj[k] - xc[a.i][k]);
        let rr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
        let qq = f64::from(a.crg * cj);
        let rq = if BEUTLER {
            a.qf
        } else {
            a.qf * (1.0 + sigma_q * (a.qi_abs * qj_abs))
        };
        let site = [l[0], l[1], l[2], l[3], qq, rq];
        let (vel, vlj, dv) = scalar_site::<BEUTLER>(method, &site, rr, lam);
        els[0] += vel;
        vdws[0] += vlj;
        if GRAD {
            for k in 0..3 {
                let f = dv * dx[k];
                g[k] -= f;
                dj[k][0] += f;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn qp_tiles<const BEUTLER: bool, const GRAD: bool>(
    method: &SoftcoreMethod,
    packed: &[Q4],
    rows: &[Lj4],
    dq: &mut [[[f64; 4]; 3]],
    partner: Partner,
    lam: f64,
    els: &mut [f64; 4],
    vdws: &mut [f64; 4],
    dj: &mut [[f64; 4]; 3],
) {
    #[cfg(target_arch = "x86_64")]
    if GRAD && std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: CPU and OS support AVX, including the stores in qp_tiles_avx4.
        #[allow(unsafe_code)]
        return unsafe {
            qp_tiles_avx4::<BEUTLER>(method, packed, rows, dq, partner, lam, els, vdws, dj)
        };
    }
    let Partner {
        xj,
        cj,
        qj_abs,
        sigma_q,
    } = partner;
    for (ti, (q, l)) in packed.iter().zip(rows).enumerate() {
        for m in 0..4 {
            let dx: [_; 3] = std::array::from_fn(|k| xj[k] - q.x[k][m]);
            let rr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            let qq = f64::from(q.crg[m] * cj);
            let rq = if BEUTLER {
                q.qf[m]
            } else {
                q.qf[m] * (1.0 + sigma_q * (q.qi_abs[m] * qj_abs))
            };
            let site = [l.c12[m], l.c6[m], l.rlj[m], l.aux[m], qq, rq];
            let (vel, vlj, dv) = scalar_site::<BEUTLER>(method, &site, rr, lam);
            els[m] += vel;
            vdws[m] += vlj;
            if GRAD {
                let g = &mut dq[ti];
                for k in 0..3 {
                    let f = dv * dx[k];
                    g[k][m] -= f;
                    dj[k][m] += f;
                }
            }
        }
    }
}

/// One partner and state; sums stay in lane order until all partners are done.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[allow(clippy::too_many_arguments)]
fn qp_tiles_avx4<const BEUTLER: bool>(
    method: &SoftcoreMethod,
    packed: &[Q4],
    rows: &[Lj4],
    dq: &mut [[[f64; 4]; 3]],
    partner: Partner,
    lam: f64,
    els: &mut [f64; 4],
    vdws: &mut [f64; 4],
    dj: &mut [[f64; 4]; 3],
) {
    use std::arch::x86_64::{
        __m256d, _CMP_GT_OQ, _CMP_LT_OQ, _mm_mul_ps, _mm_set1_ps, _mm_setr_ps,
        _mm256_add_pd as add, _mm256_and_pd, _mm256_blendv_pd as blend, _mm256_cmp_pd,
        _mm256_cvtps_pd, _mm256_div_pd as div, _mm256_movemask_pd as bits, _mm256_mul_pd as mul,
        _mm256_or_pd, _mm256_set1_pd as splat, _mm256_setr_pd, _mm256_sqrt_pd as sqrt,
        _mm256_storeu_pd, _mm256_sub_pd as sub,
    };
    let pack = |[a, b, c, d]: [f64; 4]| _mm256_setr_pd(a, b, c, d);
    let unpack = |v: __m256d| {
        let mut a = [0.0; 4];
        // SAFETY: four writable f64 slots, no vector alignment required.
        #[allow(unsafe_code)]
        unsafe {
            _mm256_storeu_pd(a.as_mut_ptr(), v);
        }
        a
    };
    let one = splat(1.0);
    let zero = splat(0.0);
    let mut el = pack(*els);
    let mut vdw = pack(*vdws);
    let mut fj = dj.map(pack);
    let Partner {
        xj,
        cj,
        qj_abs,
        sigma_q,
    } = partner;
    for ((q, l), g) in packed.iter().zip(rows).zip(dq) {
        let dx: [_; 3] = std::array::from_fn(|k| sub(splat(xj[k]), pack(q.x[k])));
        let [xx, yy, zz] = dx.map(|v| mul(v, v));
        let rr = add(add(xx, yy), zz);
        let [a, b, c, d] = q.crg;
        let qq = _mm256_cvtps_pd(_mm_mul_ps(_mm_setr_ps(a, b, c, d), _mm_set1_ps(cj)));
        let rq = if BEUTLER {
            pack(q.qf)
        } else {
            mul(
                pack(q.qf),
                add(one, mul(splat(sigma_q), mul(pack(q.qi_abs), splat(qj_abs)))),
            )
        };
        let rq2 = mul(rq, rq);
        let rr2 = mul(rr, rr);
        let den_lj = add(mul(rr2, rr), pack(l.aux));
        let den_q = add(rr, rq2);
        let valid = if BEUTLER {
            _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(den_lj, zero),
                _mm256_cmp_pd::<_CMP_GT_OQ>(den_q, zero),
            )
        } else {
            _mm256_cmp_pd::<_CMP_GT_OQ>(rr, zero)
        };
        let c12 = pack(l.c12);
        let c6 = pack(l.c6);
        let (vel, vlj, dv) = if bits(valid) != 15 {
            // Exact contacts have special energy/overlap semantics, even
            // when lambda is zero. Do not accumulate a singular reciprocal.
            let (rr, qq, rq) = (unpack(rr), unpack(qq), unpack(rq));
            let t: [_; 4] = std::array::from_fn(|i| {
                pair_general(
                    method, l.c12[i], l.c6[i], l.rlj[i], qq[i], rq[i], rr[i], lam,
                )
            });
            (
                pack(t.map(|v| v.0)),
                pack(t.map(|v| v.1)),
                pack(t.map(|v| v.2)),
            )
        } else if BEUTLER {
            let iq = div(one, den_q);
            let vel = mul(qq, sqrt(iq));
            let inv = div(one, den_lj);
            let va = mul(mul(c12, inv), inv);
            let vb = mul(c6, inv);
            let lj_d = mul(
                mul(sub(mul(splat(6.0), vb), mul(splat(12.0), va)), rr2),
                inv,
            );
            (vel, sub(va, vb), mul(sub(lj_d, mul(vel, iq)), splat(lam)))
        } else {
            let inv2 = div(one, rr);
            let inv6 = mul(mul(inv2, inv2), inv2);
            let va = mul(mul(c12, inv6), inv6);
            let vb = mul(c6, inv6);
            let mut vel = mul(qq, sqrt(inv2));
            let mut vlj = sub(va, vb);
            let mut lj_d = mul(sub(mul(splat(6.0), vb), mul(splat(12.0), va)), inv2);
            let mut q_d = mul(sub(zero, vel), inv2);
            let inside = _mm256_or_pd(
                _mm256_cmp_pd::<_CMP_LT_OQ>(rr, pack(l.aux)),
                _mm256_cmp_pd::<_CMP_LT_OQ>(rr, rq2),
            );
            if bits(inside) != 0 {
                // Match the general functions' strict sqrt(rr) < radius
                // at the actual switch. Evaluate coefficients only with a
                // positive radius, and blend before adding LJ and Coulomb.
                let r = sqrt(rr);
                let rlj = pack(l.rlj);
                let lj = _mm256_cmp_pd::<_CMP_LT_OQ>(r, rlj);
                let q = _mm256_cmp_pd::<_CMP_LT_OQ>(r, rq);
                let quadratic = |a, b, c| {
                    let v = add(sub(mul(a, rr), mul(b, r)), c);
                    let d = div(sub(mul(mul(splat(2.0), a), r), b), r);
                    (v, d)
                };
                if bits(lj) != 0 {
                    let inv = div(one, blend(one, rlj, lj));
                    let i2 = mul(inv, inv);
                    let i6 = mul(mul(i2, i2), i2);
                    let i12 = mul(i6, i6);
                    let term = |k, v, p| mul(mul(splat(k), v), p);
                    let (v, d) = quadratic(
                        sub(term(78.0, c12, mul(i12, i2)), term(21.0, c6, mul(i6, i2))),
                        sub(
                            term(168.0, c12, mul(i12, inv)),
                            term(48.0, c6, mul(i6, inv)),
                        ),
                        sub(term(91.0, c12, i12), term(28.0, c6, i6)),
                    );
                    vlj = blend(vlj, v, lj);
                    lj_d = blend(lj_d, d, lj);
                }
                if bits(q) != 0 {
                    let inv = div(one, blend(one, rq, q));
                    let i2 = mul(inv, inv);
                    let qq3 = mul(splat(3.0), qq);
                    let (v, d) = quadratic(mul(qq, mul(i2, inv)), mul(qq3, i2), mul(qq3, inv));
                    vel = blend(vel, v, q);
                    q_d = blend(q_d, d, q);
                }
            }
            (vel, vlj, mul(add(lj_d, q_d), splat(lam)))
        };
        el = add(el, vel);
        vdw = add(vdw, vlj);
        for k in 0..3 {
            let f = mul(dv, dx[k]);
            g[k] = unpack(sub(pack(g[k]), f));
            fj[k] = add(fj[k], f);
        }
    }
    *els = unpack(el);
    *vdws = unpack(vdw);
    *dj = fj.map(unpack);
}

/// Plain (outside soft-core radii for Gapsys, or positive-denominator Beutler)
/// scalar evaluation: `(V_el, V_lj, dv)`, `dv` λ-weighted.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn plain_scalar<const BEUTLER: bool, const LJ: bool>(
    c12: f64,
    c6: f64,
    aux: f64,
    qq: f64,
    rq2: f64,
    rr: f64,
    lam: f64,
) -> (f64, f64, f64) {
    if BEUTLER {
        let invq = 1.0 / (rr + rq2);
        let vel = qq * invq.sqrt();
        if !LJ {
            return (vel, 0.0, -vel * invq * lam);
        }
        let rr2 = rr * rr;
        let inv = 1.0 / (rr2 * rr + aux);
        let va = c12 * inv * inv;
        let vb = c6 * inv;
        (
            vel,
            va - vb,
            ((-12.0 * va + 6.0 * vb) * rr2 * inv - vel * invq) * lam,
        )
    } else {
        let r2 = 1.0 / rr;
        let r = r2.sqrt();
        let vel = qq * r;
        if !LJ {
            return (vel, 0.0, -vel * r2 * lam);
        }
        let r6 = r2 * r2 * r2;
        let va = c12 * r6 * r6;
        let vb = c6 * r6;
        (vel, va - vb, r2 * (-vel - (12.0 * va - 6.0 * vb)) * lam)
    }
}

/// One pair's parameters for the Q–protein plain path:
/// `c12, c6, r_lj, aux (r_lj² or r_lj⁶), qq, r_q`.
type Site = [f64; 6];

/// Scalar fallback and the 0–3 remaining Q atoms of an AVX row.
#[inline]
fn scalar_site<const BEUTLER: bool>(
    method: &SoftcoreMethod,
    p: &Site,
    rr: f64,
    lam: f64,
) -> (f64, f64, f64) {
    let rq2 = p[5] * p[5];
    let plain = if BEUTLER {
        (rr * rr * rr + p[3] > 0.0) & (rr + rq2 > 0.0)
    } else {
        (rr > 0.0) & (rr >= p[3]) & (rr >= rq2)
    };
    if plain {
        plain_scalar::<BEUTLER, true>(p[0], p[1], p[3], p[4], rq2, rr, lam)
    } else {
        pair_general(method, p[0], p[1], p[2], p[4], p[5], rr, lam)
    }
}

// ------------------------------------------------------------- Q–water (S3)

/// One water site of one Q atom in one state, packed for the tail atom:
/// `[c12, c6, r_lj, aux, qq, r_q, rq2]`.
/// - Gapsys: `aux = max(r_lj², r_q², f64::MIN_POSITIVE)` (or `max(r_q², f64::MIN_POSITIVE)` when `!LJ`).
/// - Beutler: `aux = r_lj⁶`, `rq2 = r_q²`.
#[derive(Debug, Clone, Copy)]
struct QwSite1 {
    c12: f64,
    c6: f64,
    rlj: f64,
    aux: f64,
    qq: f64,
    rq: f64,
    rq2: f64,
}

impl QwSite1 {
    fn new(w: &super::WaterSite, beutler: bool, has_lj: bool) -> Self {
        let rq2 = w.rq * w.rq;
        let aux = if beutler {
            pow6(w.rlj)
        } else if has_lj {
            (w.rlj * w.rlj).max(rq2).max(f64::MIN_POSITIVE)
        } else {
            rq2.max(f64::MIN_POSITIVE)
        };
        Self {
            c12: w.c12,
            c6: w.c6,
            rlj: w.rlj,
            aux,
            qq: w.qq,
            rq: w.rq,
            rq2,
        }
    }
}

/// Two Q atoms' water site parameters in 2-wide AoSoA layout (lanes contiguous).
#[derive(Debug, Clone, Copy)]
struct QwSite2 {
    c12: [f64; 2],
    c6: [f64; 2],
    rlj: [f64; 2],
    aux: [f64; 2],
    qq: [f64; 2],
    rq: [f64; 2],
    rq2: [f64; 2],
}

impl QwSite2 {
    fn from_pair(a: &QwSite1, b: &QwSite1) -> Self {
        Self {
            c12: [a.c12, b.c12],
            c6: [a.c6, b.c6],
            rlj: [a.rlj, b.rlj],
            aux: [a.aux, b.aux],
            qq: [a.qq, b.qq],
            rq: [a.rq, b.rq],
            rq2: [a.rq2, b.rq2],
        }
    }
}

/// A Q–water pair through the general functions with the exact kernel's
/// overlap check.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn water_general(
    method: &crate::fep::SoftcoreMethod,
    c12: f64,
    c6: f64,
    rlj: f64,
    qq: f64,
    rq: f64,
    rr: f64,
    lam: f64,
    oxygen: bool,
) -> (f64, f64, f64) {
    let (e_lj, dv_lj, ov_lj) = method.eval_lj(c12, c6, rlj, rr);
    let (e_el, dv_el, ov_q) = method.eval_coulomb(qq, rq, rr);
    if (ov_lj || ov_q) && lam > 1.0e-12 && (c12 != 0.0 || c6 != 0.0 || qq != 0.0) {
        overlap_die(if oxygen {
            "Q-water oxygen"
        } else {
            "Q-water hydrogen"
        });
    }
    (e_el, e_lj, (dv_lj + dv_el) * lam)
}

/// Cold two-lane fallback for one water site.
#[cold]
#[inline(never)]
#[allow(clippy::type_complexity)]
fn water_lanes_cold(
    nl: &Nonlinear,
    w: &QwSite2,
    rr: [f64; 2],
    lam: f64,
    oxygen: bool,
) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let mut vel = [0.0; 2];
    let mut vlj = [0.0; 2];
    let mut dv = [0.0; 2];
    for m in 0..2 {
        (vel[m], vlj[m], dv[m]) = water_general(
            &nl.method, w.c12[m], w.c6[m], w.rlj[m], w.qq[m], w.rq[m], rr[m], lam, oxygen,
        );
    }
    (vel, vlj, dv)
}

/// Two lanes of one water site: branchless plain path for both, falling back
/// to the general functions only if either lane is inside a soft-core radius
/// (Gapsys) or has a non-positive denominator (Beutler).
#[inline(always)]
#[allow(clippy::type_complexity)]
fn water_lanes_2<const BEUTLER: bool, const LJ: bool>(
    nl: &Nonlinear,
    w: &QwSite2,
    rr: [f64; 2],
    lam: f64,
    oxygen: bool,
) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let mut vel = [0.0; 2];
    let mut vlj = [0.0; 2];
    let mut dv = [0.0; 2];
    let mut ok = true;
    for m in 0..2 {
        if BEUTLER {
            ok &= if LJ {
                (rr[m] * rr[m] * rr[m] + w.aux[m] > 0.0) & (rr[m] + w.rq2[m] > 0.0)
            } else {
                rr[m] + w.rq2[m] > 0.0
            };
        } else {
            ok &= rr[m] >= w.aux[m];
        }
        (vel[m], vlj[m], dv[m]) =
            plain_scalar::<BEUTLER, LJ>(w.c12[m], w.c6[m], w.aux[m], w.qq[m], w.rq2[m], rr[m], lam);
    }
    if !ok {
        return water_lanes_cold(nl, w, rr, lam, oxygen);
    }
    (vel, vlj, dv)
}

/// Scalar evaluation for one site of an odd tail Q atom: inline plain path
/// outside `r_sc`, cold fallback otherwise.
#[inline(always)]
fn water_tail_site<const BEUTLER: bool, const LJ: bool>(
    nl: &Nonlinear,
    w: &QwSite1,
    rr: f64,
    lam: f64,
    oxygen: bool,
) -> (f64, f64, f64) {
    let ok = if BEUTLER {
        if LJ {
            (rr * rr * rr + w.aux > 0.0) & (rr + w.rq2 > 0.0)
        } else {
            rr + w.rq2 > 0.0
        }
    } else {
        rr >= w.aux
    };
    if ok {
        plain_scalar::<BEUTLER, LJ>(w.c12, w.c6, w.aux, w.qq, w.rq2, rr, lam)
    } else {
        water_general(&nl.method, w.c12, w.c6, w.rlj, w.qq, w.rq, rr, lam, oxygen)
    }
}

/// Per state: non-dummy Q atoms packed in 2-wide AoSoA oxygen/hydrogen pairs
/// plus an optional odd tail atom.
#[derive(Debug, Clone)]
struct QwState {
    // One Q atom per row, broadcast across four waters in the AVX kernel.
    #[cfg(target_arch = "x86_64")]
    rows: Vec<(usize, [QwSite1; 2])>,
    pair_atoms: Vec<[usize; 2]>,
    sites2: Vec<(QwSite2, QwSite2)>,
    tail: Option<(usize, QwSite1, QwSite1)>,
}

/// Per state: the Q atoms that are not dummies against water, with their
/// oxygen and hydrogen sites.
#[derive(Debug, Clone)]
pub(super) struct QwTables {
    /// The λ the radii were computed with (`water_params`).
    lambdas: Vec<f64>,
    states: Vec<QwState>,
    /// Some hydrogen site has LJ parameters (three-atom solvent models);
    /// else the hydrogen sites are Coulomb only.
    h_lj: bool,
}

impl QwTables {
    fn new(nl: &Nonlinear, qp: &QPairs, params: &[[super::WaterSite; 2]], lambdas: &[f64]) -> Self {
        let beutler = nl.method.beutler();
        let ns = nl.nstates;
        let h_lj = params.iter().any(|w| w[1].c12 != 0.0 || w[1].c6 != 0.0);
        let states = (0..ns)
            .map(|s| {
                let mut atoms = Vec::new();
                let mut o_sites = Vec::new();
                let mut h_sites = Vec::new();
                for (iq, &i) in qp.iqseq.iter().enumerate() {
                    let w = &params[iq * ns + s];
                    let zero = |w: &super::WaterSite| w.c12 == 0.0 && w.c6 == 0.0 && w.qq == 0.0;
                    if zero(&w[0]) && zero(&w[1]) {
                        continue;
                    }
                    atoms.push(i);
                    o_sites.push(QwSite1::new(&w[0], beutler, true));
                    h_sites.push(QwSite1::new(&w[1], beutler, h_lj));
                }
                let n2 = atoms.len() / 2;
                let mut pair_atoms = Vec::with_capacity(n2);
                let mut sites2 = Vec::with_capacity(n2);
                for c in 0..n2 {
                    pair_atoms.push([atoms[2 * c], atoms[2 * c + 1]]);
                    sites2.push((
                        QwSite2::from_pair(&o_sites[2 * c], &o_sites[2 * c + 1]),
                        QwSite2::from_pair(&h_sites[2 * c], &h_sites[2 * c + 1]),
                    ));
                }
                let tail = if atoms.len() % 2 == 1 {
                    let last = atoms.len() - 1;
                    Some((atoms[last], o_sites[last], h_sites[last]))
                } else {
                    None
                };
                QwState {
                    #[cfg(target_arch = "x86_64")]
                    rows: atoms
                        .into_iter()
                        .zip(o_sites.into_iter().zip(h_sites))
                        .map(|(i, (o, h))| (i, [o, h]))
                        .collect(),
                    pair_atoms,
                    sites2,
                    tail,
                }
            })
            .collect();
        QwTables {
            lambdas: lambdas.to_vec(),
            states,
            h_lj,
        }
    }
}

impl Nonlinear {
    /// NEQ: builds the fast Q–water tables for `lambdas` once, before the
    /// force blocks run ([`Nonlinear::set_lambdas`] drops them every step, and
    /// every block that finds them missing builds its own copy). The same
    /// tables `qw_energy_fast` would build.
    pub(crate) fn prepare_fast_qw(
        &mut self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        lambdas: &[f64],
    ) {
        if sv.nwat == 0 || self.fast_qw.get().is_some_and(|t| t.lambdas == lambdas) {
            return;
        }
        crate::par::profile::count(2);
        let built = QwTables::new(self, qp, &self.water_params(qp, sp, sv, lambdas), lambdas);
        self.fast_qw = std::sync::OnceLock::from(built);
    }

    /// Fast-mode `nonbon2_qw_softcore` for the ordinary force call
    /// (`general == false`; the caller checks): per-state `(el, vdw)`.
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energy_fast(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        list: &[usize],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        self.qw_energy_fast_rest(qp, sp, sv, list, lambdas, 1.0, x, d)
    }

    /// REST2-aware [`Self::qw_energy_fast`]: builds/caches soft-core radii at
    /// true `lambdas` and scales Q–W forces by `rest_half`.
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energy_fast_rest(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        list: &[usize],
        lambdas: &[f64],
        rest_half: f64,
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        if needs_unscaled_overlap_check(lambdas, rest_half) {
            return self.qw_energy_rest(qp, sp, sv, list, lambdas, rest_half, x, d);
        }
        let built;
        let tables = match self.fast_qw.get() {
            Some(t) if t.lambdas == lambdas => t,
            _ => {
                crate::par::profile::count(2);
                built = QwTables::new(self, qp, &self.water_params(qp, sp, sv, lambdas), lambdas);
                // The first λ seen is cached (the run's); others are built
                // per call (validation helpers).
                let _ = self.fast_qw.set(built.clone());
                &built
            }
        };
        let eff_buf: Vec<f64>;
        let force_lam = if rest_half == 1.0 {
            lambdas
        } else {
            eff_buf = lambdas.iter().map(|&l| l * rest_half).collect();
            &eff_buf
        };
        #[cfg(target_arch = "x86_64")]
        if list.len() >= 4 && std::arch::is_x86_feature_detected!("avx") {
            // SAFETY: CPU and OS support the AVX instructions in nonlinear().
            #[allow(unsafe_code)]
            return unsafe { qw_avx::nonlinear(self, tables, list, force_lam, x, d) };
        }
        match (self.method.beutler(), tables.h_lj) {
            (true, true) => self.qw_fast_impl::<true, true, true>(tables, list, force_lam, x, d),
            (true, false) => self.qw_fast_impl::<true, false, true>(tables, list, force_lam, x, d),
            (false, true) => self.qw_fast_impl::<false, true, true>(tables, list, force_lam, x, d),
            (false, false) => {
                self.qw_fast_impl::<false, false, true>(tables, list, force_lam, x, d)
            }
        }
    }

    /// Energy-only fast-mode `nonbon2_qw_softcore`: skips all gradient writes
    /// while keeping the exact energy summation order (bit-identical to
    /// [`Self::qw_energy_fast`]).
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energies_only_fast(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        list: &[usize],
        lambdas: &[f64],
        x: &[f64],
    ) -> Vec<(f64, f64)> {
        let built;
        let tables = match self.fast_qw.get() {
            Some(t) if t.lambdas == lambdas => t,
            _ => {
                built = QwTables::new(self, qp, &self.water_params(qp, sp, sv, lambdas), lambdas);
                let _ = self.fast_qw.set(built.clone());
                &built
            }
        };
        let mut empty = [];
        match (self.method.beutler(), tables.h_lj) {
            (true, true) => {
                self.qw_fast_impl::<true, true, false>(tables, list, lambdas, x, &mut empty)
            }
            (true, false) => {
                self.qw_fast_impl::<true, false, false>(tables, list, lambdas, x, &mut empty)
            }
            (false, true) => {
                self.qw_fast_impl::<false, true, false>(tables, list, lambdas, x, &mut empty)
            }
            (false, false) => {
                self.qw_fast_impl::<false, false, false>(tables, list, lambdas, x, &mut empty)
            }
        }
    }

    /// Energy-only fast-mode `nonbon2_qw_softcore` across all `nb` parallel
    /// blocks, hoisting `QwTables`, 2-wide Q-atom packing, and AABB bounds once
    /// per step while preserving the exact per-block summation order.
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energies_only_fast_blocks(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        full_list: &[usize],
        nb: usize,
        lambdas: &[f64],
        x: &[f64],
    ) -> Vec<(f64, f64)> {
        let ns = self.nstates;
        let mut tot = vec![(0.0, 0.0); ns];
        if full_list.is_empty() {
            return tot;
        }
        let built;
        let tables = match self.fast_qw.get() {
            Some(t) if t.lambdas == lambdas => t,
            _ => {
                built = QwTables::new(self, qp, &self.water_params(qp, sp, sv, lambdas), lambdas);
                let _ = self.fast_qw.set(built.clone());
                &built
            }
        };
        if self.method.beutler() || tables.h_lj {
            let mut empty = [];
            for k in 0..nb {
                let list = &full_list[crate::par::block_range(full_list.len(), k)];
                let o_qw = match (self.method.beutler(), tables.h_lj) {
                    (true, true) => {
                        self.qw_fast_impl::<true, true, false>(tables, list, lambdas, x, &mut empty)
                    }
                    (true, false) => self
                        .qw_fast_impl::<true, false, false>(tables, list, lambdas, x, &mut empty),
                    (false, true) => self
                        .qw_fast_impl::<false, true, false>(tables, list, lambdas, x, &mut empty),
                    (false, false) => unreachable!(),
                };
                for s in 0..ns {
                    tot[s].0 += o_qw[s].0;
                    tot[s].1 += o_qw[s].1;
                }
            }
            return tot;
        }

        // Gapsys, `!H_LJ` (TIP3P/SPC): pack Q positions and per-state AABB + max
        // soft radii once per step, then run block-by-block with branchless plain
        // energy-only 2-lane path for waters provably outside all soft radii.
        let xc = x.as_chunks::<3>().0;
        let total_pairs: usize = tables.states.iter().map(|st| st.pair_atoms.len()).sum();
        let mut pos2: Vec<[[f64; 2]; 3]> = Vec::with_capacity(total_pairs);
        let mut offsets = [0usize; 3];
        let mut aabbs = [([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]); 2];
        let mut max_o_aux = [0.0f64; 2];
        let mut max_h_aux = [0.0f64; 2];
        debug_assert!(ns <= 2);
        for (s, st) in tables.states.iter().enumerate() {
            offsets[s] = pos2.len();
            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            let (mut mo, mut mh) = (0.0f64, 0.0f64);
            for (&[ia, ib], (wo, wh)) in st.pair_atoms.iter().zip(&st.sites2) {
                let (xa, xb) = (xc[ia], xc[ib]);
                pos2.push([[xa[0], xb[0]], [xa[1], xb[1]], [xa[2], xb[2]]]);
                for c in 0..3 {
                    lo[c] = lo[c].min(xa[c]).min(xb[c]);
                    hi[c] = hi[c].max(xa[c]).max(xb[c]);
                }
                mo = mo.max(wo.aux[0]).max(wo.aux[1]);
                mh = mh.max(wh.aux[0]).max(wh.aux[1]);
            }
            if let Some((i, ref wo, ref wh)) = st.tail {
                let xt = xc[i];
                for c in 0..3 {
                    lo[c] = lo[c].min(xt[c]);
                    hi[c] = hi[c].max(xt[c]);
                }
                mo = mo.max(wo.aux);
                mh = mh.max(wh.aux);
            }
            aabbs[s] = (lo, hi);
            max_o_aux[s] = mo * (1.0 + 1.0e-6);
            max_h_aux[s] = mh * (1.0 + 1.0e-6);
        }
        offsets[ns] = pos2.len();
        let tail_pos: [[f64; 3]; 2] = [
            tables
                .states
                .first()
                .and_then(|st| st.tail.map(|(i, _, _)| xc[i]))
                .unwrap_or([0.0; 3]),
            tables
                .states
                .get(1)
                .and_then(|st| st.tail.map(|(i, _, _)| xc[i]))
                .unwrap_or([0.0; 3]),
        ];
        let aabb_d2 = |lo: [f64; 3], hi: [f64; 3], p: [f64; 3]| -> f64 {
            let dx = (lo[0] - p[0]).max(0.0).max(p[0] - hi[0]);
            let dy = (lo[1] - p[1]).max(0.0).max(p[1] - hi[1]);
            let dz = (lo[2] - p[2]).max(0.0).max(p[2] - hi[2]);
            dx * dx + dy * dy + dz * dz
        };

        for k in 0..nb {
            let list = &full_list[crate::par::block_range(full_list.len(), k)];
            if list.is_empty() {
                continue;
            }
            let mut el2 = [[0.0f64; 2]; 2];
            let mut vdw2 = [[0.0f64; 2]; 2];
            for &j in list {
                let xw0 = xc[j];
                let xw1 = xc[j + 1];
                let xw2 = xc[j + 2];
                for s in 0..ns {
                    let lam = lambdas[s];
                    let st = &tables.states[s];
                    let range = offsets[s]..offsets[s + 1];
                    let mut els = el2[s];
                    let mut vdws = vdw2[s];
                    let (lo, hi) = aabbs[s];
                    let d2_o = aabb_d2(lo, hi, xw0);
                    let d2_h1 = aabb_d2(lo, hi, xw1);
                    let d2_h2 = aabb_d2(lo, hi, xw2);
                    let all_plain = d2_o > 1.0e-12
                        && d2_o >= max_o_aux[s]
                        && d2_h1 > 1.0e-12
                        && d2_h1 >= max_h_aux[s]
                        && d2_h2 > 1.0e-12
                        && d2_h2 >= max_h_aux[s];
                    if all_plain {
                        for (p, (wo, wh)) in pos2[range.clone()].iter().zip(&st.sites2) {
                            for m in 0..2 {
                                let dx = xw0[0] - p[0][m];
                                let dy = xw0[1] - p[1][m];
                                let dz = xw0[2] - p[2][m];
                                let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                                let r = r2.sqrt();
                                let r6 = r2 * r2 * r2;
                                els[m] += wo.qq[m] * r;
                                vdws[m] += wo.c12[m] * r6 * r6 - wo.c6[m] * r6;
                            }
                            for m in 0..2 {
                                let dx = xw1[0] - p[0][m];
                                let dy = xw1[1] - p[1][m];
                                let dz = xw1[2] - p[2][m];
                                let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                                els[m] += wh.qq[m] * r2.sqrt();
                            }
                            for m in 0..2 {
                                let dx = xw2[0] - p[0][m];
                                let dy = xw2[1] - p[1][m];
                                let dz = xw2[2] - p[2][m];
                                let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                                els[m] += wh.qq[m] * r2.sqrt();
                            }
                        }
                        if let Some((_, ref wo, ref wh)) = st.tail {
                            let p = tail_pos[s];
                            let dx = xw0[0] - p[0];
                            let dy = xw0[1] - p[1];
                            let dz = xw0[2] - p[2];
                            let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                            let r = r2.sqrt();
                            let r6 = r2 * r2 * r2;
                            els[0] += wo.qq * r;
                            vdws[0] += wo.c12 * r6 * r6 - wo.c6 * r6;

                            let dx = xw1[0] - p[0];
                            let dy = xw1[1] - p[1];
                            let dz = xw1[2] - p[2];
                            let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                            els[0] += wh.qq * r2.sqrt();

                            let dx = xw2[0] - p[0];
                            let dy = xw2[1] - p[1];
                            let dz = xw2[2] - p[2];
                            let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                            els[0] += wh.qq * r2.sqrt();
                        }
                    } else {
                        for (p, (wo, wh)) in pos2[range.clone()].iter().zip(&st.sites2) {
                            let mut rr = [0.0; 2];
                            for m in 0..2 {
                                let dx = xw0[0] - p[0][m];
                                let dy = xw0[1] - p[1][m];
                                let dz = xw0[2] - p[2][m];
                                rr[m] = dx * dx + dy * dy + dz * dz;
                            }
                            let (vel, vlj, _) =
                                water_lanes_2::<false, true>(self, wo, rr, lam, true);
                            for m in 0..2 {
                                els[m] += vel[m];
                                vdws[m] += vlj[m];
                            }
                            for m in 0..2 {
                                let dx = xw1[0] - p[0][m];
                                let dy = xw1[1] - p[1][m];
                                let dz = xw1[2] - p[2][m];
                                rr[m] = dx * dx + dy * dy + dz * dz;
                            }
                            let (vel, _, _) =
                                water_lanes_2::<false, false>(self, wh, rr, lam, false);
                            for m in 0..2 {
                                els[m] += vel[m];
                            }
                            for m in 0..2 {
                                let dx = xw2[0] - p[0][m];
                                let dy = xw2[1] - p[1][m];
                                let dz = xw2[2] - p[2][m];
                                rr[m] = dx * dx + dy * dy + dz * dz;
                            }
                            let (vel, _, _) =
                                water_lanes_2::<false, false>(self, wh, rr, lam, false);
                            for m in 0..2 {
                                els[m] += vel[m];
                            }
                        }
                        if let Some((_, ref wo, ref wh)) = st.tail {
                            let p = tail_pos[s];
                            let dx = xw0[0] - p[0];
                            let dy = xw0[1] - p[1];
                            let dz = xw0[2] - p[2];
                            let (vel, vlj, _) = water_tail_site::<false, true>(
                                self,
                                wo,
                                dx * dx + dy * dy + dz * dz,
                                lam,
                                true,
                            );
                            els[0] += vel;
                            vdws[0] += vlj;

                            let dx = xw1[0] - p[0];
                            let dy = xw1[1] - p[1];
                            let dz = xw1[2] - p[2];
                            let (vel, _, _) = water_tail_site::<false, false>(
                                self,
                                wh,
                                dx * dx + dy * dy + dz * dz,
                                lam,
                                false,
                            );
                            els[0] += vel;

                            let dx = xw2[0] - p[0];
                            let dy = xw2[1] - p[1];
                            let dz = xw2[2] - p[2];
                            let (vel, _, _) = water_tail_site::<false, false>(
                                self,
                                wh,
                                dx * dx + dy * dy + dz * dz,
                                lam,
                                false,
                            );
                            els[0] += vel;
                        }
                    }
                    el2[s] = els;
                    vdw2[s] = vdws;
                }
            }
            for s in 0..ns {
                tot[s].0 += el2[s][0] + el2[s][1];
                tot[s].1 += vdw2[s][0] + vdw2[s][1];
            }
        }
        tot
    }

    fn qw_fast_impl<const BEUTLER: bool, const H_LJ: bool, const GRAD: bool>(
        &self,
        tables: &QwTables,
        list: &[usize],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        let ns = self.nstates;
        let mut eq = vec![(0.0, 0.0); ns];
        if list.is_empty() {
            return eq;
        }
        let xc = x.as_chunks::<3>().0;

        // Flat 2-wide AoSoA positions and gradient accumulators across states.
        let total_pairs: usize = tables.states.iter().map(|st| st.pair_atoms.len()).sum();
        let mut pos2: Vec<[[f64; 2]; 3]> = Vec::with_capacity(total_pairs);
        let mut offsets = [0usize; 3];
        debug_assert!(ns <= 2);
        for (s, st) in tables.states.iter().enumerate() {
            offsets[s] = pos2.len();
            for &[ia, ib] in &st.pair_atoms {
                let (xa, xb) = (xc[ia], xc[ib]);
                pos2.push([[xa[0], xb[0]], [xa[1], xb[1]], [xa[2], xb[2]]]);
            }
        }
        offsets[ns] = pos2.len();

        let mut dq2 = if GRAD {
            vec![[[0.0f64; 2]; 3]; total_pairs]
        } else {
            Vec::new()
        };
        let mut dq_tail = [[0.0f64; 3]; 2];
        let mut el2 = [[0.0f64; 2]; 2];
        let mut vdw2 = [[0.0f64; 2]; 2];
        let tail_pos: [[f64; 3]; 2] = [
            tables
                .states
                .first()
                .and_then(|st| st.tail.map(|(i, _, _)| xc[i]))
                .unwrap_or([0.0; 3]),
            tables
                .states
                .get(1)
                .and_then(|st| st.tail.map(|(i, _, _)| xc[i]))
                .unwrap_or([0.0; 3]),
        ];

        for &j in list {
            let xw0 = xc[j];
            let xw1 = xc[j + 1];
            let xw2 = xc[j + 2];
            let mut dj0x = [0.0f64; 2];
            let mut dj0y = [0.0f64; 2];
            let mut dj0z = [0.0f64; 2];
            let mut dj1x = [0.0f64; 2];
            let mut dj1y = [0.0f64; 2];
            let mut dj1z = [0.0f64; 2];
            let mut dj2x = [0.0f64; 2];
            let mut dj2y = [0.0f64; 2];
            let mut dj2z = [0.0f64; 2];

            for s in 0..ns {
                let lam = lambdas[s];
                let st = &tables.states[s];
                let range = offsets[s]..offsets[s + 1];
                let mut els = el2[s];
                let mut vdws = vdw2[s];

                for (pi, (p, (wo, wh))) in pos2[range.clone()].iter().zip(&st.sites2).enumerate() {
                    // Oxygen (LJ + Coulomb)
                    let mut dx = [0.0; 2];
                    let mut dy = [0.0; 2];
                    let mut dz = [0.0; 2];
                    let mut rr = [0.0; 2];
                    for m in 0..2 {
                        dx[m] = xw0[0] - p[0][m];
                        dy[m] = xw0[1] - p[1][m];
                        dz[m] = xw0[2] - p[2][m];
                        rr[m] = dx[m] * dx[m] + dy[m] * dy[m] + dz[m] * dz[m];
                    }
                    let (vel, vlj, dv) = water_lanes_2::<BEUTLER, true>(self, wo, rr, lam, true);
                    let mut fx_sum = [0.0; 2];
                    let mut fy_sum = [0.0; 2];
                    let mut fz_sum = [0.0; 2];
                    for m in 0..2 {
                        els[m] += vel[m];
                        vdws[m] += vlj[m];
                        if GRAD {
                            let fx = dv[m] * dx[m];
                            let fy = dv[m] * dy[m];
                            let fz = dv[m] * dz[m];
                            fx_sum[m] = fx;
                            fy_sum[m] = fy;
                            fz_sum[m] = fz;
                            dj0x[m] += fx;
                            dj0y[m] += fy;
                            dj0z[m] += fz;
                        }
                    }

                    // Hydrogen 1 (Coulomb only when !H_LJ)
                    for m in 0..2 {
                        dx[m] = xw1[0] - p[0][m];
                        dy[m] = xw1[1] - p[1][m];
                        dz[m] = xw1[2] - p[2][m];
                        rr[m] = dx[m] * dx[m] + dy[m] * dy[m] + dz[m] * dz[m];
                    }
                    let (vel, vlj, dv) = water_lanes_2::<BEUTLER, H_LJ>(self, wh, rr, lam, false);
                    for m in 0..2 {
                        els[m] += vel[m];
                        if H_LJ {
                            vdws[m] += vlj[m];
                        }
                        if GRAD {
                            let fx = dv[m] * dx[m];
                            let fy = dv[m] * dy[m];
                            let fz = dv[m] * dz[m];
                            fx_sum[m] += fx;
                            fy_sum[m] += fy;
                            fz_sum[m] += fz;
                            dj1x[m] += fx;
                            dj1y[m] += fy;
                            dj1z[m] += fz;
                        }
                    }

                    // Hydrogen 2 (Coulomb only when !H_LJ)
                    for m in 0..2 {
                        dx[m] = xw2[0] - p[0][m];
                        dy[m] = xw2[1] - p[1][m];
                        dz[m] = xw2[2] - p[2][m];
                        rr[m] = dx[m] * dx[m] + dy[m] * dy[m] + dz[m] * dz[m];
                    }
                    let (vel, vlj, dv) = water_lanes_2::<BEUTLER, H_LJ>(self, wh, rr, lam, false);
                    for m in 0..2 {
                        els[m] += vel[m];
                        if H_LJ {
                            vdws[m] += vlj[m];
                        }
                        if GRAD {
                            let fx = dv[m] * dx[m];
                            let fy = dv[m] * dy[m];
                            let fz = dv[m] * dz[m];
                            let g = &mut dq2[range.start + pi];
                            g[0][m] -= fx_sum[m] + fx;
                            g[1][m] -= fy_sum[m] + fy;
                            g[2][m] -= fz_sum[m] + fz;
                            dj2x[m] += fx;
                            dj2y[m] += fy;
                            dj2z[m] += fz;
                        }
                    }
                }

                if let Some((_, ref wo, ref wh)) = st.tail {
                    let p = tail_pos[s];
                    // O
                    let dx = xw0[0] - p[0];
                    let dy = xw0[1] - p[1];
                    let dz = xw0[2] - p[2];
                    let rr = dx * dx + dy * dy + dz * dz;
                    let (vel, vlj, dv) = water_tail_site::<BEUTLER, true>(self, wo, rr, lam, true);
                    els[0] += vel;
                    vdws[0] += vlj;
                    let mut fx_sum = if GRAD { dv * dx } else { 0.0 };
                    let mut fy_sum = if GRAD { dv * dy } else { 0.0 };
                    let mut fz_sum = if GRAD { dv * dz } else { 0.0 };
                    if GRAD {
                        dj0x[0] += fx_sum;
                        dj0y[0] += fy_sum;
                        dj0z[0] += fz_sum;
                    }

                    // H1
                    let dx = xw1[0] - p[0];
                    let dy = xw1[1] - p[1];
                    let dz = xw1[2] - p[2];
                    let rr = dx * dx + dy * dy + dz * dz;
                    let (vel, vlj, dv) = water_tail_site::<BEUTLER, H_LJ>(self, wh, rr, lam, false);
                    els[0] += vel;
                    if H_LJ {
                        vdws[0] += vlj;
                    }
                    if GRAD {
                        let fx = dv * dx;
                        let fy = dv * dy;
                        let fz = dv * dz;
                        fx_sum += fx;
                        fy_sum += fy;
                        fz_sum += fz;
                        dj1x[0] += fx;
                        dj1y[0] += fy;
                        dj1z[0] += fz;
                    }

                    // H2
                    let dx = xw2[0] - p[0];
                    let dy = xw2[1] - p[1];
                    let dz = xw2[2] - p[2];
                    let rr = dx * dx + dy * dy + dz * dz;
                    let (vel, vlj, dv) = water_tail_site::<BEUTLER, H_LJ>(self, wh, rr, lam, false);
                    els[0] += vel;
                    if H_LJ {
                        vdws[0] += vlj;
                    }
                    if GRAD {
                        let fx = dv * dx;
                        let fy = dv * dy;
                        let fz = dv * dz;
                        dq_tail[s][0] -= fx_sum + fx;
                        dq_tail[s][1] -= fy_sum + fy;
                        dq_tail[s][2] -= fz_sum + fz;
                        dj2x[0] += fx;
                        dj2y[0] += fy;
                        dj2z[0] += fz;
                    }
                }

                el2[s] = els;
                vdw2[s] = vdws;
            }

            if GRAD {
                let dc = d.as_chunks_mut::<3>().0;
                dc[j][0] += dj0x[0] + dj0x[1];
                dc[j][1] += dj0y[0] + dj0y[1];
                dc[j][2] += dj0z[0] + dj0z[1];
                dc[j + 1][0] += dj1x[0] + dj1x[1];
                dc[j + 1][1] += dj1y[0] + dj1y[1];
                dc[j + 1][2] += dj1z[0] + dj1z[1];
                dc[j + 2][0] += dj2x[0] + dj2x[1];
                dc[j + 2][1] += dj2y[0] + dj2y[1];
                dc[j + 2][2] += dj2z[0] + dj2z[1];
            }
        }

        for (s, st) in tables.states.iter().enumerate() {
            if GRAD {
                let dc = d.as_chunks_mut::<3>().0;
                let range = offsets[s]..offsets[s + 1];
                for (&[ia, ib], g) in st.pair_atoms.iter().zip(&dq2[range]) {
                    for k in 0..3 {
                        dc[ia][k] += g[k][0];
                        dc[ib][k] += g[k][1];
                    }
                }
                if let Some((i, _, _)) = st.tail {
                    for k in 0..3 {
                        dc[i][k] += dq_tail[s][k];
                    }
                }
            }
            eq[s] = (el2[s][0] + el2[s][1], vdw2[s][0] + vdw2[s][1]);
        }
        eq
    }
}

#[cfg(test)]
mod qp_row_tests;
