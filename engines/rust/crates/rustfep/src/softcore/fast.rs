//! Fast-mode nonlinear soft-core kernels (docs/perf-softcore.md, S3/S4).
//!
//! The exact kernels in the parent module evaluate every Q atom in every
//! state, pair by pair, through the general soft-core functions. These
//! kernels compute the same terms with three changes that only alter the
//! rounding and the order of the sums:
//!
//! - Q atoms that are dummies in a state (no charge, no LJ) are not
//!   visited in that state (their terms are exactly zero).
//! - Two Q atoms at a time with the partner's position and gradient in
//!   registers, gradients of the Q atoms in a small local array.
//! - Gapsys: a pair at or beyond both soft-core radii (`r² ≥ r_sc²`) is
//!   plain LJ and Coulomb, computed without branches; only pairs inside a
//!   radius (or at zero distance) go to the scalar soft-core functions,
//!   with the exact kernels' overlap check. Beutler has no such radius
//!   and is computed without branches throughout, with the scalar path
//!   only where a denominator is not positive.
//!
//! The radii are the exact kernels' table path (`general == false`); the
//! direct foreign evaluation (`general`) keeps the exact kernels.

use super::{Nonlinear, overlap_die, pow6};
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

/// Per state: the Q atoms that are not dummies and, per topology type of
/// the partner, `[c12, c6, r_lj, aux]` for each of them (`aux` = `r_lj²`
/// for Gapsys, `r_lj⁶` for Beutler), indexed `jt * n + p`.
#[derive(Debug, Clone, Default)]
pub(super) struct QpState {
    atoms: Vec<QpAtom>,
    lj: Vec<[f64; 4]>,
    /// The same, two Q atoms per entry, lanes contiguous (pairs of
    /// `atoms`, without an odd last one), indexed `jt * (n / 2) + c`.
    lj2: Vec<Lj2>,
}

/// `[c12, c6, r_lj, aux]` of two Q atoms, one array per field.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Lj2 {
    c12: [f64; 2],
    c6: [f64; 2],
    rlj: [f64; 2],
    aux: [f64; 2],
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
            let atoms = active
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
            let mut lj = Vec::with_capacity(natyps * active.len());
            for jt in 0..natyps {
                for &iq in &active {
                    let (c12, c6, _) = nl.qp_pair(iq, jt, s, 1);
                    let rlj = if nl.enabled[iq][s] {
                        nl.rsc_table(iq, jt, s)
                    } else {
                        0.0
                    };
                    let aux = if beutler { pow6(rlj) } else { rlj * rlj };
                    lj.push([c12, c6, rlj, aux]);
                }
            }
            let n = active.len();
            let mut lj2 = Vec::with_capacity(natyps * (n / 2));
            for jt in 0..natyps {
                for c in 0..n / 2 {
                    let (a, b) = (lj[jt * n + 2 * c], lj[jt * n + 2 * c + 1]);
                    lj2.push(Lj2 {
                        c12: [a[0], b[0]],
                        c6: [a[1], b[1]],
                        rlj: [a[2], b[2]],
                        aux: [a[3], b[3]],
                    });
                }
            }
            states.push(QpState { atoms, lj, lj2 });
        }
        let type_ok = (0..natyps)
            .map(|jt| (0..nqat).all(|iq| sp.ljcod[jt][sp.iac[qp.iqseq[iq]]] == 1))
            .collect();
        FastQp { states, type_ok }
    }
}

/// One pair through the general soft-core functions, with the exact
/// kernel's overlap check: `(V_el, V_lj, dv)`, `dv` already λ-weighted.
#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn pair_general(
    nl: &Nonlinear,
    c12: f64,
    c6: f64,
    rlj: f64,
    qq: f64,
    rq: f64,
    rr: f64,
    lam: f64,
) -> (f64, f64, f64) {
    let (va, dv_lj, ov_lj) = nl.method.eval_lj(c12, c6, rlj, rr);
    let (vel, dv_el, ov_q) = nl.method.eval_coulomb(qq, rq, rr);
    if (ov_lj || ov_q) && lam > 1.0e-12 && (c12 != 0.0 || c6 != 0.0 || qq != 0.0) {
        overlap_die("Q-protein");
    }
    (vel, va, (dv_lj + dv_el) * lam)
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
        if self.method.beutler() {
            self.qp_fast_impl::<true>(qp, sp, list, has_q14, lambdas, x, d, eq);
        } else {
            self.qp_fast_impl::<false>(qp, sp, list, has_q14, lambdas, x, d, eq);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn qp_fast_impl<const BEUTLER: bool>(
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
        /// Two Q atoms, lanes contiguous.
        struct Q2 {
            x: [[f64; 2]; 3],
            crg: [f32; 2],
            qi_abs: [f64; 2],
            qf: [f64; 2],
        }
        let packed: Vec<Vec<Q2>> = fq
            .states
            .iter()
            .map(|st| {
                st.atoms
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|[a, b]| {
                        let (xa, xb) = (xc[a.i], xc[b.i]);
                        Q2 {
                            x: [[xa[0], xb[0]], [xa[1], xb[1]], [xa[2], xb[2]]],
                            crg: [a.crg, b.crg],
                            qi_abs: [a.qi_abs, b.qi_abs],
                            qf: [a.qf, b.qf],
                        }
                    })
                    .collect()
            })
            .collect();
        // Gradients of the Q atoms: per state, per pair, component, lane;
        // and of an odd last atom.
        let mut dq: Vec<Vec<[[f64; 2]; 3]>> = packed
            .iter()
            .map(|p| vec![[[0.0; 2]; 3]; p.len()])
            .collect();
        let mut dq_tail = vec![[0.0f64; 3]; ns];
        let mut el2 = vec![[0.0f64; 2]; ns];
        let mut vdw2 = vec![[0.0f64; 2]; ns];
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
                self.qp_energy(qp, sp, &list[idx..end], lambdas, x, d, eq);
                idx = end;
                continue;
            }
            let xj = xc[j];
            let cj = sp.atoms[j].crg;
            let qj_abs = (f64::from(cj) / self.sqrt_cc).abs();
            let mut dj = [[0.0f64; 2]; 3];
            for s in 0..ns {
                let lam = lambdas[s];
                let st = &fq.states[s];
                let nc = packed[s].len();
                let rows = &st.lj2[jt * nc..(jt + 1) * nc];
                let mut els = el2[s];
                let mut vdws = vdw2[s];
                for ((q, l), g) in packed[s].iter().zip(rows).zip(dq[s].iter_mut()) {
                    let mut dx = [[0.0; 2]; 3];
                    let mut rr = [0.0; 2];
                    let mut qq = [0.0; 2];
                    let mut rq = [0.0; 2];
                    let mut vel = [0.0; 2];
                    let mut vlj = [0.0; 2];
                    let mut dv = [0.0; 2];
                    let mut ok = true;
                    for m in 0..2 {
                        for k in 0..3 {
                            dx[k][m] = xj[k] - q.x[k][m];
                        }
                        rr[m] = dx[0][m] * dx[0][m] + dx[1][m] * dx[1][m] + dx[2][m] * dx[2][m];
                        qq[m] = f64::from(q.crg[m] * cj);
                        rq[m] = if BEUTLER {
                            q.qf[m]
                        } else {
                            q.qf[m] * (1.0 + sigma_q * (q.qi_abs[m] * qj_abs))
                        };
                        let site = [l.c12[m], l.c6[m], l.rlj[m], l.aux[m], qq[m], rq[m]];
                        ok &= is_plain::<BEUTLER>(&site, rr[m]);
                        (vel[m], vlj[m], dv[m]) = plain::<BEUTLER>(&site, rr[m], lam);
                    }
                    if !ok {
                        for m in 0..2 {
                            (vel[m], vlj[m], dv[m]) = pair_general(
                                self, l.c12[m], l.c6[m], l.rlj[m], qq[m], rq[m], rr[m], lam,
                            );
                        }
                    }
                    for m in 0..2 {
                        els[m] += vel[m];
                        vdws[m] += vlj[m];
                        for k in 0..3 {
                            let f = dv[m] * dx[k][m];
                            g[k][m] -= f;
                            dj[k][m] += f;
                        }
                    }
                }
                if st.atoms.len() % 2 == 1 {
                    let n = st.atoms.len();
                    let a = &st.atoms[n - 1];
                    let l = &st.lj[jt * n + n - 1];
                    let p = xc[a.i];
                    let dx = [xj[0] - p[0], xj[1] - p[1], xj[2] - p[2]];
                    let rr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                    let qq = f64::from(a.crg * cj);
                    let rq = if BEUTLER {
                        a.qf
                    } else {
                        a.qf * (1.0 + sigma_q * (a.qi_abs * qj_abs))
                    };
                    let (vel, vlj, dv) = pair_general(self, l[0], l[1], l[2], qq, rq, rr, lam);
                    els[0] += vel;
                    vdws[0] += vlj;
                    for k in 0..3 {
                        let f = dv * dx[k];
                        dq_tail[s][k] -= f;
                        dj[k][0] += f;
                    }
                }
                el2[s] = els;
                vdw2[s] = vdws;
            }
            let dc = d.as_chunks_mut::<3>().0;
            for k in 0..3 {
                dc[j][k] += dj[k][0] + dj[k][1];
            }
            idx += nqat;
        }
        let dc = d.as_chunks_mut::<3>().0;
        for (s, st) in fq.states.iter().enumerate() {
            for (pair, g) in st.atoms.as_chunks::<2>().0.iter().zip(&dq[s]) {
                for m in 0..2 {
                    for k in 0..3 {
                        dc[pair[m].i][k] += g[k][m];
                    }
                }
            }
            if st.atoms.len() % 2 == 1 {
                let i = st.atoms[st.atoms.len() - 1].i;
                for k in 0..3 {
                    dc[i][k] += dq_tail[s][k];
                }
            }
            eq[s].qp_el += el2[s][0] + el2[s][1];
            eq[s].qp_vdw += vdw2[s][0] + vdw2[s][1];
        }
    }
}

// ------------------------------------------------------------- Q–water (S3)

/// One water site of one Q atom in one state, packed for the fast kernel:
/// `c12, c6, r_lj, aux (r_lj² or r_lj⁶), qq, r_q`.
type Site = [f64; 6];

fn site(w: &super::WaterSite, beutler: bool) -> Site {
    let aux = if beutler { pow6(w.rlj) } else { w.rlj * w.rlj };
    [w.c12, w.c6, w.rlj, aux, w.qq, w.rq]
}

/// `(V_el, V_lj, dv)` of a pair outside every soft-core radius (Gapsys:
/// plain LJ and Coulomb) or of any Beutler pair with positive
/// denominators; `dv` λ-weighted.
#[inline(always)]
fn plain<const BEUTLER: bool>(p: &Site, rr: f64, lam: f64) -> (f64, f64, f64) {
    plain_lj::<BEUTLER, true>(p, rr, lam)
}

/// As [`plain`]; `LJ == false` skips the LJ term (a site whose LJ
/// parameters are zero, as SPC hydrogens).
#[inline(always)]
fn plain_lj<const BEUTLER: bool, const LJ: bool>(p: &Site, rr: f64, lam: f64) -> (f64, f64, f64) {
    let (c12, c6, aux, qq, rq) = (p[0], p[1], p[3], p[4], p[5]);
    if BEUTLER {
        let invq = 1.0 / (rr + rq * rq);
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

/// Two lanes of one water site: plain path for both, then the general
/// functions for both if either lane is not plain.
#[inline(always)]
#[allow(clippy::type_complexity)]
fn water_lanes<const BEUTLER: bool, const LJ: bool>(
    nl: &Nonlinear,
    w: [&Site; 2],
    rr: [f64; 2],
    lam: f64,
    oxygen: bool,
) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let mut vel = [0.0; 2];
    let mut vlj = [0.0; 2];
    let mut dv = [0.0; 2];
    let mut ok = true;
    for m in 0..2 {
        ok &= is_plain::<BEUTLER>(w[m], rr[m]);
        (vel[m], vlj[m], dv[m]) = plain_lj::<BEUTLER, LJ>(w[m], rr[m], lam);
    }
    if !ok {
        for m in 0..2 {
            (vel[m], vlj[m], dv[m]) = water_general(nl, w[m], rr[m], lam, oxygen);
        }
    }
    (vel, vlj, dv)
}

#[inline(always)]
fn is_plain<const BEUTLER: bool>(p: &Site, rr: f64) -> bool {
    if BEUTLER {
        (rr * rr * rr + p[3] > 0.0) & (rr + p[5] * p[5] > 0.0)
    } else {
        (rr > 0.0) & (rr >= p[3]) & (rr >= p[5] * p[5])
    }
}

/// A Q–water pair through the general functions with the exact kernel's
/// overlap check.
#[cold]
#[inline(never)]
fn water_general(nl: &Nonlinear, p: &Site, rr: f64, lam: f64, oxygen: bool) -> (f64, f64, f64) {
    let (e_lj, dv_lj, ov_lj) = nl.method.eval_lj(p[0], p[1], p[2], rr);
    let (e_el, dv_el, ov_q) = nl.method.eval_coulomb(p[4], p[5], rr);
    if (ov_lj || ov_q) && lam > 1.0e-12 && (p[0] != 0.0 || p[1] != 0.0 || p[4] != 0.0) {
        overlap_die(if oxygen {
            "Q-water oxygen"
        } else {
            "Q-water hydrogen"
        });
    }
    (e_el, e_lj, (dv_lj + dv_el) * lam)
}

/// Per state: the Q atoms that are not dummies against water, with their
/// oxygen and hydrogen sites.
#[derive(Debug, Clone)]
pub(super) struct QwTables {
    /// The λ the radii were computed with (`water_params`).
    lambdas: Vec<f64>,
    states: Vec<(Vec<usize>, Vec<[Site; 2]>)>,
    /// Some hydrogen site has LJ parameters (three-atom solvent models);
    /// else the hydrogen sites are Coulomb only.
    h_lj: bool,
}

impl QwTables {
    fn new(nl: &Nonlinear, qp: &QPairs, params: &[[super::WaterSite; 2]], lambdas: &[f64]) -> Self {
        let beutler = nl.method.beutler();
        let ns = nl.nstates;
        let states = (0..ns)
            .map(|s| {
                let mut atoms = Vec::new();
                let mut sites = Vec::new();
                for (iq, &i) in qp.iqseq.iter().enumerate() {
                    let w = &params[iq * ns + s];
                    let zero = |w: &super::WaterSite| w.c12 == 0.0 && w.c6 == 0.0 && w.qq == 0.0;
                    if zero(&w[0]) && zero(&w[1]) {
                        continue;
                    }
                    atoms.push(i);
                    sites.push([site(&w[0], beutler), site(&w[1], beutler)]);
                }
                (atoms, sites)
            })
            .collect();
        let h_lj = params.iter().any(|w| w[1].c12 != 0.0 || w[1].c6 != 0.0);
        QwTables {
            lambdas: lambdas.to_vec(),
            states,
            h_lj,
        }
    }
}

impl Nonlinear {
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
        let built;
        let tables = match self.fast_qw.get() {
            Some(t) if t.lambdas == lambdas => t,
            _ => {
                built = QwTables::new(self, qp, &self.water_params(qp, sp, sv, lambdas), lambdas);
                // The first λ seen is cached (the run's); others are built
                // per call (validation helpers).
                let _ = self.fast_qw.set(built.clone());
                &built
            }
        };
        match (self.method.beutler(), tables.h_lj) {
            (true, true) => self.qw_fast_impl::<true, true>(tables, list, lambdas, x, d),
            (true, false) => self.qw_fast_impl::<true, false>(tables, list, lambdas, x, d),
            (false, true) => self.qw_fast_impl::<false, true>(tables, list, lambdas, x, d),
            (false, false) => self.qw_fast_impl::<false, false>(tables, list, lambdas, x, d),
        }
    }

    fn qw_fast_impl<const BEUTLER: bool, const H_LJ: bool>(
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
        let pos: Vec<Vec<[f64; 3]>> = tables
            .states
            .iter()
            .map(|(atoms, _)| atoms.iter().map(|&i| xc[i]).collect())
            .collect();
        let mut dq: Vec<Vec<[f64; 3]>> = tables
            .states
            .iter()
            .map(|(atoms, _)| vec![[0.0; 3]; atoms.len()])
            .collect();
        let mut el2 = vec![[0.0f64; 2]; ns];
        let mut vdw2 = vec![[0.0f64; 2]; ns];
        let dc = d.as_chunks_mut::<3>().0;
        for &j in list {
            let xw = [xc[j], xc[j + 1], xc[j + 2]];
            // Water-site gradients, per site, component, lane.
            let mut dw = [[[0.0f64; 2]; 3]; 3];
            for s in 0..ns {
                let lam = lambdas[s];
                let sites = &tables.states[s].1;
                let (ps, pt) = pos[s].as_chunks::<2>();
                let (ss, st) = sites.as_chunks::<2>();
                let (gs, gt) = dq[s].as_chunks_mut::<2>();
                let mut els = el2[s];
                let mut vdws = vdw2[s];
                for ((p, w), g) in ps.iter().zip(ss).zip(gs.iter_mut()) {
                    for (site, xs) in xw.iter().enumerate() {
                        let h = usize::from(site > 0);
                        let mut dx = [[0.0; 2]; 3];
                        let mut rr = [0.0; 2];
                        for m in 0..2 {
                            for k in 0..3 {
                                dx[k][m] = xs[k] - p[m][k];
                            }
                            rr[m] = dx[0][m] * dx[0][m] + dx[1][m] * dx[1][m] + dx[2][m] * dx[2][m];
                        }
                        let ws = [&w[0][h], &w[1][h]];
                        let (vel, vlj, dv) = if site == 0 || H_LJ {
                            water_lanes::<BEUTLER, true>(self, ws, rr, lam, site == 0)
                        } else {
                            water_lanes::<BEUTLER, false>(self, ws, rr, lam, false)
                        };
                        for m in 0..2 {
                            els[m] += vel[m];
                            vdws[m] += vlj[m];
                        }
                        for m in 0..2 {
                            for k in 0..3 {
                                let f = dv[m] * dx[k][m];
                                g[m][k] -= f;
                                dw[site][k][m] += f;
                            }
                        }
                    }
                }
                if let (Some(p), Some(w), Some(g)) = (pt.first(), st.first(), gt.first_mut()) {
                    for (site, xs) in xw.iter().enumerate() {
                        let dx = [xs[0] - p[0], xs[1] - p[1], xs[2] - p[2]];
                        let rr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                        let (vel, vlj, dv) =
                            water_general(self, &w[usize::from(site > 0)], rr, lam, site == 0);
                        els[0] += vel;
                        vdws[0] += vlj;
                        for k in 0..3 {
                            let f = dv * dx[k];
                            g[k] -= f;
                            dw[site][k][0] += f;
                        }
                    }
                }
                el2[s] = els;
                vdw2[s] = vdws;
            }
            for site in 0..3 {
                for k in 0..3 {
                    dc[j + site][k] += dw[site][k][0] + dw[site][k][1];
                }
            }
        }
        for (s, (atoms, _)) in tables.states.iter().enumerate() {
            for (&i, g) in atoms.iter().zip(&dq[s]) {
                for k in 0..3 {
                    dc[i][k] += g[k];
                }
            }
            eq[s] = (el2[s][0] + el2[s][1], vdw2[s][0] + vdw2[s][1]);
        }
        eq
    }
}
