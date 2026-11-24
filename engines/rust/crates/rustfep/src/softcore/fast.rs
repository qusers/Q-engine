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
            states.push(QpState { atoms, lj });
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
        // Positions and gradient accumulators of the active Q atoms.
        let pos: Vec<Vec<[f64; 3]>> = fq
            .states
            .iter()
            .map(|st| st.atoms.iter().map(|a| xc[a.i]).collect())
            .collect();
        let mut dq: Vec<Vec<[f64; 3]>> = fq
            .states
            .iter()
            .map(|st| vec![[0.0; 3]; st.atoms.len()])
            .collect();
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
                let n = st.atoms.len();
                let row = &st.lj[jt * n..(jt + 1) * n];
                let (ps, pt) = pos[s].as_chunks::<2>();
                let (atoms, at) = st.atoms.as_chunks::<2>();
                let (rows, rt) = row.as_chunks::<2>();
                let (dqs, dqt) = dq[s].as_chunks_mut::<2>();
                let mut els = el2[s];
                let mut vdws = vdw2[s];
                for (((p, a), l), g) in ps.iter().zip(atoms).zip(rows).zip(dqs.iter_mut()) {
                    let mut dx = [[0.0; 2]; 3];
                    let mut rr = [0.0; 2];
                    let mut qq = [0.0; 2];
                    let mut rq = [0.0; 2];
                    for m in 0..2 {
                        for k in 0..3 {
                            dx[k][m] = xj[k] - p[m][k];
                        }
                        rr[m] = dx[0][m] * dx[0][m] + dx[1][m] * dx[1][m] + dx[2][m] * dx[2][m];
                        qq[m] = f64::from(a[m].crg * cj);
                        rq[m] = if BEUTLER {
                            a[m].qf
                        } else {
                            a[m].qf * (1.0 + sigma_q * (a[m].qi_abs * qj_abs))
                        };
                    }
                    let plain = (0..2).all(|m| {
                        if BEUTLER {
                            rr[m] * rr[m] * rr[m] + l[m][3] > 0.0 && rr[m] + rq[m] * rq[m] > 0.0
                        } else {
                            rr[m] > 0.0 && rr[m] >= l[m][3] && rr[m] >= rq[m] * rq[m]
                        }
                    });
                    let mut dv = [0.0; 2];
                    if plain {
                        for m in 0..2 {
                            let (c12, c6) = (l[m][0], l[m][1]);
                            let (vel, vlj, dvm) = if BEUTLER {
                                let rr2 = rr[m] * rr[m];
                                let den = rr2 * rr[m] + l[m][3];
                                let inv = 1.0 / den;
                                let va = c12 * inv * inv;
                                let vb = c6 * inv;
                                let denq = rr[m] + rq[m] * rq[m];
                                let invq = 1.0 / denq;
                                let vel = qq[m] * invq.sqrt();
                                let dvm = ((-12.0 * va + 6.0 * vb) * rr2 * inv - vel * invq) * lam;
                                (vel, va - vb, dvm)
                            } else {
                                let r2 = 1.0 / rr[m];
                                let r = r2.sqrt();
                                let r6 = r2 * r2 * r2;
                                let vel = qq[m] * r;
                                let va = c12 * r6 * r6;
                                let vb = c6 * r6;
                                (vel, va - vb, r2 * (-vel - (12.0 * va - 6.0 * vb)) * lam)
                            };
                            els[m] += vel;
                            vdws[m] += vlj;
                            dv[m] = dvm;
                        }
                    } else {
                        for m in 0..2 {
                            let (vel, vlj, dvm) = pair_general(
                                self, l[m][0], l[m][1], l[m][2], qq[m], rq[m], rr[m], lam,
                            );
                            els[m] += vel;
                            vdws[m] += vlj;
                            dv[m] = dvm;
                        }
                    }
                    for m in 0..2 {
                        for k in 0..3 {
                            let f = dv[m] * dx[k][m];
                            g[m][k] -= f;
                            dj[k][m] += f;
                        }
                    }
                }
                if let (Some(p), Some(a), Some(l), Some(g)) =
                    (pt.first(), at.first(), rt.first(), dqt.first_mut())
                {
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
                        g[k] -= f;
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
            for (a, g) in st.atoms.iter().zip(&dq[s]) {
                for k in 0..3 {
                    dc[a.i][k] += g[k];
                }
            }
            eq[s].qp_el += el2[s][0] + el2[s][1];
            eq[s].qp_vdw += vdw2[s][0] + vdw2[s][1];
        }
    }
}
