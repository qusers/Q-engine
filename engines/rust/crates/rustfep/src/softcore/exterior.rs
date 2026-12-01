//! Exact ordinary-force shortcut, separate from the full scalar kernels and
//! from fast mode. Bounds live for ONE call. Compare the rounded sqrt, not
//! r² and a squared radius: equality belongs to the scalar exterior branch.

use super::{Nonlinear, SoftcoreMethod, WaterSite, overlap_die};
use crate::nonbonded::SolutePairs;
use crate::qnonbonded::{QEnergies, QPPair, QPairs};
use crate::solvent::Solvent;

#[derive(Clone, Copy)]
struct Geometry {
    invr: f64,
    invr2: f64,
    invr6: f64,
}

fn displacement(xi: [f64; 3], xj: [f64; 3]) -> ([f64; 3], f64) {
    let v = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
    (v, v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
}

// Preflight one Q atom or a run of ordinary partner sites, not the whole system.
fn finite_atoms(x: &[f64], d: &[f64], first: usize, n: usize) -> bool {
    let xyz = 3 * first..3 * (first + n);
    x[xyz.clone()].iter().all(|v| v.is_finite()) && d[xyz].iter().all(|v| v.is_finite())
}

fn eligible(r2: f64, bound: f64) -> bool {
    r2.is_finite() && r2 > 0.0 && bound.is_finite()
}

impl Geometry {
    fn exterior(r2: f64, bound: f64) -> Option<Self> {
        if !eligible(r2, bound) {
            return None;
        }
        let r = r2.sqrt();
        if r < bound {
            return None;
        }
        let invr2 = 1.0 / r2;
        let invr6 = invr2 * invr2 * invr2;
        invr6.is_finite().then(|| Self {
            invr: 1.0 / r,
            invr2,
            invr6,
        })
    }

    /// Exactly the exterior arms (including the zero-coefficient returns)
    /// of eval_gapsys_lj and eval_gapsys_coulomb. Never skip a state update.
    fn terms(self, c12: f64, c6: f64, qq: f64) -> Terms {
        let (lj, dlj) = if c12 == 0.0 && c6 == 0.0 {
            (0.0, 0.0)
        } else {
            let va = c12 * self.invr6 * self.invr6;
            let vb = c6 * self.invr6;
            (va - vb, (-12.0 * va + 6.0 * vb) * self.invr2)
        };
        let (el, del) = if qq == 0.0 {
            (0.0, 0.0)
        } else {
            let e = qq * self.invr;
            (e, -e * self.invr2)
        };
        Terms { lj, dlj, el, del }
    }
}

#[derive(Clone, Copy)]
struct Terms {
    lj: f64,
    dlj: f64,
    el: f64,
    del: f64,
}

impl Nonlinear {
    pub(crate) fn exterior_at(&self, lambdas: &[f64]) -> bool {
        let &[a, b] = lambdas else {
            return false;
        };
        !self.general
            && self.nstates == 2
            && self.source == Some([a.to_bits(), b.to_bits()])
            && [a, b].iter().all(|v| (0.0..=1.0).contains(v))
            && ((a + b) - 1.0).abs() <= 1.0e-12
            && self.sqrt_cc.is_finite()
            && self.sqrt_cc > 0.0
            && matches!(self.method, SoftcoreMethod::Gapsys { alpha_lj, alpha_q, sigma_q }
                if alpha_lj > 0.0 && alpha_lj <= 1.0 && alpha_q.is_finite() && alpha_q > 0.0
                    && sigma_q.is_finite() && sigma_q >= 0.0)
    }

    /// One bound per (Q, ordinary type). The code-1 LJ radius comes
    /// directly from the startup table, NOT a rescaled unit-sigma radius.
    /// Use an actual maximum-magnitude topology charge. For finite,
    /// nonnegative Gapsys parameters each rounded operation after abs in
    /// charge_factor and the multiplication by q_factor is monotone, so
    /// radii() at this charge bounds every actual partner's rounded rq.
    fn qp_bounds(&self, qp: &QPairs, sp: &SolutePairs, lambdas: &[f64]) -> Vec<f64> {
        let mut bounds = vec![f64::INFINITY; qp.iqseq.len() * self.natyps];
        let mut max_crg = 0.0f32;
        for a in &sp.atoms[..sp.nat_solute] {
            if !a.crg.is_finite() {
                return bounds;
            }
            max_crg = max_crg.max(a.crg.abs());
        }
        let qj_e = f64::from(max_crg) / self.sqrt_cc;
        for (idx, bound) in bounds.iter_mut().enumerate() {
            let (iq, jt) = (idx / self.natyps, idx % self.natyps);
            let mut max = 0.0f64;
            for (s, &lam) in lambdas.iter().enumerate() {
                let q = qp.qcrg[iq][s];
                let qi_e = f64::from(q) / self.sqrt_cc;
                let (a, b, sigma) = self.qp_pair(iq, jt, s, 1);
                let (rlj, rq) = if self.enabled[iq][s] {
                    self.radii(iq, jt, s, 1, sigma, qi_e, qj_e, lam)
                } else {
                    (0.0, 0.0)
                };
                // f64::max ignores a NaN operand. Reject BEFORE the max.
                if !(q * max_crg).is_finite()
                    || ![a, b, sigma, qi_e, qj_e, rlj, rq]
                        .iter()
                        .all(|v| v.is_finite())
                {
                    max = f64::INFINITY;
                    break;
                }
                max = max.max(rlj).max(rq);
            }
            *bound = max;
        }
        bounds
    }

    // The code-1 bound builder already checks the terms and radii for both
    // states. Only exceptional entries (notably 1-4) need their own check.
    // They stay on their usual per-pair scalar path if their inputs are finite.
    fn finite_other_qp(&self, qp: &QPairs, sp: &SolutePairs, p: &QPPair, lambdas: &[f64]) -> bool {
        let jt = sp.iac[p.j];
        let qj = sp.atoms[p.j].crg;
        lambdas.iter().enumerate().all(|(s, &lam)| {
            let (a, b, sigma) = self.qp_pair(p.iq, jt, s, p.ljcod);
            let qi = qp.qcrg[p.iq][s];
            let qq = f64::from(qi * qj);
            if ![a, b, sigma, qq].iter().all(|v| v.is_finite())
                || (p.ljcod == 3 && !(qq * sp.el14_scale).is_finite())
            {
                return false;
            }
            if !self.enabled[p.iq][s] {
                return true;
            }
            let (rlj, rq) = self.radii(
                p.iq,
                jt,
                s,
                p.ljcod,
                sigma,
                f64::from(qi) / self.sqrt_cc,
                f64::from(qj) / self.sqrt_cc,
                lam,
            );
            rlj.is_finite() && rq.is_finite()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exterior_qp(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        list: &[QPPair],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        let bounds = self.qp_bounds(qp, sp, lambdas);
        // Native lists group all Q partners for a given j. Check Cartesian
        // inputs once per Q atom / j run, not twice per pair in every state.
        let mut last_j = None;
        let finite = eq
            .iter()
            .take(self.nstates)
            .all(|e| e.qp_el.is_finite() && e.qp_vdw.is_finite())
            && qp.iqseq.iter().all(|&i| finite_atoms(x, d, i, 1))
            && list.iter().all(|p| {
                if p.ljcod == 2 {
                    return true; // scalar rejects before reading coordinates/parameters
                }
                if last_j != Some(p.j) {
                    if !finite_atoms(x, d, p.j, 1) {
                        return false;
                    }
                    last_j = Some(p.j);
                }
                if p.ljcod == 1 && p.j < sp.nat_solute {
                    bounds[p.iq * self.natyps + sp.iac[p.j]].is_finite()
                } else {
                    self.finite_other_qp(qp, sp, p, lambdas)
                }
            });
        if !finite {
            #[cfg(test)]
            shadow::whole_fallback(0, list.len());
            return self.qp_energy(qp, sp, list, lambdas, x, d, eq);
        }
        let x3 = x.as_chunks::<3>().0;
        for p in list {
            if p.ljcod != 1 || p.j >= sp.nat_solute {
                // In particular, let scalar reject code 2 before indexing x.
                #[cfg(test)]
                shadow::ineligible_qp();
                self.qp_energy(qp, sp, std::slice::from_ref(p), lambdas, x, d, eq);
                continue;
            }
            let i = qp.iqseq[p.iq];
            let jt = sp.iac[p.j];
            let (dx, r2) = displacement(x3[i], x3[p.j]);
            let bound = bounds[p.iq * self.natyps + jt];
            let geometry = Geometry::exterior(r2, bound);
            #[cfg(test)]
            shadow::qp(self, qp, sp, p, lambdas, r2, bound, geometry);
            let Some(g) = geometry else {
                // Includes the scalar overlap/error path.
                self.qp_energy(qp, sp, std::slice::from_ref(p), lambdas, x, d, eq);
                continue;
            };
            let d = d.as_chunks_mut::<3>().0;
            for (s, &lam) in lambdas.iter().enumerate() {
                let (a, b, _) = self.qp_pair(p.iq, jt, s, 1);
                let t = g.terms(a, b, f64::from(qp.qcrg[p.iq][s] * sp.atoms[p.j].crg));
                let dv = (t.dlj + t.del) * lam;
                for k in 0..3 {
                    d[i][k] -= dv * dx[k];
                }
                for k in 0..3 {
                    d[p.j][k] += dv * dx[k];
                }
                eq[s].qp_el += t.el;
                eq[s].qp_vdw += t.lj;
            }
        }
    }

    // Some(INFINITY) is an ordinary ineligible LJ code, NOT a nonfinite
    // coefficient. Only the latter requires the whole scalar loop.
    fn water_bound(code: u8, states: &[[WaterSite; 2]], site: usize) -> Option<f64> {
        let mut bound = 0.0f64;
        for state in states {
            let w = &state[site];
            if ![w.c12, w.c6, w.sigma, w.qq, w.rlj, w.rq, w.qfactor]
                .iter()
                .all(|v| v.is_finite())
            {
                return None;
            }
            bound = bound.max(w.rlj).max(w.rq);
        }
        Some(if code == 1 { bound } else { f64::INFINITY })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exterior_qw(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &Solvent,
        list: &[usize],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        let params = self.water_params(qp, sp, sv, lambdas);
        let bounds: Option<Vec<[f64; 2]>> = qp
            .iqseq
            .iter()
            .enumerate()
            .map(|(iq, &i)| {
                let bound = |site: usize| {
                    let code = sp.ljcod[sp.iac[sp.nat_solute + site]][sp.iac[i]];
                    Self::water_bound(code, &params[2 * iq..2 * iq + 2], site)
                };
                Some([bound(0)?, bound(1)?])
            })
            .collect();
        let Some(bounds) = bounds.filter(|_| {
            qp.iqseq.iter().all(|&i| finite_atoms(x, d, i, 1))
                && list.iter().all(|&j| finite_atoms(x, d, j, 3))
        }) else {
            #[cfg(test)]
            shadow::whole_fallback(1, 3 * list.len() * qp.iqseq.len());
            return self.qw_energy(qp, sp, sv, list, lambdas, x, d);
        };
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        let mut eq = vec![(0.0, 0.0); 2];
        for &j in list {
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                let sites: [_; 3] = std::array::from_fn(|site| {
                    let (dx, r2) = displacement(x[i], x[j + site]);
                    let kind = usize::from(site > 0);
                    let bound = bounds[iq][kind];
                    let geometry = Geometry::exterior(r2, bound);
                    #[cfg(test)]
                    shadow::qw(&params[2 * iq..2 * iq + 2], kind, r2, bound, geometry);
                    (dx, r2, geometry)
                });
                let mut dvs = [0.0; 3];
                for (s, &lam) in lambdas.iter().enumerate() {
                    for (site, &(_, r2, geometry)) in sites.iter().enumerate() {
                        let w = &params[2 * iq + s][usize::from(site > 0)];
                        let t = match geometry {
                            Some(g) => g.terms(w.c12, w.c6, w.qq),
                            None => {
                                let (lj, dlj, ov_lj) = self.method.eval_lj(w.c12, w.c6, w.rlj, r2);
                                let (el, del, ov_q) = self.method.eval_coulomb(w.qq, w.rq, r2);
                                if (ov_lj || ov_q)
                                    && lam > 1.0e-12
                                    && (w.c12 != 0.0 || w.c6 != 0.0 || w.qq != 0.0)
                                {
                                    overlap_die(if site == 0 {
                                        "Q-water oxygen"
                                    } else {
                                        "Q-water hydrogen"
                                    });
                                }
                                Terms { lj, dlj, el, del }
                            }
                        };
                        dvs[site] += (t.dlj + t.del) * lam;
                        // Scalar: ((eq + O) + H1) + H2, for each state.
                        eq[s].0 += t.el;
                        eq[s].1 += t.lj;
                    }
                }
                for k in 0..3 {
                    d[i][k] = d[i][k]
                        - dvs[0] * sites[0].0[k]
                        - dvs[1] * sites[1].0[k]
                        - dvs[2] * sites[2].0[k];
                }
                for site in 0..3 {
                    for k in 0..3 {
                        d[j + site][k] += dvs[site] * sites[site].0[k];
                    }
                }
            }
        }
        eq
    }
}

#[cfg(test)]
pub(crate) mod shadow;
