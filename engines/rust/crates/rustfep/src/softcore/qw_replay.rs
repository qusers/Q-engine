//! Exact ordinary two-state Gapsys Q–water forces. Only term evaluations
//! are independent. Replay each tile onto the *incoming* gradient in list
//! order, then reuse its storage. Never publish a partial call.

use super::{Nonlinear, SoftcoreMethod, WaterSite, eval_gapsys_coulomb, eval_gapsys_lj};
use crate::nonbonded::SolutePairs;
use crate::qnonbonded::QPairs;
use crate::solvent::Solvent;
use rayon::prelude::*;

const TILE: usize = 4096;
const CHUNK: usize = 128;

// No per-state force vectors or stored displacements. The energies cannot
// be reduced to a three-site subtotal without changing the scalar sum.
#[derive(Clone, Copy, Default)]
struct Term {
    dv: [f64; 3],
    energy: [[(f64, f64); 3]; 2],
}

fn distance2(xi: [f64; 3], xj: [f64; 3]) -> f64 {
    let v = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

fn term(xi: [f64; 3], water: &[[f64; 3]], params: &[[WaterSite; 2]], lam: &[f64]) -> Option<Term> {
    let mut t = Term::default(); // dv starts at positive zero for each site
    for (site, &xj) in water.iter().enumerate() {
        let r2 = distance2(xi, xj);
        if !r2.is_finite() || r2 <= 0.0 {
            // Defer even inactive overlaps. Scalar alone decides which site
            // (if any) panics, and which preceding gradient writes it makes.
            return None;
        }
        for s in 0..2 {
            let w = &params[s][usize::from(site > 0)];
            let (lj, dlj, _) = eval_gapsys_lj(w.c12, w.c6, w.rlj, r2);
            let (el, del, _) = eval_gapsys_coulomb(w.qq, w.rq, r2);
            t.dv[site] += (dlj + del) * lam[s];
            t.energy[s][site] = (el, lj);
        }
    }
    Some(t)
}

// Updated only after a successful call, on its calling thread. Count
// completed Rayon work inside the callbacks, not chunks inferred from size.
#[cfg(test)]
thread_local! {
    pub(crate) static COMPLETED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

impl Nonlinear {
    pub(crate) fn qw_replay_at(&self, lam: &[f64]) -> bool {
        let &[a, b] = lam else { return false };
        self.nstates == 2
            && !self.general
            && self.source == Some([a.to_bits(), b.to_bits()])
            && [a, b].iter().all(|l| (0.0..=1.0).contains(l))
            && ((a + b) - 1.0).abs() <= 1.0e-12
            && self.sqrt_cc.is_finite()
            && self.sqrt_cc > 0.0
            && matches!(self.method, SoftcoreMethod::Gapsys { alpha_lj, alpha_q, sigma_q }
                if alpha_lj > 0.0 && alpha_lj <= 1.0 && alpha_q.is_finite() && alpha_q > 0.0
                    && sigma_q.is_finite() && sigma_q >= 0.0)
    }

    /// None leaves `d` completely untouched: the caller must use the
    /// original scalar kernel on the *whole* list. `qw_replay_at` was true.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_qw_replay(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &Solvent,
        list: &[usize],
        lam: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) -> Option<Vec<(f64, f64)>> {
        if x.len() != d.len() || !x.iter().chain(d.iter()).all(|v| v.is_finite()) {
            return None;
        }
        let x = x.as_chunks::<3>().0;
        let nq = qp.iqseq.len();
        if nq == 0
            || nq > TILE // keep even a single water row within the scratch budget
            || list.is_empty()
            || qp.iqseq.iter().any(|&i| i >= x.len())
            || list.iter().any(|&j| x.len().saturating_sub(j) < 3)
        {
            return None;
        }
        // Reuse Q's water type/code, mixing and REAL charge product path,
        // including the startup vs general radii distinction for other codes.
        let params = self.water_params(qp, sp, sv, lam);
        if !params.iter().flatten().all(|w| {
            [w.c12, w.c6, w.qq, w.rlj, w.rq, w.sigma, w.qfactor]
                .iter()
                .all(|v| v.is_finite())
        }) {
            return None;
        }

        let rows = (TILE / nq).min(list.len());
        let mut terms = vec![Term::default(); rows * nq];
        let mut staged = d.to_vec();
        let grad = staged.as_chunks_mut::<3>().0;
        let mut eq = [(0.0, 0.0); 2];
        #[cfg(test)]
        let (pairs, chunks) = {
            use std::sync::atomic::AtomicUsize;
            (AtomicUsize::new(0), AtomicUsize::new(0))
        };
        for batch in list.chunks(rows) {
            let tile = &mut terms[..batch.len() * nq];
            tile.par_chunks_mut(CHUNK)
                .enumerate()
                .try_for_each(|(k, chunk)| {
                    for (offset, t) in chunk.iter_mut().enumerate() {
                        let pair = k * CHUNK + offset;
                        let (j, iq) = (batch[pair / nq], pair % nq);
                        *t = term(
                            x[qp.iqseq[iq]],
                            &x[j..j + 3],
                            &params[2 * iq..2 * iq + 2],
                            lam,
                        )?;
                    }
                    #[cfg(test)]
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        pairs.fetch_add(chunk.len(), Relaxed);
                        chunks.fetch_add(1, Relaxed);
                    }
                    Some(())
                })?;
            for (&j, row) in batch.iter().zip(tile.chunks_exact(nq)) {
                for (&i, t) in qp.iqseq.iter().zip(row) {
                    for (e, sites) in eq.iter_mut().zip(&t.energy) {
                        for &(el, lj) in sites {
                            e.0 += el;
                            e.1 += lj;
                        }
                    }
                    let p: [[f64; 3]; 3] = std::array::from_fn(|site| {
                        std::array::from_fn(|k| t.dv[site] * (x[j + site][k] - x[i][k]))
                    });
                    for (k, g) in grad[i].iter_mut().enumerate() {
                        *g = *g - p[0][k] - p[1][k] - p[2][k];
                    }
                    for (site, xyz) in p.iter().enumerate() {
                        for (g, &product) in grad[j + site].iter_mut().zip(xyz) {
                            *g += product;
                        }
                    }
                }
            }
        }
        // Every term (including zero-weight terms) feeds one of these sums.
        // With only +, -, * remaining, an Inf or NaN in a term, product or
        // running sum cannot subsequently become finite. Check before commit.
        if !eq.iter().all(|(el, lj)| el.is_finite() && lj.is_finite())
            || !staged.iter().all(|v| v.is_finite())
        {
            return None;
        }
        d.copy_from_slice(&staged);
        #[cfg(test)]
        COMPLETED.set((pairs.into_inner(), chunks.into_inner()));
        Some(eq.to_vec())
    }
}
