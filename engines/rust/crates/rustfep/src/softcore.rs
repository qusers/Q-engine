//! Nonlinear soft-core (Gapsys, Beutler) for Q-atom nonbonded pairs, from Q
//! branch `feature/softcore-charge-changing` at `998f7498a4`
//! (`qsoftcore.f90`; `qatom.f90`: `softcore_lj_pair`,
//! `softcore_init_nonlinear`; `md.f90`: the nonlinear branch of
//! `nonbon2_qq`, `nonbon2_qp_nonlinear`, `nonbon2_qw_softcore`,
//! `foreign_shape_qq/qp/qw`, `evaluate_foreign_correction_work`). See
//! `specifications/softcore-nonlinear.md`.
//!
//! Q-specific behaviour reproduced exactly:
//! - **State convention.** Each state's soft length uses its own
//!   decoupling `max(0, 1 − λ_s)`: a fully coupled state has no soft core.
//! - **Two radius paths.** For LJ code 1 pairs in the ordinary force call,
//!   the radii come from the start-up table (LJ set 1, the Coulomb factor
//!   `α_Q (1−λ)^{1/6}` times the partner-charge factor at run time). LJ
//!   code 3 pairs, and every pair during a direct foreign-Hamiltonian
//!   evaluation, use the general formulas (`α_Q (1 + σ_Q|q_i q_j|)
//!   (1−λ)^{1/6}`), which round differently.
//! - **Charge products.** `nonbon2_qq` multiplies charges in `real(8)`
//!   locals; the Q–ordinary and Q–water kernels multiply the default-`REAL`
//!   charges in single precision before widening.
//! - **Pair LJ.** `softcore_lj_pair`: arithmetic `c12 = ε·Rmin¹²`,
//!   `c6 = 2ε·Rmin⁶`, `σ = Rmin/2^{1/6}`; geometric `c12 = A_i A_j`,
//!   `c6 = B_i B_j`, `σ = (c12/c6)^{1/6}`, 3 Å when only one is nonzero.
//! - **Water.** The Q–water kernel takes the LJ code from the Q atom's
//!   topology type, the Q atom's LJ set 1 and the water's set of that code.

#[cfg(target_arch = "x86_64")]
mod beutler_work;
// Exercise the portable paths as well as AVX. These tests use no x86 intrinsics.
pub(crate) mod exterior;
mod fast;
#[cfg(test)]
#[path = "softcore/beutler_work/tests.rs"]
mod work_tests;
#[cfg(target_arch = "x86_64")]
pub(crate) use fast::qw_avx::linear as qw_linear_avx;
pub(crate) mod qw_replay;

use crate::fep::{Fep, SoftcoreMethod};
use crate::md::{Energies, RestScale};
use crate::nonbonded::SolutePairs;
use crate::qnonbonded::{QEnergies, QPPair, QPairs};

/// `SOFTCORE_SIGMA_FALLBACK` (Å).
const SIGMA_FALLBACK: f64 = 3.0;

/// Q's `x**6` (see `fep::pow6`).
#[inline]
fn pow6(x: f64) -> f64 {
    let x2 = x * x;
    let x3 = x2 * x;
    x3 * x3
}

#[inline]
fn sixth_root(x: f64) -> f64 {
    x.powf(1.0 / 6.0)
}

// ---------------------------------------------------------------------------
// qsoftcore.f90

pub fn beutler_lj_radius(alpha_lj: f64, sigma: f64, decoupling: f64) -> f64 {
    let d = decoupling.max(0.0);
    sigma.max(0.0) * sixth_root(alpha_lj.max(0.0) * (d * d))
}

pub fn beutler_coulomb_radius(alpha_c: f64, decoupling: f64) -> f64 {
    alpha_c.max(0.0).sqrt() * decoupling.max(0.0)
}

/// `(energy, dV/dr/r, exact_overlap)`.
pub fn eval_beutler_lj(c12: f64, c6: f64, r_sc: f64, r2: f64) -> (f64, f64, bool) {
    let denominator = r2 * r2 * r2 + pow6(r_sc);
    let overlap = denominator <= 0.0;
    if c12 == 0.0 && c6 == 0.0 {
        return (0.0, 0.0, overlap);
    }
    if overlap {
        return (f64::MAX, 0.0, overlap);
    }
    let va = c12 / (denominator * denominator);
    let vb = c6 / denominator;
    (
        va - vb,
        (-12.0 * va + 6.0 * vb) * (r2 * r2) / denominator,
        false,
    )
}

pub fn eval_beutler_coulomb(qq: f64, r_sc: f64, r2: f64) -> (f64, f64, bool) {
    let denominator = r2 + r_sc * r_sc;
    let overlap = denominator <= 0.0;
    if qq == 0.0 {
        return (0.0, 0.0, overlap);
    }
    if overlap {
        return (f64::MAX.copysign(qq), 0.0, overlap);
    }
    let energy = qq / denominator.sqrt();
    (energy, -energy / denominator, false)
}

#[inline(always)]
fn beutler_lj_energy_r6(c12: f64, c6: f64, r6: f64, r_sc6: f64) -> f64 {
    let denominator = r6 + r_sc6;
    if denominator <= 0.0 {
        return f64::MAX;
    }
    let va = c12 / (denominator * denominator);
    let vb = c6 / denominator;
    va - vb
}

#[inline(always)]
fn beutler_coulomb_energy_r2(qq: f64, r2: f64, r_sc2: f64) -> f64 {
    if qq == 0.0 {
        return 0.0;
    }
    let denominator = r2 + r_sc2;
    if denominator <= 0.0 {
        return f64::MAX.copysign(qq);
    }
    qq / denominator.sqrt()
}

pub fn beutler_lj_energy_difference(c12: f64, c6: f64, source: f64, target: f64, r2: f64) -> f64 {
    if source == target {
        return 0.0;
    }
    eval_beutler_lj(c12, c6, target, r2).0 - eval_beutler_lj(c12, c6, source, r2).0
}

pub fn beutler_coulomb_energy_difference(qq: f64, source: f64, target: f64, r2: f64) -> f64 {
    if source == target {
        return 0.0;
    }
    eval_beutler_coulomb(qq, target, r2).0 - eval_beutler_coulomb(qq, source, r2).0
}

pub fn gapsys_lj_radius(alpha_lj: f64, sigma_lj: f64, decoupling: f64) -> f64 {
    let omw = decoupling.max(0.0);
    if alpha_lj <= 0.0 || sigma_lj <= 0.0 || omw <= 0.0 {
        0.0
    } else {
        alpha_lj * sixth_root((26.0 / 7.0) * pow6(sigma_lj) * omw)
    }
}

/// `qi_e`, `qj_e`: physical charges (e), without Q's `sqrt(coulomb_constant)`.
pub fn gapsys_coulomb_radius(alpha_q: f64, sigma_q: f64, qi_e: f64, qj_e: f64, dec: f64) -> f64 {
    let omw = dec.max(0.0);
    if alpha_q <= 0.0 || omw <= 0.0 {
        0.0
    } else {
        alpha_q * (1.0 + sigma_q * (qi_e * qj_e).abs()) * sixth_root(omw)
    }
}

/// The soft (quadratic) LJ coefficients `a, b, c` at radius `r_sc`.
#[inline]
fn gapsys_lj_abc(c12: f64, c6: f64, r_sc: f64) -> (f64, f64, f64) {
    let inv = 1.0 / r_sc;
    let inv2 = inv * inv;
    let inv6 = inv2 * inv2 * inv2;
    let inv7 = inv6 * inv;
    let inv8 = inv6 * inv2;
    let inv12 = inv6 * inv6;
    let inv13 = inv12 * inv;
    let inv14 = inv12 * inv2;
    (
        78.0 * c12 * inv14 - 21.0 * c6 * inv8,
        168.0 * c12 * inv13 - 48.0 * c6 * inv7,
        91.0 * c12 * inv12 - 28.0 * c6 * inv6,
    )
}

#[inline]
fn gapsys_lj_contact(c12: f64, c6: f64, r_sc: f64) -> f64 {
    let inv = 1.0 / r_sc;
    let inv2 = inv * inv;
    let inv6 = inv2 * inv2 * inv2;
    let inv12 = inv6 * inv6;
    91.0 * c12 * inv12 - 28.0 * c6 * inv6
}

pub fn eval_gapsys_lj(c12: f64, c6: f64, r_sc: f64, r2: f64) -> (f64, f64, bool) {
    let overlap = r2 <= 0.0;
    if c12 == 0.0 && c6 == 0.0 {
        return (0.0, 0.0, overlap);
    }
    if overlap {
        let e = if r_sc > 0.0 {
            gapsys_lj_contact(c12, c6, r_sc)
        } else {
            f64::MAX
        };
        return (e, 0.0, overlap);
    }
    let r = r2.sqrt();
    if r_sc > 0.0 && r < r_sc {
        let (a, b, c) = gapsys_lj_abc(c12, c6, r_sc);
        (a * r2 - b * r + c, (2.0 * a * r - b) / r, false)
    } else {
        let invr2 = 1.0 / r2;
        let invr6 = invr2 * invr2 * invr2;
        let va = c12 * invr6 * invr6;
        let vb = c6 * invr6;
        (va - vb, (-12.0 * va + 6.0 * vb) * invr2, false)
    }
}

fn gapsys_lj_energy(c12: f64, c6: f64, r_sc: f64, r2: f64) -> f64 {
    if c12 == 0.0 && c6 == 0.0 {
        0.0
    } else if r2 <= 0.0 {
        if r_sc <= 0.0 {
            f64::MAX
        } else {
            gapsys_lj_contact(c12, c6, r_sc)
        }
    } else {
        let r = r2.sqrt();
        if r_sc > 0.0 && r < r_sc {
            let (a, b, c) = gapsys_lj_abc(c12, c6, r_sc);
            a * r2 - b * r + c
        } else {
            let invr2 = 1.0 / r2;
            let invr6 = invr2 * invr2 * invr2;
            c12 * invr6 * invr6 - c6 * invr6
        }
    }
}

#[inline]
fn gapsys_q_abc(qq: f64, r_sc: f64) -> (f64, f64, f64) {
    let inv = 1.0 / r_sc;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    (qq * inv3, 3.0 * qq * inv2, 3.0 * qq * inv)
}

fn gapsys_coulomb_energy(qq: f64, r_sc: f64, r2: f64) -> f64 {
    if qq == 0.0 {
        0.0
    } else if r2 <= 0.0 {
        if r_sc <= 0.0 {
            f64::MAX.copysign(qq)
        } else {
            3.0 * qq / r_sc
        }
    } else {
        let r = r2.sqrt();
        if r_sc > 0.0 && r < r_sc {
            let (a, b, c) = gapsys_q_abc(qq, r_sc);
            a * r2 - b * r + c
        } else {
            qq * (1.0 / r)
        }
    }
}

pub fn gapsys_lj_energy_difference(c12: f64, c6: f64, source: f64, target: f64, r2: f64) -> f64 {
    let m = source.max(target);
    if (c12 == 0.0 && c6 == 0.0) || r2 >= m * m {
        0.0
    } else {
        gapsys_lj_energy(c12, c6, target, r2) - gapsys_lj_energy(c12, c6, source, r2)
    }
}

pub fn gapsys_coulomb_energy_difference(qq: f64, source: f64, target: f64, r2: f64) -> f64 {
    let m = source.max(target);
    if qq == 0.0 || r2 >= m * m {
        0.0
    } else {
        gapsys_coulomb_energy(qq, target, r2) - gapsys_coulomb_energy(qq, source, r2)
    }
}

pub fn eval_gapsys_coulomb(qq: f64, r_sc: f64, r2: f64) -> (f64, f64, bool) {
    let overlap = r2 <= 0.0;
    if qq == 0.0 {
        return (0.0, 0.0, overlap);
    }
    if overlap {
        let e = if r_sc > 0.0 {
            3.0 * qq / r_sc
        } else {
            f64::MAX.copysign(qq)
        };
        return (e, 0.0, overlap);
    }
    let r = r2.sqrt();
    if r_sc > 0.0 && r < r_sc {
        let (a, b, c) = gapsys_q_abc(qq, r_sc);
        (a * r2 - b * r + c, (2.0 * a * r - b) / r, false)
    } else {
        let invr = 1.0 / r;
        let invr2 = 1.0 / r2;
        let energy = qq * invr;
        (energy, -energy * invr2, false)
    }
}

// ---------------------------------------------------------------------------
// Method dispatch (qatom.f90)

impl SoftcoreMethod {
    /// `nonlinear_lj_radius`.
    pub fn lj_radius(&self, sigma: f64, decoupling: f64) -> f64 {
        match *self {
            SoftcoreMethod::Beutler { alpha_lj, .. } => {
                beutler_lj_radius(alpha_lj, sigma, decoupling)
            }
            SoftcoreMethod::Gapsys { alpha_lj, .. } => {
                gapsys_lj_radius(alpha_lj, sigma, decoupling)
            }
            SoftcoreMethod::Standard => 0.0,
        }
    }

    /// `nonlinear_coulomb_radius`.
    pub fn coulomb_radius(&self, qi_e: f64, qj_e: f64, decoupling: f64) -> f64 {
        match *self {
            SoftcoreMethod::Beutler { alpha_c, .. } => beutler_coulomb_radius(alpha_c, decoupling),
            SoftcoreMethod::Gapsys {
                alpha_q, sigma_q, ..
            } => gapsys_coulomb_radius(alpha_q, sigma_q, qi_e, qj_e, decoupling),
            SoftcoreMethod::Standard => 0.0,
        }
    }

    /// `nonlinear_charge_factor`.
    pub fn charge_factor(&self, qi_e: f64, qj_e: f64) -> f64 {
        match *self {
            SoftcoreMethod::Gapsys { sigma_q, .. } => 1.0 + sigma_q * (qi_e * qj_e).abs(),
            _ => 1.0,
        }
    }

    fn beutler(&self) -> bool {
        matches!(self, SoftcoreMethod::Beutler { .. })
    }

    /// `eval_softcore_lj`.
    pub fn eval_lj(&self, c12: f64, c6: f64, rsc: f64, r2: f64) -> (f64, f64, bool) {
        if self.beutler() {
            eval_beutler_lj(c12, c6, rsc, r2)
        } else {
            eval_gapsys_lj(c12, c6, rsc, r2)
        }
    }

    /// `eval_softcore_coulomb`.
    pub fn eval_coulomb(&self, qq: f64, rsc: f64, r2: f64) -> (f64, f64, bool) {
        if self.beutler() {
            eval_beutler_coulomb(qq, rsc, r2)
        } else {
            eval_gapsys_coulomb(qq, rsc, r2)
        }
    }

    pub fn lj_difference(&self, c12: f64, c6: f64, source: f64, target: f64, r2: f64) -> f64 {
        if self.beutler() {
            beutler_lj_energy_difference(c12, c6, source, target, r2)
        } else {
            gapsys_lj_energy_difference(c12, c6, source, target, r2)
        }
    }

    pub fn coulomb_difference(&self, qq: f64, source: f64, target: f64, r2: f64) -> f64 {
        if self.beutler() {
            beutler_coulomb_energy_difference(qq, source, target, r2)
        } else {
            gapsys_coulomb_energy_difference(qq, source, target, r2)
        }
    }
}

/// `softcore_lj_pair`: `(c12, c6, sigma)` from per-atom parameters (`a`,
/// `b`: arithmetic `Rmin/2`, `sqrt ε`; geometric `sqrt C12`, `sqrt C6`).
pub fn lj_pair(geometric: bool, ai: f64, bi: f64, aj: f64, bj: f64) -> (f64, f64, f64) {
    if geometric {
        let (c12, c6) = (ai * aj, bi * bj);
        let sigma = if c12 > 0.0 && c6 > 0.0 {
            sixth_root(c12 / c6)
        } else if c12 != 0.0 || c6 != 0.0 {
            SIGMA_FALLBACK
        } else {
            0.0
        };
        (c12, c6, sigma)
    } else {
        let rmin = ai + aj;
        let a6 = pow6(rmin);
        (
            bi * bj * a6 * a6,
            2.0 * bi * bj * a6,
            rmin / sixth_root(2.0),
        )
    }
}

fn overlap_die(what: &str) -> ! {
    panic!("nonlinear softcore encountered exact overlap in an active {what} pair")
}

// ---------------------------------------------------------------------------
// Start-up tables and kernels

/// Nonlinear soft-core state of the Q atoms (two states).
#[derive(Debug, Clone)]
pub struct Nonlinear {
    pub method: SoftcoreMethod,
    /// `softcore_enabled[q][state]`.
    pub enabled: Vec<Vec<bool>>,
    /// `softcore_lj_rsc(q, column, state)` at the start-up λ, column a
    /// topology type (0-based) or `natyps + q`.
    lj_rsc: Vec<f64>,
    /// `softcore_q_lambda_factor(q, state)`.
    q_factor: Vec<f64>,
    /// `lj_rsc` at unit decoupling (`lj_radius(sigma, 1)`), so NEQ can
    /// rescale the table per step ([`Nonlinear::set_lambdas`], Gapsys:
    /// `r(λ) = r(1)·(1−λ)^{1/6}`). Not used by equilibrium runs.
    lj_unit: Vec<f64>,
    /// The bits of the λ the radius tables (`lj_rsc`, `q_factor`,
    /// `fast_qp`) hold: the start-up λ, or the last NEQ λ.
    pub(crate) table_lambdas: Vec<u64>,
    /// Weights used to construct the startup radii (including signed zero).
    source: Option<[u64; 2]>,
    /// `sqrt(coulomb_constant)`.
    pub(crate) sqrt_cc: f64,
    pub(crate) natyps: usize,
    pub(crate) nstates: usize,
    geometric: bool,
    /// Per (q, topology type, state, LJ code 1 or 3): `(c12, c6, sigma)`
    /// (`ensure_softcore_pair_tables`).
    qp_pairs: Vec<(f64, f64, f64)>,
    /// Precomputed per-`(iq, state)` maximum `sigma` across all partner types and LJ codes 1/3,
    /// and maximum Gapsys Coulomb `charge_factor` against the largest solute charge.
    max_sigma_qp: Vec<f64>,
    max_qfactor_qp: Vec<f64>,
    /// `foreign_hamiltonian_evaluation`: the general radius path for every
    /// pair (direct foreign-Hamiltonian evaluation).
    pub general: bool,
    /// Fast-mode Q–ordinary tables (`fast.rs`).
    fast_qp: fast::FastQp,
    /// Fast-mode Q–water tables, built at the first fast call (they need
    /// the solvent) for that call's λ.
    fast_qw: std::sync::OnceLock<fast::QwTables>,
    /// Cached `correction_work` bounds and water tables for the run's
    /// `(source, targets)` pair (bit-identical in both modes).
    foreign_cache: std::sync::OnceLock<ForeignCache>,
}

/// NEQ: the Q–ordinary pairs and (water, Q atom) pairs that can lie inside a
/// soft-core radius until the next pair-list update, so the per-step work
/// increment ([`Nonlinear::correction_work`]) scans these instead of the whole
/// Q lists. Built from the lists at coordinates `x0` with the largest radii
/// (unit decoupling) plus `WORK_NEAR_SKIN`; valid while no watched atom
/// (solute atoms and water oxygens: the atoms the scan's distance tests use)
/// has moved more than half the skin from `x0`. The entries keep list order
/// per block, and a pair left out fails the full scan's own radius test, so
/// the result is the full scan's bit for bit.
#[derive(Debug, Clone)]
pub struct WorkNear {
    x0: Vec<f64>,
    /// The atoms whose displacement decides validity.
    watch: Vec<u32>,
    blocks: bool,
    n_qp: usize,
    n_qw: usize,
    /// Per block (one block without `blocks`).
    qp: Vec<Vec<crate::qnonbonded::QPPair>>,
    /// Per block: (water oxygen, index among the soft-core Q atoms).
    qw: Vec<Vec<(usize, u32)>>,
    /// The largest soft radii (unit decoupling, per unit sigma / charge
    /// factor) the lists were built for.
    unit_lj: f64,
    unit_q: f64,
    /// The scan's tables at those radii. `any_enabled` and the water pair
    /// parameters do not depend on λ, and `qp_bound2` bounds every λ's
    /// per-state radius test, so a step with valid near lists reuses them
    /// and computes only the water radii of its own λ (`water_core`).
    stat: ForeignCache,
    /// The enabled entries of the Q–Q list with their λ-independent pair
    /// parameters, in the scan's order (state, then list order).
    qq: Vec<QqStatic>,
}

/// `correction_work`'s Q–water radii for soft radii up to `max_lj`, `max_q` per
/// state: per (Q atom, state, water site) the squared largest radius, and per
/// Q atom the squared coarse bound on the oxygen distance (hydrogens lie within
/// 2 Å of their oxygen).
fn water_core(
    params: &[[WaterSite; 2]],
    ns: usize,
    max_lj: &[f64],
    max_q: &[f64],
) -> (Vec<[f64; 2]>, Vec<f64>) {
    let core2: Vec<[f64; 2]> = params
        .iter()
        .enumerate()
        .map(|(k, w)| {
            let s = k % ns;
            std::array::from_fn(|site| {
                let c = (max_lj[s] * w[site].sigma).max(max_q[s] * w[site].qfactor);
                c * c
            })
        })
        .collect();
    let qw_bound2: Vec<f64> = (0..params.len() / ns)
        .map(|iq| {
            let (mut o, mut h) = (0.0f64, 0.0f64);
            for s in 0..ns {
                let c2 = core2[iq * ns + s];
                o = o.max(c2[0].sqrt());
                h = h.max(c2[1].sqrt());
            }
            let b = o.max(h + 2.0) * (1.0 + 1e-9);
            b * b
        })
        .collect();
    (core2, qw_bound2)
}

/// One enabled Q–Q list entry of one state: atoms and the pair parameters
/// `foreign_shape_qq` derives from the FEP file (none depends on λ or x).
#[derive(Debug, Clone, Copy)]
struct QqStatic {
    s: usize,
    /// Q atoms in the pair (REST2 factor).
    n_q: u8,
    i: usize,
    j: usize,
    c12: f64,
    c6: f64,
    qq: f64,
    sigma: f64,
    qfactor: f64,
}

/// Å. A pair enters the NEQ near list if it is closer than its largest
/// soft-core radius plus this.
const WORK_NEAR_SKIN: f64 = 3.0;

#[derive(Debug, Clone)]
struct BeutlerQpEntry {
    c12: f64,
    c6: f64,
    src_l6: f64,
    has_lj: bool,
    /// Offset into `BeutlerForeignTables::qp_tl6` / `qp_lj_diff` (stride `nt`).
    t_off: u32,
}

#[derive(Debug, Clone, Copy, Default)]
struct BeutlerQwSite {
    on: bool,
    has_lj: bool,
    c12: f64,
    c6: f64,
    qq: f64,
    src_l6: f64,
    /// Offset into `BeutlerForeignTables::qw_tl6` / `qw_lj_diff` (stride `nt`).
    t_off: u32,
}

#[derive(Debug, Clone)]
struct BeutlerForeignTables {
    /// Per-state source Coulomb radius squared (`src_q[s]^2`).
    src_q2: Vec<f64>,
    /// Flat `[s * nt + k]` target weights (`1 - targets[k]` for s=0, `targets[k]` for s=1).
    w: Vec<f64>,
    /// Flat `[s * nt + k]` target Coulomb radius squared (`tgt_q[s][k]^2`).
    tgt_q2: Vec<f64>,
    /// Flat `[s * nt + k]` whether `src_q[s] != tgt_q[s][k]`.
    q_diff: Vec<bool>,
    /// Indexed by `((iq * natyps + jt) * ns + s) * 2 + code_idx`.
    qp: Vec<BeutlerQpEntry>,
    qp_tl6: Vec<f64>,
    qp_lj_diff: Vec<bool>,
    /// Indexed by `iq * ns + s`: `[O, H]`.
    qw: Vec<[BeutlerQwSite; 2]>,
    qw_tl6: Vec<f64>,
    qw_lj_diff: Vec<bool>,
    any_h_lj: bool,
}

#[derive(Debug, Clone)]
struct ForeignCache {
    source: Vec<f64>,
    targets: Vec<f64>,
    has_wat: bool,
    any_enabled: Vec<bool>,
    qp_bound2: Vec<f64>,
    water_params: Vec<[WaterSite; 2]>,
    core2: Vec<[f64; 2]>,
    qw_bound2: Vec<f64>,
    beutler: Option<BeutlerForeignTables>,
}

#[inline]
fn qp_delta(x: &[[f64; 3]], i: usize, j: usize) -> [f64; 3] {
    let (xi, xj) = (x[i], x[j]);
    [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]]
}

#[inline]
fn add_qp_state(
    [dv, vel, va]: [f64; 3],
    dx: [f64; 3],
    i: usize,
    j: usize,
    d: &mut [[f64; 3]],
    e: &mut QEnergies,
) {
    for k in 0..3 {
        d[i][k] -= dv * dx[k];
    }
    for k in 0..3 {
        d[j][k] += dv * dx[k];
    }
    e.qp_el += vel;
    e.qp_vdw += va;
}

impl Nonlinear {
    /// `softcore_init_nonlinear` and `ensure_softcore_pair_tables`.
    pub fn new(fep: &Fep, qp: &QPairs, sp: &SolutePairs, lambdas: &[f64], cc: f64) -> Nonlinear {
        let nqat = qp.iqseq.len();
        let natyps = qp.natyps;
        let nstates = qp.nstates;
        let enabled = fep.softcore_enabled();
        let geometric = sp.geometric;
        let width = natyps + nqat;
        let mut lj_rsc = vec![0.0; nqat * width * nstates];
        let mut lj_unit = vec![0.0; nqat * width * nstates];
        let mut q_factor = vec![0.0; nqat * nstates];
        let method = fep.softcore_method;
        let pair_enabled = |iq: usize, col: usize, s: usize| {
            if col < natyps {
                enabled[iq][s]
            } else {
                enabled[iq][s] || enabled[col - natyps][s]
            }
        };
        for s in 0..nstates {
            let decoupling = (1.0 - lambdas[s]).max(0.0);
            for iq in 0..nqat {
                q_factor[iq * nstates + s] = method.coulomb_radius(0.0, 0.0, decoupling);
                let ti = qp.qiac[iq][s];
                for col in 0..width {
                    if !pair_enabled(iq, col, s) {
                        continue;
                    }
                    let (aj, bj) = if col < natyps {
                        (sp.avdw[col][0], sp.bvdw[col][0])
                    } else {
                        let tj = qp.qiac[col - natyps][s];
                        (qp.qavdw[tj][0], qp.qbvdw[tj][0])
                    };
                    let (_, _, sigma) =
                        lj_pair(geometric, qp.qavdw[ti][0], qp.qbvdw[ti][0], aj, bj);
                    lj_rsc[(iq * width + col) * nstates + s] = method.lj_radius(sigma, decoupling);
                    lj_unit[(iq * width + col) * nstates + s] = method.lj_radius(sigma, 1.0);
                }
            }
        }
        let mut qp_pairs = vec![(0.0, 0.0, 0.0); nqat * natyps * nstates * 2];
        for (code_slot, code) in [(0usize, 0usize), (1, 2)] {
            for s in 0..nstates {
                for jt in 0..natyps {
                    for iq in 0..nqat {
                        let ti = qp.qiac[iq][s];
                        qp_pairs[((iq * natyps + jt) * nstates + s) * 2 + code_slot] = lj_pair(
                            geometric,
                            qp.qavdw[ti][code],
                            qp.qbvdw[ti][code],
                            sp.avdw[jt][code],
                            sp.bvdw[jt][code],
                        );
                    }
                }
            }
        }
        let sqrt_cc = cc.sqrt();
        let qmax = sp.atoms[..sp.nat_solute]
            .iter()
            .map(|a| f64::from(a.crg).abs())
            .fold(0.0, f64::max)
            / sqrt_cc;
        let mut max_sigma_qp = vec![0.0; nqat * nstates];
        let mut max_qfactor_qp = vec![0.0; nqat * nstates];
        for iq in 0..nqat {
            for s in 0..nstates {
                let mut ms = 0.0f64;
                for jt in 0..natyps {
                    let base = ((iq * natyps + jt) * nstates + s) * 2;
                    ms = ms.max(qp_pairs[base].2).max(qp_pairs[base + 1].2);
                }
                max_sigma_qp[iq * nstates + s] = ms;
                max_qfactor_qp[iq * nstates + s] =
                    method.charge_factor((f64::from(qp.qcrg[iq][s]) / sqrt_cc).abs(), qmax);
            }
        }
        let mut nl = Nonlinear {
            method,
            enabled,
            lj_rsc,
            q_factor,
            lj_unit,
            table_lambdas: lambdas.iter().map(|l| l.to_bits()).collect(),
            source: match lambdas {
                &[a, b] => Some([a.to_bits(), b.to_bits()]),
                _ => None,
            },
            sqrt_cc,
            natyps,
            nstates,
            geometric,
            qp_pairs,
            max_sigma_qp,
            max_qfactor_qp,
            general: false,
            fast_qp: fast::FastQp::default(),
            fast_qw: std::sync::OnceLock::new(),
            foreign_cache: std::sync::OnceLock::new(),
        };
        nl.fast_qp = fast::FastQp::new(&nl, qp, sp);
        nl
    }

    /// NEQ (`[lambda_scaling]`, Gapsys only): moves the λ-dependent radius
    /// tables of the ordinary force call to `lambdas` — the LJ table as
    /// `r(1)·(1−λ_s)^{1/6}`, the Coulomb factor `α_Q (1−λ_s)^{1/6}`, the
    /// fast-mode Q–ordinary tables in place, and the fast-mode Q–water
    /// tables dropped (rebuilt, O(nqat), at the next fast call). O(nqat ×
    /// (natyps + nqat)) multiplications and two sixth roots per call; a
    /// no-op when the tables already hold `lambdas`. Equilibrium runs never
    /// call it, so their tables (and results) are unchanged. The radii
    /// equal the start-up table's up to rounding (`r(1)·d^{1/6}` instead of
    /// `α (26/7 σ⁶ d)^{1/6}`).
    pub fn set_lambdas(&mut self, lambdas: &[f64]) {
        assert!(
            !self.method.beutler(),
            "NEQ radius rescaling is implemented for Gapsys only"
        );
        if lambdas.len() == self.table_lambdas.len()
            && lambdas
                .iter()
                .zip(&self.table_lambdas)
                .all(|(l, &b)| l.to_bits() == b)
        {
            return;
        }
        let ns = self.nstates;
        let nqat = self.enabled.len();
        let width = self.natyps + nqat;
        for (s, &lambda) in lambdas[..ns].iter().enumerate() {
            let decoupling = (1.0f64 - lambda).max(0.0);
            let scale = sixth_root(decoupling);
            let qf = self.method.coulomb_radius(0.0, 0.0, decoupling);
            for iq in 0..nqat {
                self.q_factor[iq * ns + s] = qf;
                for col in 0..width {
                    let k = (iq * width + col) * ns + s;
                    self.lj_rsc[k] = self.lj_unit[k] * scale;
                }
            }
        }
        let mut fq = std::mem::take(&mut self.fast_qp);
        fq.refresh(self);
        self.fast_qp = fq;
        self.fast_qw = std::sync::OnceLock::new();
        self.table_lambdas = lambdas.iter().map(|l| l.to_bits()).collect();
    }

    pub(crate) fn rsc_table(&self, iq: usize, col: usize, s: usize) -> f64 {
        let width = self.natyps + self.enabled.len();
        self.lj_rsc[(iq * width + col) * self.nstates + s]
    }

    /// Unit-decoupling LJ soft radius (`lj_radius(sigma, 1.0)`) for Gapsys NEQ
    /// rescaling (`r_sc(λ) = lj_unit * (1 - λ_s)^{1/6}`).
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn lj_unit_table(&self, iq: usize, col: usize, s: usize) -> f64 {
        let width = self.natyps + self.enabled.len();
        self.lj_unit[(iq * width + col) * self.nstates + s]
    }

    pub(crate) fn q_factor(&self, iq: usize, s: usize) -> f64 {
        self.q_factor[iq * self.nstates + s]
    }

    fn pair_enabled(&self, iq: usize, jq: Option<usize>, s: usize) -> bool {
        self.enabled[iq][s] || jq.is_some_and(|jq| self.enabled[jq][s])
    }

    /// Radii of one pair: table path (LJ code 1, ordinary force call) or
    /// general path, `(r_sc_lj, r_sc_q)`.
    #[allow(clippy::too_many_arguments)]
    fn radii(
        &self,
        iq: usize,
        col: usize,
        s: usize,
        code: u8,
        sigma: f64,
        qi_e: f64,
        qj_e: f64,
        lambda: f64,
    ) -> (f64, f64) {
        if self.general || code != 1 {
            let decoupling = (1.0 - lambda).max(0.0);
            (
                self.method.lj_radius(sigma, decoupling),
                self.method.coulomb_radius(qi_e, qj_e, decoupling),
            )
        } else {
            (
                self.rsc_table(iq, col, s),
                self.q_factor(iq, s) * self.method.charge_factor(qi_e, qj_e),
            )
        }
    }

    /// The nonlinear branch of `nonbon2_qq` (Q–Q and Q–solute entries of
    /// the Q–Q list, both rules).
    pub fn qq_energy(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [crate::qnonbonded::QEnergies],
    ) {
        self.qq_energy_rest(qp, sp, lambdas, RestScale::default(), x, d, eq);
    }

    /// REST2-aware [`Self::qq_energy`]: Q–Q pairs scale forces by `rest.full`;
    /// near-Q–ordinary pairs scale forces by `rest.half`.
    #[allow(clippy::too_many_arguments)]
    pub fn qq_energy_rest(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        lambdas: &[f64],
        rest: RestScale,
        x: &[f64],
        d: &mut [f64],
        eq: &mut [crate::qnonbonded::QEnergies],
    ) {
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        let scaled = rest.is_scaled();
        for s in 0..self.nstates {
            for p in &qp.qq[s] {
                let i = qp.iqseq[p.iq];
                let code = p.ljcod;
                assert!(
                    code != 2,
                    "nonlinear softcore does not support exponential Q-Q nonbonded pairs"
                );
                let c = usize::from(code - 1);
                let ti = qp.qiac[p.iq][s];
                let qi = f64::from(qp.qcrg[p.iq][s]);
                let (c12, c6, sigma, qj, col) = match p.jq {
                    Some(jq) => {
                        let tj = qp.qiac[jq][s];
                        let (a, b, sg) = lj_pair(
                            self.geometric,
                            qp.qavdw[ti][c],
                            qp.qbvdw[ti][c],
                            qp.qavdw[tj][c],
                            qp.qbvdw[tj][c],
                        );
                        (a, b, sg, f64::from(qp.qcrg[jq][s]), self.natyps + jq)
                    }
                    None => {
                        let tj = sp.iac[p.j];
                        let (a, b, sg) = lj_pair(
                            self.geometric,
                            qp.qavdw[ti][c],
                            qp.qbvdw[ti][c],
                            sp.avdw[tj][c],
                            sp.bvdw[tj][c],
                        );
                        (a, b, sg, f64::from(sp.atoms[p.j].crg), tj)
                    }
                };
                let (rsc_lj, rsc_q) = if self.pair_enabled(p.iq, p.jq, s) {
                    let (qi_e, qj_e) = (qi / self.sqrt_cc, qj / self.sqrt_cc);
                    self.radii(p.iq, col, s, code, sigma, qi_e, qj_e, lambdas[s])
                } else {
                    (0.0, 0.0)
                };
                let (xi, xj) = (x[i], x[p.j]);
                let dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
                let r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                let mut qq = qi * qj * p.el_scale;
                if code == 3 {
                    qq *= sp.el14_scale;
                }
                let (va, dv_lj, ov_lj) = self.method.eval_lj(c12, c6, rsc_lj, r2);
                let (vel, dv_el, ov_q) = self.method.eval_coulomb(qq, rsc_q, r2);
                if (ov_lj || ov_q) && lambdas[s] > 1.0e-12 && (c12 != 0.0 || c6 != 0.0 || qq != 0.0)
                {
                    overlap_die("Q-Q/Q-solute");
                }
                let mut dv = (dv_lj + dv_el) * lambdas[s];
                if scaled {
                    dv *= if p.jq.is_some() { rest.full } else { rest.half };
                }
                for k in 0..3 {
                    d[i][k] -= dv * dx[k];
                }
                for k in 0..3 {
                    d[p.j][k] += dv * dx[k];
                }
                let e = &mut eq[s];
                if p.jq.is_some() {
                    e.qq_el += vel;
                    e.qq_vdw = e.qq_vdw + va - 0.0;
                } else {
                    e.qp_el += vel;
                    e.qp_vdw = e.qp_vdw + va - 0.0;
                }
            }
        }
    }

    pub(crate) fn qp_pair(&self, iq: usize, jt: usize, s: usize, code: u8) -> (f64, f64, f64) {
        let slot = usize::from(code == 3);
        self.qp_pairs[((iq * self.natyps + jt) * self.nstates + s) * 2 + slot]
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn qp_terms(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        p: &QPPair,
        lambdas: &[f64],
        rest_half: f64,
        dx: [f64; 3],
        mut emit: impl FnMut(usize, [f64; 3]),
    ) {
        assert!(
            p.ljcod != 2,
            "nonlinear softcore does not support exponential Q-protein pairs"
        );
        let r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
        let crg_j = sp.atoms[p.j].crg;
        let qj_e = f64::from(crg_j) / self.sqrt_cc;
        let (jt, code) = (sp.iac[p.j], p.ljcod);
        for (s, &lambda) in lambdas[..self.nstates].iter().enumerate() {
            let (c12, c6, sigma) = self.qp_pair(p.iq, jt, s, code);
            let qcrg = qp.qcrg[p.iq][s];
            let (rsc_lj, rsc_q) = if self.enabled[p.iq][s] {
                let qi_e = f64::from(qcrg) / self.sqrt_cc;
                self.radii(p.iq, jt, s, code, sigma, qi_e, qj_e, lambda)
            } else {
                (0.0, 0.0)
            };
            let mut qq = f64::from(qcrg * crg_j);
            if code == 3 {
                qq *= sp.el14_scale;
            }
            let (va, dv_lj, ov_lj) = self.method.eval_lj(c12, c6, rsc_lj, r2);
            let (vel, dv_el, ov_q) = self.method.eval_coulomb(qq, rsc_q, r2);
            if (ov_lj || ov_q) && lambda > 1.0e-12 && (c12 != 0.0 || c6 != 0.0 || qq != 0.0) {
                overlap_die("Q-protein");
            }
            let mut dv = (dv_lj + dv_el) * lambda;
            if rest_half != 1.0 {
                dv *= rest_half;
            }
            emit(s, [dv, vel, va]);
        }
    }

    /// `nonbon2_qp_nonlinear` (sphere, both rules).
    // Scalar dispatch and whole-call exterior fallback must execute the same
    // compiled loop: separate inlined copies can propagate NaN bits differently.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energy(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        list: &[QPPair],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        self.qp_energy_rest(qp, sp, list, lambdas, 1.0, x, d, eq);
    }

    /// REST2-aware [`Self::qp_energy`]: scales forces by `rest_half`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energy_rest(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        list: &[QPPair],
        lambdas: &[f64],
        rest_half: f64,
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        for p in list {
            let i = qp.iqseq[p.iq];
            let dx = qp_delta(x, i, p.j);
            self.qp_terms(qp, sp, p, lambdas, rest_half, dx, |s, t| {
                add_qp_state(t, dx, i, p.j, d, &mut eq[s]);
            });
        }
    }

    /// Evaluate independent pairs on the pool, then replay the pair/state
    /// rows in serial order. In particular the Q atom gets a subtraction,
    /// not an addition with reversed displacement (signed zero matters).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qp_energy_parallel(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        list: &[QPPair],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
        terms: &mut Vec<[f64; 3]>,
    ) {
        self.qp_energy_parallel_rest(qp, sp, list, lambdas, 1.0, x, d, eq, terms);
    }

    /// REST2-aware [`Self::qp_energy_parallel`]: scales forces by `rest_half`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qp_energy_parallel_rest(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        list: &[QPPair],
        lambdas: &[f64],
        rest_half: f64,
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
        terms: &mut Vec<[f64; 3]>,
    ) {
        use rayon::prelude::*;
        let x = x.as_chunks::<3>().0;
        let ns = self.nstates;
        terms.resize(list.len() * ns, [0.0; 3]);
        terms
            .par_chunks_mut(ns)
            .zip(list.par_iter())
            .with_min_len(128)
            .for_each(|(row, p)| {
                let dx = qp_delta(x, qp.iqseq[p.iq], p.j);
                self.qp_terms(qp, sp, p, lambdas, rest_half, dx, |s, t| row[s] = t);
            });
        let d = d.as_chunks_mut::<3>().0;
        for (row, p) in terms.chunks_exact(ns).zip(list) {
            let i = qp.iqseq[p.iq];
            let dx = qp_delta(x, i, p.j);
            for (&t, energy) in row.iter().zip(&mut eq[..ns]) {
                add_qp_state(t, dx, i, p.j, d, energy);
            }
        }
    }

    /// Per (q, state) and site (oxygen, hydrogen): `(c12, c6, sigma, qq,
    /// r_lj, r_q, enabled, qfactor)` of `nonbon2_qw_softcore` and
    /// `foreign_shape_qw`.
    pub(crate) fn water_params(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        lambdas: &[f64],
    ) -> Vec<[WaterSite; 2]> {
        let ns = sp.nat_solute;
        let (iac_ow, iac_hw) = (sp.iac[ns], sp.iac[ns + 1]);
        let nqat = qp.iqseq.len();
        let mut out = Vec::with_capacity(nqat * self.nstates);
        for iq in 0..nqat {
            for s in 0..self.nstates {
                let ti_top = sp.iac[qp.iqseq[iq]];
                let qcrg = qp.qcrg[iq][s];
                let qi_e = f64::from(qcrg) / self.sqrt_cc;
                let tq = qp.qiac[iq][s];
                let site = |iac_w: usize, crg_w: f32| {
                    let code = sp.ljcod[iac_w][ti_top];
                    let c = usize::from(code - 1);
                    let (c12, c6, sigma) = lj_pair(
                        self.geometric,
                        qp.qavdw[tq][0],
                        qp.qbvdw[tq][0],
                        sp.avdw[iac_w][c],
                        sp.bvdw[iac_w][c],
                    );
                    let qj_e = f64::from(crg_w) / self.sqrt_cc;
                    let on = self.enabled[iq][s];
                    let (rlj, rq) = if on {
                        self.radii(iq, iac_w, s, code, sigma, qi_e, qj_e, lambdas[s])
                    } else {
                        (0.0, 0.0)
                    };
                    WaterSite {
                        c12,
                        c6,
                        sigma,
                        qq: f64::from(qcrg * crg_w),
                        rlj,
                        rq,
                        on,
                        qfactor: self.method.charge_factor(qi_e, qj_e),
                    }
                };
                out.push([site(iac_ow, sv.crg_ow), site(iac_hw, sv.crg_hw)]);
            }
        }
        out
    }

    /// `nonbon2_qw_softcore` (SPC and three-atom solvent, both rules):
    /// per-state `(el, vdw)`.
    // The exceptional fallback and its oracle must run the same compiled
    // scalar loop; distinct inlined copies need not propagate NaNs alike.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energy(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        list: &[usize],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) -> Vec<(f64, f64)> {
        self.qw_energy_rest(qp, sp, sv, list, lambdas, 1.0, x, d)
    }

    /// REST2-aware [`Self::qw_energy`]: scales forces by `rest_half`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn qw_energy_rest(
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
        let ns = self.nstates;
        let mut eq = vec![(0.0, 0.0); ns];
        let params = self.water_params(qp, sp, sv, lambdas);
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        for &j in list {
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                let xi = x[i];
                let mut dxs = [[0.0; 3]; 3];
                let mut r2s = [0.0; 3];
                for site in 0..3 {
                    let xj = x[j + site];
                    dxs[site] = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
                    let v = dxs[site];
                    r2s[site] = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                }
                let mut dvs = [0.0; 3];
                for s in 0..ns {
                    let mut vel = [0.0; 3];
                    let mut vlj = [0.0; 3];
                    let w_force = if rest_half == 1.0 {
                        lambdas[s]
                    } else {
                        lambdas[s] * rest_half
                    };
                    for site in 0..3 {
                        let w = &params[iq * ns + s][usize::from(site > 0)];
                        let (e_lj, dv_lj, ov_lj) =
                            self.method.eval_lj(w.c12, w.c6, w.rlj, r2s[site]);
                        let (e_el, dv_el, ov_q) = self.method.eval_coulomb(w.qq, w.rq, r2s[site]);
                        if (ov_lj || ov_q)
                            && lambdas[s] > 1.0e-12
                            && (w.c12 != 0.0 || w.c6 != 0.0 || w.qq != 0.0)
                        {
                            overlap_die(if site == 0 {
                                "Q-water oxygen"
                            } else {
                                "Q-water hydrogen"
                            });
                        }
                        vlj[site] = e_lj;
                        vel[site] = e_el;
                        dvs[site] += (dv_lj + dv_el) * w_force;
                    }
                    eq[s].0 = eq[s].0 + vel[0] + vel[1] + vel[2];
                    eq[s].1 = eq[s].1 + vlj[0] + vlj[1] + vlj[2];
                }
                for k in 0..3 {
                    d[i][k] =
                        d[i][k] - dvs[0] * dxs[0][k] - dvs[1] * dxs[1][k] - dvs[2] * dxs[2][k];
                }
                for site in 0..3 {
                    for k in 0..3 {
                        d[j + site][k] += dvs[site] * dxs[site][k];
                    }
                }
            }
        }
        eq
    }

    /// The per-Q-atom scan bounds and water tables of `correction_work` for
    /// soft radii up to `max_lj`, `max_q` per state.
    #[allow(clippy::too_many_arguments)]
    fn foreign_bounds(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        source: &[f64],
        targets: &[f64],
        max_lj: &[f64],
        max_q: &[f64],
    ) -> ForeignCache {
        let ns = self.nstates;
        let gapsys = !self.method.beutler();
        let has_wat = sv.nwat > 0;
        let any_enabled: Vec<bool> = (0..qp.iqseq.len())
            .map(|iq| (0..ns).any(|s| self.enabled[iq][s]))
            .collect();
        let qp_bound2: Vec<f64> = if gapsys {
            // max over partners of max(lj * sigma, q * qfactor) equals this
            // (rounding is monotone), from the per-(iq, state) maxima.
            (0..qp.iqseq.len())
                .map(|iq| {
                    let mut b = 0.0f64;
                    for s in 0..ns {
                        let k = iq * ns + s;
                        b = b.max(
                            (max_lj[s] * self.max_sigma_qp[k])
                                .max(max_q[s] * self.max_qfactor_qp[k]),
                        );
                    }
                    b * b
                })
                .collect()
        } else {
            Vec::new()
        };
        let (water_params, core2, qw_bound2) = if has_wat {
            let params = self.water_params(qp, sp, sv, source);
            let (core2, qw_bound2) = water_core(&params, ns, max_lj, max_q);
            (params, core2, qw_bound2)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        ForeignCache {
            source: source.to_vec(),
            targets: targets.to_vec(),
            has_wat,
            any_enabled,
            qp_bound2,
            water_params,
            core2,
            qw_bound2,
            beutler: None,
        }
    }

    /// Source and target radii for the four-wide Beutler work kernels.
    /// Unlike Gapsys, these tables belong only to one (source, targets)
    /// combination and cannot be shared across switching steps.
    #[allow(clippy::too_many_arguments)]
    fn beutler_tables(
        &self,
        qp: &QPairs,
        water_params: &[[WaterSite; 2]],
        targets: &[f64],
        src_lj: &[f64],
        src_q: &[f64],
        tgt_lj: &[Vec<f64>],
        tgt_q: &[Vec<f64>],
    ) -> BeutlerForeignTables {
        let ns = self.nstates;
        let nt = targets.len();
        let nqat = qp.iqseq.len();
        let natyps = self.natyps;
        let src_q2: Vec<f64> = (0..ns).map(|s| src_q[s] * src_q[s]).collect();
        let mut w_flat = vec![0.0; ns * nt];
        let mut tgt_q2 = vec![0.0; ns * nt];
        let mut q_diff = vec![false; ns * nt];
        for s in 0..ns {
            for k in 0..nt {
                w_flat[s * nt + k] = if s == 0 { 1.0 - targets[k] } else { targets[k] };
                tgt_q2[s * nt + k] = tgt_q[s][k] * tgt_q[s][k];
                q_diff[s * nt + k] = src_q[s] != tgt_q[s][k];
            }
        }
        let n_qp_entries = nqat * natyps * ns * 2;
        let mut b_qp = Vec::with_capacity(n_qp_entries);
        let mut qp_tl6 = Vec::with_capacity(n_qp_entries * nt);
        let mut qp_lj_diff = Vec::with_capacity(n_qp_entries * nt);
        for iq in 0..nqat {
            for jt in 0..natyps {
                for s in 0..ns {
                    for &code in &[1u8, 3u8] {
                        let (c12, c6, sigma) = self.qp_pair(iq, jt, s, code);
                        let has_lj = c12 != 0.0 || c6 != 0.0;
                        let src_l = src_lj[s] * sigma;
                        let src_l6 = if has_lj { pow6(src_l) } else { 0.0 };
                        let t_off = qp_tl6.len() as u32;
                        for &t_lj in &tgt_lj[s] {
                            let tl = t_lj * sigma;
                            qp_tl6.push(if has_lj { pow6(tl) } else { 0.0 });
                            qp_lj_diff.push(has_lj && src_l != tl);
                        }
                        b_qp.push(BeutlerQpEntry {
                            c12,
                            c6,
                            src_l6,
                            has_lj,
                            t_off,
                        });
                    }
                }
            }
        }
        let mut b_qw = Vec::with_capacity(water_params.len());
        let mut qw_tl6 = Vec::new();
        let mut qw_lj_diff = Vec::new();
        let mut any_h_lj = false;
        if !water_params.is_empty() {
            for iq in 0..nqat {
                for s in 0..ns {
                    let wp = &water_params[iq * ns + s];
                    let mut pair = [BeutlerQwSite::default(); 2];
                    for site in 0..2 {
                        let ws = &wp[site];
                        let has_lj = ws.c12 != 0.0 || ws.c6 != 0.0;
                        if site == 1 && ws.on && has_lj {
                            any_h_lj = true;
                        }
                        let src_l = src_lj[s] * ws.sigma;
                        let src_l6 = if has_lj { pow6(src_l) } else { 0.0 };
                        let t_off = qw_tl6.len() as u32;
                        for &t_lj in &tgt_lj[s] {
                            let tl = t_lj * ws.sigma;
                            qw_tl6.push(if has_lj { pow6(tl) } else { 0.0 });
                            qw_lj_diff.push(has_lj && src_l != tl);
                        }
                        pair[site] = BeutlerQwSite {
                            on: ws.on,
                            has_lj,
                            c12: ws.c12,
                            c6: ws.c6,
                            qq: ws.qq,
                            src_l6,
                            t_off,
                        };
                    }
                    b_qw.push(pair);
                }
            }
        }
        BeutlerForeignTables {
            src_q2,
            w: w_flat,
            tgt_q2,
            q_diff,
            qp: b_qp,
            qp_tl6,
            qp_lj_diff,
            qw: b_qw,
            qw_tl6,
            qw_lj_diff,
            any_h_lj,
        }
    }

    /// The enabled Q–Q list entries with their pair parameters, in
    /// `foreign_shape_qq`'s order.
    fn qq_static(&self, qp: &QPairs, sp: &SolutePairs) -> Vec<QqStatic> {
        let mut out = Vec::new();
        for s in 0..self.nstates {
            for p in &qp.qq[s] {
                let code = p.ljcod;
                assert!(
                    code != 2,
                    "nonlinear softcore does not support exponential Q-Q nonbonded pairs"
                );
                let c = usize::from(code - 1);
                let qi = f64::from(qp.qcrg[p.iq][s]);
                let ti = qp.qiac[p.iq][s];
                let (c12, c6, sigma, qj) = match p.jq {
                    Some(jq) => {
                        let tj = qp.qiac[jq][s];
                        let (a, b, sg) = lj_pair(
                            self.geometric,
                            qp.qavdw[ti][c],
                            qp.qbvdw[ti][c],
                            qp.qavdw[tj][c],
                            qp.qbvdw[tj][c],
                        );
                        (a, b, sg, f64::from(qp.qcrg[jq][s]))
                    }
                    None => {
                        let tj = sp.iac[p.j];
                        let (a, b, sg) = lj_pair(
                            self.geometric,
                            qp.qavdw[ti][c],
                            qp.qbvdw[ti][c],
                            sp.avdw[tj][c],
                            sp.bvdw[tj][c],
                        );
                        (a, b, sg, f64::from(sp.atoms[p.j].crg))
                    }
                };
                if !self.pair_enabled(p.iq, p.jq, s) {
                    continue;
                }
                let mut qq = qi * qj * p.el_scale;
                if code == 3 {
                    qq *= sp.el14_scale;
                }
                let qfactor = self
                    .method
                    .charge_factor(qi / self.sqrt_cc, qj / self.sqrt_cc);
                out.push(QqStatic {
                    s,
                    n_q: if p.jq.is_some() { 2 } else { 1 },
                    i: qp.iqseq[p.iq],
                    j: p.j,
                    c12,
                    c6,
                    qq,
                    sigma,
                    qfactor,
                });
            }
        }
        out
    }

    /// NEQ: the near lists of the per-step work increment for the current
    /// pair lists at `x` (see [`WorkNear`]); `None` for Beutler, which has no
    /// radius cut in the scan.
    #[allow(clippy::too_many_arguments)]
    pub fn work_near(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        qp_list: &[crate::qnonbonded::QPPair],
        qw_list: &[usize],
        x: &[f64],
        blocks: bool,
    ) -> Option<WorkNear> {
        if self.method.beutler() {
            return None;
        }
        let ns = self.nstates;
        // The radii grow with the decoupling: unit decoupling bounds every lambda.
        let max_lj = vec![self.method.lj_radius(1.0, 1.0); ns];
        let max_q = vec![self.method.coulomb_radius(0.0, 0.0, 1.0); ns];
        let mid = vec![1.0 / ns as f64; ns];
        let c = self.foreign_bounds(qp, sp, sv, &mid, &[], &max_lj, &max_q);
        // The scan's radii must not shrink when the soft radii grow (true for
        // physical parameters): else the unit-decoupling tables bound nothing.
        let monotone = self.method.charge_factor(1.0, 1.0) >= 1.0
            && self.qp_pairs.iter().all(|p| p.2 >= 0.0)
            && (c.water_params.iter().flatten()).all(|w| w.sigma >= 0.0 && w.qfactor >= 0.0);
        if !monotone {
            return None;
        }
        let x3 = x.as_chunks::<3>().0;
        let reach2 = |b2: f64| {
            let r = b2.sqrt() * (1.0 + 1e-9) + WORK_NEAR_SKIN;
            r * r
        };
        let qp_reach2: Vec<f64> = c.qp_bound2.iter().map(|&b| reach2(b)).collect();
        let q_atoms: Vec<([f64; 3], f64)> = (qp.iqseq.iter().enumerate())
            .filter(|&(iq, _)| c.any_enabled[iq])
            .map(|(iq, &i)| (x3[i], reach2(c.qw_bound2.get(iq).copied().unwrap_or(0.0))))
            .collect();
        let dist2 = |a: [f64; 3], b: [f64; 3]| {
            let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
        };
        let nb = if blocks { crate::par::blocks() } else { 1 };
        let range = |n: usize, b: usize| b * n / nb..(b + 1) * n / nb;
        let build = |b: usize| {
            let pairs: Vec<_> = qp_list[range(qp_list.len(), b)]
                .iter()
                .filter(|p| {
                    c.any_enabled[p.iq] && dist2(x3[qp.iqseq[p.iq]], x3[p.j]) < qp_reach2[p.iq]
                })
                .copied()
                .collect();
            let mut waters = Vec::new();
            if c.has_wat {
                for &j in &qw_list[range(qw_list.len(), b)] {
                    for (k, &(xq, r2)) in q_atoms.iter().enumerate() {
                        if dist2(xq, x3[j]) < r2 {
                            waters.push((j, k as u32));
                        }
                    }
                }
            }
            (pairs, waters)
        };
        let (qp_near, qw_near): (Vec<_>, Vec<_>) = if blocks {
            use rayon::prelude::*;
            (0..nb).into_par_iter().map(build).unzip()
        } else {
            (0..nb).map(build).unzip()
        };
        // The scan tests solute-atom and water-oxygen distances only (the
        // hydrogens of an accepted water are read afterwards), so the fast
        // water hydrogens need not be watched when the solvent is 3-site.
        let natom = x3.len();
        let three_site = natom - sv.nat_solute == 3 * sv.nwat;
        let watch = (0..natom)
            .filter(|&i| i < sv.nat_solute || !three_site || (i - sv.nat_solute).is_multiple_of(3))
            .map(|i| i as u32)
            .collect();
        Some(WorkNear {
            x0: x.to_vec(),
            watch,
            blocks,
            n_qp: qp_list.len(),
            n_qw: qw_list.len(),
            qp: qp_near,
            qw: qw_near,
            unit_lj: max_lj[0],
            unit_q: max_q[0],
            stat: c,
            qq: self.qq_static(qp, sp),
        })
    }

    /// `evaluate_foreign_correction_work`: the source→target work for every
    /// target state-2 weight in `targets`, from the source `EQ%total` values.
    /// `blocks` (fast mode): the Q–protein and Q–water parts run in the
    /// fixed blocks of `par::blocks`, summed in block order (another
    /// rounding of the sums; independent of the thread count).
    #[allow(clippy::too_many_arguments)]
    pub fn correction_work(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        qp_list: &[crate::qnonbonded::QPPair],
        qw_list: &[usize],
        source: &[f64],
        totals: &[f64],
        targets: &[f64],
        x: &[f64],
        blocks: bool,
        near: Option<&WorkNear>,
    ) -> Vec<f64> {
        let corr = self.correction_shape(
            qp, sp, sv, qp_list, qw_list, source, targets, None, x, blocks, true, near,
        );
        Self::combine_work(source, totals, targets, &corr)
    }

    /// Identical to [`Self::correction_work`] with `blocks = true` (exact same
    /// `0..par::blocks()` block boundaries and summation order, bit-identical),
    /// but evaluates the blocks serially on the caller's thread so an outer
    /// snapshot-parallel Rayon loop avoids nested Rayon contention.
    #[allow(clippy::too_many_arguments)]
    pub fn correction_work_serial_blocks(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        qp_list: &[crate::qnonbonded::QPPair],
        qw_list: &[usize],
        source: &[f64],
        totals: &[f64],
        targets: &[f64],
        x: &[f64],
    ) -> Vec<f64> {
        let corr = self.correction_shape(
            qp, sp, sv, qp_list, qw_list, source, targets, None, x, true, false, None,
        );
        Self::combine_work(source, totals, targets, &corr)
    }

    /// The linear part of the work from the source `EQ%total` values plus the
    /// soft-core radius correction `corr` (Q's expression order).
    fn combine_work(source: &[f64], totals: &[f64], targets: &[f64], corr: &[f64]) -> Vec<f64> {
        (0..targets.len())
            .map(|k| {
                ((1.0 - targets[k]) - source[0]) * totals[0]
                    + (targets[k] - source[1]) * totals[1]
                    + corr[k]
            })
            .collect()
    }

    /// REST2-aware [`Self::correction_work`]: computes
    /// `H(targets[k], target_rest[k], x) - H(source, source_rest, x)` from the
    /// raw per-state energies and `e.rest_tor` of the current evaluation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn correction_work_rest(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        qp_list: &[crate::qnonbonded::QPPair],
        qw_list: &[usize],
        source: &[f64],
        source_rest: RestScale,
        e: &Energies,
        rest_tor: f64,
        targets: &[f64],
        target_rest: &[RestScale],
        x: &[f64],
        blocks: bool,
    ) -> Vec<f64> {
        let corr = self.correction_shape(
            qp,
            sp,
            sv,
            qp_list,
            qw_list,
            source,
            targets,
            Some(target_rest),
            x,
            blocks,
            true,
            None,
        );
        let s0 = e.state_energy(0, source_rest);
        let s1 = e.state_energy(1, source_rest);
        (0..targets.len())
            .map(|k| {
                let tr = target_rest[k];
                let lin = (tr.full - source_rest.full) * rest_tor
                    + ((1.0 - targets[k]) * e.state_energy(0, tr) - source[0] * s0)
                    + (targets[k] * e.state_energy(1, tr) - source[1] * s1);
                lin + corr[k]
            })
            .collect()
    }

    /// The soft-core radius part of the source→target work, per target. With
    /// `target_rest`, each target's pair weight carries its REST2 factor
    /// (scaling changes energies, not distances, so every radius and bound
    /// test below is the unscaled one).
    #[allow(clippy::too_many_arguments)]
    fn correction_shape(
        &self,
        qp: &QPairs,
        sp: &SolutePairs,
        sv: &crate::solvent::Solvent,
        qp_list: &[crate::qnonbonded::QPPair],
        qw_list: &[usize],
        source: &[f64],
        targets: &[f64],
        target_rest: Option<&[RestScale]>,
        x: &[f64],
        blocks: bool,
        parallel_blocks: bool,
        near: Option<&WorkNear>,
    ) -> Vec<f64> {
        let ns = self.nstates;
        let nt = targets.len();
        let state_lambda = |k: usize, s: usize| {
            if s == 0 { 1.0 - targets[k] } else { targets[k] }
        };
        let mut src_lj = vec![0.0; ns];
        let mut src_q = vec![0.0; ns];
        let mut tgt_lj = vec![vec![0.0; nt]; ns];
        let mut tgt_q = vec![vec![0.0; nt]; ns];
        for s in 0..ns {
            let dec = (1.0 - source[s]).max(0.0);
            src_lj[s] = self.method.lj_radius(1.0, dec);
            src_q[s] = self.method.coulomb_radius(0.0, 0.0, dec);
            for k in 0..nt {
                let dec = (1.0 - state_lambda(k, s)).max(0.0);
                tgt_lj[s][k] = self.method.lj_radius(1.0, dec);
                tgt_q[s][k] = self.method.coulomb_radius(0.0, 0.0, dec);
            }
        }
        let maxval = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let max_lj: Vec<f64> = (0..ns).map(|s| src_lj[s].max(maxval(&tgt_lj[s]))).collect();
        let max_q: Vec<f64> = (0..ns).map(|s| src_q[s].max(maxval(&tgt_q[s]))).collect();
        let gapsys = !self.method.beutler();
        // REST2 factor of a one-Q-atom pair (Q–ordinary, Q–water) per target;
        // exactly 1 (a bitwise no-op) without REST2 targets.
        let rest_qp: Vec<f64> = (0..nt)
            .map(|k| target_rest.map_or(1.0, |tr| tr[k].pair(1)))
            .collect();
        let mut corr = vec![0.0; nt];
        let x3 = x.as_chunks::<3>().0;
        let dist2 = |i: usize, j: usize| {
            let (a, b) = (x3[i], x3[j]);
            let dx = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]
        };
        // Per target: weight and the pair's energy difference.
        #[allow(clippy::too_many_arguments)]
        let accumulate = |corr: &mut [f64],
                          s: usize,
                          n_q: u8,
                          c12: f64,
                          c6: f64,
                          qq: f64,
                          sigma: f64,
                          qfactor: f64,
                          r2s: &[f64],
                          what: &str| {
            let (src_l, src_c) = (src_lj[s] * sigma, src_q[s] * qfactor);
            let has_lj = c12 != 0.0 || c6 != 0.0;
            // Beutler: the source-state energies do not depend on the target,
            // so evaluate them once per distance; each difference keeps
            // `target - source` (and 0 for equal radii), the same values.
            let src_e: [[f64; 2]; 3] = if gapsys {
                [[0.0; 2]; 3]
            } else {
                std::array::from_fn(|n| match r2s.get(n) {
                    Some(&r2) => [
                        if has_lj {
                            eval_beutler_lj(c12, c6, src_l, r2).0
                        } else {
                            0.0
                        },
                        eval_beutler_coulomb(qq, src_c, r2).0,
                    ],
                    None => [0.0; 2],
                })
            };
            for k in 0..nt {
                let lam_t = if s == 0 { 1.0 - targets[k] } else { targets[k] };
                if r2s.iter().any(|&r2| r2 <= 0.0)
                    && lam_t > 1.0e-12
                    && (c12 != 0.0 || c6 != 0.0 || qq != 0.0)
                {
                    panic!("nonlinear softcore foreign work encountered exact {what} overlap");
                }
                if lam_t == 0.0 {
                    continue;
                }
                let w = match target_rest {
                    Some(tr) => lam_t * tr[k].pair(n_q),
                    None => lam_t,
                };
                let (tl, tc) = (tgt_lj[s][k] * sigma, tgt_q[s][k] * qfactor);
                let mut delta = 0.0;
                for (n, &r2) in r2s.iter().enumerate() {
                    let (dl, dq) = if gapsys {
                        let dl = if has_lj {
                            gapsys_lj_energy_difference(c12, c6, src_l, tl, r2)
                        } else {
                            0.0
                        };
                        (dl, gapsys_coulomb_energy_difference(qq, src_c, tc, r2))
                    } else {
                        let dl = if !has_lj || src_l == tl {
                            0.0
                        } else {
                            eval_beutler_lj(c12, c6, tl, r2).0 - src_e[n][0]
                        };
                        let dq = if src_c == tc {
                            0.0
                        } else {
                            eval_beutler_coulomb(qq, tc, r2).0 - src_e[n][1]
                        };
                        (dl, dq)
                    };
                    // Q's expression order: (lj + q) for one distance, then
                    // (... + lj) + q for the second.
                    delta = if n == 0 { dl + dq } else { (delta + dl) + dq };
                }
                corr[k] += w * delta;
            }
        };
        let has_wat = sv.nwat > 0;
        // NEQ near lists: only when they provably hold every pair the full
        // scan would accept (same lists and mode, soft radii within those the
        // lists were built for, no watched atom further than half the skin).
        let near = near.filter(|n| {
            gapsys
                && n.blocks == blocks
                && n.n_qp == qp_list.len()
                && n.n_qw == qw_list.len()
                && n.x0.len() == x.len()
                && n.stat.has_wat == has_wat
                && (0..ns).all(|s| max_lj[s] <= n.unit_lj && max_q[s] <= n.unit_q)
                && {
                    let x0 = n.x0.as_chunks::<3>().0;
                    let moved2 = (n.watch.iter())
                        .map(|&i| {
                            let (a, b) = (x3[i as usize], x0[i as usize]);
                            let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                            d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
                        })
                        .fold(0.0, f64::max);
                    4.0 * moved2 <= WORK_NEAR_SKIN * WORK_NEAR_SKIN
                }
        });
        // The scan's bounds and water tables. Without near lists: cached per
        // (source, targets) (bit-identical in both modes; built once for the
        // run's source/targets, per call when NEQ moves the source). With
        // near lists: their λ-independent tables, whose Q–ordinary bound is at
        // least this λ's (a pair it lets through still meets the per-state
        // radius test below), and this call's water radii.
        let mut built_cache;
        let step_core;
        let (cache, core2, qw_bound2): (&ForeignCache, &[[f64; 2]], &[f64]) = match near {
            Some(n) => {
                step_core = water_core(&n.stat.water_params, ns, &max_lj, &max_q);
                (&n.stat, step_core.0.as_slice(), step_core.1.as_slice())
            }
            None => {
                let cache = match self.foreign_cache.get() {
                    Some(c)
                        if c.source == source && c.targets == targets && c.has_wat == has_wat =>
                    {
                        c
                    }
                    _ => {
                        built_cache =
                            self.foreign_bounds(qp, sp, sv, source, targets, &max_lj, &max_q);
                        if !gapsys {
                            built_cache.beutler = Some(self.beutler_tables(
                                qp,
                                &built_cache.water_params,
                                targets,
                                &src_lj,
                                &src_q,
                                &tgt_lj,
                                &tgt_q,
                            ));
                        }
                        // Only the first (source, targets) is kept.
                        if self.foreign_cache.get().is_none() {
                            let _ = self.foreign_cache.set(built_cache.clone());
                        }
                        &built_cache
                    }
                };
                (cache, cache.core2.as_slice(), cache.qw_bound2.as_slice())
            }
        };

        // foreign_shape_qq. With valid near lists the pair parameters come
        // from their table (the same values, computed once per list update).
        if let Some(n) = near {
            for e in &n.qq {
                let r2 = dist2(e.i, e.j);
                let core = (max_lj[e.s] * e.sigma).max(max_q[e.s] * e.qfactor);
                if gapsys && r2 >= core * core {
                    continue;
                }
                accumulate(
                    &mut corr,
                    e.s,
                    e.n_q,
                    e.c12,
                    e.c6,
                    e.qq,
                    e.sigma,
                    e.qfactor,
                    &[r2],
                    "Q-Q/Q-solute",
                );
            }
        } else {
            for s in 0..ns {
                for p in &qp.qq[s] {
                    let code = p.ljcod;
                    assert!(
                        code != 2,
                        "nonlinear softcore does not support exponential Q-Q nonbonded pairs"
                    );
                    let c = usize::from(code - 1);
                    let qi = f64::from(qp.qcrg[p.iq][s]);
                    let ti = qp.qiac[p.iq][s];
                    let (c12, c6, sigma, qj) = match p.jq {
                        Some(jq) => {
                            let tj = qp.qiac[jq][s];
                            let (a, b, sg) = lj_pair(
                                self.geometric,
                                qp.qavdw[ti][c],
                                qp.qbvdw[ti][c],
                                qp.qavdw[tj][c],
                                qp.qbvdw[tj][c],
                            );
                            (a, b, sg, f64::from(qp.qcrg[jq][s]))
                        }
                        None => {
                            let tj = sp.iac[p.j];
                            let (a, b, sg) = lj_pair(
                                self.geometric,
                                qp.qavdw[ti][c],
                                qp.qbvdw[ti][c],
                                sp.avdw[tj][c],
                                sp.bvdw[tj][c],
                            );
                            (a, b, sg, f64::from(sp.atoms[p.j].crg))
                        }
                    };
                    if !self.pair_enabled(p.iq, p.jq, s) {
                        continue;
                    }
                    let r2 = dist2(qp.iqseq[p.iq], p.j);
                    let mut qq = qi * qj * p.el_scale;
                    if code == 3 {
                        qq *= sp.el14_scale;
                    }
                    let qfactor = self
                        .method
                        .charge_factor(qi / self.sqrt_cc, qj / self.sqrt_cc);
                    let core = (max_lj[s] * sigma).max(max_q[s] * qfactor);
                    if gapsys && r2 >= core * core {
                        continue;
                    }
                    let n_q = if p.jq.is_some() { 2 } else { 1 };
                    accumulate(
                        &mut corr,
                        s,
                        n_q,
                        c12,
                        c6,
                        qq,
                        sigma,
                        qfactor,
                        &[r2],
                        "Q-Q/Q-solute",
                    );
                }
            }
        }

        // Enabled Q-atom AABB coarse filter for Gapsys: any solute partner or
        // water oxygen whose squared distance to the Q-region box exceeds the
        // largest scan bound squared (with safety margin) cannot pass any Q
        // atom's bound test below; skipping it preserves exact bit-identity.
        let mut q_min = [f64::INFINITY; 3];
        let mut q_max = [f64::NEG_INFINITY; 3];
        let mut max_qp_b2 = 0.0f64;
        let mut max_qw_b2 = 0.0f64;
        if gapsys {
            for (iq, &atom) in qp.iqseq.iter().enumerate() {
                if cache.any_enabled[iq] {
                    let p = x3[atom];
                    for c in 0..3 {
                        q_min[c] = q_min[c].min(p[c]);
                        q_max[c] = q_max[c].max(p[c]);
                    }
                    max_qp_b2 = max_qp_b2.max(cache.qp_bound2[iq]);
                    if has_wat {
                        max_qw_b2 = max_qw_b2.max(qw_bound2[iq]);
                    }
                }
            }
        }
        let aabb_dist2 = |p: [f64; 3]| -> f64 {
            let dx = (q_min[0] - p[0]).max(0.0).max(p[0] - q_max[0]);
            let dy = (q_min[1] - p[1]).max(0.0).max(p[1] - q_max[1]);
            let dz = (q_min[2] - p[2]).max(0.0).max(p[2] - q_max[2]);
            dx * dx + dy * dy + dz * dz
        };
        let max_qp_b2_safe = max_qp_b2 * (1.0 + 1.0e-6);
        let max_qw_b2_safe = max_qw_b2 * (1.0 + 1.0e-6);

        // foreign_shape_qp
        let qp_part = |corr: &mut [f64], list: &[crate::qnonbonded::QPPair]| {
            let nqat = qp.iqseq.len();
            let mut idx = 0usize;
            while idx < list.len() {
                let p = &list[idx];
                if gapsys
                    && nqat > 0
                    && idx + nqat <= list.len()
                    && p.iq == 0
                    && list[idx + nqat - 1].j == p.j
                    && list[idx + nqat - 1].iq == nqat - 1
                    && self.fast_qp_type_ok(sp.iac[p.j])
                    && aabb_dist2(x3[p.j]) >= max_qp_b2_safe
                {
                    idx += nqat;
                    continue;
                }
                idx += 1;
                if !cache.any_enabled[p.iq] {
                    continue;
                }
                let code = p.ljcod;
                assert!(
                    code != 2,
                    "nonlinear softcore does not support exponential Q-protein pairs"
                );
                let jt = sp.iac[p.j];
                let r2 = dist2(qp.iqseq[p.iq], p.j);
                if gapsys && r2 >= cache.qp_bound2[p.iq] {
                    continue;
                }
                let crg_j = sp.atoms[p.j].crg;
                let qj_e = f64::from(crg_j) / self.sqrt_cc;
                for s in 0..ns {
                    if !self.enabled[p.iq][s] {
                        continue;
                    }
                    let (c12, c6, sigma) = self.qp_pair(p.iq, jt, s, code);
                    let qcrg = qp.qcrg[p.iq][s];
                    let mut qq = f64::from(qcrg * crg_j);
                    if code == 3 {
                        qq *= sp.el14_scale;
                    }
                    let qfactor = self
                        .method
                        .charge_factor(f64::from(qcrg) / self.sqrt_cc, qj_e);
                    let core = (max_lj[s] * sigma).max(max_q[s] * qfactor);
                    if gapsys && r2 >= core * core {
                        continue;
                    }
                    accumulate(corr, s, 1, c12, c6, qq, sigma, qfactor, &[r2], "Q-protein");
                }
            }
        };

        // foreign_shape_qw: pack enabled Q atoms' positions and coarse bounds
        // into a small contiguous array to avoid random gathers in the hot scan.
        let qw_atoms: Vec<(usize, [f64; 3], f64)> = if has_wat {
            qp.iqseq
                .iter()
                .enumerate()
                .filter(|&(iq, _)| cache.any_enabled[iq])
                .map(|(iq, &i)| (iq, x3[i], qw_bound2[iq]))
                .collect()
        } else {
            Vec::new()
        };
        // One (water, Q atom) pair of foreign_shape_qw, expanded inside both
        // scans' loops (the full scan stays one inlined loop nest).
        macro_rules! qw_pair {
            ($corr:expr, $j:expr, $atom:expr) => {{
                let corr: &mut [f64] = $corr;
                let j: usize = $j;
                let (iq, xq, b2): (usize, [f64; 3], f64) = $atom;
                let params = &cache.water_params;
                let xwo = x3[j];
                let dx = xwo[0] - xq[0];
                let dy = xwo[1] - xq[1];
                let dz = xwo[2] - xq[2];
                let r2o = dx * dx + dy * dy + dz * dz;
                if gapsys && r2o >= b2 {
                    continue;
                }
                let xh1 = x3[j + 1];
                let xh2 = x3[j + 2];
                let r2h1 =
                    (xh1[0] - xq[0]).powi(2) + (xh1[1] - xq[1]).powi(2) + (xh1[2] - xq[2]).powi(2);
                let r2h2 =
                    (xh2[0] - xq[0]).powi(2) + (xh2[1] - xq[1]).powi(2) + (xh2[2] - xq[2]).powi(2);
                let r2 = [r2o, r2h1, r2h2];
                for s in 0..ns {
                    let w = &params[iq * ns + s];
                    let c2 = &core2[iq * ns + s];
                    if w[0].on && (!gapsys || r2[0] < c2[0]) {
                        let o = &w[0];
                        accumulate(
                            corr,
                            s,
                            1,
                            o.c12,
                            o.c6,
                            o.qq,
                            o.sigma,
                            o.qfactor,
                            &r2[..1],
                            "Q-water oxygen",
                        );
                    }
                    if w[1].on && (!gapsys || r2[1] < c2[1] || r2[2] < c2[1]) {
                        let h = &w[1];
                        accumulate(
                            corr,
                            s,
                            1,
                            h.c12,
                            h.c6,
                            h.qq,
                            h.sigma,
                            h.qfactor,
                            &r2[1..],
                            "Q-water hydrogen",
                        );
                    }
                }
            }};
        }
        let qw_part = |corr: &mut [f64], list: &[usize]| {
            if !has_wat || qw_atoms.is_empty() {
                return;
            }
            for &j in list {
                if gapsys && aabb_dist2(x3[j]) >= max_qw_b2_safe {
                    continue;
                }
                for &a in &qw_atoms {
                    qw_pair!(corr, j, a);
                }
            }
        };
        // The near lists' (water, Q atom) pairs, in the full scan's order.
        let qw_near = |corr: &mut [f64], list: &[(usize, u32)]| {
            for &(j, k) in list {
                qw_pair!(corr, j, qw_atoms[k as usize]);
            }
        };

        // Bit-identical 4-wide pipelined Beutler `qp_part`: uses precomputed
        // `BeutlerForeignTables`, evaluates 4 consecutive pairs independently so
        // f64 `fdiv`/`fsqrt` latencies overlap, and accumulates `corr[k]` in the
        // exact scalar `(pair, state)` order.
        let qp_part_beutler = |corr: &mut [f64], list: &[crate::qnonbonded::QPPair]| {
            let Some(bt) = cache.beutler.as_ref() else {
                qp_part(corr, list);
                return;
            };
            let natyps = self.natyps;
            let (chunks, rem) = list.as_chunks::<4>();
            for tile in chunks {
                let any_en = [
                    cache.any_enabled[tile[0].iq],
                    cache.any_enabled[tile[1].iq],
                    cache.any_enabled[tile[2].iq],
                    cache.any_enabled[tile[3].iq],
                ];
                if !(any_en[0] || any_en[1] || any_en[2] || any_en[3]) {
                    continue;
                }
                for m in 0..4 {
                    if any_en[m] {
                        assert!(
                            tile[m].ljcod != 2,
                            "nonlinear softcore does not support exponential Q-protein pairs"
                        );
                    }
                }
                let mut r2 = [0.0f64; 4];
                let mut all_pos = true;
                for m in 0..4 {
                    if any_en[m] {
                        let d = dist2(qp.iqseq[tile[m].iq], tile[m].j);
                        r2[m] = d;
                        if d <= 0.0 || d.is_nan() {
                            all_pos = false;
                        }
                    }
                }
                if !all_pos {
                    qp_part(corr, tile);
                    continue;
                }
                let r6 = [
                    (r2[0] * r2[0]) * r2[0],
                    (r2[1] * r2[1]) * r2[1],
                    (r2[2] * r2[2]) * r2[2],
                    (r2[3] * r2[3]) * r2[3],
                ];
                let jt = [
                    sp.iac[tile[0].j],
                    sp.iac[tile[1].j],
                    sp.iac[tile[2].j],
                    sp.iac[tile[3].j],
                ];
                let crg_j = [
                    sp.atoms[tile[0].j].crg,
                    sp.atoms[tile[1].j].crg,
                    sp.atoms[tile[2].j].crg,
                    sp.atoms[tile[3].j].crg,
                ];
                let code_idx = [
                    usize::from(tile[0].ljcod == 3),
                    usize::from(tile[1].ljcod == 3),
                    usize::from(tile[2].ljcod == 3),
                    usize::from(tile[3].ljcod == 3),
                ];
                // Precompute per-(lane, state) source energies & entry indices.
                // Max ns = 2 for Beutler; fallback to scalar if ns > 2.
                if ns > 2 {
                    qp_part(corr, tile);
                    continue;
                }
                let mut s_en = [[false; 2]; 4];
                let mut entry_idx = [[0usize; 2]; 4];
                let mut qq_st = [[0.0f64; 2]; 4];
                let mut src_lj_e = [[0.0f64; 2]; 4];
                let mut src_el_e = [[0.0f64; 2]; 4];
                for s in 0..ns {
                    let sq2 = bt.src_q2[s];
                    for m in 0..4 {
                        if any_en[m] && self.enabled[tile[m].iq][s] {
                            s_en[m][s] = true;
                            let eidx = ((tile[m].iq * natyps + jt[m]) * ns + s) * 2 + code_idx[m];
                            entry_idx[m][s] = eidx;
                            let ent = &bt.qp[eidx];
                            let mut qq = f64::from(qp.qcrg[tile[m].iq][s] * crg_j[m]);
                            if code_idx[m] == 1 {
                                qq *= sp.el14_scale;
                            }
                            qq_st[m][s] = qq;
                            src_lj_e[m][s] = if ent.has_lj {
                                beutler_lj_energy_r6(ent.c12, ent.c6, r6[m], ent.src_l6)
                            } else {
                                0.0
                            };
                            src_el_e[m][s] = beutler_coulomb_energy_r2(qq, r2[m], sq2);
                        }
                    }
                }
                // For each target k, compute all (m, s) deltas independently, then
                // accumulate in exact scalar (m=0..4, s=0..ns) order.
                for k in 0..nt {
                    let mut d_ms = [[0.0f64; 2]; 4];
                    for s in 0..ns {
                        let sk = s * nt + k;
                        let w = bt.w[sk];
                        if w == 0.0 {
                            continue;
                        }
                        let w = w * rest_qp[k];
                        let tq2 = bt.tgt_q2[sk];
                        let qd = bt.q_diff[sk];
                        for m in 0..4 {
                            if !s_en[m][s] {
                                continue;
                            }
                            let ent = &bt.qp[entry_idx[m][s]];
                            let tk = ent.t_off as usize + k;
                            let dl = if bt.qp_lj_diff[tk] {
                                beutler_lj_energy_r6(ent.c12, ent.c6, r6[m], bt.qp_tl6[tk])
                                    - src_lj_e[m][s]
                            } else {
                                0.0
                            };
                            let dq = if qd {
                                beutler_coulomb_energy_r2(qq_st[m][s], r2[m], tq2) - src_el_e[m][s]
                            } else {
                                0.0
                            };
                            d_ms[m][s] = w * (dl + dq);
                        }
                    }
                    let mut acc = corr[k];
                    for m in 0..4 {
                        for s in 0..ns {
                            if s_en[m][s] && bt.w[s * nt + k] != 0.0 {
                                acc += d_ms[m][s];
                            }
                        }
                    }
                    corr[k] = acc;
                }
            }
            if !rem.is_empty() {
                qp_part(corr, rem);
            }
        };

        // Bit-identical 4-wide pipelined Beutler `qw_part`: for each water `j`,
        // processes chunks of 4 Q atoms independently (overlapping f64 `fdiv`/`fsqrt`),
        // and accumulates into `corr[k]` in exact `(j, iq, s, O then H)` scalar order.
        let qw_part_beutler = |corr: &mut [f64], list: &[usize]| {
            if !has_wat || qw_atoms.is_empty() {
                return;
            }
            let Some(bt) = cache.beutler.as_ref() else {
                qw_part(corr, list);
                return;
            };
            if ns > 2 {
                qw_part(corr, list);
                return;
            }
            let (q_chunks, q_rem) = qw_atoms.as_chunks::<4>();
            let any_h_lj = bt.any_h_lj;
            for &j in list {
                let xwo = x3[j];
                let xh1 = x3[j + 1];
                let xh2 = x3[j + 2];
                for qtile in q_chunks {
                    let mut r2o = [0.0f64; 4];
                    let mut r2h1 = [0.0f64; 4];
                    let mut r2h2 = [0.0f64; 4];
                    let mut all_pos = true;
                    for m in 0..4 {
                        let xq = qtile[m].1;
                        let dx = xwo[0] - xq[0];
                        let dy = xwo[1] - xq[1];
                        let dz = xwo[2] - xq[2];
                        let ro = dx * dx + dy * dy + dz * dz;
                        let rh1 = (xh1[0] - xq[0]).powi(2)
                            + (xh1[1] - xq[1]).powi(2)
                            + (xh1[2] - xq[2]).powi(2);
                        let rh2 = (xh2[0] - xq[0]).powi(2)
                            + (xh2[1] - xq[1]).powi(2)
                            + (xh2[2] - xq[2]).powi(2);
                        r2o[m] = ro;
                        r2h1[m] = rh1;
                        r2h2[m] = rh2;
                        if !(ro > 0.0 && rh1 > 0.0 && rh2 > 0.0) {
                            all_pos = false;
                        }
                    }
                    if !all_pos {
                        for &(iq, _, _) in qtile {
                            let r2 = [
                                dist2(qp.iqseq[iq], j),
                                dist2(qp.iqseq[iq], j + 1),
                                dist2(qp.iqseq[iq], j + 2),
                            ];
                            for s in 0..ns {
                                let w = &cache.water_params[iq * ns + s];
                                if w[0].on {
                                    let o = &w[0];
                                    accumulate(
                                        corr,
                                        s,
                                        1,
                                        o.c12,
                                        o.c6,
                                        o.qq,
                                        o.sigma,
                                        o.qfactor,
                                        &r2[..1],
                                        "Q-water oxygen",
                                    );
                                }
                                if w[1].on {
                                    let h = &w[1];
                                    accumulate(
                                        corr,
                                        s,
                                        1,
                                        h.c12,
                                        h.c6,
                                        h.qq,
                                        h.sigma,
                                        h.qfactor,
                                        &r2[1..],
                                        "Q-water hydrogen",
                                    );
                                }
                            }
                        }
                        continue;
                    }
                    let r6o = [
                        (r2o[0] * r2o[0]) * r2o[0],
                        (r2o[1] * r2o[1]) * r2o[1],
                        (r2o[2] * r2o[2]) * r2o[2],
                        (r2o[3] * r2o[3]) * r2o[3],
                    ];
                    let (r6h1, r6h2) = if any_h_lj {
                        (
                            [
                                (r2h1[0] * r2h1[0]) * r2h1[0],
                                (r2h1[1] * r2h1[1]) * r2h1[1],
                                (r2h1[2] * r2h1[2]) * r2h1[2],
                                (r2h1[3] * r2h1[3]) * r2h1[3],
                            ],
                            [
                                (r2h2[0] * r2h2[0]) * r2h2[0],
                                (r2h2[1] * r2h2[1]) * r2h2[1],
                                (r2h2[2] * r2h2[2]) * r2h2[2],
                                (r2h2[3] * r2h2[3]) * r2h2[3],
                            ],
                        )
                    } else {
                        ([0.0; 4], [0.0; 4])
                    };

                    // Source-state energies for all 4 Q atoms × ns states.
                    let mut src_o_lj = [[0.0f64; 2]; 4];
                    let mut src_o_el = [[0.0f64; 2]; 4];
                    let mut src_h1_lj = [[0.0f64; 2]; 4];
                    let mut src_h2_lj = [[0.0f64; 2]; 4];
                    let mut src_h1_el = [[0.0f64; 2]; 4];
                    let mut src_h2_el = [[0.0f64; 2]; 4];
                    for s in 0..ns {
                        let sq2 = bt.src_q2[s];
                        for m in 0..4 {
                            let [ow, hw] = &bt.qw[qtile[m].0 * ns + s];
                            if ow.on {
                                if ow.has_lj {
                                    src_o_lj[m][s] =
                                        beutler_lj_energy_r6(ow.c12, ow.c6, r6o[m], ow.src_l6);
                                }
                                src_o_el[m][s] = beutler_coulomb_energy_r2(ow.qq, r2o[m], sq2);
                            }
                            if hw.on {
                                if any_h_lj && hw.has_lj {
                                    src_h1_lj[m][s] =
                                        beutler_lj_energy_r6(hw.c12, hw.c6, r6h1[m], hw.src_l6);
                                    src_h2_lj[m][s] =
                                        beutler_lj_energy_r6(hw.c12, hw.c6, r6h2[m], hw.src_l6);
                                }
                                src_h1_el[m][s] = beutler_coulomb_energy_r2(hw.qq, r2h1[m], sq2);
                                src_h2_el[m][s] = beutler_coulomb_energy_r2(hw.qq, r2h2[m], sq2);
                            }
                        }
                    }

                    for k in 0..nt {
                        let mut do_ms = [[0.0f64; 2]; 4];
                        let mut dh_ms = [[0.0f64; 2]; 4];
                        for s in 0..ns {
                            let sk = s * nt + k;
                            let w = bt.w[sk];
                            if w == 0.0 {
                                continue;
                            }
                            let w = w * rest_qp[k];
                            let tq2 = bt.tgt_q2[sk];
                            let qd = bt.q_diff[sk];
                            for m in 0..4 {
                                let [ow, hw] = &bt.qw[qtile[m].0 * ns + s];
                                if ow.on {
                                    let tk = ow.t_off as usize + k;
                                    let dl = if bt.qw_lj_diff[tk] {
                                        beutler_lj_energy_r6(ow.c12, ow.c6, r6o[m], bt.qw_tl6[tk])
                                            - src_o_lj[m][s]
                                    } else {
                                        0.0
                                    };
                                    let dq = if qd {
                                        beutler_coulomb_energy_r2(ow.qq, r2o[m], tq2)
                                            - src_o_el[m][s]
                                    } else {
                                        0.0
                                    };
                                    do_ms[m][s] = w * (dl + dq);
                                }
                                if hw.on {
                                    let tk = hw.t_off as usize + k;
                                    let (dl1, dl2) = if any_h_lj && bt.qw_lj_diff[tk] {
                                        let tl6 = bt.qw_tl6[tk];
                                        (
                                            beutler_lj_energy_r6(hw.c12, hw.c6, r6h1[m], tl6)
                                                - src_h1_lj[m][s],
                                            beutler_lj_energy_r6(hw.c12, hw.c6, r6h2[m], tl6)
                                                - src_h2_lj[m][s],
                                        )
                                    } else {
                                        (0.0, 0.0)
                                    };
                                    let (dq1, dq2) = if qd {
                                        (
                                            beutler_coulomb_energy_r2(hw.qq, r2h1[m], tq2)
                                                - src_h1_el[m][s],
                                            beutler_coulomb_energy_r2(hw.qq, r2h2[m], tq2)
                                                - src_h2_el[m][s],
                                        )
                                    } else {
                                        (0.0, 0.0)
                                    };
                                    let d0 = dl1 + dq1;
                                    dh_ms[m][s] = w * ((d0 + dl2) + dq2);
                                }
                            }
                        }
                        let mut acc = corr[k];
                        for m in 0..4 {
                            for s in 0..ns {
                                if bt.w[s * nt + k] == 0.0 {
                                    continue;
                                }
                                let [ow, hw] = &bt.qw[qtile[m].0 * ns + s];
                                if ow.on {
                                    acc += do_ms[m][s];
                                }
                                if hw.on {
                                    acc += dh_ms[m][s];
                                }
                            }
                        }
                        corr[k] = acc;
                    }
                }
                for &(iq, xq, _) in q_rem {
                    let dx = xwo[0] - xq[0];
                    let dy = xwo[1] - xq[1];
                    let dz = xwo[2] - xq[2];
                    let r2o = dx * dx + dy * dy + dz * dz;
                    let r2h1 = (xh1[0] - xq[0]).powi(2)
                        + (xh1[1] - xq[1]).powi(2)
                        + (xh1[2] - xq[2]).powi(2);
                    let r2h2 = (xh2[0] - xq[0]).powi(2)
                        + (xh2[1] - xq[1]).powi(2)
                        + (xh2[2] - xq[2]).powi(2);
                    let r2 = [r2o, r2h1, r2h2];
                    for s in 0..ns {
                        let w = &cache.water_params[iq * ns + s];
                        if w[0].on {
                            let o = &w[0];
                            accumulate(
                                corr,
                                s,
                                1,
                                o.c12,
                                o.c6,
                                o.qq,
                                o.sigma,
                                o.qfactor,
                                &r2[..1],
                                "Q-water oxygen",
                            );
                        }
                        if w[1].on {
                            let h = &w[1];
                            accumulate(
                                corr,
                                s,
                                1,
                                h.c12,
                                h.c6,
                                h.qq,
                                h.sigma,
                                h.qfactor,
                                &r2[1..],
                                "Q-water hydrogen",
                            );
                        }
                    }
                }
            }
        };

        crate::par::profile::count(usize::from(near.is_none()));
        if let Some(n) = near.filter(|_| !blocks) {
            qp_part(&mut corr, &n.qp[0]);
            qw_near(&mut corr, &n.qw[0]);
        } else if !blocks {
            if gapsys {
                qp_part(&mut corr, qp_list);
                if has_wat {
                    qw_part(&mut corr, qw_list);
                }
            } else {
                qp_part_beutler(&mut corr, qp_list);
                if has_wat {
                    qw_part_beutler(&mut corr, qw_list);
                }
            }
        } else {
            // Fixed blocks of `par::blocks`, summed in block order (thread-invariant).
            let nb = crate::par::blocks();
            #[cfg(target_arch = "x86_64")]
            let avx = (!gapsys && std::arch::is_x86_feature_detected!("avx")).then(|| {
                beutler_work::states(targets, target_rest, &src_lj, &src_q, &tgt_lj, &tgt_q)
            });
            let eval_block = |b: usize, c: &mut [f64]| {
                if let Some(n) = near {
                    qp_part(c, &n.qp[b]);
                    qw_near(c, &n.qw[b]);
                    return;
                }
                let pairs = &qp_list[crate::par::block_range(qp_list.len(), b)];
                let waters = &qw_list[crate::par::block_range(qw_list.len(), b)];
                #[cfg(target_arch = "x86_64")]
                if let Some(states) = &avx {
                    let (p4, pt) = pairs.as_chunks::<4>();
                    let (w4, wt) = waters.as_chunks::<4>();
                    // SAFETY: states is Some only after runtime AVX detection.
                    #[allow(unsafe_code)]
                    let packed = unsafe {
                        beutler_work::block(self, qp, sp, cache, x3, states, &qw_atoms, p4, w4, nt)
                    };
                    if let Some(mut v) = packed {
                        qp_part(&mut v, pt);
                        qw_part(&mut v, wt);
                        c.copy_from_slice(&v);
                        return;
                    }
                }
                if gapsys {
                    qp_part(c, pairs);
                    if has_wat {
                        qw_part(c, waters);
                    }
                } else {
                    qp_part_beutler(c, pairs);
                    if has_wat {
                        qw_part_beutler(c, waters);
                    }
                }
            };
            if parallel_blocks {
                use rayon::prelude::*;
                let parts: Vec<Vec<f64>> = (0..nb)
                    .into_par_iter()
                    .map(|b| {
                        let mut c = vec![0.0; nt];
                        eval_block(b, &mut c);
                        c
                    })
                    .collect();
                for c in parts {
                    for (a, v) in corr.iter_mut().zip(c) {
                        *a += v;
                    }
                }
            } else {
                let mut c = vec![0.0; nt];
                for b in 0..nb {
                    c.fill(0.0);
                    eval_block(b, &mut c);
                    for (a, &v) in corr.iter_mut().zip(&c) {
                        *a += v;
                    }
                }
            }
        }
        corr
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct WaterSite {
    pub(crate) c12: f64,
    pub(crate) c6: f64,
    pub(crate) sigma: f64,
    pub(crate) qq: f64,
    pub(crate) rlj: f64,
    pub(crate) rq: f64,
    pub(crate) on: bool,
    pub(crate) qfactor: f64,
}

#[cfg(test)]
mod parallel_pair_tests {
    use super::*;
    use crate::reference::fixture;

    #[test]
    fn nonlinear_pair_replay_matches_scalar_bits() {
        let _ = crate::par::threads();
        for (method, rule, driver) in [
            ("gapsys", "arithmetic", "correction"),
            ("beutler", "arithmetic", "validate"),
            ("gapsys", "geometric", "direct"),
            ("beutler", "geometric", "correction"),
        ] {
            let top =
                crate::topology::read(&fixture(&format!("softcore/na_benzene_water_{rule}.top")))
                    .unwrap();
            let text = std::fs::read_to_string(fixture(&format!(
                "softcore/drv_{method}_{rule}_{driver}.fep"
            )))
            .unwrap();
            let fep = crate::fep::load(&text, &top).unwrap();
            let q: Vec<_> = fep.iqseq.iter().map(|&i| i as usize - 1).collect();
            let sp = SolutePairs::new(&top, &q);
            let qp = QPairs::new(&top, &fep, &sp);
            let pairs = qp.qp_list(&sp, &top.xtop, 99.0);
            let mut first = *pairs.iter().find(|p| p.iq == 0).unwrap();
            let i = qp.iqseq[first.iq];
            let mut list: Vec<_> = pairs.iter().cycle().take(2051).copied().collect();
            first.ljcod = 3;
            list[17] = first; // general LJ-14 radius path
            for distance in [0.4, 6.0] {
                let mut x = top.xtop.clone();
                x[3 * first.j] = x[3 * i] + distance;
                x[3 * first.j + 1] = x[3 * i + 1]; // exercise exact zero displacement components
                x[3 * first.j + 2] = x[3 * i + 2];
                for l in [[1.0, 0.0], [0.375, 0.625], [0.0, 1.0]] {
                    let mut nl = Nonlinear::new(&fep, &qp, &sp, &l, top.coulomb_constant);
                    for general in [false, true] {
                        nl.general = general;
                        let mut a: Vec<_> = (0..x.len())
                            .map(|k| {
                                if k % 3 == 1 {
                                    -0.0
                                } else {
                                    (k + 1) as f64 / 13.0
                                }
                            })
                            .collect();
                        let mut b = a.clone();
                        let mut ea = [QEnergies {
                            qp_el: 0.123,
                            qp_vdw: -0.456,
                            ..QEnergies::default()
                        }; 2];
                        let mut eb = ea;
                        nl.qp_energy(&qp, &sp, &list, &l, &x, &mut a, &mut ea);
                        nl.qp_energy_parallel(
                            &qp,
                            &sp,
                            &list,
                            &l,
                            &x,
                            &mut b,
                            &mut eb,
                            &mut Vec::new(),
                        );
                        assert!(a.iter().all(|v| v.is_finite()));
                        assert!(
                            a.iter()
                                .map(|v| v.to_bits())
                                .eq(b.iter().map(|v| v.to_bits()))
                        );
                        for (old, new) in ea.iter().zip(&eb) {
                            assert!(old.qp_el.is_finite() && old.qp_vdw.is_finite());
                            assert_eq!(
                                [old.qp_el, old.qp_vdw].map(f64::to_bits),
                                [new.qp_el, new.qp_vdw].map(f64::to_bits)
                            );
                        }
                    }
                }
            }
        }
    }
}
