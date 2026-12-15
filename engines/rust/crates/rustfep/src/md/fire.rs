//! FIRE minimiser: Q dev's `fire_minimize` (`md.f90` at `74f4739c2a`;
//! commits `1cddd95c`, `6e508556`, `e47d5f17`) with the constraint
//! correction of `reference/q6/fire-constraint-projection.patch` (not
//! upstream, and not in this repository; see reference/PROVENANCE.md).
//! Reject a bonded-only endpoint that creates a severe solute overlap. See
//! specifications/fire-minimiser.md for the analysis of Q dev's FIRE
//! (defects D1-D3) and docs/minimise-constraints.md for the corrected
//! projection.
//!
//! Two phases of at most `max_steps` `pot_energy` calls each: bonded terms
//! plus the SCAAS `fix_shell` restraint, then the full force field with
//! every non-Q bond to hydrogen added to the SHAKE set as one extra group.
//! Every atom moves (optionally not the Q-atoms). After every step the
//! constraints of Q dev's `apply_constraints` hold the structure: LINCS and
//! SETTLE (Q dev's rules, docs/minimise-constraints.md), then Q dev's strict
//! SHAKE ([`crate::shake::shake_strict`]) over the MD SHAKE set plus the
//! phase-2 hydrogen group. The gradient and velocities are projected
//! exactly onto the rows of all three solvers ([`ConstraintProjector`]).
//! The MD velocities and the water-polarisation shell state are restored
//! afterwards.

use super::*;
use crate::shake::{Constraint, shake_strict};

/// Q dev's `FS_TO_INTERNAL`: fs → Q's internal time unit.
pub const FS_TO_INTERNAL: f64 = 0.020462;
const FINC: f64 = 1.1;
const FDEC: f64 = 0.5;
const ALPHA_START: f64 = 0.1;
const FALPHA: f64 = 0.99;
/// Rounds of LINCS + SHAKE after `apply_constraints` when they share atoms.
const MAX_SHARED_ROUNDS: usize = 100;

/// Catastrophic overlap, not a minimisation tolerance. At 1 Å this
/// repulsive term alone exerts 12 million kcal/mol/Å, enough to clip
/// even a carbon atom's first default FIRE step many times over.
const CLASH_KCAL: f64 = 1.0e6;

/// Σ aₖbₖ accumulated in order from 0.0, as patched Q dev's loops do.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

/// Fortran's `a**2` (one multiplication).
fn sq(a: f64) -> f64 {
    a * a
}

/// Q dev's `[MD]` FIRE settings (`fire_dt_start`, `fire_dt_max` in fs,
/// `fire_nmin`, `fire_maxmove`, `fire_list_skin` in Å,
/// `minimize_freeze_qatoms`), with `max_minimize_steps` and
/// `minimize_tolerance`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fire {
    pub max_steps: usize,
    pub tolerance: f64,
    pub dt_start_fs: f64,
    pub dt_max_fs: f64,
    pub nmin: i64,
    pub maxmove: f64,
    pub list_skin: f64,
    pub freeze_qatoms: bool,
}

impl Default for Fire {
    fn default() -> Fire {
        Fire {
            max_steps: 1000,
            tolerance: f64::from(0.1f32),
            dt_start_fs: 0.1,
            dt_max_fs: 1.0,
            nmin: 5,
            maxmove: 0.1,
            list_skin: 0.1,
            freeze_qatoms: false,
        }
    }
}

impl Fire {
    /// The settings of a parsed input (Q dev's defaults where absent).
    pub fn from_input(inp: &crate::input::QdynInput) -> Fire {
        Fire {
            max_steps: inp.max_min_steps.unwrap_or(1000).max(0) as usize,
            tolerance: inp.min_tol.unwrap_or(f64::from(0.1f32)),
            dt_start_fs: inp.fire_dt_start,
            dt_max_fs: inp.fire_dt_max,
            nmin: inp.fire_nmin,
            maxmove: inp.fire_maxmove,
            list_skin: inp.fire_list_skin,
            freeze_qatoms: inp.min_freeze_qatoms,
        }
    }
}

impl System {
    /// `fire_minimize`: both FIRE phases on `x`; `v` (the MD velocities)
    /// is left unchanged, as are the water-polarisation shell averages and
    /// corrections. Q's log lines are appended to `lines`. A SHAKE failure
    /// is returned as an error (Q dies).
    pub fn fire_minimize(
        &mut self,
        x: &mut [f64],
        v: &mut [f64],
        f: &Fire,
        lines: &mut Vec<String>,
    ) -> Result<(), String> {
        lines.push("Fast inertial relaxation engine, Bitzek et al. PRL 97, 170201 (2006).".into());
        lines.push("All atoms are mobile; convergence is on the RMS force.".into());
        lines.push(String::new());
        let v_save = v.to_vec();
        let wpol_save = (self.restraints.wpol_restr && !self.restraints.shells.is_empty())
            .then(|| self.restraints.shells.clone());

        lines.push("--- Phase 1: bonded terms only ---".into());
        let initial = x.to_vec();
        self.min_bonded_only = true;
        self.fire_fix_shell = true;
        let md_set: Vec<Vec<Constraint>> = self.shake.molecules.clone();
        self.fire_residuals.clear();
        self.fire_violations.clear();
        let result = self.fire_descend(x, v, f, &md_set, lines);
        self.min_bonded_only = false;
        self.fire_fix_shell = false;
        result?;

        // Bonded-only descent can move nonbonded neighbours through one
        // another. Do not trade a usable start for a singular repulsion:
        // the capped first steps can fold a ring into a torsion singularity.
        // Phase 2 will impose its constraints and rebuild all lists afresh.
        let peak = |x: &[f64]| self.sp.peak_repulsion(x, self.rcpp, self.pbc.as_ref());
        let after = peak(x);
        if after >= CLASH_KCAL && peak(&initial) < CLASH_KCAL {
            lines.push(format!(
                "Rejecting bonded-only endpoint: peak solute LJ repulsion {after:.4e} kcal/mol. \
                 Starting phase 2 from the pre-FIRE coordinates."
            ));
            x.copy_from_slice(&initial);
        }

        lines.push("--- Phase 2: full force field ---".into());
        let mut set = md_set;
        if let Some(group) = self.fire_hydrogen_group() {
            let n = group.len();
            set.push(group);
            let total: usize = set.iter().map(Vec::len).sum();
            lines.push(format!(
                "Constraining {} bonds to hydrogen for the minimization ({} constraints in total).",
                crate::fortran::i_edit(8, n as i64),
                crate::fortran::i_edit(8, total as i64)
            ));
        }
        self.fire_descend(x, v, f, &set, lines)?;

        v.copy_from_slice(&v_save);
        if let Some(saved) = wpol_save {
            for (s, o) in self.restraints.shells.iter_mut().zip(saved) {
                s.avtheta = o.avtheta;
                s.avn_insh = o.avn_insh;
                s.theta_corr = o.theta_corr;
            }
        }
        Ok(())
    }

    /// Phase-2-only FIRE descent (test hook for verifying that phase-1 clash
    /// rejection matches direct phase-2 descent from the pre-FIRE coordinates).
    #[doc(hidden)]
    pub fn fire_phase2_only(
        &mut self,
        x: &mut [f64],
        v: &mut [f64],
        f: &Fire,
        lines: &mut Vec<String>,
    ) -> Result<(), String> {
        let mut set = self.shake.molecules.clone();
        if let Some(group) = self.fire_hydrogen_group() {
            set.push(group);
        }
        self.fire_descend(x, v, f, &set, lines)
    }

    /// `fire_constrain_hydrogens`: every bond of the (shrunk) bond list
    /// with a positive code, no Q-atom and at least one light atom, in
    /// list order, constrained at `bnd0²`; `None` without such bonds.
    fn fire_hydrogen_group(&self) -> Option<Vec<Constraint>> {
        let mut is_q = vec![false; self.natom];
        if let Some((qp, _)) = &self.q {
            for &a in &qp.iqseq {
                is_q[a] = true;
            }
        }
        let group: Vec<Constraint> = self
            .bonded
            .bonds
            .iter()
            .filter(|b| b.cod > 0)
            .filter(|b| !is_q[b.i] && !is_q[b.j])
            .filter(|b| !(self.heavy[b.i] && self.heavy[b.j]))
            .map(|b| {
                let bnd0 = self.bonded.bond_params[b.cod as usize - 1].1;
                Constraint {
                    i: b.i,
                    j: b.j,
                    dist2: bnd0 * bnd0,
                }
            })
            .collect();
        (!group.is_empty()).then_some(group)
    }

    /// `fire_descend` of patched Q dev: Q dev's FIRE parameters, step
    /// order, step cap, pair-list rule, SHAKE and log, with the three
    /// corrections of defects D1-D3 of specifications/fire-minimiser.md:
    /// - D1: the gradient is projected exactly onto the constraint tangent
    ///   space ([`ConstraintProjector::project_gradient`]), so the printed
    ///   and tested force is the constrained gradient;
    /// - D2: after SHAKE, the velocities (x_new − x_old)/Δt are projected
    ///   onto the tangent space at x_new (RATTLE's velocity step), which
    ///   removes SHAKE's tolerance residual from them;
    /// - D3: frozen Q-atoms have zero inverse mass in SHAKE and in the
    ///   projections, keep their coordinates bit for bit, and are left out
    ///   of the RMS and maximum force; constraints between two frozen atoms
    ///   are dropped (they cannot change).
    fn fire_descend(
        &mut self,
        x: &mut [f64],
        v: &mut [f64],
        f: &Fire,
        set: &[Vec<Constraint>],
        lines: &mut Vec<String>,
    ) -> Result<(), String> {
        use crate::fortran::{es_edit, f_edit, i_edit};
        let nat3 = x.len();
        let mut frozen = vec![false; self.natom];
        if f.freeze_qatoms
            && let Some((qp, _)) = &self.q
        {
            for &a in &qp.iqseq {
                frozen[a] = true;
            }
        }
        let winv32: Vec<f32> = (self.shake.winv.iter().zip(&frozen))
            .map(|(&w, &fz)| if fz { 0.0 } else { w })
            .collect();
        let winv: Vec<f64> = winv32.iter().map(|&w| f64::from(w)).collect();
        let set: Vec<Vec<Constraint>> = set
            .iter()
            .map(|m| {
                m.iter()
                    .filter(|c| !(frozen[c.i] && frozen[c.j]))
                    .copied()
                    .collect()
            })
            .collect();
        if f.freeze_qatoms {
            // fire_freeze_begin (patched Q dev): LINCS and SETTLE fix their
            // masses at setup, so their atoms cannot be frozen.
            if let Some(l) = &self.constraints.lincs
                && (0..l.len()).any(|k| frozen[l.atom_i[k]] || frozen[l.atom_j[k]])
            {
                return Err(
                    "minimize_freeze_qatoms: a Q-atom is in a LINCS constraint (use SHAKE)".into(),
                );
            }
            if self.constraints.settle.is_some() && frozen[self.nat_solute..].iter().any(|&z| z) {
                return Err(
                    "minimize_freeze_qatoms: a Q-atom is in a SETTLE water (use SHAKE)".into(),
                );
            }
        }
        // Rows of every active solver, in patched Q dev's order
        // (fire_constraint_rows): LINCS, SETTLE (O-H1, O-H2, H1-H2), SHAKE.
        let mut rows: Vec<(usize, usize)> = Vec::new();
        if let Some(l) = &self.constraints.lincs {
            rows.extend((0..l.len()).map(|k| (l.atom_i[k], l.atom_j[k])));
        }
        if let Some(s) = &self.constraints.settle {
            for &o in &s.oxygens {
                rows.extend([(o, o + 1), (o, o + 2), (o + 1, o + 2)]);
            }
        }
        rows.extend(set.iter().flatten().map(|c| (c.i, c.j)));
        let constrained = !rows.is_empty();
        let mobile3 = 3 * frozen.iter().filter(|&&fz| !fz).count();
        // apply_constraints: LINCS, SETTLE, then strict SHAKE on FIRE's set.
        // FIRE's hydrogen group can share atoms with a LINCS constraint or
        // another SHAKE group (FEP constraints not owned with the bonds to
        // hydrogen); the later solver or group then undoes the earlier one,
        // which Q dev leaves unchecked. rustFEP re-applies LINCS and SHAKE
        // until every constraint meets its own tolerance again; without
        // shared atoms no extra round runs (docs/minimise-constraints.md,
        // amendments 1 and 2).
        let shake = |sys: &mut System, reference: &[f64], candidate: &mut [f64]| {
            sys.constraints.apply(reference, candidate)?;
            let groups = || set.iter().map(Vec::as_slice);
            shake_strict(groups(), &winv32, reference, candidate)?;
            let mut round = 0;
            loop {
                let lincs_error = sys.constraints.lincs.as_ref().map_or(0.0, |l| {
                    let e = l.measure(candidate).0;
                    if e > l.tolerance { e } else { 0.0 }
                });
                let shake_held = set.iter().flatten().all(|c| {
                    let (i3, j3) = (3 * c.i, 3 * c.j);
                    let d2 = sq(candidate[i3] - candidate[j3])
                        + sq(candidate[i3 + 1] - candidate[j3 + 1])
                        + sq(candidate[i3 + 2] - candidate[j3 + 2]);
                    (c.dist2 - d2).abs() < crate::shake::STRICT_TOL * c.dist2
                });
                if lincs_error == 0.0 && shake_held {
                    break;
                }
                if round == MAX_SHARED_ROUNDS {
                    return Err(format!(
                        "constraints sharing atoms did not converge together in FIRE \
                         (maximum LINCS relative error = {}, SHAKE held: {shake_held})",
                        crate::lincs::es12_4(lincs_error)
                    ));
                }
                if let Some(l) = sys.constraints.lincs.as_mut()
                    && let Err(f) = l.positions(reference, candidate)
                {
                    return Err(l.failure_message(f));
                }
                shake_strict(groups(), &winv32, reference, candidate)?;
                round += 1;
            }
            Ok::<(), String>(())
        };
        let mut dt = FS_TO_INTERNAL * f.dt_start_fs;
        let dt_max = FS_TO_INTERNAL * f.dt_max_fs;
        let dt_floor = FS_TO_INTERNAL * 1.0e-4;
        let mut alpha = ALPHA_START;
        let mut n_pos: i64 = 0;
        let mut n_rebuild = 1;
        let mut converged = false;
        let (mut frms, mut fmax) = (0.0f64, 0.0f64);
        let mut epot = 0.0;
        let (mut max_grad_residual, mut max_vel_residual) = (0.0f64, 0.0f64);
        let mut violations = [0.0f64; 3];

        v.fill(0.0);
        let mut xx = x.to_vec();
        if constrained {
            shake(self, &xx.clone(), x)?;
            self.note_violations(&set, x, &mut violations);
        }
        self.make_pair_lists(x);
        let mut x_ref = x.to_vec();
        lines.push(format!(
            "{:<12}{:<19}{:<15}{:<13}{:<10}alpha",
            "   step", "E_pot", "F_rms", "F_max", "dt/fs"
        ));
        let row = |iter: usize, e: f64, frms: f64, fmax: f64, dt: f64, alpha: f64| {
            format!(
                "{}  {}     {}   {} {}   {}",
                i_edit(7, iter as i64),
                es_edit(15, 6, e),
                f_edit(12, 3, frms),
                f_edit(12, 3, fmax),
                f_edit(7, 4, dt / FS_TO_INTERNAL),
                f_edit(8, 5, alpha)
            )
        };
        let mut iter = 1;
        while iter <= f.max_steps {
            if iter > 1 {
                let mut dmax = 0.0f64;
                for i in 0..self.natom {
                    let i3 = 3 * i;
                    let dx = sq(x[i3] - x_ref[i3])
                        + sq(x[i3 + 1] - x_ref[i3 + 1])
                        + sq(x[i3 + 2] - x_ref[i3 + 2]);
                    if dx > dmax {
                        dmax = dx;
                    }
                }
                if dmax > sq(f.list_skin) {
                    self.make_pair_lists(x);
                    x_ref.copy_from_slice(x);
                    n_rebuild += 1;
                }
            }
            let (e, mut d) = self.pot_energy(0, x);
            epot = e.totals(&self.lambdas).potential;
            for g in d.iter_mut() {
                if g.is_nan() {
                    *g = 0.0;
                }
            }
            for i in 0..self.natom {
                if frozen[i] {
                    d[3 * i..3 * i + 3].fill(0.0);
                }
            }
            if constrained {
                let p = ConstraintProjector::new(&rows, &winv, x);
                let wg: Vec<f64> = (0..nat3).map(|k| d[k] * winv[k / 3]).collect();
                let scale = p.residual(&wg);
                p.project_gradient(&mut d);
                if scale > 0.0 {
                    let wg: Vec<f64> = (0..nat3).map(|k| d[k] * winv[k / 3]).collect();
                    max_grad_residual = max_grad_residual.max(p.residual(&wg) / scale);
                }
            }
            let mut fsq = 0.0;
            fmax = 0.0;
            for i in 0..self.natom {
                if frozen[i] {
                    // A frozen atom's projected component is a constraint
                    // reaction it never acts on.
                    d[3 * i..3 * i + 3].fill(0.0);
                    continue;
                }
                for g in &d[3 * i..3 * i + 3] {
                    fsq += g * g;
                    fmax = fmax.max(g.abs());
                }
            }
            frms = (fsq / mobile3.max(1) as f64).sqrt();
            if (iter - 1) % 50 == 0 {
                lines.push(row(iter, epot, frms, fmax, dt, alpha));
            }
            if frms < f.tolerance {
                converged = true;
                break;
            }
            let mut power = 0.0;
            for k in 0..nat3 {
                power -= d[k] * v[k];
            }
            if iter == 1 {
                power = 1.0;
            }
            if power > 0.0 {
                n_pos += 1;
                if n_pos > f.nmin {
                    dt = (dt * FINC).min(dt_max);
                    alpha *= FALPHA;
                }
                let mut vv = 0.0;
                for &a in v.iter() {
                    vv += a * a;
                }
                let vnorm = vv.sqrt();
                let fnorm = fsq.sqrt();
                if fnorm > 1.0e-10 {
                    let vscale = alpha * vnorm / fnorm;
                    for k in 0..nat3 {
                        v[k] = (1.0 - alpha) * v[k] - vscale * d[k];
                    }
                }
            } else {
                n_pos = 0;
                dt = (dt * FDEC).max(dt_floor);
                alpha = ALPHA_START;
                v.fill(0.0);
            }
            xx.copy_from_slice(x);
            for i in 0..self.natom {
                let i3 = 3 * i;
                if frozen[i] {
                    v[i3..i3 + 3].fill(0.0);
                    continue;
                }
                let mut dxi = [0.0; 3];
                for k in 0..3 {
                    v[i3 + k] -= d[i3 + k] * winv[i] * dt;
                    dxi[k] = v[i3 + k] * dt;
                }
                let dxnorm = (sq(dxi[0]) + sq(dxi[1]) + sq(dxi[2])).sqrt();
                if dxnorm > f.maxmove {
                    let s = f.maxmove / dxnorm;
                    for k in 0..3 {
                        dxi[k] *= s;
                        v[i3 + k] = dxi[k] / dt;
                    }
                }
                for k in 0..3 {
                    x[i3 + k] += dxi[k];
                }
            }
            if constrained {
                shake(self, &xx, x)?;
                self.note_violations(&set, x, &mut violations);
                for k in 0..nat3 {
                    v[k] = (x[k] - xx[k]) / dt;
                }
                let p = ConstraintProjector::new(&rows, &winv, x);
                p.project_velocity(v);
                let vmax = v.iter().fold(0.0f64, |m, a| m.max(a.abs()));
                if vmax > 0.0 {
                    max_vel_residual = max_vel_residual.max(p.residual(v) / vmax);
                }
            }
            iter += 1;
        }
        let last = iter.min(f.max_steps);
        lines.push(row(last, epot, frms, fmax, dt, alpha));
        if converged {
            lines.push(format!(
                "FIRE converged after {} steps: projected RMS force = {} kcal/mol/A",
                i_edit(6, last as i64),
                f_edit(10, 4, frms)
            ));
        } else {
            lines.push(format!(
                ">>> WARNING: FIRE did not converge in {} steps: projected RMS force = {} > tolerance {} kcal/mol/A",
                i_edit(6, f.max_steps as i64),
                f_edit(10, 4, frms),
                f_edit(10, 4, f.tolerance)
            ));
        }
        lines.push(format!(
            "Energy after minimization = {} kcal/mol, projected max force = {} kcal/mol/A",
            es_edit(15, 6, epot),
            es_edit(12, 4, fmax)
        ));
        lines.push(format!(
            "Pair list rebuilds        = {}",
            i_edit(6, n_rebuild)
        ));
        // Not printed (Q prints no such line): kept for validation.
        self.fire_residuals
            .push((max_grad_residual, max_vel_residual));
        self.fire_violations.push(violations);
        lines.push(String::new());
        Ok(())
    }
}

impl System {
    /// Raises `worst` to the constraint violations at `x` (validation of
    /// docs/minimise-constraints.md M4; no effect on the trajectory).
    fn note_violations(&self, set: &[Vec<Constraint>], x: &[f64], worst: &mut [f64; 3]) {
        if let Some(l) = &self.constraints.lincs {
            worst[0] = worst[0].max(l.measure(x).0);
        }
        if let Some(s) = &self.constraints.settle {
            worst[1] = worst[1].max(s.max_error(x));
        }
        for c in set.iter().flatten() {
            let (i3, j3) = (3 * c.i, 3 * c.j);
            let d2 = sq(x[i3] - x[j3]) + sq(x[i3 + 1] - x[j3 + 1]) + sq(x[i3 + 2] - x[j3 + 2]);
            worst[2] = worst[2].max((d2 - c.dist2).abs() / c.dist2);
        }
    }
}

/// Exact constraint projections of FIRE (patched Q dev's
/// `fire_project_gradient`, `fire_project_velocity`). For bond constraints with unit bond
/// vectors u_k at `x` (Jacobian rows J_k: +u_k on atom i, −u_k on atom j)
/// and inverse masses W, solves (J W Jᵀ) λ = b by Jacobi-preconditioned
/// conjugate gradients (serial, fixed order: thread-count independent).
/// A constraint whose atoms both have zero inverse mass must not be passed
/// (its row of J W Jᵀ is zero).
pub struct ConstraintProjector<'a> {
    cons: Vec<(usize, usize)>,
    winv: &'a [f64],
    u: Vec<[f64; 3]>,
}

impl<'a> ConstraintProjector<'a> {
    /// The projector at positions `x` for the constrained atom pairs
    /// `cons` (0-based), in row order.
    pub fn new(cons: &[(usize, usize)], winv: &'a [f64], x: &[f64]) -> ConstraintProjector<'a> {
        let cons = cons.to_vec();
        let u = cons
            .iter()
            .map(|&(i, j)| {
                let (i3, j3) = (3 * i, 3 * j);
                let r = [x[i3] - x[j3], x[i3 + 1] - x[j3 + 1], x[i3 + 2] - x[j3 + 2]];
                let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                [r[0] / n, r[1] / n, r[2] / n]
            })
            .collect();
        ConstraintProjector { cons, winv, u }
    }

    /// J·y.
    fn jac(&self, y: &[f64], out: &mut [f64]) {
        for (k, &(ci, cj)) in self.cons.iter().enumerate() {
            let u = &self.u[k];
            let (i3, j3) = (3 * ci, 3 * cj);
            out[k] = u[0] * (y[i3] - y[j3])
                + u[1] * (y[i3 + 1] - y[j3 + 1])
                + u[2] * (y[i3 + 2] - y[j3 + 2]);
        }
    }

    /// z = Jᵀ·λ (z overwritten).
    fn jac_t(&self, lambda: &[f64], z: &mut [f64]) {
        z.fill(0.0);
        for (k, &(ci, cj)) in self.cons.iter().enumerate() {
            let u = &self.u[k];
            let (i3, j3) = (3 * ci, 3 * cj);
            for a in 0..3 {
                z[i3 + a] += lambda[k] * u[a];
                z[j3 + a] -= lambda[k] * u[a];
            }
        }
    }

    /// Solves (J W Jᵀ) λ = b; returns λ and the CG iteration count.
    fn solve(&self, b: &[f64]) -> (Vec<f64>, usize) {
        let n = self.cons.len();
        let natom3 = self.winv.len() * 3;
        let mut lambda = vec![0.0; n];
        let bnorm = dot(b, b).sqrt();
        if n == 0 || bnorm == 0.0 {
            return (lambda, 0);
        }
        let diag: Vec<f64> = self
            .cons
            .iter()
            .map(|&(ci, cj)| self.winv[ci] + self.winv[cj])
            .collect();
        let mut z3 = vec![0.0; natom3];
        let apply = |p: &[f64], out: &mut [f64], z3: &mut Vec<f64>| {
            self.jac_t(p, z3);
            for (i, w) in self.winv.iter().enumerate() {
                for a in 0..3 {
                    z3[3 * i + a] *= w;
                }
            }
            self.jac(z3, out);
        };
        let mut r = b.to_vec();
        let mut zr: Vec<f64> = r.iter().zip(&diag).map(|(a, d)| a / d).collect();
        let mut p = zr.clone();
        let mut rz = dot(&r, &zr);
        let mut ap = vec![0.0; n];
        let max_iter = 10 * n + 100;
        let mut it = 0;
        while it < max_iter {
            let rnorm = dot(&r, &r).sqrt();
            if rnorm <= 1.0e-14 * bnorm {
                break;
            }
            apply(&p, &mut ap, &mut z3);
            let pap = dot(&p, &ap);
            if pap <= 0.0 {
                break;
            }
            let alpha = rz / pap;
            for k in 0..n {
                lambda[k] += alpha * p[k];
                r[k] -= alpha * ap[k];
            }
            for k in 0..n {
                zr[k] = r[k] / diag[k];
            }
            let rz_new = dot(&r, &zr);
            let beta = rz_new / rz;
            rz = rz_new;
            for k in 0..n {
                p[k] = zr[k] + beta * p[k];
            }
            it += 1;
        }
        (lambda, it)
    }

    /// Projects a gradient `g` so that J·W·g = 0: g ← g − Jᵀλ with
    /// (J W Jᵀ) λ = J W g (the mass-weighted tangent projection; the
    /// constrained steepest-descent direction is −W·g afterwards).
    pub fn project_gradient(&self, g: &mut [f64]) -> usize {
        let mut wg = g.to_vec();
        for (i, w) in self.winv.iter().enumerate() {
            for a in 0..3 {
                wg[3 * i + a] *= w;
            }
        }
        let mut b = vec![0.0; self.cons.len()];
        self.jac(&wg, &mut b);
        let (lambda, it) = self.solve(&b);
        let mut z = vec![0.0; g.len()];
        self.jac_t(&lambda, &mut z);
        for (a, b) in g.iter_mut().zip(&z) {
            *a -= b;
        }
        it
    }

    /// Projects velocities onto the constraint tangent space (RATTLE's
    /// velocity step): v ← v − W Jᵀμ with (J W Jᵀ) μ = J v.
    pub fn project_velocity(&self, v: &mut [f64]) -> usize {
        let mut b = vec![0.0; self.cons.len()];
        self.jac(v, &mut b);
        let (mu, it) = self.solve(&b);
        let mut z = vec![0.0; v.len()];
        self.jac_t(&mu, &mut z);
        for (i, w) in self.winv.iter().enumerate() {
            for a in 0..3 {
                v[3 * i + a] -= w * z[3 * i + a];
            }
        }
        it
    }

    /// max_k |J_k·y| (the residual of the linearised constraints).
    pub fn residual(&self, y: &[f64]) -> f64 {
        let mut b = vec![0.0; self.cons.len()];
        self.jac(y, &mut b);
        b.iter().fold(0.0, |m, a| m.max(a.abs()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{input, reference::fixture, topology};

    #[test]
    fn screen_uses_group_images_and_excludes_q_atoms() {
        let top = topology::read(&fixture("na_benzene_geometric.top")).unwrap();
        let cell = PbcBox::new([20.0; 3], [0.0; 3]);
        let mut x = top.xtop.clone();
        // Na (13) is one box length plus 0.35 Å above carbon 1.
        x.copy_within(0..3, 36);
        x[38] += 20.35;
        let ordinary = SolutePairs::new(&top, &[]);
        let alchemical = SolutePairs::new(&top, &[12]);
        assert!(ordinary.peak_repulsion(&x, 9.0, None) < CLASH_KCAL);
        assert!(ordinary.peak_repulsion(&x, 9.0, Some(&cell)) >= CLASH_KCAL);
        assert!(alchemical.peak_repulsion(&x, 9.0, Some(&cell)) < CLASH_KCAL);
    }

    #[test]
    fn reject_only_new_repulsive_overlaps() {
        let inp = input::parse(
            "[MD]\nsteps 0\nstepsize 0.5\ntemperature 1\nbath_coupling 1\n\
             random_seed 1\ninitial_temperature 1\nshake_hydrogens off\n\
             [files]\ntopology system.top\nfinal final.re\n",
        )
        .unwrap();
        let fire = Fire {
            max_steps: 200,
            ..Fire::default()
        };
        for rule in ["arithmetic_synthetic", "geometric"] {
            let top = topology::read(&fixture(&format!("na_benzene_{rule}.top"))).unwrap();
            let system = || System::new(&top, None, &inp);
            // Put Na above carbon 1, then expand the ring while keeping each
            // C-H vector intact. Bonded descent contracts it back onto Na.
            let mut close = top.xtop.clone();
            close.copy_within(0..3, 36);
            close[38] += 0.35;
            let mut expanded = close.clone();
            for i in 0..18 {
                expanded[i] += close[i];
                expanded[18 + i] += close[i];
            }

            let run = |start: &[f64], reject: bool| {
                let mut sys = system();
                let mut x = start.to_vec();
                let mut v = vec![0.125; x.len()];
                let mut lines = Vec::new();
                sys.last_tfree = 0.987;
                sys.fire_minimize(&mut x, &mut v, &fire, &mut lines)
                    .unwrap();
                assert_eq!(
                    lines.iter().any(|s| s.starts_with("Rejecting bonded-only")),
                    reject,
                    "{rule}: {lines:?}"
                );
                assert!(x.iter().all(|a| a.is_finite()));
                assert!(v.iter().all(|&a| a == 0.125));
                assert_eq!(sys.last_tfree, 0.987);
                x
            };
            run(&top.xtop, false);
            run(&close, false); // Already strained: no safe fallback.
            let guarded = run(&expanded, true);

            // The guard must actually restore the input, not just warn.
            let mut direct = system();
            let set = [direct.fire_hydrogen_group().unwrap()];
            let mut v = vec![0.0; expanded.len()];
            direct
                .fire_descend(&mut expanded, &mut v, &fire, &set, &mut Vec::new())
                .unwrap();
            assert_eq!(guarded, expanded);
        }
    }
}
