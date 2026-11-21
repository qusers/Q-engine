//! Q dev's FIRE minimiser (`fire_minimize`, `fire_descend`,
//! `fire_project_gradient`, `fire_constrain_hydrogens` in `md.f90` at
//! `74f4739c2a`; commits `1cddd95c`, `6e508556`, `e47d5f17`). See
//! docs/fire-minimiser.md for the analysis, the known defects (ported
//! faithfully) and the validation against Q dev.
//!
//! Two phases of at most `max_steps` `pot_energy` calls each: bonded terms
//! plus the SCAAS `fix_shell` restraint, then the full force field with
//! every non-Q bond to hydrogen added to the SHAKE set as one extra group.
//! Every atom moves (optionally not the Q-atoms). Q dev's SHAKE
//! ([`crate::shake::shake_q_dev`]) is used throughout; LINCS and SETTLE,
//! which Q dev's `apply_constraints` also calls, are not part of rustFEP
//! yet (see `apply_constraints` below). The MD velocities and the
//! water-polarisation shell state are restored afterwards.

use super::*;
use crate::shake::{Constraint, shake_q_dev};

/// Q dev's `FS_TO_INTERNAL`: fs → Q's internal time unit.
pub const FS_TO_INTERNAL: f64 = 0.020462;
const FINC: f64 = 1.1;
const FDEC: f64 = 0.5;
const ALPHA_START: f64 = 0.1;
const FALPHA: f64 = 0.99;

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
    /// rustFEP's `fire_corrected` (not in Q; docs/fire-fix.md): exact
    /// tangent projection (D1), velocities projected after SHAKE (D2) and a
    /// clean Q-atom freeze (D3).
    pub corrected: bool,
    /// Ablation switches of the corrected FIRE (both on with
    /// `fire_corrected on`; for the single-variable checks of
    /// docs/fire-fix.md, not input keys): D1's exact projection (off:
    /// Q dev's virtual-step projection) and D2's velocity projection.
    pub exact_projection: bool,
    pub project_velocities: bool,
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
            corrected: false,
            exact_projection: false,
            project_velocities: false,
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
            corrected: inp.fire_corrected,
            exact_projection: inp.fire_corrected,
            project_velocities: inp.fire_corrected,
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
        self.min_bonded_only = true;
        self.fire_fix_shell = true;
        let md_set: Vec<Vec<Constraint>> = self.shake.molecules.clone();
        let result = if f.corrected {
            self.fire_descend_corrected(x, v, f, &md_set, lines)
        } else {
            self.fire_descend(x, v, f, &md_set, lines)
        };
        self.min_bonded_only = false;
        self.fire_fix_shell = false;
        result?;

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
        if f.corrected {
            self.fire_descend_corrected(x, v, f, &set, lines)?;
        } else {
            self.fire_descend(x, v, f, &set, lines)?;
        }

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

    /// Q dev's `apply_constraints` for the FIRE set: SHAKE only. LINCS and
    /// SETTLE (Q dev's other solvers) are not in rustFEP; when they are
    /// added (branch `feat/lincs-settle`), they run here first, in Q dev's
    /// order (LINCS, SETTLE, SHAKE).
    fn fire_apply_constraints(
        &self,
        set: &[Vec<Constraint>],
        reference: &[f64],
        candidate: &mut [f64],
    ) -> Result<usize, String> {
        shake_q_dev(
            set.iter().map(Vec::as_slice),
            &self.shake.winv,
            reference,
            candidate,
        )
    }

    /// `fire_project_gradient`: projects `d` onto the constraint tangent
    /// space by a virtual steepest-descent step of at most 1e-4 Å through
    /// SHAKE; `xx` keeps the projected trial positions, as in Q.
    ///
    /// Q dev defect D1 (docs/fire-minimiser.md), kept for bit-identity: the
    /// virtual step (about 1e-7·|d| Å) is far inside SHAKE's tolerance, so
    /// for ordinary forces nothing is projected, and when SHAKE does act its
    /// tolerance-sized correction is amplified by 1/step.
    fn fire_project_gradient(
        &self,
        set: &[Vec<Constraint>],
        x: &[f64],
        xx: &mut [f64],
        d: &mut [f64],
    ) -> Result<(), String> {
        if set.iter().all(Vec::is_empty) {
            return Ok(());
        }
        let winv = &self.shake.winv;
        let mut max_acc = 0.0f64;
        for i in 0..self.natom {
            let m = d[3 * i]
                .abs()
                .max(d[3 * i + 1].abs())
                .max(d[3 * i + 2].abs());
            max_acc = max_acc.max(m * f64::from(winv[i]));
        }
        if max_acc <= 0.0 {
            return Ok(());
        }
        let scale = 1.0e-6f64.min(1.0e-4 / max_acc);
        for i in 0..self.natom {
            let w = scale * f64::from(winv[i]);
            for k in 3 * i..3 * i + 3 {
                xx[k] = x[k] - w * d[k];
            }
        }
        self.fire_apply_constraints(set, x, xx)?;
        for i in 0..self.natom {
            let w = scale * f64::from(winv[i]);
            for k in 3 * i..3 * i + 3 {
                d[k] = -(xx[k] - x[k]) / w;
            }
        }
        Ok(())
    }

    /// `fire_descend`: one FIRE descent on the current potential with the
    /// constraint set `set`.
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
        let constrained = set.iter().any(|m| !m.is_empty());
        let mut dt = FS_TO_INTERNAL * f.dt_start_fs;
        let dt_max = FS_TO_INTERNAL * f.dt_max_fs;
        let dt_floor = FS_TO_INTERNAL * 1.0e-4;
        let mut alpha = ALPHA_START;
        let mut n_pos: i64 = 0;
        let mut n_rebuild = 1;
        let mut converged = false;
        let (mut frms, mut fmax) = (0.0f64, 0.0f64);
        let mut epot = 0.0;
        let is_q: Vec<bool> = {
            let mut q = vec![false; self.natom];
            if f.freeze_qatoms
                && let Some((qp, _)) = &self.q
            {
                for &a in &qp.iqseq {
                    q[a] = true;
                }
            }
            q
        };
        let winv: Vec<f64> = self.shake.winv.iter().map(|&w| f64::from(w)).collect();

        v.fill(0.0);
        let mut xx = x.to_vec();
        if constrained {
            self.fire_apply_constraints(set, &xx.clone(), x)?;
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
            self.fire_project_gradient(set, x, &mut xx, &mut d)?;
            let mut fsq = 0.0;
            fmax = 0.0;
            for g in d.iter_mut() {
                if g.is_nan() {
                    *g = 0.0;
                }
                fsq += *g * *g;
                if g.abs() > fmax {
                    fmax = g.abs();
                }
            }
            frms = (fsq / nat3 as f64).sqrt();
            if (iter - 1) % 50 == 0 {
                lines.push(row(iter, epot, frms, fmax, dt, alpha));
            }
            if frms < f.tolerance {
                converged = true;
                break;
            }
            // F1: P = F·v (d is the gradient).
            let mut power = 0.0;
            for k in 0..nat3 {
                power -= d[k] * v[k];
            }
            if iter == 1 {
                power = 1.0;
            }
            if power > 0.0 {
                // F3, then F2: v → (1 − α) v + α |v| F̂.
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
                // F4: uphill, freeze and cut the time step.
                n_pos = 0;
                dt = (dt * FDEC).max(dt_floor);
                alpha = ALPHA_START;
                v.fill(0.0);
            }
            // Semi-implicit Euler with the per-atom displacement cap. A
            // frozen Q-atom keeps the projected trial position in `xx`, as
            // in Q (its velocity below is then (x − xx)/dt).
            for i in 0..self.natom {
                let i3 = 3 * i;
                if is_q[i] {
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
                xx[i3..i3 + 3].copy_from_slice(&x[i3..i3 + 3]);
                for k in 0..3 {
                    x[i3 + k] += dxi[k];
                }
            }
            if constrained {
                self.fire_apply_constraints(set, &xx, x)?;
                for k in 0..nat3 {
                    v[k] = (x[k] - xx[k]) / dt;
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
        lines.push(String::new());
        Ok(())
    }
}

impl System {
    /// The corrected `fire_descend` (`fire_corrected on`; not in Q, see
    /// docs/fire-fix.md). Q dev's FIRE parameters, step order, step cap,
    /// pair-list rule, SHAKE and log, with three changes:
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
    fn fire_descend_corrected(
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
        let constrained = set.iter().any(|m| !m.is_empty());
        let mobile3 = 3 * frozen.iter().filter(|&&fz| !fz).count();
        let shake = |reference: &[f64], candidate: &mut [f64]| {
            shake_q_dev(set.iter().map(Vec::as_slice), &winv32, reference, candidate)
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

        v.fill(0.0);
        let mut xx = x.to_vec();
        if constrained {
            shake(&xx.clone(), x)?;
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
            if constrained && f.exact_projection {
                let p = ConstraintProjector::new(set.iter().flatten(), &winv, x);
                let wg: Vec<f64> = (0..nat3).map(|k| d[k] * winv[k / 3]).collect();
                let scale = p.residual(&wg);
                p.project_gradient(&mut d);
                if scale > 0.0 {
                    let wg: Vec<f64> = (0..nat3).map(|k| d[k] * winv[k / 3]).collect();
                    max_grad_residual = max_grad_residual.max(p.residual(&wg) / scale);
                }
            } else if constrained {
                // Ablation: Q dev's virtual-step projection (D1 kept).
                let mut trial = x.to_vec();
                self.fire_project_gradient(&set, x, &mut trial, &mut d)?;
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
                let vnorm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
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
                shake(&xx, x)?;
                for k in 0..nat3 {
                    v[k] = (x[k] - xx[k]) / dt;
                }
                if f.project_velocities {
                    let p = ConstraintProjector::new(set.iter().flatten(), &winv, x);
                    p.project_velocity(v);
                    let vmax = v.iter().fold(0.0f64, |m, a| m.max(a.abs()));
                    if vmax > 0.0 {
                        max_vel_residual = max_vel_residual.max(p.residual(v) / vmax);
                    }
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
        if constrained {
            lines.push(format!(
                "Constraint residuals (max over steps): gradient |J W g|/|J W g_raw| = {}, velocity |J v|/|v|max = {}",
                es_edit(10, 3, max_grad_residual),
                es_edit(10, 3, max_vel_residual)
            ));
        }
        lines.push(String::new());
        Ok(())
    }
}

/// Exact constraint projections of the corrected FIRE (`fire_corrected
/// on`, docs/fire-fix.md; not in Q). For bond constraints with unit bond
/// vectors u_k at `x` (Jacobian rows J_k: +u_k on atom i, −u_k on atom j)
/// and inverse masses W, solves (J W Jᵀ) λ = b by Jacobi-preconditioned
/// conjugate gradients (serial, fixed order: thread-count independent).
/// A constraint whose atoms both have zero inverse mass must not be passed
/// (its row of J W Jᵀ is zero).
pub struct ConstraintProjector<'a> {
    cons: Vec<&'a Constraint>,
    winv: &'a [f64],
    u: Vec<[f64; 3]>,
}

impl<'a> ConstraintProjector<'a> {
    /// The projector at positions `x`.
    pub fn new(
        cons: impl IntoIterator<Item = &'a Constraint>,
        winv: &'a [f64],
        x: &[f64],
    ) -> ConstraintProjector<'a> {
        let cons: Vec<&Constraint> = cons.into_iter().collect();
        let u = cons
            .iter()
            .map(|c| {
                let (i3, j3) = (3 * c.i, 3 * c.j);
                let r = [x[i3] - x[j3], x[i3 + 1] - x[j3 + 1], x[i3 + 2] - x[j3 + 2]];
                let n = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                [r[0] / n, r[1] / n, r[2] / n]
            })
            .collect();
        ConstraintProjector { cons, winv, u }
    }

    /// J·y.
    fn jac(&self, y: &[f64], out: &mut [f64]) {
        for (k, c) in self.cons.iter().enumerate() {
            let u = &self.u[k];
            let (i3, j3) = (3 * c.i, 3 * c.j);
            out[k] = u[0] * (y[i3] - y[j3])
                + u[1] * (y[i3 + 1] - y[j3 + 1])
                + u[2] * (y[i3 + 2] - y[j3 + 2]);
        }
    }

    /// z = Jᵀ·λ (z overwritten).
    fn jac_t(&self, lambda: &[f64], z: &mut [f64]) {
        z.fill(0.0);
        for (k, c) in self.cons.iter().enumerate() {
            let u = &self.u[k];
            let (i3, j3) = (3 * c.i, 3 * c.j);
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
        let bnorm = b.iter().map(|a| a * a).sum::<f64>().sqrt();
        if n == 0 || bnorm == 0.0 {
            return (lambda, 0);
        }
        let diag: Vec<f64> = self
            .cons
            .iter()
            .map(|c| self.winv[c.i] + self.winv[c.j])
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
        let mut rz: f64 = r.iter().zip(&zr).map(|(a, b)| a * b).sum();
        let mut ap = vec![0.0; n];
        let max_iter = 10 * n + 100;
        let mut it = 0;
        while it < max_iter {
            let rnorm = r.iter().map(|a| a * a).sum::<f64>().sqrt();
            if rnorm <= 1.0e-14 * bnorm {
                break;
            }
            apply(&p, &mut ap, &mut z3);
            let pap: f64 = p.iter().zip(&ap).map(|(a, b)| a * b).sum();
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
            let rz_new: f64 = r.iter().zip(&zr).map(|(a, b)| a * b).sum();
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
