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
        self.min_bonded_only = true;
        self.fire_fix_shell = true;
        let md_set: Vec<Vec<Constraint>> = self.shake.molecules.clone();
        let result = self.fire_descend(x, v, f, &md_set, lines);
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
