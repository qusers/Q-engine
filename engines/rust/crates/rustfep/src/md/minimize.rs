//! Q main's energy minimisation at the start of `md_run`.

use super::*;

/// Q main's `[MD] minimize` settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Minimize {
    pub max_steps: usize,
    pub tolerance: f64,
    pub step: f64,
    /// Q dev's steepest descent (`minimize_method SD` under Q dev's
    /// constraint rules): the SCAAS `fix_shell` restraint stays on in the
    /// bonded-only phase (`e47d5f17`); otherwise as Q main.
    pub q_dev: bool,
}

/// Displacement cap per coordinate and force cap of Q's minimisation.
const MIN_MAX_DISP: f64 = 0.1;
const MIN_FMAX: f64 = 1000.0;

impl System {
    /// Q main's energy minimisation at the start of `md_run` (after the
    /// first `temperature`): steepest descent in two phases of at most
    /// `max_steps` `pot_energy` calls each, first bonded terms only (Q
    /// bonded terms included), then the full force field with lists built
    /// before the loop and rebuilt when `mod(iter, NBcycle) == 1`, iter > 1.
    /// NaN gradient components are zeroed (phase 2 also caps them at ±1000
    /// kcal/mol/Å); a phase stops when `sqrt(d·d/3N)` falls below the
    /// tolerance, otherwise each non-Q solute atom moves by
    /// `−step·d·winv`, capped at ±0.1 Å per coordinate. `observe` sees each
    /// call's positions, energies and raw gradient; Q's log lines are
    /// appended to `lines`. `pot_energy` runs at step 0, as in Q.
    pub fn minimize(
        &mut self,
        x: &mut [f64],
        m: &Minimize,
        mut observe: impl FnMut(&[f64], &Energies, &[f64]),
        lines: &mut Vec<String>,
    ) {
        use crate::fortran::{es_edit, f_edit, i_edit};
        let is_q: Vec<bool> = {
            let mut q = vec![false; self.natom];
            if let Some((qp, _)) = &self.q {
                for &a in &qp.iqseq {
                    q[a] = true;
                }
            }
            q
        };
        let nat3 = x.len();
        lines.push("Two-phase steepest descent energy minimization:".into());
        lines.push("  Phase 1: Bonded terms only (fixes geometric strain)".into());
        lines.push("  Phase 2: Full force field with force capping".into());
        lines.push("Q-atoms and solvent atoms are frozen during minimization.".into());
        lines.push(String::new());
        for phase in [1, 2] {
            lines.push(if phase == 1 {
                "--- Phase 1: Bonded-only minimization ---".into()
            } else {
                "--- Phase 2: Full force field minimization ---".into()
            });
            self.min_bonded_only = phase == 1;
            self.fire_fix_shell = phase == 1 && m.q_dev;
            let alpha = m.step;
            if phase == 2 {
                self.make_pair_lists(x);
            }
            let mut last = Energies::default();
            for iter in 1..=m.max_steps {
                if phase == 2 && iter % self.nb_cycle == 1 && iter > 1 {
                    self.make_pair_lists(x);
                }
                let (e, mut d) = self.pot_energy(0, x);
                observe(x, &e, &d);
                for g in d.iter_mut() {
                    if g.is_nan() {
                        *g = 0.0;
                    } else if phase == 2 && *g > MIN_FMAX {
                        *g = MIN_FMAX;
                    } else if phase == 2 && *g < -MIN_FMAX {
                        *g = -MIN_FMAX;
                    }
                }
                let mut dot = 0.0;
                for g in &d {
                    dot += g * g;
                }
                let grms = (dot / nat3 as f64).sqrt();
                if iter % 500 == 1 || iter == 1 {
                    let (label, value) = if phase == 1 {
                        (": E_bonded = ", f_edit(14, 4, e.bond + e.angle + e.torsion))
                    } else {
                        (
                            ": E_total = ",
                            es_edit(14, 4, e.totals(&self.lambdas).potential),
                        )
                    };
                    lines.push(format!(
                        "Min step {}{label}{value}, RMS = {}, step = {}",
                        i_edit(6, iter as i64),
                        f_edit(10, 4, grms),
                        es_edit(8, 1, alpha)
                    ));
                }
                last = e;
                if grms < m.tolerance {
                    lines.push(format!(
                        "Phase {phase} converged at step {}, RMS force = {}",
                        i_edit(6, iter as i64),
                        f_edit(10, 4, grms)
                    ));
                    break;
                }
                for i in 0..self.nat_solute {
                    if is_q[i] {
                        continue;
                    }
                    let w = f64::from(self.shake.winv[i]);
                    for k in 3 * i..3 * i + 3 {
                        let dx = (-(alpha * d[k] * w)).clamp(-MIN_MAX_DISP, MIN_MAX_DISP);
                        x[k] += dx;
                    }
                }
            }
            if phase == 1 {
                lines.push(format!(
                    "Phase 1 final bonded energy: {}",
                    f_edit(14, 4, last.bond + last.angle + last.torsion)
                ));
            } else {
                lines.push(format!(
                    "Phase 2 final total energy:  {}",
                    es_edit(14, 4, last.totals(&self.lambdas).potential)
                ));
            }
            lines.push(String::new());
        }
        self.min_bonded_only = false;
        self.fire_fix_shell = false;
    }

    /// Constraints that steepest descent would leave unheld under Q dev's
    /// rules: (LINCS, SHAKE) constraints with an atom it moves (a non-Q
    /// solute atom). Q dev's steepest descent calls no constraint solver, and
    /// the bond terms of constrained bonds are removed, so such atoms drift
    /// freely (docs/minimise-constraints.md, A and decision 3). SETTLE waters
    /// never move.
    pub fn sd_unheld_constraints(&self) -> (usize, usize) {
        let mut mobile = vec![false; self.natom];
        mobile[..self.nat_solute].fill(true);
        if let Some((qp, _)) = &self.q {
            for &a in &qp.iqseq {
                mobile[a] = false;
            }
        }
        let lincs = self.constraints.lincs.as_ref().map_or(0, |l| {
            (0..l.len())
                .filter(|&k| mobile[l.atom_i[k]] || mobile[l.atom_j[k]])
                .count()
        });
        let shake = self
            .shake
            .molecules
            .iter()
            .flatten()
            .filter(|c| mobile[c.i] || mobile[c.j])
            .count();
        (lincs, shake)
    }
}
