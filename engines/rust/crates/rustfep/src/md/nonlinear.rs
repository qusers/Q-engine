//! The `System` side of Q branch `feature/softcore-charge-changing`
//! (`998f7498a4`): the `get_fep` checks of the nonlinear soft-core
//! methods, the per-state exterior Born term (`wat_sphere`,
//! `init_perstate_born`) and the foreign-Hamiltonian work
//! (`write_foreign_hamiltonians`). See `docs/softcore-nonlinear.md`.

use super::*;
use crate::input::ForeignMode;

/// `born_ke` (kcal Å / (mol e²)).
const BORN_KE: f64 = 332.0637;

/// Foreign-Hamiltonian targets (`[foreign_lambdas]` and optional
/// `[foreign_rest]`).
#[derive(Debug, Clone)]
pub struct Foreign {
    pub mode: ForeignMode,
    /// Target state-2 weights (`foreign_lambda`).
    pub targets: Vec<f64>,
    /// Target REST2 scales (`[foreign_rest]`, same length as `targets`;
    /// defaults to 1.0).
    pub rest: Vec<RestScale>,
    pub iene_cycle: usize,
}

/// The foreign works of an energy step (Q branch: one `.fhe` row; rustFEP:
/// energy-table columns): the source weights and the source→target works, with
/// the validate mode's largest correction/direct difference.
#[derive(Debug, Clone, PartialEq)]
pub struct ForeignRow {
    pub source: [f64; 2],
    pub work: Vec<f64>,
    pub max_difference: Option<f64>,
}

/// The `get_fep` and `prep_sim` refusals of the nonlinear methods, the
/// foreign targets and the Born term (Q dies; rustFEP returns the message).
pub(super) fn check(top: &Topology, fep: Option<&Fep>, inp: &QdynInput) -> Result<(), String> {
    let nonlinear = fep.is_some_and(|f| f.softcore_method.nonlinear());
    let periodic = matches!(top.boundary, Boundary::Periodic { .. });
    let nwat = (top.nat_pro - top.nat_solute) / 3;
    if inp.perstate_born && !periodic && nwat == 0 {
        return Err("per-state exterior Born correction requires explicit solvent".into());
    }
    if inp.perstate_born && periodic {
        // Q leaves the Born energies unallocated in a box.
        return Err("perstate_born_correction requires a spherical boundary".into());
    }
    let rest_val = inp.rest_scale_value();
    if !rest_val.is_finite() || rest_val <= 0.0 || rest_val > 1.0 {
        return Err(format!(
            "rest_scale must be finite and in (0, 1], got {rest_val}"
        ));
    }
    for &v in &inp.foreign_lambdas {
        if !(0.0..=1.0).contains(&v) {
            return Err(format!(
                "[foreign_lambdas] value {v} must be finite and in [0, 1]"
            ));
        }
    }
    if !inp.foreign_rest.is_empty() && inp.foreign_rest.len() != inp.foreign_lambdas.len() {
        return Err(format!(
            "[foreign_rest] has {} values but [foreign_lambdas] has {}",
            inp.foreign_rest.len(),
            inp.foreign_lambdas.len()
        ));
    }
    if let Some(&bad) = inp
        .foreign_rest
        .iter()
        .find(|&&v| !v.is_finite() || v <= 0.0 || v > 1.0)
    {
        return Err(format!(
            "[foreign_rest] value {bad} must be finite and in (0, 1]"
        ));
    }
    for (i, &v) in inp.foreign_lambdas.iter().enumerate() {
        let r = inp.foreign_rest.get(i).copied().unwrap_or(1.0);
        if (0..i).any(|j| {
            (inp.foreign_lambdas[j] - v).abs() < 1.0e-12
                && (inp.foreign_rest.get(j).copied().unwrap_or(1.0) - r).abs() < 1.0e-12
        }) {
            return Err(format!("duplicate foreign target (lambda={v}, rest={r})"));
        }
    }
    if inp.uses_rest2() {
        let Some(f) = fep else {
            return Err("REST2 scaling requires a FEP file".into());
        };
        if inp.lambda_scaling.is_some() {
            return Err("REST2 scaling does not support [lambda_scaling] NEQ runs".into());
        }
        if !f.off_diagonals.is_empty() {
            return Err("REST2 scaling does not support EVB [off_diagonals]".into());
        }
    }
    let Some(f) = fep.filter(|_| nonlinear) else {
        if !inp.foreign_lambdas.is_empty() {
            let Some(f) = fep else {
                return Err("[foreign_lambdas] requires a FEP file".into());
            };
            let lam = &inp.lambdas;
            if f.nstates != 2 || lam.len() != 2 {
                return Err(
                    "[foreign_lambdas] requires two FEP states and two lambda weights".into(),
                );
            }
            if !lam.iter().all(|l| l.is_finite())
                || lam.iter().any(|&l| !(0.0..=1.0).contains(&l))
                || ((lam[0] + lam[1]) - 1.0).abs() > 1.0e-12
            {
                return Err(
                    "[foreign_lambdas] requires lambda weights in [0,1] summing to one".into(),
                );
            }
            if inp.lambda_scaling.is_some() {
                return Err("[foreign_lambdas] does not support [lambda_scaling] NEQ runs".into());
            }
            if !f.off_diagonals.is_empty() {
                return Err("[foreign_lambdas] does not support EVB [off_diagonals]".into());
            }
        }
        return Ok(());
    };
    let lam = &inp.lambdas;
    if f.nstates != 2 || lam.len() != 2 {
        return Err("nonlinear softcore requires two FEP states and two lambda weights".into());
    }
    if !lam.iter().all(|l| l.is_finite()) {
        return Err("nonlinear softcore requires finite lambda weights".into());
    }
    if lam.iter().any(|&l| !(0.0..=1.0).contains(&l)) || ((lam[0] + lam[1]) - 1.0).abs() > 1.0e-12 {
        return Err("nonlinear softcore lambda weights must be in [0,1] and sum to one".into());
    }
    if !f.qvdw_flag {
        return Err("nonlinear softcore requires [atom_types] and [change_atoms]".into());
    }
    if periodic {
        return Err("nonlinear softcore does not yet support periodic boundaries".into());
    }
    // rustFEP (docs/neq.md, "Gapsys NEQ"): Gapsys with NEQ accumulates
    // the exact work increment H(λ_{i+1}, x_i) − H(λ_i, x_i); the branch
    // refuses any nonlinear NEQ. Beutler is not implemented.
    let neq = inp.lambda_scaling.is_some();
    if neq
        && matches!(
            f.softcore_method,
            crate::fep::SoftcoreMethod::Beutler { .. }
        )
    {
        return Err(
            "nonlinear softcore NEQ lambda scaling is implemented for GAPSYS only \
             (BEUTLER is not supported)"
                .into(),
        );
    }
    if neq && !inp.foreign_lambdas.is_empty() {
        return Err(
            "nonlinear softcore NEQ lambda scaling does not support [foreign_lambdas] \
             (the source lambda moves every step)"
                .into(),
        );
    }
    if !f.off_diagonals.is_empty() {
        return Err("nonlinear softcore does not yet support EVB off-diagonal elements".into());
    }
    if f.monitor_group_pairs > 0 {
        return Err("nonlinear softcore does not yet support nonbonded monitor groups".into());
    }
    // sum(qcrg(:,s)) over default-REAL charges, in single precision.
    let sum = |s: usize| f.qcrg.iter().fold(0.0f32, |a, row| a + row[s]);
    if f64::from((sum(0) - sum(1)).abs()) > 1.0e-2 {
        if inp.wpol_born {
            return Err("charge-changing nonlinear softcore requires charge_correction off".into());
        }
        if !inp.perstate_born {
            return Err(
                "charge-changing nonlinear softcore requires perstate_born_correction on".into(),
            );
        }
    }
    if inp.iene_cycle > 0 && inp.foreign_lambdas.is_empty() && !neq {
        return Err(
            "nonlinear softcore production energy output requires [foreign_lambdas] \
                    direct-H targets"
                .into(),
        );
    }
    if !inp.foreign_lambdas.is_empty()
        && !inp
            .foreign_lambdas
            .iter()
            .any(|&t| (t - lam[1]).abs() < 1.0e-12)
    {
        return Err(
            "nonlinear softcore [foreign_lambdas] must include the source state-2 weight".into(),
        );
    }
    if f.qq_use_library_charges {
        return Err("nonlinear softcore does not yet support qq_use_library_charges".into());
    }
    let enabled = f.softcore_enabled();
    if !enabled.iter().flatten().any(|&e| e) {
        return Err(
            "nonlinear softcore requested but no [softcore] activation flags are set".into(),
        );
    }
    // qbvdw after get_fep's sqrt for the arithmetic rule (LJ set 1).
    let geometric = top.ivdw_rule == 1;
    let lj = |q: usize, s: usize| {
        let t = &f.atom_types[f.qiac[q][s] as usize - 1];
        let b = if geometric {
            t.bvdw[0]
        } else {
            t.bvdw[0].sqrt()
        };
        (t.avdw[0], b)
    };
    for (q, on) in enabled.iter().enumerate() {
        let tiny = 1.0e-12;
        let dum = |s: usize| {
            let (a, b) = lj(q, s);
            a.abs() < tiny && b.abs() < tiny && f64::from(f.qcrg[q][s]).abs() < tiny
        };
        let wall = |s: usize| {
            let (a, b) = lj(q, s);
            a.abs() >= tiny && b.abs() >= tiny
        };
        if dum(0) && on[0] {
            return Err(
                "nonlinear softcore [softcore] incorrectly enables a state-1 DUM atom".into(),
            );
        }
        if dum(1) && on[1] {
            return Err(
                "nonlinear softcore [softcore] incorrectly enables a state-2 DUM atom".into(),
            );
        }
        if !dum(0) && dum(1) && !on[0] {
            return Err(
                "nonlinear softcore missing real-state activation for a real->DUM atom".into(),
            );
        }
        if dum(0) && !dum(1) && !on[1] {
            return Err(
                "nonlinear softcore missing real-state activation for a DUM->real atom".into(),
            );
        }
        if wall(0) && !wall(1) && !on[0] {
            return Err(
                "nonlinear softcore missing state-1 activation for an atom whose LJ \
                        vanishes in state 2"
                    .into(),
            );
        }
        if wall(1) && !wall(0) && !on[1] {
            return Err(
                "nonlinear softcore missing state-2 activation for an atom whose LJ \
                        vanishes in state 1"
                    .into(),
            );
        }
    }
    // rustFEP only: the branch contains Q dev (74f4739c), so its constraint
    // rules are dev's. An input that rustFEP reads with Q main's rules
    // (legacy `shake_*` keys or no constraint key) would run SHAKE, or the
    // excluded-atom thermostat, differently from the branch: refused
    // (docs/softcore-constraints.md, SC9).
    if inp.constraint_rules == crate::input::ConstraintRules::Main
        && (inp.shake_solvent
            || inp.shake_solute
            || inp.shake_hydrogens
            || inp.excluded_thermostat == "frozen")
    {
        return Err(
            "nonlinear softcore follows Q dev constraint rules (Q branch \
             feature/softcore-charge-changing): add `constraint_rules dev` to [MD] or use \
             the constrain_* keys"
                .into(),
        );
    }
    Ok(())
}

/// `wat_sphere` and `init_perstate_born`: the pure-state Q-region charges
/// and Born self-energies, and `crgQtot` in the summation order Q uses
/// with the Born term on (`dot_product` of the state charges and λ).
pub(super) fn born(
    top: &Topology,
    fep: Option<&Fep>,
    excl: &[bool],
    inp: &QdynInput,
) -> (Vec<f64>, Option<f64>) {
    let (Some(f), true) = (fep, inp.perstate_born) else {
        return (Vec::new(), None);
    };
    let Boundary::Sphere { rwat, .. } = &top.boundary else {
        return (Vec::new(), None);
    };
    let rwat = match inp.rwat_in {
        Some(r) if r > 0.0 => r,
        _ => *rwat,
    };
    let mut is_q = vec![false; top.nat_solute];
    for &a in &f.iqseq {
        is_q[a as usize - 1] = true;
    }
    let mut env = 0.0f64;
    for i in 0..top.nat_solute {
        if !excl[i] && !is_q[i] {
            env += f64::from(top.crg[i]);
        }
    }
    let region: Vec<f64> = (0..f.nstates)
        .map(|s| f.qcrg.iter().fold(0.0f64, |a, row| a + f64::from(row[s])))
        .collect();
    let eps = inp.born_eps.unwrap_or(80.0);
    let c = BORN_KE * (1.0 - 1.0 / eps) / (2.0 * rwat);
    let born = region.iter().map(|&q| {
        let qs = env + q;
        -c * qs * qs
    });
    let crg_q_tot = region
        .iter()
        .zip(&inp.lambdas)
        .fold(0.0, |a, (&q, &l)| a + q * l);
    (born.collect(), Some(crg_q_tot))
}

impl System {
    /// The targets validated at construction. Changing them requires
    /// rebuilding the system and its cached lists and torsion selection.
    pub fn foreign(&self) -> Option<&Foreign> {
        self.foreign.as_ref()
    }

    /// The active REST2 scale (one for unscaled dynamics).
    pub fn rest_scale(&self) -> RestScale {
        self.rest_scale
    }

    /// Foreign-Hamiltonian works for `istep`, `x` and `e`, when
    /// `[foreign_lambdas]` is active. Leaves the system state unchanged.
    pub fn foreign_work(
        &mut self,
        istep: usize,
        x: &[f64],
        e: &Energies,
    ) -> Result<Option<ForeignRow>, String> {
        if self.foreign.is_none() {
            return Ok(None);
        }
        self.foreign_row(istep, x, e).map(Some)
    }

    /// Whether any configured foreign target has a non-unit REST2 scale.
    pub(super) fn has_foreign_rest(&self) -> bool {
        self.foreign
            .as_ref()
            .is_some_and(|fw| fw.rest.iter().any(|r| r.is_scaled()))
    }

    pub(super) fn linear_foreign(&self) -> bool {
        self.foreign.is_some() && self.q.as_ref().is_none_or(|(qp, _)| qp.nonlinear.is_none())
    }

    /// Check once per row, not once per target. GPU-resident correction
    /// uses Q lists only; a direct energy needs the full host lists.
    fn check_probe(&self, x: &[f64], scaled: bool, direct: bool) -> Result<(), String> {
        if self.lambdas.len() != 2 || self.q.as_ref().is_none_or(|(qp, _)| qp.nstates != 2) {
            return Err("Hamiltonian probe requires two Q states and two lambda weights".into());
        }
        if x.len() != 3 * self.natom || !x.iter().all(|v| v.is_finite()) {
            return Err("Hamiltonian probe requires finite coordinates for every atom".into());
        }
        if self.metal() && (scaled || (direct && self.gpu_lists_dirty)) {
            return Err("Metal cannot probe REST2 or use stale host lists; use the CPU".into());
        }
        if scaled && (self.neq.is_some() || !self.off_diagonals.is_empty()) {
            return Err("REST2 probes do not support NEQ or EVB off-diagonals".into());
        }
        Ok(())
    }

    /// `write_foreign_hamiltonians` at an energy step: the source→target
    /// works from the positions and energies of this step's `pot_energy`.
    pub fn foreign_row(
        &mut self,
        istep: usize,
        x: &[f64],
        e: &Energies,
    ) -> Result<ForeignRow, String> {
        let Some(fw) = self.foreign.clone() else {
            return Err("foreign work requires configured targets".into());
        };
        if e.rest_scale != self.rest_scale {
            return Err("foreign work requires energies at the source REST2 scale".into());
        }
        let has_rest = self.rest_scale.is_scaled() || self.has_foreign_rest();
        self.check_probe(x, has_rest, fw.mode != ForeignMode::Correction)?;
        if self.metal() && self.linear_foreign() {
            return Err("the Metal path does not support linear foreign work; use the CPU".into());
        }
        let source = [self.lambdas[0], self.lambdas[1]];
        if !source.iter().all(|v| (0.0..=1.0).contains(v))
            || (source[0] + source[1] - 1.0).abs() > 1e-12
        {
            return Err("foreign work requires lambda weights in [0,1] summing to one".into());
        }
        let source_h = e.totals(&self.lambdas).potential;
        let rest_tor = if has_rest {
            e.rest_tor
                .ok_or("foreign work requires the recorded all-Q torsion energy")?
        } else {
            // The coefficient of this subtotal is zero for every target.
            0.0
        };
        let correction = || -> Vec<f64> {
            let (qp, _) = self.q.as_ref().expect("Q atoms");
            if let Some(nl) = qp.nonlinear.as_ref() {
                if !has_rest {
                    let totals: Vec<f64> = crate::energy_file::q_state_energies(e, &self.lambdas)
                        .iter()
                        .map(|s| s.total)
                        .collect();
                    nl.correction_work(
                        qp,
                        &self.sp,
                        &self.sv,
                        &self.qp_list,
                        &self.qw_list,
                        &self.lambdas,
                        &totals,
                        &fw.targets,
                        x,
                        self.fast(),
                        None,
                    )
                } else {
                    nl.correction_work_rest(
                        qp,
                        &self.sp,
                        &self.sv,
                        &self.qp_list,
                        &self.qw_list,
                        &self.lambdas,
                        self.rest_scale,
                        e,
                        rest_tor,
                        &fw.targets,
                        &fw.rest,
                        x,
                        self.fast(),
                    )
                }
            } else {
                // Linear FEP (with or without REST2): exact algebraic recombination.
                let sr = self.rest_scale;
                let s0 = e.state_energy(0, sr);
                let s1 = e.state_energy(1, sr);
                fw.targets
                    .iter()
                    .zip(&fw.rest)
                    .map(|(&t, &tr)| {
                        (tr.full - sr.full) * rest_tor
                            + ((1.0 - t) * e.state_energy(0, tr) - source[0] * s0)
                            + (t * e.state_energy(1, tr) - source[1] * s1)
                    })
                    .collect()
            }
        };
        let (work, max_difference) = match fw.mode {
            ForeignMode::Correction => (correction(), None),
            ForeignMode::Direct => (
                self.direct_work(istep, x, source_h, &fw.targets, &fw.rest),
                None,
            ),
            ForeignMode::Validate => {
                let c = correction();
                let d = self.direct_work(istep, x, source_h, &fw.targets, &fw.rest);
                if !c.iter().chain(&d).all(|v| v.is_finite()) {
                    return Err("non-finite foreign Hamiltonian work during validation".into());
                }
                let max = c
                    .iter()
                    .zip(&d)
                    .map(|(a, b)| (a - b).abs())
                    .fold(f64::NEG_INFINITY, f64::max);
                for (k, (a, b)) in c.iter().zip(&d).enumerate() {
                    if (a - b).abs() > 1.0e-7 * (1.0 + b.abs()) {
                        return Err(format!(
                            "foreign work correction/direct mismatch for target {}: {a:e} {b:e}",
                            k + 1
                        ));
                    }
                }
                (c, Some(max))
            }
        };
        if !work.iter().all(|v| v.is_finite()) {
            return Err("non-finite foreign Hamiltonian work".into());
        }
        Ok(ForeignRow {
            source,
            work,
            max_difference,
        })
    }

    /// `evaluate_direct_foreign_work`: `pot_energy` at each target's λ and
    /// REST2 scale with the general radius path and frozen polarisation
    /// statistics.
    fn direct_work(
        &mut self,
        istep: usize,
        x: &[f64],
        source_h: f64,
        targets: &[f64],
        target_rest: &[RestScale],
    ) -> Vec<f64> {
        targets
            .iter()
            .zip(target_rest)
            .map(|(&t, &r)| self.probe_energy(istep, x, t, r) - source_h)
            .collect()
    }

    /// Validation: the potential `H(λ, x)` at state-2 weight `target`
    /// (state 1 `1 − target`) through the direct foreign evaluation (the
    /// general radius path, frozen polarisation statistics), with the
    /// current lists. λ, the NEQ schedule and the radius tables are left
    /// as they were.
    ///
    /// # Panics
    ///
    /// Requires a two-state system, current host lists and a valid target.
    /// Use [`Self::hamiltonian_at_rest`] for a checked request.
    pub fn hamiltonian_at(&mut self, istep: usize, x: &[f64], target: f64) -> f64 {
        self.hamiltonian_at_rest(istep, x, target, self.rest_scale.full)
            .expect("valid two-state Hamiltonian probe")
    }

    /// Validation: [`Self::hamiltonian_at`] at both target state-2 weight
    /// `target` and REST2 scale `rest_scale`.
    pub fn hamiltonian_at_rest(
        &mut self,
        istep: usize,
        x: &[f64],
        target: f64,
        rest_scale: f64,
    ) -> Result<f64, String> {
        if !(0.0..=1.0).contains(&target) {
            return Err("target lambda must be in [0, 1]".into());
        }
        if !(rest_scale > 0.0 && rest_scale <= 1.0) {
            return Err("rest_scale must be in (0, 1]".into());
        }
        self.check_probe(x, rest_scale != 1.0, true)?;
        Ok(self.probe_energy(istep, x, target, RestScale::new(rest_scale)))
    }

    /// Evaluate a checked target without leaking its lambda-weighted
    /// coupling gradients to the source state or the next target.
    fn probe_energy(&mut self, istep: usize, x: &[f64], target: f64, rest: RestScale) -> f64 {
        let saved_lam = self.lambdas.clone();
        let saved_rest = self.rest_scale;
        let saved_morse = self.morse.clone();
        self.set_foreign_evaluation(true);
        self.lambdas = vec![1.0 - target, target];
        self.rest_scale = rest;
        let (e, _) = self.pot_energy_at(istep, x, false);
        let h = e.totals(&self.lambdas).potential;
        self.set_foreign_evaluation(false);
        self.lambdas = saved_lam;
        self.rest_scale = saved_rest;
        self.morse = saved_morse;
        h
    }

    /// Gapsys NEQ: moves the nonlinear radius tables to `lambdas` (no-op
    /// without nonlinear soft-core).
    pub(super) fn neq_tables(&mut self, lambdas: &[f64]) {
        let fast = self.fast();
        if let Some((qp, _)) = &mut self.q
            && let Some(mut nl) = qp.nonlinear.take()
        {
            nl.set_lambdas(lambdas);
            if fast {
                nl.prepare_fast_qw(qp, &self.sp, &self.sv, lambdas);
            }
            qp.nonlinear = Some(nl);
        }
    }

    /// Gapsys NEQ: builds the work increment's near lists after a pair-list
    /// update (sphere only; the periodic lists keep the full scan).
    pub(super) fn neq_work_near(&mut self, x: &[f64]) {
        if self.work_near.is_some() || self.pbc.is_some() {
            return;
        }
        let Some((qp, _)) = self.q.as_ref() else {
            return;
        };
        let Some(nl) = qp.nonlinear.as_ref() else {
            return;
        };
        self.work_near = nl.work_near(
            qp,
            &self.sp,
            &self.sv,
            &self.qp_list,
            &self.qw_list,
            x,
            self.fast(),
        );
    }

    /// Gapsys NEQ: the exact work increment `H(λ_next, x) − H(λ, x)` from
    /// this call's energies `e` at `self.lambdas` = λ, through the
    /// foreign-correction machinery (the linear part from the state totals
    /// plus the soft-core energy differences of the pairs inside a soft
    /// radius); `None` without nonlinear soft-core.
    pub(super) fn neq_work_increment(&self, x: &[f64], e: &Energies, next2: f64) -> Option<f64> {
        let (qp, _) = self.q.as_ref()?;
        let nl = qp.nonlinear.as_ref()?;
        let totals: Vec<f64> = crate::energy_file::q_state_energies(e, &self.lambdas)
            .iter()
            .map(|s| s.total)
            .collect();
        let w = nl.correction_work(
            qp,
            &self.sp,
            &self.sv,
            &self.qp_list,
            &self.qw_list,
            &self.lambdas,
            &totals,
            &[next2],
            x,
            self.fast(),
            self.work_near.as_ref(),
        );
        Some(w[0])
    }

    fn set_foreign_evaluation(&mut self, on: bool) {
        self.restraints.foreign = on;
        if let Some((qp, _)) = &mut self.q
            && let Some(nl) = &mut qp.nonlinear
        {
            nl.general = on;
        }
    }
}

/// One unit-weight Q term: its gradient and `(el, vdw)` of that state.
pub type UnitTerm = (Vec<f64>, (f64, f64));

impl System {
    /// Validation: the Q–Q, Q–ordinary and Q–water kernels with the state
    /// weights set to each state's unit vector (as the reference dump's
    /// DQQ, DQP, DQW; the Q–ordinary energies include the Q–solute entries
    /// of the Q–Q list, which the dump does not reset in between).
    pub fn q_unit_terms(&self, x: &[f64]) -> (Vec<UnitTerm>, Vec<UnitTerm>, Vec<UnitTerm>) {
        let (qp, _) = self.q.as_ref().expect("Q atoms");
        let ns = self.lambdas.len();
        let (mut qq, mut qpo, mut qw) = (Vec::new(), Vec::new(), Vec::new());
        for s in 0..ns {
            let mut unit = vec![0.0; ns];
            unit[s] = 1.0;
            let mut eq = vec![QEnergies::default(); ns];
            let mut d = vec![0.0; x.len()];
            qp.qq_energy(&self.sp, &unit, x, &mut d, &mut eq);
            qq.push((d, (eq[s].qq_el, eq[s].qq_vdw)));
            let mut d = vec![0.0; x.len()];
            qp.qp_energy(&self.sp, &self.qp_list, None, &unit, x, &mut d, &mut eq);
            qpo.push((d, (eq[s].qp_el, eq[s].qp_vdw)));
            let mut d = vec![0.0; x.len()];
            let w = if self.sv.nwat > 0 {
                self.sv
                    .qw_energy(&self.sp, qp, &self.qw_list, None, &unit, x, &mut d)[s]
            } else {
                (0.0, 0.0)
            };
            qw.push((d, w));
        }
        (qq, qpo, qw)
    }
}

impl System {
    /// Validation: the Q–Q, Q–ordinary and Q–water kernels at weights
    /// `lambdas` with the current lists: the gradient (λ-weighted, as in
    /// `pot_energy`) and each state's Q nonbonded energy
    /// (`qq + qp + qw`, electrostatic plus van der Waals).
    pub fn q_nonbonded(&self, x: &[f64], lambdas: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (qp, _) = self.q.as_ref().expect("Q atoms");
        let ns = lambdas.len();
        let mut eq = vec![QEnergies::default(); ns];
        let mut d = vec![0.0; x.len()];
        qp.qq_energy(&self.sp, lambdas, x, &mut d, &mut eq);
        qp.qp_energy(&self.sp, &self.qp_list, None, lambdas, x, &mut d, &mut eq);
        let qw = if self.sv.nwat > 0 {
            self.sv
                .qw_energy(&self.sp, qp, &self.qw_list, None, lambdas, x, &mut d)
        } else {
            vec![(0.0, 0.0); ns]
        };
        let e = (0..ns)
            .map(|s| eq[s].qq_el + eq[s].qq_vdw + eq[s].qp_el + eq[s].qp_vdw + qw[s].0 + qw[s].1)
            .collect();
        (d, e)
    }
}
