//! Force assembly and leap-frog dynamics (`md.f90`: `pot_energy`,
//! `md_run`, `temperature`), QGPU `c783d270`. This increment covers
//! simulation-sphere systems without SHAKE or LRF; solvent terms, LRF,
//! restraints from the input and SHAKE are added by later increments.
//!
//! The gradient is accumulated in `pot_energy`'s order:
//! 1. nonbonded terms: solute pairs, then Q–ordinary;
//! 2. bonded terms, alternating solute and solvent per type
//!    (Urey–Bradley after both angle sets for CHARMM);
//! 3. fix/shell restraints;
//! 4. Q–Q pairs;
//! 5. Q bonded terms per state.
//!
//! The integrator is Q's leap-frog with Berendsen scaling:
//! `v = (v - d·winv·dt)·Tscale`, then `x += v·dt`. `winv` is default
//! `REAL`, and Tscale comes from the previous `temperature` call.

// Index loops mirror Q's atom loops over parallel arrays.
#![allow(clippy::needless_range_loop)]

use crate::bonded::{BondedTerms, FF_CHARMM};
use crate::fep::Fep;
use crate::input::QdynInput;
use crate::nonbonded::{Pair, SolutePairs};
use crate::qbonded::{MorseState, QBonded};
use crate::qnonbonded::{QEnergies, QPPair, QPairs};
use crate::restraints::{SphereRestraints, SphereSettings};
use crate::topology::Topology;

const BOLTZ: f32 = 0.001986;

/// Energies of one force evaluation (Q's `E` and `EQ` subset).
#[derive(Debug, Clone, Default)]
pub struct Energies {
    pub pp_el: f64,
    pub pp_vdw: f64,
    pub bond: f64,
    pub angle: f64,
    pub torsion: f64,
    pub improper: f64,
    pub w_bond: f64,
    pub w_angle: f64,
    pub w_torsion: f64,
    pub w_improper: f64,
    pub fix: f64,
    pub shell: f64,
    pub q: Vec<QEnergies>,
    pub q_bonded: Vec<[f64; 4]>,
}

pub struct System {
    pub natom: usize,
    pub nat_solute: usize,
    pub sp: SolutePairs,
    pub bonded: BondedTerms,
    pub q: Option<(QPairs, QBonded)>,
    pub morse: MorseState,
    pub restraints: SphereRestraints,
    pub lambdas: Vec<f64>,
    pub winv: Vec<f32>,
    pub mass: Vec<f64>,
    pub rcpp: f64,
    pub rcq: f64,
    pub nb_cycle: usize,
    pub dt: f64,
    pub tau_t: f64,
    pub temp0: f64,
    pub ndegfree: i64,
    pub rexcl_o: f64,
    pairs: Vec<Pair>,
    qp_list: Vec<QPPair>,
    qp_built: bool,
}

impl System {
    pub fn new(top: &Topology, fep: Option<&Fep>, inp: &QdynInput) -> System {
        let q_atoms: Vec<usize> = fep.map_or(Vec::new(), |f| {
            f.iqseq.iter().map(|&a| a as usize - 1).collect()
        });
        let mut sp = SolutePairs::new(top, &q_atoms);
        if let Some(f) = fep {
            sp.apply_special_exclusions(f).expect("special exclusions");
        }
        let q = fep.map(|f| (QPairs::new(top, f, &sp), QBonded::new(f, top.ff_type)));
        let nqb = q.as_ref().map_or(0, |(_, b)| b.bonds.len());
        let settings = SphereSettings {
            rexcl_i: inp.rexcl_i.unwrap_or(0.85),
            fk_pshell: inp.fk_pshell.unwrap_or(10.0),
            rwat_in: inp.rwat_in.unwrap_or(0.0),
            fk_wsphere: inp.fk_wsphere.filter(|&v| v != -1.0),
            dwmz: inp.dwmz.filter(|&v| v != -1.0),
            awmz: inp.awmz.filter(|&v| v != -1.0),
            fkwpol: inp.fkwpol.filter(|&v| v != -1.0),
            wpol_restr: inp.wpol_restr,
            wpol_born: inp.wpol_born,
            crg_q_tot: 0.0,
        };
        let restraints = SphereRestraints::new(top, &sp, &settings);
        let mass: Vec<f64> = top
            .iac
            .iter()
            .map(|&t| top.atom_types[t as usize - 1].mass)
            .collect();
        let ndegfree = restraints.ndegfree;
        System {
            natom: top.nat_pro,
            nat_solute: top.nat_solute,
            bonded: BondedTerms::new(top, fep, inp.exclude_bonded),
            q,
            morse: MorseState::new(nqb),
            restraints,
            lambdas: inp.lambdas.clone(),
            winv: mass.iter().map(|&m| (1.0 / m) as f32).collect(),
            mass,
            rcpp: inp.rcpp,
            rcq: inp.rcq,
            nb_cycle: inp.nb_cycle.max(1) as usize,
            dt: inp.dt,
            tau_t: inp.tau_t,
            temp0: inp.temp0,
            ndegfree,
            rexcl_o: match &top.boundary {
                crate::topology::Boundary::Sphere { rexcl_o, .. } => *rexcl_o,
                crate::topology::Boundary::Periodic { .. } => f64::INFINITY,
            },
            sp,
            pairs: Vec::new(),
            qp_list: Vec::new(),
            qp_built: false,
        }
    }

    /// `make_pair_lists` (sphere, no LRF, solute only).
    pub fn make_pair_lists(&mut self, x: &[f64]) {
        self.pairs = self.sp.list(x, self.rcpp);
        if let Some((qp, _)) = &self.q {
            // nbqplist is rebuilt each list update unless rcq exceeds the
            // exclusion radius, in which case Q builds it once.
            if !self.qp_built || self.rcq <= self.rexcl_o {
                self.qp_list = qp.qp_list(&self.sp, x, self.rcq);
                self.qp_built = true;
            }
        }
    }

    /// `pot_energy`: energies and the total gradient.
    pub fn pot_energy(&mut self, x: &[f64]) -> (Energies, Vec<f64>) {
        let n = x.len();
        let mut d = vec![0.0; n];
        let mut e = Energies {
            q: vec![QEnergies::default(); self.lambdas.len()],
            ..Energies::default()
        };
        (e.pp_el, e.pp_vdw) = self.sp.energy(&self.pairs, x, &mut d);
        if let Some((qp, _)) = &self.q {
            qp.qp_energy(&self.sp, &self.qp_list, &self.lambdas, x, &mut d, &mut e.q);
        }
        let b = &self.bonded;
        let (ps, pw) = (0..b.nbonds_solute, b.nbonds_solute..b.bonds.len());
        e.bond = b.bond(ps, x, &mut d);
        e.w_bond = b.bond(pw, x, &mut d);
        let (ps, pw) = (0..b.nangles_solute, b.nangles_solute..b.angles.len());
        e.angle = b.angle(ps.clone(), x, &mut d);
        e.w_angle = b.angle(pw.clone(), x, &mut d);
        if b.ff_type == FF_CHARMM {
            e.angle += b.urey_bradley(ps, x, &mut d);
            e.w_angle += b.urey_bradley(pw, x, &mut d);
        }
        e.torsion = b.torsion(0..b.ntors_solute, x, &mut d);
        e.w_torsion = b.torsion(b.ntors_solute..b.torsions.len(), x, &mut d);
        e.improper = b.improper(0..b.nimps_solute, x, &mut d);
        e.w_improper = b.improper(b.nimps_solute..b.impropers.len(), x, &mut d);
        (e.fix, e.shell) = self.restraints.fix_shell(x, &mut d);
        if let Some((qp, qb)) = &self.q {
            qp.qq_energy(&self.sp, &self.lambdas, x, &mut d, &mut e.q);
            for (s, &l) in self.lambdas.iter().enumerate() {
                e.q_bonded.push(qb.state(s, l, x, &mut d, &mut self.morse));
            }
        }
        (e, d)
    }

    /// `temperature`: Tfree and the Berendsen factors (single scaling).
    pub fn temperature(&self, v: &[f64]) -> (f64, f64) {
        let ekin = |i: usize| {
            0.5 * self.mass[i]
                * (v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2])
        };
        let mut solute = 0.0;
        for i in 0..self.nat_solute {
            if !self.sp.excl[i] {
                solute += ekin(i);
            }
        }
        let mut solvent = 0.0;
        for i in self.nat_solute..self.natom {
            if !self.sp.excl[i] {
                solvent += ekin(i);
            }
        }
        let tfree = 2.0 * (solvent + solute) / f64::from(BOLTZ) / f64::from(self.ndegfree as f32);
        let t = if tfree != 0.0 {
            self.temp0 / tfree - 1.0
        } else {
            0.0
        };
        (tfree, (1.0 + self.dt / self.tau_t * t).sqrt())
    }

    /// One `md_run` step from `x`, `v` (velocities entering the step) with
    /// Berendsen factor `tscale`; returns the energies, the new factor and
    /// Tfree.
    pub fn step(
        &mut self,
        istep: usize,
        x: &mut [f64],
        v: &mut [f64],
        tscale: f64,
    ) -> (Energies, f64, f64) {
        if istep.is_multiple_of(self.nb_cycle) {
            self.make_pair_lists(x);
        }
        let (e, d) = self.pot_energy(x);
        for i in 0..self.natom {
            let w = f64::from(self.winv[i]);
            for k in 3 * i..3 * i + 3 {
                v[k] = (v[k] - d[k] * w * self.dt) * tscale;
                x[k] += v[k] * self.dt;
            }
        }
        let (tfree, ts) = self.temperature(v);
        (e, ts, tfree)
    }
}
