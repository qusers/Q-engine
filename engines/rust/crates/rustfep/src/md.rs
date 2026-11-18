//! Force assembly and leap-frog dynamics (`md.f90`: `pot_energy`,
//! `md_run`, `temperature`), QGPU `c783d270`, for simulation-sphere
//! systems.
//!
//! `pot_energy` order, which fixes the gradient's summation order:
//! 1. **Nonbonded.** Geometric rule: solute pairs, solute–water,
//!    Q–ordinary. Arithmetic rule: solute pairs, Q–ordinary, solute–water,
//!    Q–water, water–water. Then LRF.
//! 2. **Bonded:** solute and solvent per type (Urey–Bradley for CHARMM).
//! 3. **Restraints:** fix/shell, input restraints, then (with water) the
//!    radial restraint and water polarisation.
//! 4. **Q–Q pairs**, then Q bonded terms per state.
//!
//! `md_run`: lists (and LRF fields) are rebuilt every `NBcycle` steps. The
//! leap-frog update is `v = (v − d·winv·dt)·Tscale`, `x += v·dt`, then
//! SHAKE with `v = (x − x_old)/dt`, and `temperature` gives Tfree and the
//! next Tscale. The radial restraint uses the last Tfree.
//!
//! Not yet covered: the geometric-rule water kernels (SPC, three-atom) and
//! periodic boxes.

// Index loops mirror Q's atom loops over parallel arrays.
#![allow(clippy::needless_range_loop)]

use crate::bonded::{BondedTerms, FF_CHARMM};
use crate::fep::Fep;
use crate::input::QdynInput;
use crate::lrf::Lrf;
use crate::nonbonded::{Pair, SolutePairs};
use crate::prestrain::{InputRestraints, RestraintEnergies};
use crate::qbonded::{MorseState, QBonded};
use crate::qnonbonded::{QEnergies, QPPair, QPairs};
use crate::restraints::{SphereRestraints, SphereSettings};
use crate::shake::{Shake, ShakeFlags};
use crate::solvent::Solvent;
use crate::topology::{Boundary, Topology};

/// Q's `boltz` (default `REAL`).
pub const BOLTZ: f32 = 0.001986;

/// Energies of one force evaluation (Q's `E` and `EQ`).
#[derive(Debug, Clone, Default)]
pub struct Energies {
    pub pp_el: f64,
    pub pp_vdw: f64,
    pub pw_el: f64,
    pub pw_vdw: f64,
    pub ww_el: f64,
    pub ww_vdw: f64,
    pub lrf: f64,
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
    pub radial: f64,
    pub water_pol: f64,
    pub restraints: RestraintEnergies,
    pub q: Vec<QEnergies>,
    pub qw: Vec<(f64, f64)>,
    pub q_bonded: Vec<[f64; 4]>,
}

/// The λ-weighted totals `pot_energy` forms at its end (`E%q`, `E%qx`,
/// `E%restraint`, `E%potential`), in Q's order.
#[derive(Debug, Clone, Copy, Default)]
pub struct Totals {
    /// `E%q`: bond, angle, torsion, improper.
    pub q: [f64; 4],
    /// `E%qx`: electrostatic, van der Waals.
    pub qx: (f64, f64),
    /// `E%restraint%protein` including the λ-weighted state restraints.
    pub protein: f64,
    /// `E%restraint%total`.
    pub restraint: f64,
    /// `E%potential`.
    pub potential: f64,
}

impl Energies {
    /// The end of `pot_energy`: Q-state summary and total energy.
    pub fn totals(&self, lambdas: &[f64]) -> Totals {
        let mut t = Totals {
            protein: self.restraints.protein,
            ..Totals::default()
        };
        for (s, &l) in lambdas.iter().enumerate() {
            let q = self.q_bonded.get(s).copied().unwrap_or([0.0; 4]);
            let p = self.q.get(s).copied().unwrap_or_default();
            let qw = self.qw.get(s).copied().unwrap_or((0.0, 0.0));
            let qx = (p.qq_el + p.qp_el + qw.0, p.qq_vdw + p.qp_vdw + qw.1);
            for k in 0..4 {
                t.q[k] += q[k] * l;
            }
            t.qx.0 += qx.0 * l;
            t.qx.1 += qx.1 * l;
            t.protein += self.restraints.states.get(s).copied().unwrap_or(0.0) * l;
        }
        t.restraint = self.fix + self.shell + t.protein + self.radial + self.water_pol;
        t.potential = self.bond
            + self.w_bond
            + self.angle
            + self.w_angle
            + self.torsion
            + self.improper
            + self.pp_el
            + self.pp_vdw
            + self.pw_el
            + self.pw_vdw
            + self.ww_el
            + self.ww_vdw
            + t.q[0]
            + t.q[1]
            + t.q[2]
            + t.q[3]
            + t.qx.0
            + t.qx.1
            + t.restraint
            + self.lrf;
        t
    }
}

/// Temperatures from `temperature`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Temperatures {
    /// Q's `Temp`: all atoms over `Ndegf`.
    pub temp: f64,
    pub tfree: f64,
    pub tfree_solute: f64,
    pub tfree_solvent: f64,
    pub kinetic: f64,
    /// Kinetic energy of the non-excluded atoms.
    pub kinetic_free: f64,
    pub tscale_solute: f64,
    pub tscale_solvent: f64,
}

pub struct System {
    pub natom: usize,
    pub nat_solute: usize,
    pub sp: SolutePairs,
    pub sv: Solvent,
    pub bonded: BondedTerms,
    pub q: Option<(QPairs, QBonded)>,
    pub morse: MorseState,
    pub restraints: SphereRestraints,
    pub input_restraints: InputRestraints,
    pub shake: Shake,
    pub lambdas: Vec<f64>,
    pub mass: Vec<f64>,
    pub rcpp: f64,
    pub rcpw: f64,
    pub rcww: f64,
    pub rcq: f64,
    pub rc_lrf: Option<f64>,
    pub nb_cycle: usize,
    pub dt: f64,
    pub tau_t: f64,
    pub temp0: f64,
    pub separate_scaling: bool,
    pub detail_temps: bool,
    pub rexcl_o: f64,
    pub xpcent: [f64; 3],
    /// Tfree of the last `temperature` call (radial restraint).
    pub last_tfree: f64,
    pairs: Vec<Pair>,
    pw: Vec<Pair>,
    ww: Vec<Option<usize>>,
    qp_list: Vec<QPPair>,
    qw_list: Vec<usize>,
    lrf: Option<Lrf>,
    qlists_built: bool,
    tscale: (f64, f64),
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
        let flags = ShakeFlags {
            solvent: inp.shake_solvent,
            solute: inp.shake_solute,
            hydrogens: inp.shake_hydrogens,
        };
        let shake = Shake::new(top, fep, &inp.lambdas, flags, &sp.excl);
        let bonded = BondedTerms::with_shake(
            top,
            fep,
            inp.exclude_bonded,
            &shake.removed_bonds,
            &shake.cleared_angles,
        );
        let q = fep.map(|f| (QPairs::new(top, f, &sp), QBonded::new(f, top.ff_type)));
        let nqb = q.as_ref().map_or(0, |(_, b)| b.bonds.len());
        let mut crg_q_tot = 0.0;
        if let Some(f) = fep {
            for row in &f.qcrg {
                for (s, &c) in row.iter().enumerate() {
                    crg_q_tot += f64::from(c) * inp.lambdas[s];
                }
            }
        }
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
            crg_q_tot,
        };
        let restraints = SphereRestraints::new(top, &sp, &settings);
        let mass: Vec<f64> = top
            .iac
            .iter()
            .map(|&t| top.atom_types[t as usize - 1].mass)
            .collect();
        let (rexcl_o, xpcent) = match &top.boundary {
            Boundary::Sphere {
                rexcl_o, xpcent, ..
            } => (*rexcl_o, *xpcent),
            Boundary::Periodic { .. } => panic!("periodic boxes are not supported yet"),
        };
        let sv = Solvent::new(top);
        assert!(
            top.ivdw_rule == 2 || sv.nwat == 0,
            "geometric-rule water kernels are not implemented yet (T4.1b)"
        );
        let detail_temps = shake.ndegfree_solvent * shake.ndegfree_solute != 0;
        System {
            natom: top.nat_pro,
            nat_solute: top.nat_solute,
            bonded,
            q,
            morse: MorseState::new(nqb),
            restraints,
            input_restraints: InputRestraints::new(top, inp).expect("input restraints"),
            lambdas: inp.lambdas.clone(),
            mass,
            rcpp: inp.rcpp,
            rcpw: inp.rcpw,
            rcww: inp.rcww,
            rcq: inp.rcq,
            rc_lrf: if inp.use_lrf { inp.rc_lrf } else { None },
            nb_cycle: inp.nb_cycle.max(1) as usize,
            dt: inp.dt,
            tau_t: inp.tau_t,
            temp0: inp.temp0,
            separate_scaling: inp.separate_scaling && detail_temps,
            detail_temps,
            rexcl_o,
            xpcent,
            last_tfree: 0.0,
            shake,
            sv,
            sp,
            pairs: Vec::new(),
            pw: Vec::new(),
            ww: Vec::new(),
            qp_list: Vec::new(),
            qw_list: Vec::new(),
            lrf: None,
            qlists_built: false,
            tscale: (1.0, 1.0),
        }
    }

    /// `make_pair_lists` (sphere).
    pub fn make_pair_lists(&mut self, x: &[f64]) {
        self.pairs = self.sp.list(x, self.rcpp);
        self.pw = self.sv.pw_list(&self.sp, x, self.rcpw);
        self.ww = self.sv.ww_list(&self.sp, x, self.rcww);
        if let Some(rc) = self.rc_lrf {
            self.lrf = Some(Lrf::build(
                &self.sp, &self.sv, x, self.rcpp, self.rcpw, self.rcww, rc,
            ));
        }
        if let Some((qp, _)) = &self.q {
            // nbqplist/nbqwlist are built once when rcq exceeds the
            // exclusion radius.
            if !self.qlists_built || self.rcq <= self.rexcl_o {
                self.qp_list = qp.qp_list(&self.sp, x, self.rcq);
                self.qw_list = self
                    .sv
                    .qw_list(&self.sp, x, self.xpcent, self.rcq, qp.iqseq.len());
                self.qlists_built = true;
            }
        }
    }

    /// `pot_energy` at step `istep` (water polarisation needs it).
    pub fn pot_energy(&mut self, istep: usize, x: &[f64]) -> (Energies, Vec<f64>) {
        let n = x.len();
        let mut d = vec![0.0; n];
        let ns = self.lambdas.len();
        let mut e = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            ..Energies::default()
        };
        (e.pp_el, e.pp_vdw) = self.sp.energy(&self.pairs, x, &mut d);
        if self.sp.geometric {
            (e.pw_el, e.pw_vdw) = self.sv.pw_energy(&self.sp, &self.pw, x, &mut d);
            if let Some((qp, _)) = &self.q {
                qp.qp_energy(&self.sp, &self.qp_list, &self.lambdas, x, &mut d, &mut e.q);
            }
        } else {
            if let Some((qp, _)) = &self.q {
                qp.qp_energy(&self.sp, &self.qp_list, &self.lambdas, x, &mut d, &mut e.q);
            }
            if self.sv.nwat > 0 {
                (e.pw_el, e.pw_vdw) = self.sv.pw_energy(&self.sp, &self.pw, x, &mut d);
                if let Some((qp, _)) = &self.q {
                    e.qw = self
                        .sv
                        .qw_energy(&self.sp, qp, &self.qw_list, &self.lambdas, x, &mut d);
                }
                (e.ww_el, e.ww_vdw) = self.sv.ww_energy(&self.sp, &self.ww, x, &mut d);
            }
        }
        if let Some(lrf) = &self.lrf {
            e.lrf = lrf.energy(&self.sp, x, &mut d);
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
        e.restraints = self.input_restraints.energy(&self.lambdas, x, &mut d);
        if self.sv.nwat > 0 {
            e.radial = self.restraints.radial(self.last_tfree, x, &mut d);
            if self.restraints.wpol_restr {
                e.water_pol = self.restraints.watpol(istep, x, &mut d);
            }
        }
        if let Some((qp, qb)) = &self.q {
            qp.qq_energy(&self.sp, &self.lambdas, x, &mut d, &mut e.q);
            for (s, &l) in self.lambdas.iter().enumerate() {
                e.q_bonded.push(qb.state(s, l, x, &mut d, &mut self.morse));
            }
        }
        (e, d)
    }

    /// `temperature`: Tfree and the Berendsen factors.
    pub fn temperature(&mut self, v: &[f64]) -> Temperatures {
        let ekin = |i: usize| {
            0.5 * self.mass[i]
                * (v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2])
        };
        let (mut solute, mut solvent, mut total) = (0.0, 0.0, 0.0);
        for i in 0..self.nat_solute {
            let k = ekin(i);
            total += k;
            if !self.sp.excl[i] {
                solute += k;
            }
        }
        let mut total_w = 0.0;
        for i in self.nat_solute..self.natom {
            let k = ekin(i);
            total_w += k;
            if !self.sp.excl[i] {
                solvent += k;
            }
        }
        let b = f64::from(BOLTZ);
        let real = |n: i64| f64::from(n as f32);
        let sh = &self.shake;
        let tfree = 2.0 * (solvent + solute) / b / real(sh.ndegfree);
        let kinetic = total + total_w;
        let temp = 2.0 * kinetic / b / real(sh.ndegf);
        let (mut tfs, mut tfw) = (solute, solvent);
        if self.detail_temps {
            tfs = 2.0 * solute / b / real(sh.ndegfree_solute);
            tfw = 2.0 * solvent / b / real(sh.ndegfree_solvent);
        }
        let (mut tsu, mut tsw) = self.tscale_raw();
        let ratio = self.dt / self.tau_t;
        if self.separate_scaling {
            if tfw != 0.0 {
                tsw = self.temp0 / tfw - 1.0;
            }
            tsw = (1.0 + ratio * tsw).sqrt();
            if tfs != 0.0 {
                tsu = self.temp0 / tfs - 1.0;
            }
            tsu = (1.0 + ratio * tsu).sqrt();
        } else {
            if tfree != 0.0 {
                tsw = self.temp0 / tfree - 1.0;
            }
            tsw = (1.0 + ratio * tsw).sqrt();
            tsu = tsw;
        }
        self.tscale = (tsu, tsw);
        self.last_tfree = tfree;
        Temperatures {
            temp,
            tfree,
            tfree_solute: tfs,
            tfree_solvent: tfw,
            kinetic,
            kinetic_free: solvent + solute,
            tscale_solute: tsu,
            tscale_solvent: tsw,
        }
    }

    fn tscale_raw(&self) -> (f64, f64) {
        self.tscale
    }

    /// One `md_run` step from `x`, `v` (velocities entering the step);
    /// returns the energies and the temperatures after the step.
    pub fn step(
        &mut self,
        istep: usize,
        x: &mut [f64],
        v: &mut [f64],
    ) -> Result<(Energies, Temperatures), String> {
        if istep.is_multiple_of(self.nb_cycle) {
            self.make_pair_lists(x);
        }
        let (e, d) = self.pot_energy(istep, x);
        let (tsu, tsw) = self.tscale;
        let xx = x.to_vec();
        for i in 0..self.natom {
            let w = f64::from(self.shake.winv[i]);
            let ts = if i < self.nat_solute { tsu } else { tsw };
            for k in 3 * i..3 * i + 3 {
                v[k] = (v[k] - d[k] * w * self.dt) * ts;
                x[k] += v[k] * self.dt;
            }
        }
        if self.shake.constraints() > 0 {
            self.shake.shake(&xx, x)?;
            for k in 0..x.len() {
                v[k] = (x[k] - xx[k]) / self.dt;
            }
        }
        let t = self.temperature(v);
        Ok((e, t))
    }
}

/// Q's `randm` linear congruential generator (state persists between
/// calls, seeded on first use with `|seed| mod 1e8`).
#[derive(Debug, Clone)]
pub struct Randm {
    irand: i64,
}

impl Randm {
    pub fn new(seed: i32) -> Randm {
        Randm {
            irand: i64::from(seed).abs() % 100_000_000,
        }
    }

    /// `randm`: the value is formed in default `REAL` and promoted.
    pub fn uniform(&mut self) -> f64 {
        const M: i64 = 100_000_000;
        const M1: i64 = 10_000;
        const MULT: i64 = 31_415_821;
        let (irandh, irandl) = (self.irand / M1, self.irand % M1);
        let (multh, multl) = (MULT / M1, MULT % M1);
        let mut irand = ((irandh * multl + irandl * multh) % M1) * M1 + irandl * multl;
        irand = (irand + 1) % M;
        self.irand = irand;
        let r = ((irand / 10) as f32) * 10.0f32 / (M as f32);
        if r <= 0.0 || r > 1.0 {
            0.0
        } else {
            f64::from(r)
        }
    }

    /// `gauss`: sum of 12 uniforms.
    pub fn gauss(&mut self, mean: f64, sd: f64) -> f64 {
        let mut a = 0.0;
        for _ in 0..12 {
            a += self.uniform();
        }
        (a - 6.0) * sd + mean
    }
}

impl System {
    /// qdyn start-up with a random seed: `maxwell`, `initial_shaking` (with
    /// constraints) and `stop_cm_translation`. Returns the velocities and
    /// the iteration counts of the two `initial_shaking` SHAKE calls.
    pub fn startup(
        &mut self,
        x: &mut [f64],
        seed: i32,
        tmaxw: f64,
    ) -> Result<(Vec<f64>, [usize; 2]), String> {
        let mut rng = Randm::new(seed);
        let kt = f64::from(BOLTZ) * tmaxw;
        let mut v = vec![0.0; x.len()];
        for i in 0..self.natom {
            let sd = (kt / self.mass[i]).sqrt();
            for j in 0..3 {
                v[3 * i + j] = rng.gauss(0.0, sd);
            }
        }
        // qdyn always calls initial_shaking; without constraints SHAKE is a
        // no-op but v = (x - (x - dt*v))/dt still rounds.
        let mut iters = [0, 0];
        let xx = x.to_vec();
        iters[0] = self.shake.shake(&xx, x)?;
        let mut xx: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a - self.dt * b).collect();
        iters[1] = self.shake.shake(x, &mut xx)?;
        for k in 0..v.len() {
            v[k] = (x[k] - xx[k]) / self.dt;
        }
        let mut total = 0.0;
        let mut vcm = [0.0; 3];
        for i in 0..self.natom {
            total += self.mass[i];
            for j in 0..3 {
                vcm[j] += self.mass[i] * v[3 * i + j];
            }
        }
        for c in &mut vcm {
            *c /= total;
        }
        for i in 0..self.natom {
            for j in 0..3 {
                v[3 * i + j] -= vcm[j];
            }
        }
        Ok((v, iters))
    }
}
