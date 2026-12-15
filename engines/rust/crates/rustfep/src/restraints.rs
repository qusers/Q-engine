//! Simulation-sphere restraints (`md.f90`: `make_shell`, `make_shell2`,
//! `fix_shell`, `wat_sphere`, `wat_shells`, `restrain_solvent`, `watpol`,
//! `temperature`'s Tfree), Q main `ebb00769`.
//!
//! Q's precision conventions are kept:
//! - `boltz`, `rho_wat`, `wpolr_layer` and `drout` are default `REAL`;
//! - the shell fields (`rout`, `dr`, `cstb`, `theta_corr`, `avtheta`,
//!   `avn_insh`) are stored in default `REAL`;
//! - the target-angle argument `1 + (1 − 2l)/n` is evaluated in single
//!   precision;
//! - `wat_sphere`'s defaults use f32 literals.
//!
//! Q's quirks are kept too: the selection sort in `watpol` resets its
//! minimum from `theta` rather than `tdum`, and the radial restraint
//! uses the Tfree of the most recent `temperature` call.

// Index loops mirror Q's atom loops over several parallel arrays.
#![allow(clippy::needless_range_loop)]

use crate::nonbonded::SolutePairs;
use crate::topology::{Boundary, Topology};

const BOLTZ: f32 = 0.001986;
const RHO_WAT: f32 = 0.0335;
const WPOLR_LAYER: f32 = 3.0001;
const DROUT: f32 = 0.5;
const FK_FIX: f64 = 200.0;

fn pi() -> f64 {
    f64::from(std::f32::consts::PI)
}

/// One polarisation shell (`shell_type`, default `REAL` fields).
/// Below this sin θ (water dipole against the radial direction) `watpol`
/// uses the bounded form of its force instead of Q's (docs/watpol-minimize.md).
const POLE_SIN: f64 = 1.0e-4;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Shell {
    pub rout: f32,
    pub dr: f32,
    pub cstb: f32,
    pub avtheta: f32,
    pub avn_insh: f32,
    pub theta_corr: f32,
    pub n_insh: usize,
}

#[derive(Debug, Clone)]
pub struct SphereRestraints {
    pub nat_solute: usize,
    pub nwat: usize,
    pub excl: Vec<bool>,
    pub shell: Vec<bool>,
    pub xtop: Vec<f64>,
    pub mass: Vec<f64>,
    pub fk_pshell: f64,
    pub xwcent: [f64; 3],
    pub rwat: f64,
    pub fk_wsphere: f64,
    pub dwmz: f64,
    pub awmz: f64,
    pub fkwpol: f64,
    pub wpol_restr: bool,
    /// Solvent switching atoms (`cgp(iw)%iswitch` of the solvent groups).
    pub solvent_switch: Vec<usize>,
    pub shells: Vec<Shell>,
    pub ndegfree: i64,
    /// Q branch `polarization_adaptation off`: `theta_corr` stays fixed.
    pub wpol_frozen: bool,
    /// Q branch `foreign_hamiltonian_evaluation`: a direct foreign
    /// evaluation leaves the shell statistics alone.
    pub foreign: bool,
}

/// Restraint settings from the qdyn input (`None` = Q's -1 "default").
#[derive(Debug, Clone, Copy)]
pub struct SphereSettings {
    pub rexcl_i: f64,
    pub fk_pshell: f64,
    pub rwat_in: f64,
    pub fk_wsphere: Option<f64>,
    pub dwmz: Option<f64>,
    pub awmz: Option<f64>,
    pub fkwpol: Option<f64>,
    pub wpol_restr: bool,
    pub wpol_born: bool,
    /// `crgQtot` before the Born switch (λ-weighted Q charge, unscaled).
    pub crg_q_tot: f64,
    /// `polarization_adaptation off` (Q branch).
    pub wpol_frozen: bool,
}

impl SphereRestraints {
    pub fn new(top: &Topology, sp: &SolutePairs, s: &SphereSettings) -> SphereRestraints {
        let masses = crate::hmr::raw_masses(top);
        Self::with_masses(top, sp, s, &masses)
    }

    /// [`Self::new`] with explicit per-atom `masses` (raw or HMR).
    pub fn with_masses(
        top: &Topology,
        sp: &SolutePairs,
        s: &SphereSettings,
        masses: &[f64],
    ) -> SphereRestraints {
        let Boundary::Sphere {
            rexcl_o,
            rwat,
            xpcent,
            xwcent,
            ..
        } = &top.boundary
        else {
            panic!("sphere restraints need a sphere topology");
        };
        let ns = top.nat_solute;
        let nwat = (top.nat_pro - ns) / 3;
        let mass = masses.to_vec();
        // prep_coord: a fraction <= 1 of the exclusion radius.
        let mut rexcl_i = s.rexcl_i;
        if (0.0..=1.0).contains(&rexcl_i) {
            rexcl_i *= rexcl_o;
        }
        let rin2 = rexcl_i * rexcl_i;
        let mut shell = vec![false; top.nat_pro];
        for (sw, members) in &sp.groups[..sp.ncgp_solute] {
            if sp.excl[*sw] || !top.heavy[*sw] {
                continue;
            }
            let r2 = if sp.switch_atoms {
                let a = 3 * sw;
                let d = [
                    top.xtop[a] - xpcent[0],
                    top.xtop[a + 1] - xpcent[1],
                    top.xtop[a + 2] - xpcent[2],
                ];
                d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
            } else {
                let mut c = [0.0; 3];
                for &m in members {
                    for k in 0..3 {
                        c[k] += top.xtop[3 * m + k];
                    }
                }
                let n = f64::from(members.len() as f32);
                let d: Vec<f64> = (0..3).map(|k| c[k] / n - xpcent[k]).collect();
                0.0 + d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
            };
            if r2 > rin2 {
                for &m in members {
                    shell[m] = true;
                }
            }
        }
        let rwat = if s.rwat_in > 0.0 { s.rwat_in } else { *rwat };
        let lit = |v: f32| f64::from(v);
        let dwmz = s
            .dwmz
            .unwrap_or_else(|| lit(0.26) * (-lit(0.19) * (rwat - 15.0)).exp() + lit(0.74));
        let awmz = s
            .awmz
            .unwrap_or_else(|| lit(0.2) / (1.0 + (lit(0.4) * (rwat - 25.0)).exp()) + lit(0.3));
        let crg_q_tot = if s.wpol_born { s.crg_q_tot } else { 0.0 };
        // wat_shells (crg and geometry as read from the topology).
        let mut shells = Vec::new();
        if s.wpol_restr && nwat > 0 {
            let wb = top.bonds.last().unwrap();
            let wa = top.angles.last().unwrap();
            let bnd0 = top.bond_types[wb.cod as usize - 1].bnd0;
            let ang0 =
                f64::from(std::f32::consts::PI) / 180.0 * top.angle_types[wa.cod as usize - 1].ang0;
            let crg_ow = f64::from(top.crg[ns]);
            // mu_w is real(4) in Q; rho_wat*mu_w*4. is formed in single precision.
            let mu_w = (-crg_ow * bnd0 * (ang0 / 2.0).cos()) as f32;
            let drs = f64::from(WPOLR_LAYER / DROUT);
            let n = (-0.5 + (2.0 * drs + 0.25).sqrt()) as usize;
            let mut rout = rwat;
            for is in 1..=n {
                let dr = f64::from(DROUT * is as f32);
                let ri = rout - dr;
                let rshell =
                    (0.5 * (rout * rout * rout + ri * ri * ri)).powf(f64::from(1.0f32 / 3.0f32));
                let cstb = crg_q_tot * lit(0.98750)
                    / (f64::from(RHO_WAT * mu_w * 4.0f32) * pi() * (rshell * rshell));
                shells.push(Shell {
                    rout: rout as f32,
                    dr: dr as f32,
                    cstb: cstb as f32,
                    ..Shell::default()
                });
                rout -= dr;
            }
        }
        let nexats = top.nat_pro - sp.excl.iter().filter(|&&e| !e).count();
        SphereRestraints {
            nat_solute: ns,
            nwat,
            excl: sp.excl.clone(),
            shell,
            xtop: top.xtop.clone(),
            mass,
            fk_pshell: s.fk_pshell,
            xwcent: *xwcent,
            rwat,
            fk_wsphere: s.fk_wsphere.unwrap_or(60.0),
            dwmz,
            awmz,
            fkwpol: s.fkwpol.unwrap_or(20.0),
            wpol_restr: s.wpol_restr,
            solvent_switch: sp.groups[sp.ncgp_solute..].iter().map(|g| g.0).collect(),
            shells,
            ndegfree: 3 * top.nat_pro as i64 - 3 * nexats as i64,
            wpol_frozen: s.wpol_frozen,
            foreign: false,
        }
    }

    /// A periodic box has none of the sphere restraints (Q skips
    /// `fix_shell`, `restrain_solvent` and `watpol` with `use_PBC`): no
    /// excluded or shell atoms and no polarisation shells.
    pub fn periodic(top: &Topology) -> SphereRestraints {
        let ns = top.nat_solute;
        SphereRestraints {
            nat_solute: ns,
            nwat: (top.nat_pro - ns) / 3,
            excl: vec![false; top.nat_pro],
            shell: vec![false; top.nat_pro],
            xtop: top.xtop.clone(),
            mass: Vec::new(),
            fk_pshell: 0.0,
            xwcent: [0.0; 3],
            rwat: 0.0,
            fk_wsphere: 0.0,
            dwmz: 0.0,
            awmz: 0.0,
            fkwpol: 0.0,
            wpol_restr: false,
            solvent_switch: Vec::new(),
            shells: Vec::new(),
            ndegfree: 3 * top.nat_pro as i64,
            wpol_frozen: false,
            foreign: false,
        }
    }

    /// `temperature`'s Tfree from velocities `v` (no SHAKE).
    pub fn tfree(&self, v: &[f64]) -> f64 {
        let ekin = |i: usize| {
            0.5 * self.mass[i]
                * (v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2])
        };
        let (mut solute, mut solvent) = (0.0, 0.0);
        for i in 0..self.nat_solute {
            if !self.excl[i] {
                solute += ekin(i);
            }
        }
        for i in self.nat_solute..self.excl.len() {
            if !self.excl[i] {
                solvent += ekin(i);
            }
        }
        2.0 * (solvent + solute) / f64::from(BOLTZ) / f64::from(self.ndegfree as f32)
    }

    /// `fix_shell`: returns `(fix, shell)`.
    pub fn fix_shell(&self, x: &[f64], d: &mut [f64]) -> (f64, f64) {
        let (mut fix, mut sh) = (0.0, 0.0);
        for i in 0..self.excl.len() {
            if !(self.excl[i] || self.shell[i]) {
                continue;
            }
            let fk = if self.excl[i] { FK_FIX } else { self.fk_pshell };
            let dr = [
                x[3 * i] - self.xtop[3 * i],
                x[3 * i + 1] - self.xtop[3 * i + 1],
                x[3 * i + 2] - self.xtop[3 * i + 2],
            ];
            let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            let erst = 0.5 * fk * r2;
            if self.excl[i] {
                fix += erst;
            }
            if self.shell[i] {
                sh += erst;
            }
            for k in 0..3 {
                d[3 * i + k] += fk * dr[k];
            }
        }
        (fix, sh)
    }

    /// `restrain_solvent` with the current `tfree`.
    pub fn radial(&self, tfree: f64, x: &[f64], d: &mut [f64]) -> f64 {
        let shift = if self.fk_wsphere != 0.0 {
            (f64::from(BOLTZ) * tfree / self.fk_wsphere).sqrt()
        } else {
            0.0
        };
        let mut e = 0.0;
        for &i in &self.solvent_switch {
            if self.excl[i] {
                continue;
            }
            let dr = [
                x[3 * i] - self.xwcent[0],
                x[3 * i + 1] - self.xwcent[1],
                x[3 * i + 2] - self.xwcent[2],
            ];
            let b = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
            let db = b - (self.rwat - shift);
            let (erst, dv) = if db > 0.0 {
                (
                    0.5 * self.fk_wsphere * (db * db) - self.dwmz,
                    self.fk_wsphere * db / b,
                )
            } else if b > 0.0 {
                let fexp = (self.awmz * db).exp();
                (
                    self.dwmz * (fexp * fexp - 2.0 * fexp),
                    -2.0 * self.dwmz * self.awmz * (fexp - fexp * fexp) / b,
                )
            } else {
                (0.0, 0.0)
            };
            e += erst;
            for k in 0..3 {
                d[3 * i + k] += dv * dr[k];
            }
        }
        e
    }

    /// Water dipole and radial unit vectors and their lengths.
    fn orient(&self, x: &[f64], iw: usize) -> ([f64; 3], f64, [f64; 3], f64, f64) {
        let i3 = 3 * (self.nat_solute + 3 * iw);
        let mut rmu = [
            x[i3 + 3] + x[i3 + 6] - 2.0 * x[i3],
            x[i3 + 4] + x[i3 + 7] - 2.0 * x[i3 + 1],
            x[i3 + 5] + x[i3 + 8] - 2.0 * x[i3 + 2],
        ];
        let rm = (rmu[0] * rmu[0] + rmu[1] * rmu[1] + rmu[2] * rmu[2]).sqrt();
        rmu = rmu.map(|v| v / rm);
        let mut rcu = [
            x[i3] - self.xwcent[0],
            x[i3 + 1] - self.xwcent[1],
            x[i3 + 2] - self.xwcent[2],
        ];
        let rc = (rcu[0] * rcu[0] + rcu[1] * rcu[1] + rcu[2] * rcu[2]).sqrt();
        rcu = rcu.map(|v| v / rc);
        let scp = (rmu[0] * rcu[0] + rmu[1] * rcu[1] + rmu[2] * rcu[2]).clamp(-1.0, 1.0);
        (rmu, rm, rcu, rc, scp)
    }

    /// Clears the running shell averages (`avtheta`, `avn_insh`).
    ///
    /// Q's `watpol` adds to them at every force call and, at every 100th
    /// MD step, divides by 100 and moves `theta_corr` by the result. The
    /// minimiser's phase-2 force calls (all at step 0) are added as well,
    /// so after a minimisation of `n` calls the first average is
    /// `(n + 100)/100` times too large and the correction it sets is
    /// meaningless (shell angles of about 1000 degrees after 1,000 calls).
    /// Called after the minimisation when `minimize_reset_polarisation` is
    /// on, the first average covers exactly the 100 MD steps. `theta_corr`
    /// is not touched: the minimiser never updates it. `qdyn::run` calls
    /// this; code that calls `System::minimize` directly must do so itself.
    pub fn reset_polarisation_history(&mut self) {
        for s in &mut self.shells {
            s.avtheta = 0.0;
            s.avn_insh = 0.0;
        }
    }

    /// `watpol` at step `istep`: updates the shell state as Q does and
    /// returns `E%restraint%water_pol`.
    pub fn watpol(&mut self, istep: usize, x: &[f64], d: &mut [f64]) -> f64 {
        let nsh = self.shells.len();
        let mut theta = vec![0.0; self.nwat];
        let mut tdum = vec![0.0; self.nwat];
        let mut lists: Vec<Vec<usize>> = vec![Vec::new(); nsh];
        for s in &mut self.shells {
            s.n_insh = 0;
        }
        let inner = self.shells[nsh - 1].rout - self.shells[nsh - 1].dr;
        for iw in 0..self.nwat {
            if self.excl[self.nat_solute + 3 * iw] {
                continue;
            }
            let (_, _, _, rc, scp) = self.orient(x, iw);
            theta[iw] = scp.acos();
            tdum[iw] = theta[iw];
            if rc > f64::from(inner) {
                let mut is = nsh;
                while is >= 2 && rc > f64::from(self.shells[is - 1].rout) {
                    is -= 1;
                }
                self.shells[is - 1].n_insh += 1;
                lists[is - 1].push(iw);
            }
        }
        let mut sorted: Vec<Vec<usize>> = vec![Vec::new(); nsh];
        for is in 0..nsh {
            for _ in 0..lists[is].len() {
                let mut tmin = 2.0 * pi();
                let mut jmin = usize::MAX;
                for &jw in &lists[is] {
                    if tdum[jw] < tmin {
                        jmin = jw;
                        tmin = theta[jw];
                    }
                }
                sorted[is].push(jmin);
                tdum[jmin] = 99999.0;
            }
        }
        if !self.foreign && istep != 0 && istep.is_multiple_of(100) {
            for s in &mut self.shells {
                s.avtheta /= 100.0f32;
                s.avn_insh /= 100.0f32;
                // All default REAL in Q, including acos of the f32 cstb.
                if !self.wpol_frozen {
                    s.theta_corr = s.theta_corr + s.avtheta - s.cstb.acos();
                }
                s.avtheta = 0.0;
                s.avn_insh = 0.0;
            }
        }
        let mut e = 0.0;
        for is in 0..nsh {
            let sh = self.shells[is];
            if sh.n_insh == 0 {
                continue;
            }
            let mut avtdum = 0.0;
            for (k, &iw) in sorted[is].iter().enumerate() {
                let il = (k + 1) as f32;
                let arg = 1.0f32 + (1.0f32 - 2.0f32 * il) / sh.n_insh as f32;
                let mut t0 = f64::from(arg).acos();
                t0 -= 3.0 * t0.sin() * f64::from(sh.cstb) / 2.0;
                t0 = t0.clamp(0.0, pi());
                avtdum += theta[iw];
                let dev = theta[iw] - t0 + f64::from(sh.theta_corr);
                e += 0.5 * self.fkwpol * (dev * dev);
                let dv = self.fkwpol * dev;
                let (rmu, rm, rcu, rc, scp) = self.orient(x, iw);
                // p1, p2: the components of rcu and rmu perpendicular to the
                // other; both have length sin θ.
                let p1: [f64; 3] = std::array::from_fn(|c| rcu[c] - rmu[c] * scp);
                let p2: [f64; 3] = std::array::from_fn(|c| rmu[c] - rcu[c] * scp);
                let len = |p: &[f64; 3]| (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                let (f0, g, f1o, f2): (f64, [f64; 3], [f64; 3], [f64; 3]);
                if len(&p1) < POLE_SIN {
                    // Deviation from Q (docs/watpol-minimize.md, "The singular
                    // force"): near θ = 0 or π Q's sine from the arc cosine
                    // loses the angle and its 1e-12 clamp inflates the
                    // force. Each vector is divided by its own length
                    // instead: the force is dv/rm and dv/rc along unit vectors.
                    let unit = |p: &[f64; 3]| {
                        let l = len(p);
                        if l > 0.0 { p.map(|v| v / l) } else { [0.0; 3] }
                    };
                    let (u1, u2) = (unit(&p1), unit(&p2));
                    f0 = -dv;
                    g = u1.map(|v| v / rm);
                    f1o = u1.map(|v| -2.0 * v / rm);
                    f2 = u2.map(|v| v / rc);
                } else {
                    let s0 = scp.acos().sin();
                    let s0 = if s0.abs() < f64::from(1.0e-12f32) {
                        f64::from(1.0e-12f32)
                    } else {
                        s0
                    };
                    f0 = dv * (-1.0 / s0);
                    g = p1.map(|v| v / rm);
                    f1o = p1.map(|v| -2.0 * v / rm);
                    f2 = p2.map(|v| v / rc);
                }
                let i3 = 3 * (self.nat_solute + 3 * iw);
                for c in 0..3 {
                    d[i3 + c] += f0 * (f1o[c] + f2[c]);
                }
                for c in 0..3 {
                    d[i3 + 3 + c] += f0 * g[c];
                }
                for c in 0..3 {
                    d[i3 + 6 + c] += f0 * g[c];
                }
            }
            if self.foreign {
                continue;
            }
            let s = &mut self.shells[is];
            s.avtheta = (f64::from(s.avtheta) + avtdum / f64::from(s.n_insh as f32)) as f32;
            s.avn_insh += s.n_insh as f32;
        }
        e
    }
}
