//! Two-state Q bonded terms (`md.f90`: `qbond`, `qangle`, `qurey_bradley`,
//! `qtorsion`, `qimproper`), Q main `ebb00769`.
//!
//! For each state Q evaluates the terms with that state's parameter code
//! (0 = absent). It accumulates the unweighted state energy and adds the
//! gradient weighted by the state's λ.
//! - Q bonds are Morse (`D(e^{-2aΔ} − 2e^{-aΔ})`) plus harmonic `½kΔ²`;
//!   either part is zero for a given type. The gradient loop updates atom i
//!   before atom j.
//! - Preserve Q's division order away from planar dihedrals. Near a
//!   plane, use a signed angle and regular Cartesian derivatives (#49).
//!   Q impropers are always harmonic, whatever the force field.
//! - Couplings scale a term by the Morse factor (1 on compression,
//!   0 for an absent bond) or its complement (improper flag 1).
//!   Differentiate both factors of the product. `qangle` uses the
//!   first matching coupling, the others the last.
//! - Unlike Q, apply the Urey–Bradley distance gradient as well as the
//!   coupling contribution (docs/q-bonded-gradients.md, #46).
//! - Do not reuse Morse values across states or steps. Q can leave
//!   these undefined for missing bonds (#47).

use crate::fep::{Fep, QAngleType, QBondType, QImproperType, QTorsionType};

const SMALL: f32 = 1.0e-12;

/// Scratch for one state: the Morse factor and its λ-weighted gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct MorseState {
    pub e_morse_d: Vec<f64>,
    pub d_morse_i: Vec<[f64; 3]>,
    pub d_morse_j: Vec<[f64; 3]>,
}

impl MorseState {
    pub fn new(nbonds: usize) -> MorseState {
        MorseState {
            e_morse_d: vec![0.0; nbonds],
            d_morse_i: vec![[0.0; 3]; nbonds],
            d_morse_j: vec![[0.0; 3]; nbonds],
        }
    }
}

/// A Q term with 0-based atoms and one type code per state.
#[derive(Debug, Clone, PartialEq)]
pub struct Term {
    pub atoms: Vec<usize>,
    pub cod: Vec<i32>,
}

/// A coupling: the term, the Morse bond (both 0-based) and Q's third
/// field (1 means use `1 − EMorseD`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coupling {
    pub term: usize,
    pub bond: usize,
    pub flag: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QBonded {
    pub bonds: Vec<Term>,
    pub bond_types: Vec<QBondType>,
    pub angles: Vec<Term>,
    pub angle_types: Vec<QAngleType>,
    pub torsions: Vec<Term>,
    pub torsion_types: Vec<QTorsionType>,
    pub impropers: Vec<Term>,
    pub improper_types: Vec<QImproperType>,
    pub angle_couplings: Vec<Coupling>,
    pub torsion_couplings: Vec<Coupling>,
    pub improper_couplings: Vec<Coupling>,
    /// CHARMM force field: Urey–Bradley terms are evaluated.
    pub charmm: bool,
    /// Q branch `1ba96fe8` (see `BondedTerms::qgpu_singularity`) for
    /// `qangle` and nonplanar `qtorsion` grouping; nonlinear runs only.
    /// Both modes use the same planar derivatives (#49).
    pub qgpu_singularity: bool,
}

fn terms(list: &[crate::fep::QTerm]) -> Vec<Term> {
    list.iter()
        .map(|t| Term {
            atoms: t.atoms.iter().map(|&a| a as usize - 1).collect(),
            cod: t.cod.clone(),
        })
        .collect()
}

fn couplings(list: impl Iterator<Item = (i32, i32, i32)>) -> Vec<Coupling> {
    list.map(|(t, b, f)| Coupling {
        term: t as usize - 1,
        bond: b as usize - 1,
        flag: f,
    })
    .collect()
}

/// Per-state Q bonded energies `[bond, angle (+ Urey–Bradley), torsion, improper]`.
pub type StateEnergies = [f64; 4];

impl QBonded {
    pub fn new(fep: &Fep, ff_type: i32) -> QBonded {
        QBonded {
            bonds: terms(&fep.bonds),
            bond_types: fep.bond_types.clone(),
            angles: terms(&fep.angles),
            angle_types: fep.angle_types.clone(),
            torsions: terms(&fep.torsions),
            torsion_types: fep.torsion_types.clone(),
            impropers: terms(&fep.impropers),
            improper_types: fep.improper_types.clone(),
            // Q never reads a third field for angle and torsion couplings.
            angle_couplings: couplings(fep.angle_couplings.iter().map(|&(a, b)| (a, b, 0))),
            torsion_couplings: couplings(fep.torsion_couplings.iter().map(|&(a, b)| (a, b, 0))),
            improper_couplings: couplings(fep.improper_couplings.iter().copied()),
            charmm: ff_type == crate::bonded::FF_CHARMM,
            qgpu_singularity: false,
        }
    }

    /// One state's Q bonded terms, in `pot_energy`'s order. The gradient
    /// is weighted by `lambda`; the returned energies are not.
    pub fn state(
        &self,
        state: usize,
        lambda: f64,
        x: &[f64],
        d: &mut [f64],
        morse: &mut MorseState,
    ) -> StateEnergies {
        self.state_rest(state, lambda, 1.0, x, d, morse)
    }

    /// [`Self::state`] with REST2 torsion scaling (`rest_full`): Q torsions
    /// (and their coupled Morse gradients) scale their forces by `rest_full`,
    /// while the returned per-state torsion energy remains raw (unscaled).
    #[allow(clippy::too_many_arguments)]
    pub fn state_rest(
        &self,
        state: usize,
        lambda: f64,
        rest_full: f64,
        x: &[f64],
        d: &mut [f64],
        morse: &mut MorseState,
    ) -> StateEnergies {
        let b = self.qbond(state, lambda, x, d, morse);
        let mut a = self.qangle(state, lambda, x, d, morse);
        if self.charmm {
            a = self.qurey_bradley(state, lambda, x, d, morse, a);
        }
        let t = if rest_full == 1.0 {
            self.qtorsion(state, lambda, x, d, morse)
        } else {
            self.qtorsion_rest(state, lambda, rest_full, x, d, morse)
        };
        let i = self.qimproper(state, lambda, x, d, morse);
        [b, a, t, i]
    }

    fn qbond(&self, s: usize, lambda: f64, x: &[f64], d: &mut [f64], m: &mut MorseState) -> f64 {
        let mut e = 0.0;
        for (ib, t) in self.bonds.iter().enumerate() {
            let ic = t.cod[s];
            if ic <= 0 {
                // A missing bond is at the dissociated limit, not the
                // previous state's geometry or lambda.
                m.e_morse_d[ib] = 0.0;
                m.d_morse_i[ib] = [0.0; 3];
                m.d_morse_j[ib] = [0.0; 3];
                continue;
            }
            let p = self.bond_types[ic as usize - 1];
            let (i3, j3) = (3 * t.atoms[0], 3 * t.atoms[1]);
            let r = [x[j3] - x[i3], x[j3 + 1] - x[i3 + 1], x[j3 + 2] - x[i3 + 2]];
            let b = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let db = b - p.r0;
            let fexp = (-(p.amz * db)).exp();
            let be = p.dmz * (fexp * fexp - 2.0 * fexp) + 0.5 * p.fk * (db * db);
            m.e_morse_d[ib] = -(fexp * fexp - 2.0 * fexp);
            e += be;
            let dv = (2.0 * p.dmz * p.amz * (fexp - fexp * fexp) + p.fk * db) * lambda / b;
            for c in 0..3 {
                d[i3 + c] -= dv * r[c];
            }
            for c in 0..3 {
                d[j3 + c] += dv * r[c];
            }
            if db > 0.0 {
                let f = 2.0 * p.amz * (fexp - fexp * fexp) * lambda / b;
                m.d_morse_i[ib] = [f * r[0], f * r[1], f * r[2]];
                m.d_morse_j[ib] = [-(f * r[0]), -(f * r[1]), -(f * r[2])];
            } else {
                m.e_morse_d[ib] = 1.0;
                m.d_morse_i[ib] = [0.0; 3];
                m.d_morse_j[ib] = [0.0; 3];
            }
        }
        e
    }

    /// Keep the selected coupling with γ so the gradient uses the same flag.
    fn coupling(
        list: &[Coupling],
        idx: usize,
        first: bool,
        m: &MorseState,
    ) -> (f64, Option<Coupling>) {
        let mut found = None;
        for c in list {
            if c.term == idx {
                found = Some(*c);
                if first {
                    break;
                }
            }
        }
        match found {
            None => (1.0, None),
            Some(c) => {
                let g = m.e_morse_d[c.bond];
                (if c.flag == 1 { 1.0 - g } else { g }, Some(c))
            }
        }
    }

    fn add_morse(&self, coupling: Option<Coupling>, energy: f64, d: &mut [f64], m: &MorseState) {
        if let Some(Coupling { bond: ib, flag, .. }) = coupling {
            // ∇(1 − g) = −∇g. d_morse already includes the state weight.
            let energy = if flag == 1 { -energy } else { energy };
            let (i3, j3) = (3 * self.bonds[ib].atoms[0], 3 * self.bonds[ib].atoms[1]);
            for c in 0..3 {
                d[i3 + c] += m.d_morse_i[ib][c] * energy;
            }
            for c in 0..3 {
                d[j3 + c] += m.d_morse_j[ib][c] * energy;
            }
        }
    }

    fn qangle(&self, s: usize, lambda: f64, x: &[f64], d: &mut [f64], m: &MorseState) -> f64 {
        let mut e = 0.0;
        for (ia, t) in self.angles.iter().enumerate() {
            let ic = t.cod[s];
            if ic <= 0 {
                continue;
            }
            let p = self.angle_types[ic as usize - 1];
            let (gamma, bond) = Self::coupling(&self.angle_couplings, ia, true, m);
            let (i3, j3, k3) = (3 * t.atoms[0], 3 * t.atoms[1], 3 * t.atoms[2]);
            let rji = [x[i3] - x[j3], x[i3 + 1] - x[j3 + 1], x[i3 + 2] - x[j3 + 2]];
            let rjk = [x[k3] - x[j3], x[k3 + 1] - x[j3 + 1], x[k3 + 2] - x[j3 + 2]];
            let bji = (rji[0] * rji[0] + rji[1] * rji[1] + rji[2] * rji[2]).sqrt();
            let bjk = (rjk[0] * rjk[0] + rjk[1] * rjk[1] + rjk[2] * rjk[2]).sqrt();
            let mut scp = rji[0] * rjk[0] + rji[1] * rjk[1] + rji[2] * rjk[2];
            scp /= bji * bjk;
            let scp_force = scp;
            let limit = if self.qgpu_singularity { 0.999 } else { 1.0 };
            scp = scp.clamp(-limit, limit);
            let ang = scp.acos();
            let da = ang - p.ang0;
            let ae = 0.5 * p.fk * (da * da);
            e += ae * gamma;
            let dv = gamma * p.fk * da * lambda;
            let (f1, scp) = if self.qgpu_singularity {
                (-1.0 / ang.sin(), scp_force)
            } else {
                (-1.0 / clamp_sin(ang.sin()), scp)
            };
            let mut di = [0.0; 3];
            let mut dk = [0.0; 3];
            for c in 0..3 {
                di[c] = f1 * (rjk[c] / (bji * bjk) - scp * rji[c] / (bji * bji));
            }
            for c in 0..3 {
                dk[c] = f1 * (rji[c] / (bji * bjk) - scp * rjk[c] / (bjk * bjk));
            }
            for c in 0..3 {
                d[i3 + c] += dv * di[c];
            }
            for c in 0..3 {
                d[k3 + c] += dv * dk[c];
            }
            for c in 0..3 {
                d[j3 + c] -= dv * (di[c] + dk[c]);
            }
            self.add_morse(bond, ae, d, m);
        }
        e
    }

    /// Adds Urey–Bradley energies to the state's angle energy `e`.
    fn qurey_bradley(
        &self,
        s: usize,
        lambda: f64,
        x: &[f64],
        d: &mut [f64],
        m: &MorseState,
        mut e: f64,
    ) -> f64 {
        for (ia, t) in self.angles.iter().enumerate() {
            let ic = t.cod[s];
            if ic <= 0 || self.angle_types[ic as usize - 1].ureyfk == 0.0 {
                continue;
            }
            let p = self.angle_types[ic as usize - 1];
            let (gamma, bond) = Self::coupling(&self.angle_couplings, ia, false, m);
            let (i3, k3) = (3 * t.atoms[0], 3 * t.atoms[2]);
            let r = [x[k3] - x[i3], x[k3 + 1] - x[i3 + 1], x[k3 + 2] - x[i3 + 2]];
            let dik = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let ru = dik - p.ureyr0;
            let eurey = p.ureyfk * (ru * ru);
            e += eurey * gamma;
            if lambda != 0.0 && gamma != 0.0 {
                let du = 2.0 * p.ureyfk * gamma * lambda;
                let scale = if p.ureyr0 == 0.0 { du } else { du * ru / dik };
                for c in 0..3 {
                    d[k3 + c] += scale * r[c];
                    d[i3 + c] -= scale * r[c];
                }
            }
            self.add_morse(bond, eurey, d, m);
        }
        e
    }

    fn qtorsion(&self, s: usize, lambda: f64, x: &[f64], d: &mut [f64], m: &MorseState) -> f64 {
        let mut e = 0.0;
        for (ip, t) in self.torsions.iter().enumerate() {
            let ic = t.cod[s];
            if ic <= 0 {
                continue;
            }
            let p = self.torsion_types[ic as usize - 1];
            let (gamma, bond) = Self::coupling(&self.torsion_couplings, ip, false, m);
            let g = Dihedral::new(&t.atoms, x);
            let arg = p.rmult * g.phi - p.deltor;
            let (sin, cos) = crate::bonded::sin_cos(arg);
            let pe = p.fk * (1.0 + cos);
            e += pe * gamma;
            let dv = -(p.rmult * p.fk * sin * gamma * lambda);
            if g.near_plane() {
                g.apply_planar(&t.atoms, dv, d);
            } else if self.qgpu_singularity {
                // Keep Q dev's grouping away from the plane.
                g.apply_unit(&t.atoms, -dv / g.phi.sin(), d);
            } else {
                g.apply(&t.atoms, dv, d);
            }
            self.add_morse(bond, pe, d, m);
        }
        e
    }

    fn qtorsion_rest(
        &self,
        s: usize,
        lambda: f64,
        rest_full: f64,
        x: &[f64],
        d: &mut [f64],
        m: &MorseState,
    ) -> f64 {
        let mut e = 0.0;
        let w = lambda * rest_full;
        for (ip, t) in self.torsions.iter().enumerate() {
            let ic = t.cod[s];
            if ic <= 0 {
                continue;
            }
            let p = self.torsion_types[ic as usize - 1];
            let (gamma, bond) = Self::coupling(&self.torsion_couplings, ip, false, m);
            let g = Dihedral::new(&t.atoms, x);
            let arg = p.rmult * g.phi - p.deltor;
            let (sin, cos) = crate::bonded::sin_cos(arg);
            let pe = p.fk * (1.0 + cos);
            e += pe * gamma;
            let dv = -(p.rmult * p.fk * sin * gamma * w);
            if self.qgpu_singularity {
                let sp = g.phi.sin();
                let dv = if sp.abs() < 1.0e-6 {
                    let c = if g.scp < 0.0 { -1.0 } else { 1.0 };
                    p.fk * (p.rmult * p.rmult) * gamma * w * cos / c
                } else {
                    -dv / sp
                };
                g.apply_unit(&t.atoms, dv, d);
            } else {
                g.apply(&t.atoms, dv, d);
            }
            self.add_morse(bond, pe * rest_full, d, m);
        }
        e
    }

    fn qimproper(&self, s: usize, lambda: f64, x: &[f64], d: &mut [f64], m: &MorseState) -> f64 {
        use std::f64::consts::TAU;
        let mut e = 0.0;
        for (ip, t) in self.impropers.iter().enumerate() {
            let ic = t.cod[s];
            if ic <= 0 {
                continue;
            }
            let p = self.improper_types[ic as usize - 1];
            let (gamma, bond) = Self::coupling(&self.improper_couplings, ip, false, m);
            let g = Dihedral::new(&t.atoms, x);
            let mut arg = g.phi - p.imp0;
            // Wrap the geometric angle, not its stored f32 conversion
            // constant. The exact antipode uses the negative half turn.
            if arg.abs() >= std::f64::consts::PI {
                arg -= TAU * (arg / TAU).round();
                if arg == std::f64::consts::PI {
                    arg = -arg;
                }
            }
            let mut dv = p.fk * arg;
            let pe = 0.5 * dv * arg;
            e += pe * gamma;
            dv = dv * gamma * lambda;
            if g.near_plane() {
                g.apply_planar(&t.atoms, dv, d);
            } else {
                g.apply(&t.atoms, dv, d);
            }
            self.add_morse(bond, pe, d, m);
        }
        e
    }
}

fn clamp_sin(s: f64) -> f64 {
    if s.abs() < f64::from(SMALL) {
        f64::from(SMALL)
    } else {
        s
    }
}

/// Dihedral geometry as in `qtorsion`/`qimproper`.
struct Dihedral {
    rji: [f64; 3],
    rjk: [f64; 3],
    rkl: [f64; 3],
    rnj: [f64; 3],
    rnk: [f64; 3],
    bj: f64,
    bk: f64,
    scp: f64,
    phi: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Dihedral {
    fn ill_conditioned(cos: f64) -> bool {
        // Relative roundoff in the acos gradient scales as ε/sin²φ.
        // Switch before it reaches ~1e-8, in either bonded mode.
        1.0 - cos.abs() <= 1e-8
    }

    fn near_plane(&self) -> bool {
        Self::ill_conditioned(self.scp)
    }

    /// Blondel–Karplus form, as in the Metal dihedral accumulator.
    /// No assumption that dU/dφ vanishes at 0 or ±π.
    fn apply_planar(&self, atoms: &[usize], dv: f64, d: &mut [f64]) {
        let axis2 = dot(self.rjk, self.rjk);
        let scale = dv * axis2.sqrt();
        let ci = dot(self.rji, self.rjk) / axis2;
        let cl = dot(self.rkl, self.rjk) / axis2;
        for c in 0..3 {
            let gi = (scale / (self.bj * self.bj)) * self.rnj[c];
            let gl = -(scale / (self.bk * self.bk)) * self.rnk[c];
            let h = ci * gi + cl * gl;
            d[3 * atoms[0] + c] += gi;
            d[3 * atoms[1] + c] += h - gi;
            d[3 * atoms[2] + c] -= h + gl;
            d[3 * atoms[3] + c] += gl;
        }
    }

    fn new(atoms: &[usize], x: &[f64]) -> Dihedral {
        let at = |a: usize, c: usize| x[3 * atoms[a] + c];
        let rji = [
            at(0, 0) - at(1, 0),
            at(0, 1) - at(1, 1),
            at(0, 2) - at(1, 2),
        ];
        let rjk = [
            at(2, 0) - at(1, 0),
            at(2, 1) - at(1, 1),
            at(2, 2) - at(1, 2),
        ];
        let rkl = [
            at(3, 0) - at(2, 0),
            at(3, 1) - at(2, 1),
            at(3, 2) - at(2, 2),
        ];
        let rnj = [
            rji[1] * rjk[2] - rji[2] * rjk[1],
            rji[2] * rjk[0] - rji[0] * rjk[2],
            rji[0] * rjk[1] - rji[1] * rjk[0],
        ];
        let rnk = [
            -(rjk[1] * rkl[2]) + rjk[2] * rkl[1],
            -(rjk[2] * rkl[0]) + rjk[0] * rkl[2],
            -(rjk[0] * rkl[1]) + rjk[1] * rkl[0],
        ];
        let bj = (rnj[0] * rnj[0] + rnj[1] * rnj[1] + rnj[2] * rnj[2]).sqrt();
        let bk = (rnk[0] * rnk[0] + rnk[1] * rnk[1] + rnk[2] * rnk[2]).sqrt();
        let scp =
            ((rnj[0] * rnk[0] + rnj[1] * rnk[1] + rnj[2] * rnk[2]) / (bj * bk)).clamp(-1.0, 1.0);
        let sgn = rjk[0] * (rnj[1] * rnk[2] - rnj[2] * rnk[1])
            + rjk[1] * (rnj[2] * rnk[0] - rnj[0] * rnk[2])
            + rjk[2] * (rnj[0] * rnk[1] - rnj[1] * rnk[0]);
        let phi = if Self::ill_conditioned(scp) {
            let axis = dot(rjk, rjk).sqrt();
            // The triple product gives the sign and first-order angle
            // even after the cosine has rounded to ±1.
            (sgn / (axis * bj * bk)).atan2(scp)
        } else if sgn < 0.0 {
            -scp.acos()
        } else {
            scp.acos()
        };
        Dihedral {
            rji,
            rjk,
            rkl,
            rnj,
            rnk,
            bj,
            bk,
            scp,
            phi,
        }
    }

    fn apply(&self, atoms: &[usize], dv: f64, d: &mut [f64]) {
        self.apply_with(atoms, dv, d, Some(-1.0 / clamp_sin(self.phi.sin())));
    }

    /// The Q branch's `qtorsion`: brackets without the `-1/sin φ` factor.
    fn apply_unit(&self, atoms: &[usize], dv: f64, d: &mut [f64]) {
        self.apply_with(atoms, dv, d, None);
    }

    fn apply_with(&self, atoms: &[usize], dv: f64, d: &mut [f64], f1: Option<f64>) {
        let (rji, rjk, rkl, rnj, rnk) = (self.rji, self.rjk, self.rkl, self.rnj, self.rnk);
        let (bj, bk, scp) = (self.bj, self.bk, self.scp);
        let mut di = [0.0; 3];
        let mut dl = [0.0; 3];
        for c in 0..3 {
            let a = rnk[c] / (bj * bk) - scp * rnj[c] / (bj * bj);
            let b = rnj[c] / (bj * bk) - scp * rnk[c] / (bk * bk);
            (di[c], dl[c]) = match f1 {
                Some(f) => (f * a, f * b),
                None => (a, b),
            };
        }
        let rki = [rji[0] - rjk[0], rji[1] - rjk[1], rji[2] - rjk[2]];
        let rlj = [-rjk[0] - rkl[0], -rjk[1] - rkl[1], -rjk[2] - rkl[2]];
        let dp = [
            rjk[1] * di[2] - rjk[2] * di[1],
            rjk[2] * di[0] - rjk[0] * di[2],
            rjk[0] * di[1] - rjk[1] * di[0],
            rki[1] * di[2] - rki[2] * di[1] + rkl[1] * dl[2] - rkl[2] * dl[1],
            rki[2] * di[0] - rki[0] * di[2] + rkl[2] * dl[0] - rkl[0] * dl[2],
            rki[0] * di[1] - rki[1] * di[0] + rkl[0] * dl[1] - rkl[1] * dl[0],
            rlj[1] * dl[2] - rlj[2] * dl[1] - rji[1] * di[2] + rji[2] * di[1],
            rlj[2] * dl[0] - rlj[0] * dl[2] - rji[2] * di[0] + rji[0] * di[2],
            rlj[0] * dl[1] - rlj[1] * dl[0] - rji[0] * di[1] + rji[1] * di[0],
            rjk[1] * dl[2] - rjk[2] * dl[1],
            rjk[2] * dl[0] - rjk[0] * dl[2],
            rjk[0] * dl[1] - rjk[1] * dl[0],
        ];
        for (n, &atom) in atoms.iter().enumerate() {
            for c in 0..3 {
                d[3 * atom + c] += dv * dp[3 * n + c];
            }
        }
    }
}
