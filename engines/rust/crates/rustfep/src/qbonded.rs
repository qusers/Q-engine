//! Two-state Q bonded terms (`md.f90`: `qbond`, `qangle`, `qurey_bradley`,
//! `qtorsion`, `qimproper`), Q main `ebb00769`.
//!
//! For each state Q evaluates the terms with that state's parameter code
//! (0 = absent). It accumulates the unweighted state energy and adds the
//! gradient weighted by the state's λ. Q's behaviour is kept exactly:
//! - Q bonds are Morse (`D(e^{-2aΔ} − 2e^{-aΔ})`) plus harmonic `½kΔ²`;
//!   either part is zero for a given type. The gradient loop updates atom i
//!   before atom j.
//! - The Q-term routines divide by `bj*bk` and `bj**2` (the ordinary
//!   routines multiply by precomputed inverses), and clamp `sin` to
//!   `1e-12`. Q impropers are always harmonic, whatever the force field.
//! - Couplings scale an angle, torsion or improper term by the coupled
//!   Morse bond's `EMorseD` (1 if the bond is compressed). The bond's
//!   Morse gradient times the unweighted term energy is added. `qangle`
//!   uses the first matching coupling, the others the last.
//! - `qurey_bradley` adds the Urey–Bradley energy but never its own
//!   gradient (only the coupling part): a bug in Q, reproduced here.
//! - `EMorseD` and the Morse gradients persist between calls. A bond
//!   absent in the current state keeps the values of the last state that
//!   had it ([`MorseState`]).

use crate::fep::{Fep, PI_F32, QAngleType, QBondType, QImproperType, QTorsionType};

const SMALL: f32 = 1.0e-12;

/// Q's module arrays `EMorseD`, `dMorse_i`, `dMorse_j` (initially zero).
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
    /// `qangle` and `qtorsion`; nonlinear soft-core runs only.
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
            a = self.qurey_bradley(state, x, d, morse, a);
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

    /// The coupling of term `idx`: Q's `gamma` and the coupled bond.
    fn coupling(
        list: &[Coupling],
        idx: usize,
        first: bool,
        m: &MorseState,
    ) -> (f64, Option<usize>) {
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
                (if c.flag == 1 { 1.0 - g } else { g }, Some(c.bond))
            }
        }
    }

    fn add_morse(&self, bond: Option<usize>, energy: f64, d: &mut [f64], m: &MorseState) {
        if let Some(ib) = bond {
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
    fn qurey_bradley(&self, s: usize, x: &[f64], d: &mut [f64], m: &MorseState, mut e: f64) -> f64 {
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
            if self.qgpu_singularity {
                // Q branch: dv/sin φ, or the analytic limit near 0 and π.
                let sp = g.phi.sin();
                let dv = if sp.abs() < 1.0e-6 {
                    let c = if g.scp < 0.0 { -1.0 } else { 1.0 };
                    p.fk * (p.rmult * p.rmult) * gamma * lambda * cos / c
                } else {
                    -dv / sp
                };
                g.apply_unit(&t.atoms, dv, d);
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
        let pi = f64::from(PI_F32);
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
            arg -= 2.0 * pi * (arg / (2.0 * pi)).round();
            let mut dv = p.fk * arg;
            let pe = 0.5 * dv * arg;
            e += pe * gamma;
            dv = dv * gamma * lambda;
            g.apply(&t.atoms, dv, d);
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

impl Dihedral {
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
        let mut phi = scp.acos();
        let sgn = rjk[0] * (rnj[1] * rnk[2] - rnj[2] * rnk[1])
            + rjk[1] * (rnj[2] * rnk[0] - rnj[0] * rnk[2])
            + rjk[2] * (rnj[0] * rnk[1] - rnj[1] * rnk[0]);
        if sgn < 0.0 {
            phi = -phi;
        }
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
