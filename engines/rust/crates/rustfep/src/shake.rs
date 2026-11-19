//! SHAKE (`md.f90`: `init_shake`, `shake`, `initial_shaking`), Q main
//! `ebb00769`.
//!
//! Constraints are collected per molecule in topology bond order, as in
//! `init_shake`:
//! - bonds redefined by the FEP file (code 0) are skipped;
//! - molecules advance only forward (`istart_mol`);
//! - FEP `[shake_constraints]` replace or add a constraint with the
//!   λ-weighted distance;
//! - empty molecules are compacted.
//!
//! Shaken bonds leave the bonded terms (code −1), and the first angle
//! spanning each constraint is cleared. Degrees of freedom are Q's: `Ndegf
//! = 3 natom − constraints` and `Ndegfree = Ndegf − 3 nexats + exclshk`
//! (truncated).
//!
//! The iteration keeps Q's arithmetic: `winv` is default `REAL` (and
//! `winv(i)+winv(j)` an f32 sum), the tolerance is the f32 literal
//! `0.0001`, and the correction is applied even in the pass that marks a
//! constraint converged.

use crate::fep::Fep;
use crate::topology::Topology;

const SHAKE_TOL: f32 = 0.0001;
const SHAKE_MAX_ITER: usize = 1000;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constraint {
    pub i: usize,
    pub j: usize,
    pub dist2: f64,
}

#[derive(Debug, Clone)]
pub struct Shake {
    pub molecules: Vec<Vec<Constraint>>,
    pub nmol: usize,
    pub winv: Vec<f32>,
    /// Topology bond indices (0-based) shaken, and angle indices cleared.
    pub removed_bonds: Vec<usize>,
    pub cleared_angles: Vec<usize>,
    pub ndegf: i64,
    pub ndegfree: i64,
    pub ndegf_solute: i64,
    pub ndegf_solvent: i64,
    pub ndegfree_solute: i64,
    pub ndegfree_solvent: i64,
}

/// SHAKE flags from the qdyn input.
#[derive(Debug, Clone, Copy)]
pub struct ShakeFlags {
    pub solvent: bool,
    pub solute: bool,
    pub hydrogens: bool,
}

impl Shake {
    pub fn new(
        top: &Topology,
        fep: Option<&Fep>,
        lambdas: &[f64],
        flags: ShakeFlags,
        excl: &[bool],
    ) -> Shake {
        let nmol = top.istart_mol.len();
        let mut start: Vec<usize> = top.istart_mol.iter().map(|&s| s as usize).collect();
        start.push(top.nat_pro + 1);
        let ns = top.nat_solute;
        // Bond codes after get_fep (redefined bonds -> 0).
        let mut cod: Vec<i32> = top.bonds.iter().map(|b| b.cod).collect();
        if let Some(f) = fep {
            for (k, b) in top.bonds.iter().enumerate() {
                for t in &f.bonds {
                    if (b.i == t.atoms[0] && b.j == t.atoms[1])
                        || (b.i == t.atoms[1] && b.j == t.atoms[0])
                    {
                        cod[k] = 0;
                    }
                }
            }
        }
        let shaken = |ia: usize, ja: usize| {
            (flags.hydrogens && (!top.heavy[ia - 1] || !top.heavy[ja - 1]))
                || (flags.solute && ia <= ns)
                || (flags.solvent && ia > ns)
        };
        let mut molecules: Vec<Vec<Constraint>> = vec![Vec::new(); nmol + 1];
        let mut removed_bonds = Vec::new();
        let mut exclshk = 0.0f64;
        let mut mol = 0usize;
        for (k, b) in top.bonds.iter().enumerate() {
            let (ia, ja) = (b.i as usize, b.j as usize);
            while ia >= start[mol] {
                mol += 1;
            }
            if cod[k] == 0 {
                continue;
            }
            if shaken(ia, ja) {
                if excl[ia - 1] {
                    exclshk += 0.5;
                }
                if excl[ja - 1] {
                    exclshk += 0.5;
                }
                let bnd0 = top.bond_types[cod[k] as usize - 1].bnd0;
                molecules[mol].push(Constraint {
                    i: ia - 1,
                    j: ja - 1,
                    dist2: bnd0 * bnd0,
                });
                removed_bonds.push(k);
            }
        }
        if let Some(f) = fep {
            for (i, j, dist) in &f.shake {
                let (ia, ja) = (*i as usize, *j as usize);
                let mut m = 1;
                while ia >= start[m] {
                    m += 1;
                }
                let d: f64 = lambdas.iter().zip(dist).map(|(l, d)| l * d).sum();
                let c = Constraint {
                    i: ia - 1,
                    j: ja - 1,
                    dist2: d * d,
                };
                let list = &mut molecules[m];
                match list.iter().position(|x| {
                    (x.i == ia - 1 && x.j == ja - 1) || (x.j == ia - 1 && x.i == ja - 1)
                }) {
                    Some(p) => list[p] = c,
                    None => list.push(c),
                }
            }
        }
        // Molecule 0 never receives constraints (istart_mol(1) = 1).
        let molecules: Vec<Vec<Constraint>> = molecules.into_iter().skip(1).collect();
        let nwat = (top.nat_pro - ns) / 3;
        let solute_constraints: i64 = molecules[..nmol - nwat]
            .iter()
            .map(|m| m.len() as i64)
            .sum();
        let constraints: i64 = molecules.iter().map(|m| m.len() as i64).sum();
        let mut cleared_angles = Vec::new();
        let compact: Vec<Vec<Constraint>> =
            molecules.into_iter().filter(|m| !m.is_empty()).collect();
        for m in &compact {
            for c in m {
                if let Some(a) = top.angles.iter().position(|a| {
                    let (ai, ak) = (a.i as usize - 1, a.k as usize - 1);
                    (ai == c.i && ak == c.j) || (ai == c.j && ak == c.i)
                }) {
                    cleared_angles.push(a);
                }
            }
        }
        let nexats = excl.iter().filter(|&&e| e).count() as i64;
        let natom = top.nat_pro as i64;
        let ndegf = 3 * natom - constraints;
        let ndegfree = (ndegf as f64 - 3.0 * nexats as f64 + exclshk) as i64;
        let ndegf_solvent = ndegf - 3 * ns as i64 + solute_constraints;
        let ndegfree_solvent = 3 * (natom - ns as i64) - (constraints - solute_constraints);
        Shake {
            molecules: compact,
            nmol,
            winv: top
                .iac
                .iter()
                .map(|&t| (1.0 / top.atom_types[t as usize - 1].mass) as f32)
                .collect(),
            removed_bonds,
            cleared_angles,
            ndegf,
            ndegfree,
            ndegf_solute: ndegf - ndegf_solvent,
            ndegf_solvent,
            ndegfree_solute: ndegfree - ndegfree_solvent,
            ndegfree_solvent,
        }
    }

    pub fn constraints(&self) -> usize {
        self.molecules.iter().map(Vec::len).sum()
    }

    /// `shake(xx, x)`: corrects `x` towards the constraints along the bond
    /// vectors of the reference `xx`. Returns the total iteration count
    /// (Q returns this divided by `nmol`), or an error on Q's failure.
    pub fn shake(&self, xx: &[f64], x: &mut [f64]) -> Result<usize, String> {
        if crate::par::threads() > 1 && self.molecules.len() > 64 {
            return self.shake_par(xx, x);
        }
        self.shake_serial(xx, x)
    }

    /// SHAKE with molecules in parallel: each molecule's constraints touch
    /// only its own atoms, so every molecule iterates exactly as in the
    /// serial loop; the iteration total is an integer sum.
    fn shake_par(&self, xx: &[f64], x: &mut [f64]) -> Result<usize, String> {
        use rayon::prelude::*;
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        // Molecules own disjoint atoms; relaxed atomics give each task
        // shared access without `unsafe` (plain loads and stores).
        let cells: Vec<AtomicU64> = x.iter().map(|v| AtomicU64::new(v.to_bits())).collect();
        let out: Result<Vec<usize>, String> = self
            .molecules
            .par_iter()
            .map(|m| {
                let mut ready = vec![false; m.len()];
                let mut nits = 0;
                let get = |k: usize| f64::from_bits(cells[k].load(Relaxed));
                let set = |k: usize, v: f64| cells[k].store(v.to_bits(), Relaxed);
                loop {
                    for (ic, c) in m.iter().enumerate() {
                        if ready[ic] {
                            continue;
                        }
                        if self.winv[c.i] + self.winv[c.j] == 0.0 {
                            ready[ic] = true;
                            continue;
                        }
                        let (i3, j3) = (3 * c.i, 3 * c.j);
                        let xij = [
                            get(i3) - get(j3),
                            get(i3 + 1) - get(j3 + 1),
                            get(i3 + 2) - get(j3 + 2),
                        ];
                        let xij2 = xij[0] * xij[0] + xij[1] * xij[1] + xij[2] * xij[2];
                        let diff = c.dist2 - xij2;
                        if diff.abs() < f64::from(SHAKE_TOL) * c.dist2 {
                            ready[ic] = true;
                        }
                        let xxij = [
                            xx[i3] - xx[j3],
                            xx[i3 + 1] - xx[j3 + 1],
                            xx[i3 + 2] - xx[j3 + 2],
                        ];
                        let scp = xij[0] * xxij[0] + xij[1] * xxij[1] + xij[2] * xxij[2];
                        let (wi, wj) = (self.winv[c.i], self.winv[c.j]);
                        let corr = diff / (2.0 * scp * f64::from(wi + wj));
                        for (k, &r) in xxij.iter().enumerate() {
                            set(i3 + k, get(i3 + k) + r * corr * f64::from(wi));
                        }
                        for (k, &r) in xxij.iter().enumerate() {
                            set(j3 + k, get(j3 + k) - r * corr * f64::from(wj));
                        }
                    }
                    nits += 1;
                    if ready.iter().all(|&r| r) {
                        return Ok(nits);
                    }
                    if nits >= SHAKE_MAX_ITER {
                        return Err("shake failure".to_string());
                    }
                }
            })
            .collect();
        let total = out?.into_iter().sum();
        for (v, c) in x.iter_mut().zip(&cells) {
            *v = f64::from_bits(c.load(Relaxed));
        }
        Ok(total)
    }

    fn shake_serial(&self, xx: &[f64], x: &mut [f64]) -> Result<usize, String> {
        let mut total = 0;
        for m in &self.molecules {
            let mut ready = vec![false; m.len()];
            let mut nits = 0;
            loop {
                for (ic, c) in m.iter().enumerate() {
                    if ready[ic] {
                        continue;
                    }
                    // Q main: both atoms frozen (excluded_thermostat frozen).
                    if self.winv[c.i] + self.winv[c.j] == 0.0 {
                        ready[ic] = true;
                        continue;
                    }
                    let (i3, j3) = (3 * c.i, 3 * c.j);
                    let xij = [x[i3] - x[j3], x[i3 + 1] - x[j3 + 1], x[i3 + 2] - x[j3 + 2]];
                    let xij2 = xij[0] * xij[0] + xij[1] * xij[1] + xij[2] * xij[2];
                    let diff = c.dist2 - xij2;
                    if diff.abs() < f64::from(SHAKE_TOL) * c.dist2 {
                        ready[ic] = true;
                    }
                    let xxij = [
                        xx[i3] - xx[j3],
                        xx[i3 + 1] - xx[j3 + 1],
                        xx[i3 + 2] - xx[j3 + 2],
                    ];
                    let scp = xij[0] * xxij[0] + xij[1] * xxij[1] + xij[2] * xxij[2];
                    let (wi, wj) = (self.winv[c.i], self.winv[c.j]);
                    let corr = diff / (2.0 * scp * f64::from(wi + wj));
                    for k in 0..3 {
                        x[i3 + k] += xxij[k] * corr * f64::from(wi);
                    }
                    for k in 0..3 {
                        x[j3 + k] -= xxij[k] * corr * f64::from(wj);
                    }
                }
                nits += 1;
                if ready.iter().all(|&r| r) {
                    break;
                }
                if nits >= SHAKE_MAX_ITER {
                    return Err("shake failure".into());
                }
            }
            total += nits;
        }
        Ok(total)
    }
}
