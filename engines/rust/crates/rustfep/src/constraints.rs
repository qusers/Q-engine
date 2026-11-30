//! Constraint solvers of Q `dev` `74f4739c` (`md.f90`: `init_constraints`,
//! `init_lincs`, `init_settle`, `apply_constraints`); see
//! docs/lincs-settle.md.
//!
//! Under Q `dev`'s rules LINCS claims its bonds first (and the first angle
//! spanning each), then SETTLE claims every solvent bond (and clears every
//! solvent angle), then SHAKE takes the remaining requested bonds with the
//! strict convergence rule. Positions are constrained in that order. Under
//! Q main's rules only SHAKE exists ([`Constraints::main`]).

// Index loops mirror the Fortran (and its operation order).
#![allow(clippy::needless_range_loop)]

use crate::fep::Fep;
use crate::input::{ConstraintAlgorithm, ConstraintRules, QdynInput};
use crate::lincs::{Lincs, LincsFailure, es12_4};
use crate::settle::Settle;
use crate::shake::{Shake, ShakeFlags, ShakeOwners, fep_bond_codes};
use crate::topology::Topology;

/// The constraint solvers of a run.
#[derive(Debug, Clone)]
pub struct Constraints {
    pub lincs: Option<Lincs>,
    pub settle: Option<Settle>,
    /// Per solver: LINCS solute and solvent constraints, SETTLE constraints.
    pub lincs_solute: usize,
    pub lincs_solvent: usize,
    pub settle_constraints: usize,
    /// Topology bonds (0-based) claimed by LINCS and SETTLE, and angles they
    /// cleared.
    pub removed_bonds: Vec<usize>,
    pub cleared_angles: Vec<usize>,
}

/// What `init_constraints` builds: the solvers, SHAKE (degrees of freedom
/// already adjusted for LINCS and SETTLE) and Q's `detail_temps` (decided
/// by `init_shake` from the SHAKE set alone).
pub struct Built {
    pub constraints: Constraints,
    pub shake: Shake,
    pub detail_temps: bool,
}

impl Constraints {
    pub fn none() -> Constraints {
        Constraints {
            lincs: None,
            settle: None,
            lincs_solute: 0,
            lincs_solvent: 0,
            settle_constraints: 0,
            removed_bonds: Vec::new(),
            cleared_angles: Vec::new(),
        }
    }

    pub fn lincs_constraints(&self) -> usize {
        self.lincs_solute + self.lincs_solvent
    }

    /// Q `dev`'s echo line (`init_constraints`).
    pub fn report(&self, shake: &Shake) -> String {
        let (l, s, k) = (
            self.lincs_constraints(),
            self.settle_constraints,
            shake.constraints(),
        );
        format!(
            "Constraints by solver: LINCS = {l:8}, SETTLE = {s:8}, SHAKE = {k:8}, total = {:8}",
            l + s + k
        )
    }

    /// `init_constraints` (Q `dev`) or `init_shake` (Q main), from the
    /// input's rules. `winv` is Q's default-`REAL` inverse mass per atom.
    pub fn build(
        top: &Topology,
        fep: Option<&Fep>,
        inp: &QdynInput,
        excl: &[bool],
    ) -> Result<Built, String> {
        let flags = ShakeFlags {
            solvent: inp.shake_solvent,
            solute: inp.shake_solute,
            hydrogens: inp.shake_hydrogens,
        };
        if inp.constraint_rules == ConstraintRules::Main {
            let shake = Shake::new(top, fep, &inp.lambdas, flags, excl);
            let detail_temps = shake.ndegfree_solvent * shake.ndegfree_solute != 0;
            return Ok(Built {
                constraints: Constraints::none(),
                shake,
                detail_temps,
            });
        }
        let (solute_alg, solvent_alg) = (inp.solute_constraint, inp.solvent_constraint);
        let ns = top.nat_solute;
        let nwat = (top.nat_pro - ns) / 3;
        let winv: Vec<f32> = top
            .iac
            .iter()
            .map(|&t| (1.0 / top.atom_types[t as usize - 1].mass) as f32)
            .collect();
        let nqshake = fep.map_or(0, |f| f.shake.len());
        let mut cod = fep_bond_codes(top, fep);
        let mut c = Constraints::none();
        let mut cleared = vec![false; top.angles.len()];
        let mut excluded = 0.0f64;

        if (solute_alg == ConstraintAlgorithm::Lincs
            && (inp.shake_solute || inp.shake_hydrogens || nqshake > 0))
            || (solvent_alg == ConstraintAlgorithm::Lincs
                && (inp.shake_solvent || inp.shake_hydrogens)
                && nwat > 0)
        {
            excluded += c.init_lincs(top, fep, inp, excl, &winv, &mut cod, &mut cleared)?;
        }
        if solvent_alg == ConstraintAlgorithm::Settle
            && (inp.shake_solvent || inp.shake_hydrogens)
            && nwat > 0
        {
            excluded += c.init_settle(top, excl, &winv, &mut cod, &mut cleared)?;
        }
        let claimed: Vec<bool> = cod.iter().map(|&k| k < 0).collect();
        let mut shake = Shake::with_owners(
            top,
            fep,
            &inp.lambdas,
            flags,
            excl,
            ShakeOwners {
                solute: solute_alg == ConstraintAlgorithm::Shake,
                solvent: solvent_alg == ConstraintAlgorithm::Shake,
                claimed: &claimed,
                strict: true,
            },
        );
        let detail_temps = shake.ndegfree_solvent * shake.ndegfree_solute != 0;
        let (lincs, settle) = (c.lincs_constraints() as i64, c.settle_constraints as i64);
        shake.ndegf -= lincs + settle;
        shake.ndegfree = shake.ndegfree - lincs - settle + excluded.round() as i64;
        shake.ndegf_solvent -= c.lincs_solvent as i64 + settle;
        shake.ndegfree_solvent -= c.lincs_solvent as i64 + settle;
        shake.ndegf_solute = shake.ndegf - shake.ndegf_solvent;
        shake.ndegfree_solute = shake.ndegfree - shake.ndegfree_solvent;
        c.cleared_angles = (0..cleared.len()).filter(|&a| cleared[a]).collect();
        Ok(Built {
            constraints: c,
            shake,
            detail_temps,
        })
    }

    /// `init_lincs`. Returns the excluded-atom compensation.
    #[allow(clippy::too_many_arguments)]
    fn init_lincs(
        &mut self,
        top: &Topology,
        fep: Option<&Fep>,
        inp: &QdynInput,
        excl: &[bool],
        winv: &[f32],
        cod: &mut [i32],
        cleared: &mut [bool],
    ) -> Result<f64, String> {
        let ns = top.nat_solute;
        let periodic = matches!(top.boundary, crate::topology::Boundary::Periodic { .. });
        let (solute, solvent) = (
            inp.solute_constraint == ConstraintAlgorithm::Lincs,
            inp.solvent_constraint == ConstraintAlgorithm::Lincs,
        );
        let mut atom_i = Vec::new();
        let mut atom_j = Vec::new();
        let mut target = Vec::new();
        let mut excluded = 0.0;
        for (b, bond) in top.bonds.iter().enumerate() {
            if cod[b] <= 0 {
                continue;
            }
            let (ia, ja) = (bond.i as usize, bond.j as usize);
            let hydrogen = inp.shake_hydrogens && (!top.heavy[ia - 1] || !top.heavy[ja - 1]);
            let selected = if ia <= ns && ja <= ns && solute {
                inp.shake_solute || hydrogen
            } else if ia > ns && ja > ns && solvent {
                inp.shake_solvent || hydrogen
            } else {
                false
            };
            if !selected {
                continue;
            }
            atom_i.push(ia - 1);
            atom_j.push(ja - 1);
            target.push(top.bond_types[cod[b] as usize - 1].bnd0);
            if ia <= ns {
                self.lincs_solute += 1;
            } else {
                self.lincs_solvent += 1;
            }
            if !periodic {
                excluded +=
                    0.5 * (f64::from(u8::from(excl[ia - 1])) + f64::from(u8::from(excl[ja - 1])));
            }
            cod[b] = -1;
            self.removed_bonds.push(b);
        }
        if solute && let Some(f) = fep {
            for (i, j, dist) in &f.shake {
                let (ia, ja) = (*i as usize - 1, *j as usize - 1);
                let length: f64 = inp.lambdas.iter().zip(dist).map(|(l, d)| l * d).sum();
                match (0..atom_i.len()).find(|&k| {
                    (atom_i[k] == ia && atom_j[k] == ja) || (atom_i[k] == ja && atom_j[k] == ia)
                }) {
                    Some(k) => target[k] = length,
                    None => {
                        atom_i.push(ia);
                        atom_j.push(ja);
                        target.push(length);
                        self.lincs_solute += 1;
                        if !periodic {
                            excluded += 0.5
                                * (f64::from(u8::from(excl[ia])) + f64::from(u8::from(excl[ja])));
                        }
                    }
                }
            }
        }
        for k in 0..atom_i.len() {
            let (ia, ja) = (atom_i[k], atom_j[k]);
            if let Some(a) = top.angles.iter().position(|a| {
                let (ai, ak) = (a.i as usize - 1, a.k as usize - 1);
                (ai == ia && ak == ja) || (ai == ja && ak == ia)
            }) {
                cleared[a] = true;
            }
        }
        if !atom_i.is_empty() {
            let inverse_mass: Vec<f64> = winv.iter().map(|&w| f64::from(w)).collect();
            self.lincs = Some(Lincs::qdyn(&atom_i, &atom_j, &target, &inverse_mass)?);
        }
        Ok(excluded)
    }

    /// `init_settle`. Returns the excluded-atom compensation.
    fn init_settle(
        &mut self,
        top: &Topology,
        excl: &[bool],
        winv: &[f32],
        cod: &mut [i32],
        cleared: &mut [bool],
    ) -> Result<f64, String> {
        const PARAMETER_TOL: f64 = 1.0e-6;
        let ns = top.nat_solute;
        let nwat = (top.nat_pro - ns) / 3;
        let periodic = matches!(top.boundary, crate::topology::Boundary::Periodic { .. });
        let nres_solute = top.nres_solute as usize;
        if top.residues.len() - nres_solute != nwat {
            return Err("SETTLE requires one solvent residue per three-site HOH molecule".into());
        }
        let mut oxygens = Vec::with_capacity(nwat);
        for w in 0..nwat {
            let residue = &top.residues[nres_solute + w];
            let oxygen = ns + 3 * w + 1;
            if residue.name.trim() != "HOH" {
                return Err("SETTLE supports only solvent residues named HOH".into());
            }
            if residue.start as usize != oxygen {
                return Err("SETTLE requires sequential O-H1-H2 solvent triplets".into());
            }
            oxygens.push(oxygen - 1);
        }
        let (o, h1, h2) = (oxygens[0] + 1, oxygens[0] + 2, oxygens[0] + 3);
        let (mut d_oh1, mut d_oh2, mut d_hh) = (0.0f64, 0.0f64, 0.0f64);
        let pair = |b: &crate::topology::Bond, p: usize, q: usize| {
            (b.i as usize == p && b.j as usize == q) || (b.i as usize == q && b.j as usize == p)
        };
        for (b, bond) in top.bonds.iter().enumerate() {
            if cod[b] <= 0 {
                continue;
            }
            let bnd0 = top.bond_types[cod[b] as usize - 1].bnd0;
            if pair(bond, o, h1) {
                d_oh1 = bnd0;
            } else if pair(bond, o, h2) {
                d_oh2 = bnd0;
            } else if pair(bond, h1, h2) {
                d_hh = bnd0;
            }
        }
        if d_oh1.min(d_oh2).min(d_hh) <= 0.0 {
            return Err("SETTLE requires O-H1, O-H2, and H1-H2 bonds for HOH".into());
        }
        if (d_oh1 - d_oh2).abs() > PARAMETER_TOL * d_oh1.max(d_oh2) {
            return Err("SETTLE requires identical O-H1 and O-H2 distances".into());
        }
        let m_o = 1.0 / f64::from(winv[o - 1]);
        let m_h1 = 1.0 / f64::from(winv[h1 - 1]);
        let m_h2 = 1.0 / f64::from(winv[h2 - 1]);
        if (m_h1 - m_h2).abs() > PARAMETER_TOL * m_h1.max(m_h2) {
            return Err("SETTLE requires identical hydrogen masses".into());
        }
        let mut claimed = 0;
        let mut excluded = 0.0;
        for (b, bond) in top.bonds.iter().enumerate() {
            if cod[b] <= 0 {
                continue;
            }
            let (i, j) = (bond.i as usize, bond.j as usize);
            if i > ns && j > ns {
                claimed += 1;
                if !periodic {
                    if excl[i - 1] {
                        excluded += 0.5;
                    }
                    if excl[j - 1] {
                        excluded += 0.5;
                    }
                }
                cod[b] = -1;
                self.removed_bonds.push(b);
            }
        }
        if claimed != 3 * nwat {
            return Err("SETTLE requires exactly three bonds per HOH molecule".into());
        }
        for (a, angle) in top.angles.iter().enumerate() {
            if angle.i as usize > ns && angle.j as usize > ns && angle.k as usize > ns {
                cleared[a] = true;
            }
        }
        self.settle = Some(Settle::new(
            0.5 * (d_oh1 + d_oh2),
            d_hh,
            m_o,
            0.5 * (m_h1 + m_h2),
            oxygens,
        )?);
        self.settle_constraints = claimed;
        Ok(excluded)
    }

    /// The initial LINCS projection of the starting coordinates
    /// (`init_constraints`), when LINCS is active.
    pub fn project_initial(&mut self, x: &mut [f64]) -> Result<(), String> {
        if let Some(l) = &mut self.lincs {
            l.initialize_positions(x).map_err(|f| {
                format!(
                    "Initial LINCS projection failed at constraint {}; maximum relative error = {}",
                    f.constraint,
                    es12_4(f.error.unwrap_or(0.0))
                )
            })?;
        }
        Ok(())
    }

    /// LINCS then SETTLE of `apply_constraints` (SHAKE follows in the
    /// caller).
    pub fn apply(&mut self, x_reference: &[f64], x: &mut [f64]) -> Result<(), String> {
        if overlap() && crate::par::threads() > 1 && self.disjoint() {
            return self.apply_overlapped(x_reference, x);
        }
        if let Some(l) = &mut self.lincs {
            let error = l
                .positions(x_reference, x)
                .map_err(|f: LincsFailure| f.message())?;
            if error > crate::lincs::FATAL_ERROR {
                return Err(format!(
                    "LINCS maximum relative constraint error = {}",
                    es12_4(error)
                ));
            }
        }
        if let Some(s) = &self.settle {
            s.positions(x_reference, x)
                .map_err(|o| format!("SETTLE failed for HOH oxygen atom {o}"))?;
        }
        Ok(())
    }

    /// Whether LINCS and SETTLE touch disjoint atoms (both present).
    fn disjoint(&self) -> bool {
        let (Some(l), Some(s)) = (&self.lincs, &self.settle) else {
            return false;
        };
        let mut water = std::collections::HashSet::with_capacity(3 * s.oxygens.len());
        for &o in &s.oxygens {
            water.extend([o, o + 1, o + 2]);
        }
        l.atom_i.iter().chain(&l.atom_j).all(|a| !water.contains(a))
    }

    /// LINCS and SETTLE at the same time on disjoint atoms: every atom is
    /// changed by one solver only, with the same operations, so the bits
    /// equal the sequential order. Errors: LINCS's first, as sequentially;
    /// on a LINCS error the waters have also been settled (the run stops).
    fn apply_overlapped(&mut self, x_reference: &[f64], x: &mut [f64]) -> Result<(), String> {
        let (l, s) = (self.lincs.as_mut().unwrap(), self.settle.as_ref().unwrap());
        // Two disjoint views of x: copy LINCS's result back from a private
        // buffer to keep the borrow simple (only LINCS atoms change in it).
        let mut xl = x.to_vec();
        let (rl, rs) = rayon::join(|| l.positions(x_reference, &mut xl), || s.positions(x_reference, x));
        let error = rl.map_err(|f: LincsFailure| f.message())?;
        for (&i, &j) in l.atom_i.iter().zip(&l.atom_j) {
            x[3 * i..3 * i + 3].copy_from_slice(&xl[3 * i..3 * i + 3]);
            x[3 * j..3 * j + 3].copy_from_slice(&xl[3 * j..3 * j + 3]);
        }
        if error > crate::lincs::FATAL_ERROR {
            return Err(format!("LINCS maximum relative constraint error = {}", es12_4(error)));
        }
        rs.map_err(|o| format!("SETTLE failed for HOH oxygen atom {o}"))
    }
}

/// `RUSTFEP_CONSTRAINT_OVERLAP` set to anything but `0`: run LINCS and
/// SETTLE concurrently when their atoms are disjoint (opt-in; scheduling).
fn overlap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("RUSTFEP_CONSTRAINT_OVERLAP").is_ok_and(|v| !v.is_empty() && v != "0"))
}
