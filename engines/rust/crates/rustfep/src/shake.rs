//! SHAKE (`md.f90`: `init_shake`, `shake`, `initial_shaking`), Q main
//! `ebb00769`, and Q `dev` `74f4739c`'s strict variant.
//!
//! Constraints are collected per molecule in topology bond order, as in
//! `init_shake`:
//! - bonds redefined by the FEP file (code 0) are skipped, and under Q
//!   `dev`'s rules also bonds claimed by LINCS or SETTLE (code −1);
//! - molecules advance only forward (`istart_mol`);
//! - FEP `[shake_constraints]` replace or add a constraint with the
//!   λ-weighted distance (Q `dev`: only when SHAKE owns the solute);
//! - empty molecules are compacted, then groups sharing atoms are
//!   solved together so a later solve cannot undo an earlier one.
//!
//! Shaken bonds leave the bonded terms (code −1), and the first angle
//! spanning each constraint is cleared. Degrees of freedom are Q's: `Ndegf
//! = 3 natom − constraints` and `Ndegfree = Ndegf − 3 nexats + exclshk`
//! (truncated).
//!
//! Both input dialects use **strict SHAKE** (Q `dev` `8fd45975`): the
//! tolerance is the f64 `0.0001d0`, the inverse-mass sum is formed in f64, a
//! constraint already within tolerance is not corrected, and after every
//! sweep that corrected anything all constraints of the molecule are
//! rechecked; a molecule is accepted only when all hold at once. Invalid
//! targets, non-finite bonds, a reference projection `≤ 1e-6·d0²` and a
//! correction scale above one stop the run. Only unpatched-Q tests
//! select the old ready-bit rule (docs/shake-convergence.md).

use crate::fep::Fep;
use crate::topology::Topology;

const SHAKE_TOL: f32 = 0.0001;
const SHAKE_MAX_ITER: usize = 1000;
/// Q `dev`'s strict SHAKE (`shake_tol = 0.0001d0`, `shake_min_projection`,
/// `shake_max_correction_scale`).
pub const STRICT_TOL: f64 = 0.0001;
const STRICT_MIN_PROJECTION: f64 = 1.0e-6;
const STRICT_MAX_CORRECTION: f64 = 1.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constraint {
    pub i: usize,
    pub j: usize,
    pub dist2: f64,
}

#[derive(Debug, Clone)]
pub struct Shake {
    /// Atom-disjoint solve groups in strict mode; the original lists
    /// in Q-main oracle tests. `nmol` remains the topology count.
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
    /// Q `dev`'s strict convergence rule.
    pub strict: bool,
}

/// SHAKE flags from the qdyn input.
#[derive(Debug, Clone, Copy)]
pub struct ShakeFlags {
    pub solvent: bool,
    pub solute: bool,
    pub hydrogens: bool,
}

/// Which parts SHAKE owns under Q `dev`'s rules (`solute_constraint_algorithm`
/// and `solvent_constraint_algorithm == CONSTRAINT_SHAKE`), the bonds other
/// solvers claimed, and the strict rule. [`ShakeOwners::main`] is Q main.
#[derive(Debug, Clone, Copy)]
pub struct ShakeOwners<'a> {
    pub solute: bool,
    pub solvent: bool,
    pub claimed: &'a [bool],
    pub strict: bool,
}

impl ShakeOwners<'_> {
    pub fn main() -> ShakeOwners<'static> {
        ShakeOwners {
            solute: true,
            solvent: true,
            claimed: &[],
            strict: true,
        }
    }
}

/// Bond codes after `get_fep`: bonds redefined by the FEP file become 0.
pub fn fep_bond_codes(top: &Topology, fep: Option<&Fep>) -> Vec<i32> {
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
    cod
}

/// SHAKE's convergence sweep is local to one group. An inter-molecular
/// bond (for example a disulfide) or FEP constraint can put the same
/// atom in several groups. Join those groups before CPU or Metal sees
/// them, keeping the original visit order within each connected set.
fn coupled_groups(groups: Vec<Vec<Constraint>>, natom: usize) -> Vec<Vec<Constraint>> {
    fn root(parent: &mut [usize], mut g: usize) -> usize {
        while parent[g] != g {
            parent[g] = parent[parent[g]];
            g = parent[g];
        }
        g
    }

    if groups.len() < 2 {
        return groups;
    }
    let mut parent: Vec<_> = (0..groups.len()).collect();
    let mut owner = vec![usize::MAX; natom];
    let mut shared = false;
    for (g, bonds) in groups.iter().enumerate() {
        for c in bonds {
            for atom in [c.i, c.j] {
                let other = owner[atom];
                if other == usize::MAX {
                    owner[atom] = g;
                } else if other != g {
                    let a = root(&mut parent, other);
                    let b = root(&mut parent, g);
                    parent[a.max(b)] = a.min(b);
                    shared = true;
                }
            }
        }
    }
    if !shared {
        return groups;
    }
    let mut merged = vec![Vec::new(); groups.len()];
    for (g, mut bonds) in groups.into_iter().enumerate() {
        merged[root(&mut parent, g)].append(&mut bonds);
    }
    merged.retain(|bonds| !bonds.is_empty());
    merged
}

/// One checked FEP row, shared by SHAKE and LINCS. Atom indices are
/// zero-based; molecule slots start at one as in `init_shake`.
pub(crate) struct FepTarget {
    pub i: usize,
    pub j: usize,
    pub length: f64,
    molecule: usize,
}

/// Check the offset-adjusted topology numbers and the distances here, not
/// in the Q-compatible FEP reader. Only the run knows the lambda weights.
pub(crate) fn fep_targets(
    top: &Topology,
    fep: Option<&Fep>,
    lambdas: &[f64],
) -> Result<Vec<FepTarget>, String> {
    let Some(f) = fep else {
        return Ok(Vec::new());
    };
    let mut targets = Vec::with_capacity(f.shake.len());
    for &(i, j, ref dist) in &f.shake {
        let error = |why: &str| format!("[shake_constraints]: {why} ({i}, {j})");
        let valid = |a: i32| a >= 1 && a as usize <= top.nat_pro;
        if !valid(i) || !valid(j) || i == j {
            return Err(error("invalid atom pair"));
        }
        let molecule_of = |a| top.istart_mol.partition_point(|&start| start <= a);
        let molecule = molecule_of(i);
        if molecule == 0 || molecule != molecule_of(j) {
            return Err(error("atoms must belong to the same molecule"));
        }
        if f.nstates == 0 || dist.len() != f.nstates || lambdas.len() != f.nstates {
            return Err(error("expected one distance and one lambda per state"));
        }
        if let Some(s) = dist.iter().position(|&d| !d.is_finite() || d <= 0.0) {
            return Err(error(&format!(
                "distance in state {} must be finite and positive",
                s + 1
            )));
        }
        let length: f64 = lambdas.iter().zip(dist).map(|(l, d)| l * d).sum();
        let dist2 = length * length;
        if length <= 0.0 || !dist2.is_finite() || dist2 <= 0.0 {
            return Err(error(
                "weighted distance and its square must be finite and positive",
            ));
        }
        targets.push(FepTarget {
            i: i as usize - 1,
            j: j as usize - 1,
            length,
            molecule,
        });
    }
    Ok(targets)
}

impl Shake {
    /// Raw-mass convenience for valid inputs. For fallible setup from
    /// user input, use [`crate::constraints::Constraints::build`].
    pub fn new(
        top: &Topology,
        fep: Option<&Fep>,
        lambdas: &[f64],
        flags: ShakeFlags,
        excl: &[bool],
    ) -> Shake {
        let masses = crate::hmr::raw_masses(top);
        Self::with_owners(top, fep, lambdas, flags, excl, ShakeOwners::main(), &masses)
    }

    /// `init_shake` with Q `dev`'s solver ownership (see [`ShakeOwners`]) and
    /// the run's per-atom `masses` (raw or HMR-repartitioned). Like
    /// [`Self::new`], this convenience panics on invalid FEP constraints.
    pub fn with_owners(
        top: &Topology,
        fep: Option<&Fep>,
        lambdas: &[f64],
        flags: ShakeFlags,
        excl: &[bool],
        owners: ShakeOwners,
        masses: &[f64],
    ) -> Shake {
        let targets = fep_targets(top, fep, lambdas).unwrap_or_else(|e| panic!("{e}"));
        Self::from_targets(top, fep, &targets, flags, excl, owners, masses)
    }

    pub(crate) fn from_targets(
        top: &Topology,
        fep: Option<&Fep>,
        targets: &[FepTarget],
        flags: ShakeFlags,
        excl: &[bool],
        owners: ShakeOwners,
        masses: &[f64],
    ) -> Shake {
        let nmol = top.istart_mol.len();
        let mut start: Vec<usize> = top.istart_mol.iter().map(|&s| s as usize).collect();
        start.push(top.nat_pro + 1);
        let ns = top.nat_solute;
        // Bond codes after get_fep (redefined bonds -> 0).
        let cod = fep_bond_codes(top, fep);
        // Q main's test; under dev rules (`ia` decides the part) it is the
        // same when SHAKE owns both parts.
        let shaken = |ia: usize, ja: usize| {
            let hydrogen = flags.hydrogens && (!top.heavy[ia - 1] || !top.heavy[ja - 1]);
            if ia <= ns {
                owners.solute && (hydrogen || flags.solute)
            } else {
                owners.solvent && (hydrogen || flags.solvent)
            }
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
            if cod[k] == 0 || owners.claimed.get(k).copied().unwrap_or(false) {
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
        if owners.solute {
            for t in targets {
                let c = Constraint {
                    i: t.i,
                    j: t.j,
                    dist2: t.length * t.length,
                };
                let list = &mut molecules[t.molecule];
                match list
                    .iter()
                    .position(|x| (x.i == c.i && x.j == c.j) || (x.j == c.i && x.i == c.j))
                {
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
            molecules: if owners.strict {
                coupled_groups(compact, top.nat_pro)
            } else {
                compact
            },
            nmol,
            winv: masses.iter().map(|&m| (1.0 / m) as f32).collect(),
            removed_bonds,
            cleared_angles,
            ndegf,
            ndegfree,
            ndegf_solute: ndegf - ndegf_solvent,
            ndegf_solvent,
            ndegfree_solute: ndegfree - ndegfree_solvent,
            ndegfree_solvent,
            strict: owners.strict,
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
    /// serial loop; the iteration total is an integer sum. Consecutive
    /// molecules are grouped into tasks that own disjoint stretches of `x`
    /// (molecules must occupy increasing, non-overlapping atom ranges, as
    /// Q's topologies have them; otherwise the serial loop runs).
    fn shake_par(&self, xx: &[f64], x: &mut [f64]) -> Result<usize, String> {
        use rayon::prelude::*;
        // Tasks of about `TASK` constraints: (first molecule, end molecule,
        // end atom).
        const TASK: usize = 192;
        let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
        let (mut first, mut count, mut end_atom) = (0, 0, 0);
        for (im, m) in self.molecules.iter().enumerate() {
            if m.is_empty() {
                continue;
            }
            let lo = m.iter().map(|c| c.i.min(c.j)).min().unwrap();
            let hi = m.iter().map(|c| c.i.max(c.j)).max().unwrap();
            if lo < end_atom {
                return self.shake_serial(xx, x);
            }
            end_atom = hi + 1;
            count += m.len();
            if count >= TASK {
                tasks.push((first, im + 1, end_atom));
                (first, count) = (im + 1, 0);
            }
        }
        if count > 0 {
            tasks.push((first, self.molecules.len(), end_atom));
        }
        let mut parts = Vec::with_capacity(tasks.len());
        let (mut rest, mut start) = (&mut x[..], 0);
        for &(m0, m1, end) in &tasks {
            let (head, tail) = rest.split_at_mut(3 * (end - start));
            parts.push((m0, m1, start, head));
            (rest, start) = (tail, end);
        }
        let nits: Result<Vec<usize>, String> = parts
            .into_par_iter()
            .map(|(m0, m1, start, xs)| {
                let mut ready = Vec::new();
                let mut total = 0;
                for m in &self.molecules[m0..m1] {
                    total += self.shake_molecule(m, xx, xs, start, &mut ready)?;
                }
                Ok(total)
            })
            .collect();
        Ok(nits?.into_iter().sum())
    }

    fn shake_serial(&self, xx: &[f64], x: &mut [f64]) -> Result<usize, String> {
        let mut ready = Vec::new();
        let mut total = 0;
        for m in &self.molecules {
            total += self.shake_molecule(m, xx, x, 0, &mut ready)?;
        }
        Ok(total)
    }

    /// One molecule's SHAKE iterations; `x` starts at atom `first`.
    fn shake_molecule(
        &self,
        m: &[Constraint],
        xx: &[f64],
        x: &mut [f64],
        first: usize,
        ready: &mut Vec<bool>,
    ) -> Result<usize, String> {
        if self.strict {
            self.shake_molecule_strict(m, xx, x, first)
        } else {
            self.shake_molecule_main(m, xx, x, first, ready)
        }
    }

    /// Q `dev`'s `shake` for one molecule ([`strict_molecule`]).
    fn shake_molecule_strict(
        &self,
        m: &[Constraint],
        xx: &[f64],
        x: &mut [f64],
        first: usize,
    ) -> Result<usize, String> {
        strict_molecule(m, &self.winv, xx, x, first)
    }

    /// Q main's `shake` for one molecule.
    fn shake_molecule_main(
        &self,
        m: &[Constraint],
        xx: &[f64],
        x: &mut [f64],
        first: usize,
        ready: &mut Vec<bool>,
    ) -> Result<usize, String> {
        ready.clear();
        ready.resize(m.len(), false);
        let mut nits = 0;
        loop {
            for (ic, c) in m.iter().enumerate() {
                if ready[ic] {
                    continue;
                }
                let (i3, j3) = (3 * c.i, 3 * c.j);
                let (a3, b3) = (i3 - 3 * first, j3 - 3 * first);
                let xij = [x[a3] - x[b3], x[a3 + 1] - x[b3 + 1], x[a3 + 2] - x[b3 + 2]];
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
                    x[a3 + k] += xxij[k] * corr * f64::from(wi);
                }
                for k in 0..3 {
                    x[b3 + k] -= xxij[k] * corr * f64::from(wj);
                }
            }
            nits += 1;
            if ready.iter().all(|&r| r) {
                return Ok(nits);
            }
            if nits >= SHAKE_MAX_ITER {
                return Err("shake failure".into());
            }
        }
    }
}

/// Q `dev`'s `shake` (`md.f90` at `74f4739c`, commit `8fd45975`) for one
/// group: the single strict SHAKE of rustFEP, used by the dynamics
/// under either input dialect ([`Shake::shake`]) and by FIRE
/// ([`shake_strict`]); docs/minimise-constraints.md (item D).
///
/// A sweep corrects every constraint outside the tolerance (and skips the
/// others); after a sweep that corrected anything, a check sweep accepts
/// the molecule only if every constraint is within tolerance at once.
/// Differences from Q main's rule: the tolerance is the double literal
/// `0.0001d0`, `winv(i)+winv(j)` is summed in f64, no correction is
/// applied in the pass that finds a constraint converged, and invalid
/// targets or inverse masses, non-finite bonds, a reference projection at
/// or below `1e-6·d0²` and corrections with `|corr·winv| > 1` stop the run.
/// `winv` is Q's default-`REAL` inverse mass (FIRE passes zero for frozen
/// Q-atoms); `x` starts at atom `first`, `xx` at atom 0. Returns the
/// molecule's iteration count.
pub fn strict_molecule(
    m: &[Constraint],
    winv: &[f32],
    xx: &[f64],
    x: &mut [f64],
    first: usize,
) -> Result<usize, String> {
    let fail = |reason: &str, c: &Constraint| {
        Err(format!(
            "Shake failed: {reason} (atoms {} {})",
            c.i + 1,
            c.j + 1
        ))
    };
    let mut nits = 0;
    loop {
        let mut corrected = false;
        for c in m {
            let (i3, j3) = (3 * c.i, 3 * c.j);
            let (a3, b3) = (i3 - 3 * first, j3 - 3 * first);
            let target2 = c.dist2;
            let inverse_mass_sum = f64::from(winv[c.i]) + f64::from(winv[c.j]);
            if !target2.is_finite()
                || target2 <= 0.0
                || !inverse_mass_sum.is_finite()
                || inverse_mass_sum <= 0.0
            {
                return fail("invalid target or inverse mass", c);
            }
            let xij = [x[a3] - x[b3], x[a3 + 1] - x[b3 + 1], x[a3 + 2] - x[b3 + 2]];
            let xij2 = xij[0] * xij[0] + xij[1] * xij[1] + xij[2] * xij[2];
            let diff = target2 - xij2;
            if !xij2.is_finite() || !diff.is_finite() {
                return fail("non-finite candidate bond", c);
            }
            if diff.abs() < STRICT_TOL * target2 {
                continue;
            }
            let xxij = [
                xx[i3] - xx[j3],
                xx[i3 + 1] - xx[j3 + 1],
                xx[i3 + 2] - xx[j3 + 2],
            ];
            let scp = xij[0] * xxij[0] + xij[1] * xxij[1] + xij[2] * xxij[2];
            if !scp.is_finite() || scp <= STRICT_MIN_PROJECTION * target2 {
                return fail("invalid reference projection", c);
            }
            let corr = diff / (2.0 * scp * inverse_mass_sum);
            let (wi, wj) = (f64::from(winv[c.i]), f64::from(winv[c.j]));
            if !corr.is_finite()
                || (corr * wi).abs() > STRICT_MAX_CORRECTION
                || (corr * wj).abs() > STRICT_MAX_CORRECTION
            {
                return fail("invalid or excessive correction", c);
            }
            for k in 0..3 {
                x[a3 + k] += xxij[k] * corr * wi;
            }
            for k in 0..3 {
                x[b3 + k] -= xxij[k] * corr * wj;
            }
            corrected = true;
        }
        nits += 1;
        if !corrected {
            return Ok(nits);
        }
        let converged = m.iter().all(|c| {
            let (a3, b3) = (3 * c.i - 3 * first, 3 * c.j - 3 * first);
            let xij = [x[a3] - x[b3], x[a3 + 1] - x[b3 + 1], x[a3 + 2] - x[b3 + 2]];
            let xij2 = xij[0] * xij[0] + xij[1] * xij[1] + xij[2] * xij[2];
            xij2.is_finite() && (c.dist2 - xij2).abs() < STRICT_TOL * c.dist2
        });
        if converged {
            return Ok(nits);
        }
        if nits >= SHAKE_MAX_ITER {
            return Err("shake failure after maximum iterations".into());
        }
    }
}

/// Q `dev`'s `shake` over constraint groups in Q's order (FIRE's SHAKE
/// set, which may hold empty groups): [`strict_molecule`] per group.
/// Returns Q's iteration count (total over groups, divided by their
/// number).
pub fn shake_strict<'a>(
    groups: impl IntoIterator<Item = &'a [Constraint]>,
    winv: &[f32],
    xx: &[f64],
    x: &mut [f64],
) -> Result<usize, String> {
    let (mut total, mut nmol) = (0usize, 0usize);
    for m in groups {
        nmol += 1;
        if !m.is_empty() {
            total += strict_molecule(m, winv, xx, x, 0)?;
        }
    }
    Ok(total.checked_div(nmol).unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The first O-H bond starts exactly at its target. Correcting H-H
    // moves H1, so that first check alone cannot certify convergence.
    #[test]
    fn legacy_water_rechecks_the_first_bond() {
        let water = Shake {
            nmol: 1,
            molecules: vec![vec![
                Constraint {
                    i: 0,
                    j: 1,
                    dist2: 1.0,
                },
                Constraint {
                    i: 0,
                    j: 2,
                    dist2: 1.0,
                },
                Constraint {
                    i: 1,
                    j: 2,
                    dist2: 2.0,
                },
            ]],
            winv: vec![1.0 / 16.0, 1.0, 1.0],
            removed_bonds: Vec::new(),
            cleared_angles: Vec::new(),
            ndegf: 6,
            ndegfree: 6,
            ndegf_solute: 0,
            ndegf_solvent: 6,
            ndegfree_solute: 0,
            ndegfree_solvent: 6,
            strict: ShakeOwners::main().strict,
        };
        let old = [0., 0., 0., 1., 0., 0., 0., 1., 0.];
        let mut trial = old;
        trial[7] += 0.08;
        let mut x = trial;
        water.shake(&old, &mut x).unwrap();
        for c in &water.molecules[0] {
            let d2: f64 = (0..3)
                .map(|k| (x[3 * c.i + k] - x[3 * c.j + k]).powi(2))
                .sum();
            let error = (d2 - c.dist2).abs() / c.dist2;
            assert!(
                error < 1e-4,
                "{c:?} relative squared-distance error {error:e}"
            );
        }
        for k in 0..3 {
            let centre = |r: &[f64]| (16. * r[k] + r[k + 3] + r[k + 6]) / 18.;
            assert!((centre(&x) - centre(&trial)).abs() < 1e-12);
        }
        trial[3] = 0.0;
        let err = water.shake(&old, &mut trial).unwrap_err();
        assert!(err.contains("invalid reference projection"), "{err}");
    }

    // Groups 0 and 1 are disjoint until the last constraint bridges
    // them. Solving each group once would leave both outer bonds wrong.
    #[test]
    fn coupled_groups_converge_together() {
        let bond = |i, j| Constraint { i, j, dist2: 1.0 };
        let groups = vec![
            vec![bond(0, 1)],
            vec![bond(2, 3)],
            vec![bond(4, 5)],
            vec![bond(1, 2)],
        ];
        let mut old = [0.0; 18];
        for i in 0..6 {
            old[3 * i] = i as f64;
        }
        let mut x = old;
        x[6] += 0.1;
        x[9] += 0.1;
        let groups = coupled_groups(groups, 6);
        for group in &groups {
            strict_molecule(group, &[1.0; 6], &old, &mut x, 0).unwrap();
        }
        for i in [0, 1, 2, 4] {
            let err = ((x[3 * i + 3] - x[3 * i]).powi(2) - 1.).abs();
            assert!(err < 1e-4, "{i}: error {err:e}");
        }
        assert_eq!(
            groups,
            [vec![bond(0, 1), bond(2, 3), bond(1, 2)], vec![bond(4, 5)]]
        );
    }

    /// Waters and five-atom chains (more molecules than the threading
    /// threshold) displaced at random: the molecule-parallel loop must give
    /// the serial bits and iteration total, for Q main's and the strict rule.
    #[test]
    fn threaded_path_is_bit_identical() {
        let mut seed = 987654321u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let (mut molecules, mut winv, mut xx) = (Vec::new(), Vec::new(), Vec::new());
        let mut atom = 0;
        for m in 0..400 {
            let base = [rnd() * 40.0, rnd() * 40.0, rnd() * 40.0];
            let n = if m % 3 == 0 { 5 } else { 3 };
            for a in 0..n {
                xx.extend([base[0] + a as f64, base[1] + 0.5 * (a % 2) as f64, base[2]]);
                winv.push(if a == 0 {
                    1.0 / 15.9994f32
                } else {
                    1.0 / 1.008f32
                });
            }
            let mut cs = Vec::new();
            for a in 1..n {
                cs.push((atom + a - 1, atom + a));
            }
            if n == 3 {
                cs.push((atom, atom + 2));
            }
            molecules.push(
                cs.into_iter()
                    .map(|(i, j)| {
                        let d2: f64 = (0..3)
                            .map(|k| (xx[3 * i + k] - xx[3 * j + k]).powi(2))
                            .sum();
                        Constraint { i, j, dist2: d2 }
                    })
                    .collect::<Vec<_>>(),
            );
            atom += n;
        }
        let x0: Vec<f64> = xx.iter().map(|v| v + 0.05 * (rnd() - 0.5)).collect();
        for strict in [false, true] {
            let shake = Shake {
                nmol: molecules.len(),
                molecules: molecules.clone(),
                winv: winv.clone(),
                removed_bonds: Vec::new(),
                cleared_angles: Vec::new(),
                ndegf: 0,
                ndegfree: 0,
                ndegf_solute: 0,
                ndegf_solvent: 0,
                ndegfree_solute: 0,
                ndegfree_solvent: 0,
                strict,
            };
            let (mut a, mut b) = (x0.clone(), x0.clone());
            let na = shake.shake_serial(&xx, &mut a).unwrap();
            let nb = shake.shake_par(&xx, &mut b).unwrap();
            assert_eq!(na, nb, "strict {strict}");
            assert!(na > shake.nmol, "strict {strict}: corrections expected");
            assert!(a.iter().zip(&b).all(|(u, v)| u.to_bits() == v.to_bits()));
        }
    }
}
