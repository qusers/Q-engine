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
//! - empty molecules are compacted.
//!
//! Shaken bonds leave the bonded terms (code −1), and the first angle
//! spanning each constraint is cleared. Degrees of freedom are Q's: `Ndegf
//! = 3 natom − constraints` and `Ndegfree = Ndegf − 3 nexats + exclshk`
//! (truncated).
//!
//! The iteration keeps Q main's arithmetic: `winv` is default `REAL` (and
//! `winv(i)+winv(j)` an f32 sum), the tolerance is the f32 literal
//! `0.0001`, and the correction is applied even in the pass that marks a
//! constraint converged.
//!
//! **Strict SHAKE** (Q `dev` `8fd45975`, used under `dev` rules): the
//! tolerance is the f64 `0.0001d0`, the inverse-mass sum is formed in f64, a
//! constraint already within tolerance is not corrected, and after every
//! sweep that corrected anything all constraints of the molecule are
//! rechecked; a molecule is accepted only when all hold at once. Invalid
//! targets, non-finite bonds, a reference projection `≤ 1e-6·d0²` and a
//! correction moving an atom by more than 1 Å stop the run.

use crate::fep::Fep;
use crate::topology::Topology;

const SHAKE_TOL: f32 = 0.0001;
const SHAKE_MAX_ITER: usize = 1000;
/// Q `dev`'s strict SHAKE (`shake_tol = 0.0001d0`, `shake_min_projection`,
/// `shake_max_correction_scale`).
const STRICT_TOL: f64 = 0.0001;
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
            strict: false,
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

impl Shake {
    pub fn new(
        top: &Topology,
        fep: Option<&Fep>,
        lambdas: &[f64],
        flags: ShakeFlags,
        excl: &[bool],
    ) -> Shake {
        Self::with_owners(top, fep, lambdas, flags, excl, ShakeOwners::main())
    }

    /// `init_shake` with Q `dev`'s solver ownership (see [`ShakeOwners`]).
    pub fn with_owners(
        top: &Topology,
        fep: Option<&Fep>,
        lambdas: &[f64],
        flags: ShakeFlags,
        excl: &[bool],
        owners: ShakeOwners,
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
        if let Some(f) = fep.filter(|_| owners.solute) {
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

    /// Q `dev`'s `shake` for one molecule (strict convergence).
    fn shake_molecule_strict(
        &self,
        m: &[Constraint],
        xx: &[f64],
        x: &mut [f64],
        first: usize,
    ) -> Result<usize, String> {
        let fail = |reason: &str| Err(format!("Shake failed: {reason}"));
        let mut nits = 0;
        loop {
            let mut corrected = false;
            for c in m {
                let (wi, wj) = (self.winv[c.i], self.winv[c.j]);
                if wi + wj == 0.0 {
                    continue;
                }
                let (i3, j3) = (3 * c.i, 3 * c.j);
                let (a3, b3) = (i3 - 3 * first, j3 - 3 * first);
                let target2 = c.dist2;
                let inverse_mass_sum = f64::from(wi) + f64::from(wj);
                if !target2.is_finite()
                    || target2 <= 0.0
                    || !inverse_mass_sum.is_finite()
                    || inverse_mass_sum <= 0.0
                {
                    return fail("invalid target or inverse mass");
                }
                let xij = [x[a3] - x[b3], x[a3 + 1] - x[b3 + 1], x[a3 + 2] - x[b3 + 2]];
                let xij2 = xij[0] * xij[0] + xij[1] * xij[1] + xij[2] * xij[2];
                let diff = target2 - xij2;
                if !xij2.is_finite() || !diff.is_finite() {
                    return fail("non-finite candidate bond");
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
                    return fail("invalid reference projection");
                }
                let corr = diff / (2.0 * scp * inverse_mass_sum);
                if !corr.is_finite()
                    || (corr * f64::from(wi)).abs() > STRICT_MAX_CORRECTION
                    || (corr * f64::from(wj)).abs() > STRICT_MAX_CORRECTION
                {
                    return fail("invalid or excessive correction");
                }
                for k in 0..3 {
                    x[a3 + k] += xxij[k] * corr * f64::from(wi);
                }
                for k in 0..3 {
                    x[b3 + k] -= xxij[k] * corr * f64::from(wj);
                }
                corrected = true;
            }
            nits += 1;
            if !corrected {
                return Ok(nits);
            }
            let converged = m.iter().all(|c| {
                if self.winv[c.i] + self.winv[c.j] == 0.0 {
                    return true;
                }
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

/// Q dev's SHAKE (`shake` in `md.f90` at `74f4739c2a`, commit `8fd45975`),
/// used only by the FIRE minimiser (`md/fire.rs`); the dynamics keep Q
/// main's [`Shake::shake`]. Per molecule, a sweep corrects every
/// constraint outside the tolerance (and skips the others), then a full
/// check sweep accepts the molecule only if every constraint is within
/// `SHAKE_TOL` at once. Differences from Q main's: the tolerance is the
/// double literal `0.0001d0`, `winv(i)+winv(j)` is summed in f64, no
/// correction is applied in the pass that finds a constraint converged,
/// and invalid targets, non-finite bonds, a reference projection at or
/// below `1e-6·d0²` and corrections with `|corr·winv| > 1` stop the run.
/// `groups` are the constraint molecules in Q's order. Returns Q's
/// iteration count (total over molecules, divided by their number).
pub fn shake_q_dev<'a>(
    groups: impl IntoIterator<Item = &'a [Constraint]>,
    winv: &[f32],
    xx: &[f64],
    x: &mut [f64],
) -> Result<usize, String> {
    const TOL: f64 = 0.0001;
    const MIN_PROJECTION: f64 = 1.0e-6;
    const MAX_CORRECTION: f64 = 1.0;
    let fail = |reason: &str, c: &Constraint| {
        Err(format!(
            "shake failure ({reason}, atoms {} {})",
            c.i + 1,
            c.j + 1
        ))
    };
    let bond = |x: &[f64], c: &Constraint| {
        let (i3, j3) = (3 * c.i, 3 * c.j);
        [x[i3] - x[j3], x[i3 + 1] - x[j3 + 1], x[i3 + 2] - x[j3 + 2]]
    };
    let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut total = 0usize;
    let mut nmol = 0usize;
    for m in groups {
        nmol += 1;
        if m.is_empty() {
            continue;
        }
        let mut nits = 0usize;
        loop {
            let mut corrected = false;
            for c in m {
                let target2 = c.dist2;
                let ims = f64::from(winv[c.i]) + f64::from(winv[c.j]);
                if !target2.is_finite() || target2 <= 0.0 || !ims.is_finite() || ims <= 0.0 {
                    return fail("invalid target or inverse mass", c);
                }
                let xij = bond(x, c);
                let xij2 = dot(&xij, &xij);
                let diff = target2 - xij2;
                if !xij2.is_finite() || !diff.is_finite() {
                    return fail("non-finite candidate bond", c);
                }
                if diff.abs() < TOL * target2 {
                    continue;
                }
                let xxij = bond(xx, c);
                let scp = dot(&xij, &xxij);
                if !scp.is_finite() || scp <= MIN_PROJECTION * target2 {
                    return fail("invalid reference projection", c);
                }
                let corr = diff / (2.0 * scp * ims);
                let (wi, wj) = (f64::from(winv[c.i]), f64::from(winv[c.j]));
                if !corr.is_finite()
                    || (corr * wi).abs() > MAX_CORRECTION
                    || (corr * wj).abs() > MAX_CORRECTION
                {
                    return fail("invalid or excessive correction", c);
                }
                let (i3, j3) = (3 * c.i, 3 * c.j);
                for k in 0..3 {
                    x[i3 + k] += xxij[k] * corr * wi;
                }
                for k in 0..3 {
                    x[j3 + k] -= xxij[k] * corr * wj;
                }
                corrected = true;
            }
            nits += 1;
            if !corrected {
                break;
            }
            let converged = m.iter().all(|c| {
                let xij = bond(x, c);
                let xij2 = dot(&xij, &xij);
                xij2.is_finite() && (c.dist2 - xij2).abs() < TOL * c.dist2
            });
            if converged {
                break;
            }
            if nits >= SHAKE_MAX_ITER {
                return Err("shake failure after maximum iterations".into());
            }
        }
        total += nits;
    }
    Ok(total.checked_div(nmol).unwrap_or(0))
}

#[cfg(test)]
mod tests {
    use super::*;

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
