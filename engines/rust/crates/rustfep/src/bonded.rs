//! Ordinary bonded terms (`md.f90`: `bond`, `angle`, `urey_bradley`,
//! `torsion`, `improper`, `improper2`, `pot_energy_bonds`), Q main `ebb00769`.
//!
//! In exact mode each routine repeats Q's arithmetic operation for operation: the same
//! association, f32 parameters promoted where Q promotes them (torsion and
//! improper libraries are default `REAL`; `rmult*fk` is an f32 product),
//! f32 literals (`1.e-12`, `-1.e12`, `acos(±1.0)`), and Q's loop order
//! (torsions and impropers run backwards). Energies and gradients therefore
//! match Q bit for bit on the reference fixtures.
//!
//! Q selects the improper form by force-field type, not by `imp_type`:
//! GROMOS uses harmonic impropers, AMBER periodic `improper2`, and CHARMM
//! harmonic impropers plus Urey–Bradley terms.
//!
//! [`BondedTerms::new`] prepares the term lists as qdyn does before
//! dynamics: the unit conversions of `md.f90::topology`, the removal of
//! terms redefined in the FEP file (`get_fep`), and `shrink_topology`, whose
//! swap-with-last removal sets the summation order.

use crate::fep::{Fep, PI_F32};
use crate::topology::{Dihedral, Topology};
use std::ops::Range;

pub const FF_GROMOS: i32 = 1;
pub const FF_AMBER: i32 = 2;
pub const FF_CHARMM: i32 = 3;

/// Q's `md` module `pi` (`4.0*atan(1.0)` in default `REAL`).
fn pi() -> f64 {
    f64::from(PI_F32)
}

fn deg2rad() -> f64 {
    pi() / 180.0
}

const SMALL: f32 = 1.0e-12;
const LARGE: f32 = 1.0e12;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondTerm {
    pub i: usize,
    pub j: usize,
    pub cod: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngleTerm {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub cod: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DihedralTerm {
    pub i: usize,
    pub j: usize,
    pub k: usize,
    pub l: usize,
    pub cod: i32,
}

/// Cache from the final, REAL-rounded phase, not its topology input.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Phase {
    radians: f32,
    sin: f64,
    cos: f64,
}

impl Phase {
    fn new(radians: f32) -> Self {
        let (sin, cos) = sin_cos(f64::from(radians));
        Self { radians, sin, cos }
    }

    fn matches(self, radians: f32) -> bool {
        // Parameters are public; a caller may have changed the phase.
        radians.is_finite() && radians.to_bits() == self.radians.to_bits()
    }
}

/// Torsion parameters after `topology`: `deltor` in radians and `paths`
/// inverted, both still default `REAL`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorsionParams {
    pub fk: f32,
    pub rmult: f32,
    pub deltor: f32,
    pub paths: f32,
    phase: Phase,
}

impl TorsionParams {
    /// From the converted Q parameters (phase in radians, inverted paths).
    pub fn new(fk: f32, rmult: f32, deltor: f32, paths: f32) -> Self {
        Self {
            fk,
            rmult,
            deltor,
            paths,
            phase: Phase::new(deltor),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImproperParams {
    pub fk: f32,
    pub imp0: f32,
    phase: Phase,
}

impl ImproperParams {
    /// From the converted Q parameters (phase in radians).
    pub fn new(fk: f32, imp0: f32) -> Self {
        Self {
            fk,
            imp0,
            phase: Phase::new(imp0),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngleParams {
    pub fk: f64,
    /// Radians.
    pub ang0: f64,
    pub ureyfk: f64,
    pub ureyr0: f64,
}

/// Bonded term lists and parameters, ready for evaluation. Atom indices are
/// 0-based; solute terms come first (`*_solute` counts).
#[derive(Debug, Clone, PartialEq)]
pub struct BondedTerms {
    pub ff_type: i32,
    pub bonds: Vec<BondTerm>,
    pub nbonds_solute: usize,
    pub bond_params: Vec<(f64, f64)>,
    pub angles: Vec<AngleTerm>,
    pub nangles_solute: usize,
    pub angle_params: Vec<AngleParams>,
    pub torsions: Vec<DihedralTerm>,
    pub ntors_solute: usize,
    /// True for each torsion in `torsions` whose four atoms are all Q atoms
    /// (REST2 scales these by `rest_scale`, QGPU PR #144).
    pub rest_torsions: Vec<bool>,
    pub torsion_params: Vec<TorsionParams>,
    pub impropers: Vec<DihedralTerm>,
    pub nimps_solute: usize,
    pub improper_params: Vec<ImproperParams>,
    /// Q branch `feature/softcore-charge-changing` (`1ba96fe8`, QGPU's
    /// singularity handling): angle cosines clamped at ±0.999 for the
    /// energy, and torsions/periodic impropers with |sin φ| < 1e-6 take the
    /// analytic limit of −dU/dφ / sin φ. Set for nonlinear soft-core runs
    /// only (they follow that branch); Q main otherwise.
    pub qgpu_singularity: bool,
}

/// `angle_cosine_limit`, `dihedral_sin_threshold` (Q branch).
const ANGLE_COSINE_LIMIT: f64 = 0.999;
const DIHEDRAL_SIN_THRESHOLD: f64 = 1.0e-6;

/// `shrink_topology`'s removal: swap with the last solute term, then the
/// last term, keeping solute terms first.
fn shrink<T: Copy>(list: &mut Vec<T>, solute: &mut usize, remove: impl Fn(&T) -> bool) {
    let mut i = 0;
    let mut n = list.len();
    while i < n {
        if remove(&list[i]) {
            if i < *solute {
                list[i] = list[*solute - 1];
                list[*solute - 1] = list[n - 1];
                *solute -= 1;
            } else {
                list[i] = list[n - 1];
            }
            n -= 1;
            continue;
        }
        i += 1;
    }
    list.truncate(n);
}

fn dihedrals(list: &[Dihedral]) -> Vec<DihedralTerm> {
    list.iter()
        .map(|t| DihedralTerm {
            i: t.i as usize - 1,
            j: t.j as usize - 1,
            k: t.k as usize - 1,
            l: t.l as usize - 1,
            cod: t.cod,
        })
        .collect()
}

impl BondedTerms {
    /// Prepare the bonded terms of `top` as qdyn does. `fep` removes terms
    /// redefined as Q terms. `exclude_bonded` with the topology's excluded
    /// atoms drops torsions and impropers whose four atoms are all excluded.
    pub fn new(top: &Topology, fep: Option<&Fep>, exclude_bonded: bool) -> BondedTerms {
        Self::with_shake(top, fep, exclude_bonded, &[], &[])
    }

    /// As [`BondedTerms::new`], with `init_shake`'s changes applied before
    /// `shrink_topology`: shaken bonds (0-based topology indices) are
    /// removed (code −1) and cleared angles get code 0.
    pub fn with_shake(
        top: &Topology,
        fep: Option<&Fep>,
        exclude_bonded: bool,
        shaken_bonds: &[usize],
        cleared_angles: &[usize],
    ) -> BondedTerms {
        let d2r = deg2rad();
        let mut bonds: Vec<BondTerm> = top
            .bonds
            .iter()
            .map(|b| BondTerm {
                i: b.i as usize - 1,
                j: b.j as usize - 1,
                cod: b.cod,
            })
            .collect();
        let mut angles: Vec<AngleTerm> = top
            .angles
            .iter()
            .map(|a| AngleTerm {
                i: a.i as usize - 1,
                j: a.j as usize - 1,
                k: a.k as usize - 1,
                cod: a.cod,
            })
            .collect();
        let mut torsions = dihedrals(&top.torsions);
        let mut impropers = dihedrals(&top.impropers);

        if let Some(f) = fep {
            let q = |a: i32| a as usize - 1;
            for b in &mut bonds {
                for t in &f.bonds {
                    let (i, j) = (q(t.atoms[0]), q(t.atoms[1]));
                    if (b.i == i && b.j == j) || (b.i == j && b.j == i) {
                        b.cod = 0;
                    }
                }
            }
            for a in &mut angles {
                for t in &f.angles {
                    let (i, j, k) = (q(t.atoms[0]), q(t.atoms[1]), q(t.atoms[2]));
                    if (a.i == i && a.j == j && a.k == k) || (a.i == k && a.j == j && a.k == i) {
                        a.cod = 0;
                    }
                }
            }
            for d in &mut torsions {
                for t in &f.torsions {
                    let (i, j, k, l) = (q(t.atoms[0]), q(t.atoms[1]), q(t.atoms[2]), q(t.atoms[3]));
                    let same = (d.i == i && d.j == j && d.k == k && d.l == l)
                        || (d.i == l && d.j == k && d.k == j && d.l == i);
                    if same && d.cod != 0 {
                        d.cod = 0;
                    }
                }
            }
            for d in &mut impropers {
                for t in &f.impropers {
                    let (i, j, k, l) = (q(t.atoms[0]), q(t.atoms[1]), q(t.atoms[2]), q(t.atoms[3]));
                    let same = if top.ff_type == FF_CHARMM {
                        (d.i == i || d.i == l || d.l == i || d.l == l)
                            && (d.j == i || d.j == j || d.j == k || d.j == l)
                            && (d.k == i || d.k == j || d.k == k || d.k == l)
                    } else {
                        (d.j == j && d.k == k) || (d.j == k && d.k == j)
                    };
                    if same && d.cod != 0 {
                        d.cod = 0;
                    }
                }
            }
        }

        for &b in shaken_bonds {
            bonds[b].cod = -1;
        }
        for &a in cleared_angles {
            angles[a].cod = 0;
        }

        let excl: &[bool] = match &top.boundary {
            crate::topology::Boundary::Sphere { excl, .. } => excl,
            crate::topology::Boundary::Periodic { .. } => &[],
        };
        let all_excluded = |t: &DihedralTerm| {
            exclude_bonded
                && [t.i, t.j, t.k, t.l]
                    .iter()
                    .all(|&a| excl.get(a).copied().unwrap_or(false))
        };
        let mut nbonds_solute = top.nbonds_solute as usize;
        let mut nangles_solute = top.nangles_solute as usize;
        let mut ntors_solute = top.ntors_solute as usize;
        let mut nimps_solute = top.nimps_solute as usize;
        shrink(&mut bonds, &mut nbonds_solute, |b| b.cod <= 0);
        shrink(&mut angles, &mut nangles_solute, |a| a.cod == 0);
        shrink(&mut torsions, &mut ntors_solute, |t| {
            all_excluded(t) || t.cod == 0
        });
        shrink(&mut impropers, &mut nimps_solute, |t| {
            all_excluded(t) || t.cod == 0
        });
        let mut is_q = vec![false; top.nat_pro];
        if let Some(f) = fep {
            for &a in &f.iqseq {
                if let Some(slot) = is_q.get_mut(a as usize - 1) {
                    *slot = true;
                }
            }
        }
        let rest_torsions = torsions
            .iter()
            .map(|t| is_q[t.i] && is_q[t.j] && is_q[t.k] && is_q[t.l])
            .collect();

        BondedTerms {
            ff_type: top.ff_type,
            qgpu_singularity: false,
            bonds,
            nbonds_solute,
            bond_params: top.bond_types.iter().map(|b| (b.fk, b.bnd0)).collect(),
            angles,
            nangles_solute,
            angle_params: top
                .angle_types
                .iter()
                .map(|a| AngleParams {
                    fk: a.fk,
                    ang0: d2r * a.ang0,
                    ureyfk: a.ureyfk,
                    ureyr0: a.ureyr0,
                })
                .collect(),
            torsions,
            ntors_solute,
            rest_torsions,
            torsion_params: top
                .torsion_types
                .iter()
                .map(|t| {
                    let deltor = (d2r * f64::from(t.deltor)) as f32;
                    TorsionParams::new(t.fk, t.rmult, deltor, 1.0f32 / t.paths)
                })
                .collect(),
            impropers,
            nimps_solute,
            improper_params: top
                .improper_types
                .iter()
                .map(|t| {
                    let imp0 = (d2r * f64::from(t.imp0)) as f32;
                    ImproperParams::new(t.fk, imp0)
                })
                .collect(),
        }
    }

    /// `bond(istart, iend)` over `range` (0-based, half-open).
    pub fn bond(&self, range: Range<usize>, x: &[f64], d: &mut [f64]) -> f64 {
        let mut e = 0.0;
        for b in &self.bonds[range] {
            let (fk, bnd0) = self.bond_params[b.cod as usize - 1];
            let (i3, j3) = (3 * b.i, 3 * b.j);
            let r = [x[j3] - x[i3], x[j3 + 1] - x[i3 + 1], x[j3 + 2] - x[i3 + 2]];
            let len = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            let db = len - bnd0;
            e += 0.5 * fk * (db * db);
            let dv = fk * db / len;
            for c in 0..3 {
                d[j3 + c] += r[c] * dv;
            }
            for c in 0..3 {
                d[i3 + c] -= r[c] * dv;
            }
        }
        e
    }

    /// `angle(istart, iend)` over `range`.
    pub fn angle(&self, range: Range<usize>, x: &[f64], d: &mut [f64]) -> f64 {
        self.angle_mode::<false>(range, x, d)
    }

    pub(crate) fn angle_mode<const FAST: bool>(
        &self,
        range: Range<usize>,
        x: &[f64],
        d: &mut [f64],
    ) -> f64 {
        let mut e = 0.0;
        for a in &self.angles[range] {
            let p = self.angle_params[a.cod as usize - 1];
            let (i3, j3, k3) = (3 * a.i, 3 * a.j, 3 * a.k);
            let rji = [x[i3] - x[j3], x[i3 + 1] - x[j3 + 1], x[i3 + 2] - x[j3 + 2]];
            let rjk = [x[k3] - x[j3], x[k3 + 1] - x[j3 + 1], x[k3 + 2] - x[j3 + 2]];
            let bji2inv = 1.0 / (rji[0] * rji[0] + rji[1] * rji[1] + rji[2] * rji[2]);
            let bjk2inv = 1.0 / (rjk[0] * rjk[0] + rjk[1] * rjk[1] + rjk[2] * rjk[2]);
            let bjiinv = bji2inv.sqrt();
            let bjkinv = bjk2inv.sqrt();
            let mut scp = rji[0] * rjk[0] + rji[1] * rjk[1] + rji[2] * rjk[2];
            scp = scp * bjiinv * bjkinv;
            let scp_force = scp;
            let limit = if self.qgpu_singularity {
                ANGLE_COSINE_LIMIT
            } else {
                1.0
            };
            scp = scp.clamp(-limit, limit);
            let angv = scp.acos();
            let da = angv - p.ang0;
            e += 0.5 * p.fk * (da * da);
            let dv = p.fk * da;
            let s = if FAST { sine_abs(scp) } else { angv.sin() };
            let (f1, scp) = if self.qgpu_singularity {
                (-1.0 / s, scp_force)
            } else if s.abs() < f64::from(SMALL) {
                (-f64::from(LARGE), scp)
            } else {
                (-1.0 / s, scp)
            };
            let mut di = [0.0; 3];
            let mut dk = [0.0; 3];
            for c in 0..3 {
                di[c] = f1 * (rjk[c] * bjiinv * bjkinv - scp * rji[c] * bji2inv);
            }
            for c in 0..3 {
                dk[c] = f1 * (rji[c] * bjiinv * bjkinv - scp * rjk[c] * bjk2inv);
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
        }
        e
    }

    /// `urey_bradley(istart, iend)` over `range` (CHARMM only).
    pub fn urey_bradley(&self, range: Range<usize>, x: &[f64], d: &mut [f64]) -> f64 {
        let mut e = 0.0;
        for a in &self.angles[range] {
            let p = self.angle_params[a.cod as usize - 1];
            if p.ureyfk > 0.0 {
                let (i3, k3) = (3 * a.i, 3 * a.k);
                let r = [x[k3] - x[i3], x[k3 + 1] - x[i3 + 1], x[k3 + 2] - x[i3 + 2]];
                let dik = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                let ru = dik - p.ureyr0;
                e += p.ureyfk * (ru * ru);
                let du = 2.0 * p.ureyfk * ru / dik;
                for c in 0..3 {
                    d[k3 + c] += du * r[c];
                }
                for c in 0..3 {
                    d[i3 + c] -= du * r[c];
                }
            }
        }
        e
    }

    /// `torsion(istart, iend)` over `range` (evaluated last to first).
    ///
    /// Two shortcuts that keep every bit of the result
    /// (docs/perf-torsion.md): a term on the same four atoms as the term
    /// evaluated just before it (another multiplicity of the same
    /// dihedral) reuses that term's geometry and gradient factors, and a
    /// term with a zero force constant is skipped (it adds `+0.0` to the
    /// energy and `±0.0` to gradient sums that are never `-0.0`).
    pub fn torsion(&self, range: Range<usize>, x: &[f64], d: &mut [f64]) -> f64 {
        self.torsion_mode::<false>(range, x, d)
    }

    pub(crate) fn torsion_mode<const FAST: bool>(
        &self,
        range: Range<usize>,
        x: &[f64],
        d: &mut [f64],
    ) -> f64 {
        let mut e = 0.0;
        // The last evaluated term's atoms, geometry and, in Q main's
        // form, the factors of `dv` in the gradient.
        let mut last = None::<(DihedralKey, Geometry, [f64; 12])>;
        for t in self.torsions[range].iter().rev() {
            let p = self.torsion_params[t.cod as usize - 1];
            if p.fk == 0.0 {
                continue;
            }
            let algebraic = FAST
                && (1.0..=6.0).contains(&p.rmult)
                && p.rmult == p.rmult.round()
                && p.phase.matches(p.deltor)
                && p.fk.is_finite()
                && p.paths.is_finite();
            let key = ([t.i, t.j, t.k, t.l], algebraic);
            if last.as_ref().is_none_or(|(a, _, _)| *a != key) {
                let g = Geometry::new(t, x, true, algebraic);
                let dp = if self.qgpu_singularity {
                    [0.0; 12]
                } else {
                    g.factors(true)
                };
                last = Some((key, g, dp));
            }
            let (_, g, dp) = last.as_ref().unwrap();
            let (rmult, fk, deltor, paths) = (
                f64::from(p.rmult),
                f64::from(p.fk),
                f64::from(p.deltor),
                f64::from(p.paths),
            );
            let (sin, cos) = g.periodic(rmult, deltor, &p.phase);
            e += fk * (1.0 + cos) * paths;
            let dv = -(f64::from(p.rmult * p.fk) * sin * paths);
            if self.qgpu_singularity {
                // fk*rmult**2*paths in default REAL, then *cos(arg)/limit.
                let k = f64::from(p.fk * (p.rmult * p.rmult) * p.paths);
                g.apply_limit(t, dv, |c| k * cos / c, d, true);
            } else {
                Geometry::add_factors(t, dv, dp, d);
            }
        }
        e
    }

    /// REST2-aware [`Self::torsion_mode`]: returns `(torsion_energy, raw_rest_tor)`.
    ///
    /// At `rest == 1.0 && !track_rest_tor` this delegates straight to
    /// [`Self::torsion_mode`] with zero extra arithmetic (N0 bit-identity).
    /// When `rest == 1.0 && track_rest_tor`, `torsion_energy` keeps the exact
    /// unscaled summation order while `raw_rest_tor` records the 4-Q subset for
    /// foreign REST work. When `rest != 1.0`, 4-Q torsions scale their gradient
    /// by `rest` and contribute `rest * raw_rest_tor` to `torsion_energy`.
    pub(crate) fn torsion_mode_rest<const FAST: bool>(
        &self,
        range: Range<usize>,
        x: &[f64],
        d: &mut [f64],
        rest: f64,
        track_rest_tor: bool,
    ) -> (f64, f64) {
        if rest == 1.0 && !track_rest_tor {
            return (self.torsion_mode::<FAST>(range, x, d), 0.0);
        }
        let mut e_other = 0.0;
        let mut e_rest = 0.0;
        let mut e_all = 0.0;
        let mut last = None::<(DihedralKey, Geometry, [f64; 12])>;
        for idx in range.rev() {
            let t = &self.torsions[idx];
            let p = self.torsion_params[t.cod as usize - 1];
            if p.fk == 0.0 {
                continue;
            }
            let algebraic = FAST
                && (1.0..=6.0).contains(&p.rmult)
                && p.rmult == p.rmult.round()
                && p.phase.matches(p.deltor)
                && p.fk.is_finite()
                && p.paths.is_finite();
            let key = ([t.i, t.j, t.k, t.l], algebraic);
            if last.as_ref().is_none_or(|(a, _, _)| *a != key) {
                let g = Geometry::new(t, x, true, algebraic);
                let dp = if self.qgpu_singularity {
                    [0.0; 12]
                } else {
                    g.factors(true)
                };
                last = Some((key, g, dp));
            }
            let (_, g, dp) = last.as_ref().unwrap();
            let (rmult, fk, deltor, paths) = (
                f64::from(p.rmult),
                f64::from(p.fk),
                f64::from(p.deltor),
                f64::from(p.paths),
            );
            let (sin, cos) = g.periodic(rmult, deltor, &p.phase);
            let term_e = fk * (1.0 + cos) * paths;
            let is_rest = self.rest_torsions.get(idx).copied().unwrap_or(false);
            if rest == 1.0 {
                e_all += term_e;
                if is_rest {
                    e_rest += term_e;
                }
            } else if is_rest {
                e_rest += term_e;
            } else {
                e_other += term_e;
            }
            let scale = if is_rest { rest } else { 1.0 };
            let dv = -(f64::from(p.rmult * p.fk) * sin * paths) * scale;
            if self.qgpu_singularity {
                let k = f64::from(p.fk * (p.rmult * p.rmult) * p.paths) * scale;
                g.apply_limit(t, dv, |c| k * cos / c, d, true);
            } else {
                Geometry::add_factors(t, dv, dp, d);
            }
        }
        if rest == 1.0 {
            (e_all, e_rest)
        } else {
            (e_other + rest * e_rest, e_rest)
        }
    }

    /// `improper` (harmonic) or `improper2` (periodic) over `range`, chosen
    /// by force-field type as in `pot_energy_bonds`.
    pub fn improper(&self, range: Range<usize>, x: &[f64], d: &mut [f64]) -> f64 {
        self.improper_mode::<false>(range, x, d)
    }

    pub(crate) fn improper_mode<const FAST: bool>(
        &self,
        range: Range<usize>,
        x: &[f64],
        d: &mut [f64],
    ) -> f64 {
        let periodic = self.ff_type == FF_AMBER;
        let mut e = 0.0;
        for t in self.impropers[range].iter().rev() {
            let p = self.improper_params[t.cod as usize - 1];
            let algebraic = FAST && p.phase.matches(p.imp0) && p.fk.is_finite();
            let g = Geometry::new(t, x, false, algebraic);
            let (fk, imp0) = (f64::from(p.fk), f64::from(p.imp0));
            let dv = if periodic {
                let (sin, cos) = g.periodic(2.0, imp0, &p.phase);
                e += fk * (1.0 + cos);
                let dv = -(f64::from(2.0 * p.fk) * sin);
                if self.qgpu_singularity {
                    g.apply_limit(t, dv, |c| 4.0 * fk * cos / c, d, false);
                    continue;
                }
                dv
            } else {
                let mut arg = g.phi() - imp0;
                let two_pi = 2.0 * pi();
                arg -= two_pi * (arg / two_pi).round();
                let dv = fk * arg;
                e += 0.5 * dv * arg;
                dv
            };
            g.apply(t, dv, d, false);
        }
        e
    }

    /// `pot_energy_bonds` for solute (`solvent = false`) or solvent terms:
    /// `(bond, angle [+ Urey–Bradley], torsion, improper)`.
    pub fn energies(&self, solvent: bool, x: &[f64], d: &mut [f64]) -> [f64; 4] {
        let pick = |n_solute: usize, n: usize| if solvent { n_solute..n } else { 0..n_solute };
        let b = self.bond(pick(self.nbonds_solute, self.bonds.len()), x, d);
        let ar = pick(self.nangles_solute, self.angles.len());
        let mut a = self.angle(ar.clone(), x, d);
        if self.ff_type == FF_CHARMM {
            a += self.urey_bradley(ar, x, d);
        }
        let t = self.torsion(pick(self.ntors_solute, self.torsions.len()), x, d);
        let i = self.improper(pick(self.nimps_solute, self.impropers.len()), x, d);
        [b, a, t, i]
    }
}

fn sine_abs(c: f64) -> f64 {
    ((1.0 - c) * (1.0 + c)).sqrt()
}

type DihedralKey = ([usize; 4], bool);

enum Azimuth {
    Libm(f64),
    Algebraic { sin: f64, negative: bool },
}

/// Shared dihedral geometry of `torsion`, `improper` and `improper2`.
struct Geometry {
    rji: [f64; 3],
    rjk: [f64; 3],
    rkl: [f64; 3],
    rnj: [f64; 3],
    rnk: [f64; 3],
    bjinv: f64,
    bkinv: f64,
    bj2inv: f64,
    bk2inv: f64,
    scp: f64,
    azimuth: Azimuth,
}

impl Geometry {
    /// `torsion_form` selects the torsion routine's special cases (f32
    /// `acos(±1.0)` when clamping).
    fn new(t: &DihedralTerm, x: &[f64], torsion_form: bool, algebraic: bool) -> Geometry {
        let at = |a: usize, c: usize| x[3 * a + c];
        let rji = [
            at(t.i, 0) - at(t.j, 0),
            at(t.i, 1) - at(t.j, 1),
            at(t.i, 2) - at(t.j, 2),
        ];
        let rjk = [
            at(t.k, 0) - at(t.j, 0),
            at(t.k, 1) - at(t.j, 1),
            at(t.k, 2) - at(t.j, 2),
        ];
        let rkl = [
            at(t.l, 0) - at(t.k, 0),
            at(t.l, 1) - at(t.k, 1),
            at(t.l, 2) - at(t.k, 2),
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
        let bj2inv = 1.0 / (rnj[0] * rnj[0] + rnj[1] * rnj[1] + rnj[2] * rnj[2]);
        let bk2inv = 1.0 / (rnk[0] * rnk[0] + rnk[1] * rnk[1] + rnk[2] * rnk[2]);
        let bjinv = bj2inv.sqrt();
        let bkinv = bk2inv.sqrt();
        let mut scp = (rnj[0] * rnk[0] + rnj[1] * rnk[1] + rnj[2] * rnk[2]) * (bjinv * bkinv);
        let sign = rjk[0] * (rnj[1] * rnk[2] - rnj[2] * rnk[1])
            + rjk[1] * (rnj[2] * rnk[0] - rnj[0] * rnk[2])
            + rjk[2] * (rnj[0] * rnk[1] - rnj[1] * rnk[0]);
        let negative = sign < 0.0;
        let signed = |v: f64| if negative { -v } else { v };
        // Endpoints too stay on libm: sin(f64::PI) is not exactly zero.
        let azimuth = if algebraic && scp.abs() < 1.0 && sign.is_finite() && sign != 0.0 {
            Azimuth::Algebraic {
                sin: signed(sine_abs(scp)),
                negative,
            }
        } else {
            let phi = if scp > 1.0 {
                scp = 1.0;
                if torsion_form {
                    f64::from(1.0f32.acos())
                } else {
                    1.0f64.acos()
                }
            } else if scp < -1.0 {
                scp = -1.0;
                if torsion_form {
                    f64::from((-1.0f32).acos())
                } else {
                    (-1.0f64).acos()
                }
            } else {
                scp.acos()
            };
            Azimuth::Libm(signed(phi))
        };
        Geometry {
            rji,
            rjk,
            rkl,
            rnj,
            rnk,
            bjinv,
            bkinv,
            bj2inv,
            bk2inv,
            scp,
            azimuth,
        }
    }

    fn phi(&self) -> f64 {
        match self.azimuth {
            Azimuth::Libm(phi) => phi,
            Azimuth::Algebraic { negative: true, .. } => -self.scp.acos(),
            Azimuth::Algebraic { .. } => self.scp.acos(),
        }
    }

    fn periodic(&self, n: f64, delta: f64, phase: &Phase) -> (f64, f64) {
        match self.azimuth {
            Azimuth::Libm(phi) => sin_cos(n * phi - delta),
            Azimuth::Algebraic { sin, .. } => {
                let c = self.scp;
                let (mut sn, mut cn) = (sin, c);
                for _ in 1..n as u8 {
                    (sn, cn) = (sn * c + cn * sin, cn * c - sn * sin);
                }
                (
                    sn * phase.cos - cn * phase.sin,
                    cn * phase.cos + sn * phase.sin,
                )
            }
        }
    }

    /// The bracket of `di`, `dl` (before any `-1/sin φ` factor).
    fn brackets(&self, c: usize, torsion_form: bool) -> (f64, f64) {
        let (rnj, rnk) = (self.rnj, self.rnk);
        let (bjinv, bkinv, bj2inv, bk2inv, scp) =
            (self.bjinv, self.bkinv, self.bj2inv, self.bk2inv, self.scp);
        if torsion_form {
            (
                rnk[c] * (bjinv * bkinv) - scp * rnj[c] * bj2inv,
                rnj[c] * (bjinv * bkinv) - scp * rnk[c] * bk2inv,
            )
        } else {
            (
                rnk[c] * bjinv * bkinv - scp * rnj[c] * bj2inv,
                rnj[c] * bjinv * bkinv - scp * rnk[c] * bk2inv,
            )
        }
    }

    /// Add `dv * dphi/dx` to the gradient. `torsion_form` uses the torsion
    /// routine's grouping `rnk*(bjinv*bkinv)`; the improper routines use
    /// `rnk*bjinv*bkinv`.
    fn apply(&self, t: &DihedralTerm, dv: f64, d: &mut [f64], torsion_form: bool) {
        Self::add_factors(t, dv, &self.factors(torsion_form), d);
    }

    /// The factors of `dv` in the gradient of the four atoms (Q main's
    /// form, with `-1/sin φ`): they depend on the geometry only.
    fn factors(&self, torsion_form: bool) -> [f64; 12] {
        let s = match self.azimuth {
            Azimuth::Libm(phi) => phi.sin(),
            Azimuth::Algebraic { sin, .. } => sin,
        };
        let s = if s.abs() < f64::from(SMALL) {
            f64::from(SMALL)
        } else {
            s
        };
        let f1 = -1.0 / s;
        let mut di = [0.0; 3];
        let mut dl = [0.0; 3];
        for c in 0..3 {
            let (a, b) = self.brackets(c, torsion_form);
            di[c] = f1 * a;
            dl[c] = f1 * b;
        }
        self.cross(di, dl)
    }

    /// Q branch (QGPU) form: `force = −dv/sin φ`, or `limit(±1)` (the
    /// analytic limit with `cos φ → ±1`) when |sin φ| < 1e-6; the brackets
    /// carry no `1/sin φ` factor.
    fn apply_limit(
        &self,
        t: &DihedralTerm,
        dv: f64,
        limit: impl Fn(f64) -> f64,
        d: &mut [f64],
        torsion_form: bool,
    ) {
        // Keep QGPU's decision and denominator on libm even in fast mode.
        let s = self.phi().sin();
        let force = if s.abs() < DIHEDRAL_SIN_THRESHOLD {
            limit(if self.scp < 0.0 { -1.0 } else { 1.0 })
        } else {
            -dv / s
        };
        let mut di = [0.0; 3];
        let mut dl = [0.0; 3];
        for c in 0..3 {
            (di[c], dl[c]) = self.brackets(c, torsion_form);
        }
        self.add(t, force, di, dl, d);
    }

    fn add(&self, t: &DihedralTerm, dv: f64, di: [f64; 3], dl: [f64; 3], d: &mut [f64]) {
        Self::add_factors(t, dv, &self.cross(di, dl), d);
    }

    /// `dphi/dx` of the four atoms from `di` and `dl`.
    fn cross(&self, di: [f64; 3], dl: [f64; 3]) -> [f64; 12] {
        let (rji, rjk, rkl) = (self.rji, self.rjk, self.rkl);
        let rki = [rji[0] - rjk[0], rji[1] - rjk[1], rji[2] - rjk[2]];
        let rlj = [-rjk[0] - rkl[0], -rjk[1] - rkl[1], -rjk[2] - rkl[2]];
        [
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
        ]
    }

    fn add_factors(t: &DihedralTerm, dv: f64, dp: &[f64; 12], d: &mut [f64]) {
        for (n, atom) in [t.i, t.j, t.k, t.l].into_iter().enumerate() {
            for c in 0..3 {
                d[3 * atom + c] += dv * dp[3 * n + c];
            }
        }
    }
}

/// `(sin x, cos x)` as two separate libm calls, as Q's binary computes
/// them. gfortran combines Q's `cos(arg)` and `sin(arg)` into `cexp(i·arg)`,
/// which on macOS equals `sin` and `cos` exactly. LLVM may instead merge
/// the pair into `__sincos_stret`, whose sine differs in the last bit for
/// about 0.07% of arguments, and does so only at some inlined call sites.
/// `black_box` on one argument keeps the calls separate.
#[inline]
pub(crate) fn sin_cos(x: f64) -> (f64, f64) {
    (std::hint::black_box(x).sin(), x.cos())
}

#[cfg(test)]
mod trig_tests;
