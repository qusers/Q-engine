//! Input restraints (`md.f90::p_restrain`; sphere), Q main `ebb00769`:
//! sequence (to topology positions, geometric centre or mass centre), atom,
//! distance (flat-bottomed), angle and wall restraints.
//!
//! Q's bookkeeping is kept: restraints with `ipsi = 0` add their energy to
//! every state's `EQ%restraint` (or to `E%restraint%protein` without
//! states) at full weight; state-specific ones go to that state, and their
//! gradient is weighted by its λ. Sequence and wall restraints always go to
//! `E%restraint%protein`. Unlike Q, differentiate the centre displacement
//! with respect to each selected atom (docs/sequence-centre.md).

use crate::input::{DistanceAtoms, QdynInput};
use crate::topology::{Boundary, Topology};

#[derive(Debug, Clone, Default)]
struct Terms {
    seq: Vec<(usize, usize, f64, bool, i32)>,
    pos: Vec<(usize, [f64; 3], [f64; 3], usize)>,
    dist: Vec<(usize, usize, f64, f64, f64, usize)>,
    angle: Vec<(usize, usize, usize, f64, f64, usize)>,
    wall: Vec<(usize, usize, f64, f64, f64, f64, bool)>,
}

#[derive(Debug, Clone)]
pub struct InputRestraints {
    terms: Terms,
    heavy: Vec<bool>,
    mass: Vec<f64>,
    xtop: Vec<f64>,
    xwcent: [f64; 3],
}

/// `E%restraint%protein` and the per-state `EQ%restraint` contributions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RestraintEnergies {
    pub protein: f64,
    pub states: Vec<f64>,
}

fn atom_index(top: &Topology, kind: &str, i: i32) -> Result<usize, String> {
    if i < 1 || i as usize > top.nat_pro {
        return Err(format!(
            "{kind} restraint: atom {i} outside 1..={}",
            top.nat_pro
        ));
    }
    Ok(i as usize - 1)
}

/// `get_atom_from_resnum_atnum` (0-based result). Either endpoint can
/// still be an absolute number when the other is a residue:atom label.
fn distance_atom(top: &Topology, text: &str) -> Result<usize, String> {
    let invalid = |_| format!("distance restraint: invalid atom {text:?}");
    let Some((r, a)) = text.split_once(':') else {
        return atom_index(top, "distance", text.trim().parse().map_err(invalid)?);
    };
    let r: usize = r.trim().parse().map_err(invalid)?;
    let a: usize = a.trim().parse().map_err(invalid)?;
    if r < 1 || r > top.residues.len() {
        return Err(format!("distance restraint: no residue {r}"));
    }
    let start = top.residues[r - 1].start as usize;
    let end = top
        .residues
        .get(r)
        .map_or(top.nat_pro + 1, |n| n.start as usize);
    if start == 0 || a == 0 || a > end.min(top.nat_pro + 1).saturating_sub(start) {
        return Err(format!("distance restraint: no atom {a} in residue {r}"));
    }
    Ok(start + a - 2)
}

impl Terms {
    fn resolve(top: &Topology, inp: &QdynInput) -> Result<Self, String> {
        let state = |kind: &str, p: i32| {
            if p < 0 || p as usize > inp.lambdas.len() {
                return Err(format!(
                    "{kind} restraint: ipsi {p} outside 0..={}",
                    inp.lambdas.len()
                ));
            }
            Ok(p as usize)
        };
        let mut terms = Self::default();
        for r in &inp.sequence_restraints {
            terms.seq.push((
                atom_index(top, "sequence", r.i)?,
                atom_index(top, "sequence", r.j)?,
                r.fk,
                r.ih == 1,
                r.to_center,
            ));
        }
        for r in &inp.atom_restraints {
            terms.pos.push((
                atom_index(top, "atom", r.i)?,
                r.x,
                r.fk,
                state("atom", r.ipsi)?,
            ));
        }
        for r in &inp.distance_restraints {
            let (i, j) = match &r.atoms {
                DistanceAtoms::Numbers(i, j) => (
                    atom_index(top, "distance", *i)?,
                    atom_index(top, "distance", *j)?,
                ),
                DistanceAtoms::Text(i, j) => (distance_atom(top, i)?, distance_atom(top, j)?),
            };
            terms
                .dist
                .push((i, j, r.d1, r.d2, r.fk, state("distance", r.ipsi)?));
        }
        for r in &inp.angle_restraints {
            terms.angle.push((
                atom_index(top, "angle", r.i)?,
                atom_index(top, "angle", r.j)?,
                atom_index(top, "angle", r.k)?,
                r.ang,
                r.fk,
                state("angle", r.ipsi)?,
            ));
        }
        for r in inp.wall_restraints.iter().flatten() {
            terms.wall.push((
                atom_index(top, "wall", r.i)?,
                atom_index(top, "wall", r.j)?,
                r.d,
                r.fk,
                r.a_morse,
                r.d_morse,
                r.ih == 1,
            ));
        }
        Ok(terms)
    }
}

impl InputRestraints {
    /// Check a proposed input before replacing a live engine's settings,
    /// without copying the topology coordinates or masses.
    pub fn validate(top: &Topology, inp: &QdynInput) -> Result<(), String> {
        Terms::resolve(top, inp).map(drop)
    }

    /// With the topology's unmodified masses; runs use [`Self::with_masses`]
    /// with `System`'s (possibly HMR) masses.
    pub fn new(top: &Topology, inp: &QdynInput) -> Result<InputRestraints, String> {
        Self::with_masses(top, inp, &crate::hmr::raw_masses(top))
    }

    /// [`Self::new`] with explicit per-atom `masses` (raw or HMR).
    pub fn with_masses(
        top: &Topology,
        inp: &QdynInput,
        masses: &[f64],
    ) -> Result<InputRestraints, String> {
        let xwcent = match &top.boundary {
            Boundary::Sphere { xwcent, .. } => *xwcent,
            Boundary::Periodic { .. } => [0.0; 3],
        };
        Ok(InputRestraints {
            terms: Terms::resolve(top, inp)?,
            heavy: top.heavy.clone(),
            mass: masses.to_vec(),
            xtop: top.xtop.clone(),
            xwcent,
        })
    }

    /// Selected atoms and their unnormalised weights, shared by the CPU
    /// energy/gradient and the Metal centre kernel's input table.
    pub(crate) fn centre_members(
        &self,
        a: usize,
        b: usize,
        ih: bool,
        mode: i32,
    ) -> impl Iterator<Item = (usize, f64)> + Clone + '_ {
        debug_assert!(matches!(mode, 1 | 2));
        (a..=b)
            .filter(move |&i| self.heavy[i] || ih)
            .map(move |i| (i, if mode == 1 { 1.0 } else { self.mass[i] }))
    }

    /// The original Metal path excludes centres. The extended path
    /// dispatches them through `aux_seq_center`.
    pub(crate) fn gpu_covered(&self) -> bool {
        !self
            .terms
            .seq
            .iter()
            .any(|&(_, _, _, _, mode)| mode == 1 || mode == 2)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn seq(&self) -> &[(usize, usize, f64, bool, i32)] {
        &self.terms.seq
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn pos(&self) -> &[(usize, [f64; 3], [f64; 3], usize)] {
        &self.terms.pos
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn dist(&self) -> &[(usize, usize, f64, f64, f64, usize)] {
        &self.terms.dist
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn angle(&self) -> &[(usize, usize, usize, f64, f64, usize)] {
        &self.terms.angle
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn wall(&self) -> &[(usize, usize, f64, f64, f64, f64, bool)] {
        &self.terms.wall
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn heavy(&self) -> &[bool] {
        &self.heavy
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn mass(&self) -> &[f64] {
        &self.mass
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn xtop(&self) -> &[f64] {
        &self.xtop
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn xwcent(&self) -> [f64; 3] {
        self.xwcent
    }

    /// `p_restrain` (sphere): energies, gradient added to `d`.
    pub fn energy(&self, lambdas: &[f64], x: &[f64], d: &mut [f64]) -> RestraintEnergies {
        let mut e = RestraintEnergies {
            protein: 0.0,
            states: vec![0.0; lambdas.len()],
        };
        let book = |e: &mut RestraintEnergies, s: usize, v: f64| {
            if s == 0 {
                for st in &mut e.states {
                    *st += v;
                }
                if lambdas.is_empty() {
                    e.protein += v;
                }
            } else {
                e.states[s - 1] += v;
            }
        };
        let wgt = |s: usize| if s == 0 { 1.0 } else { lambdas[s - 1] };
        for &(a, b, fk, ih, mode) in &self.terms.seq {
            let pick = |i: usize| self.heavy[i] || ih;
            match mode {
                1 | 2 => {
                    let mut dr = [0.0; 3];
                    let members = self.centre_members(a, b, ih, mode);
                    let mut div = 0.0;
                    for (i, weight) in members.clone() {
                        div += weight;
                        for (k, component) in dr.iter_mut().enumerate() {
                            let j = 3 * i + k;
                            if mode == 1 {
                                // Retain Q's rounding order: (dr + x) - xtop.
                                *component = *component + x[j] - self.xtop[j];
                            } else {
                                *component += (x[j] - self.xtop[j]) * weight;
                            }
                        }
                    }
                    if div > 0.0 {
                        dr = dr.map(|v| v / div);
                        let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                        e.protein += 0.5 * fk * r2;
                        for (i, weight) in members {
                            let fraction = weight / div;
                            for k in 0..3 {
                                d[3 * i + k] += fk * dr[k] * fraction;
                            }
                        }
                    }
                }
                _ => {
                    for i in a..=b {
                        if pick(i) {
                            let dr = [
                                x[3 * i] - self.xtop[3 * i],
                                x[3 * i + 1] - self.xtop[3 * i + 1],
                                x[3 * i + 2] - self.xtop[3 * i + 2],
                            ];
                            let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                            e.protein += 0.5 * fk * r2;
                            for k in 0..3 {
                                d[3 * i + k] += fk * dr[k];
                            }
                        }
                    }
                }
            }
        }
        for &(i, x0, fk, s) in &self.terms.pos {
            let dr = [x[3 * i] - x0[0], x[3 * i + 1] - x0[1], x[3 * i + 2] - x0[2]];
            let w = wgt(s);
            let edum = 0.5 * fk[0] * (dr[0] * dr[0])
                + 0.5 * fk[1] * (dr[1] * dr[1])
                + 0.5 * fk[2] * (dr[2] * dr[2]);
            for k in 0..3 {
                d[3 * i + k] += fk[k] * dr[k] * w;
            }
            book(&mut e, s, edum);
        }
        for &(i, j, d1, d2, fk, s) in &self.terms.dist {
            let dr = [
                x[3 * j] - x[3 * i],
                x[3 * j + 1] - x[3 * i + 1],
                x[3 * j + 2] - x[3 * i + 2],
            ];
            let b = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
            let db = if b < d1 {
                b - d1
            } else if b > d2 {
                b - d2
            } else {
                continue;
            };
            let edum = 0.5 * fk * (db * db);
            let dv = wgt(s) * fk * db / b;
            for k in 0..3 {
                d[3 * j + k] += dr[k] * dv;
            }
            for k in 0..3 {
                d[3 * i + k] -= dr[k] * dv;
            }
            book(&mut e, s, edum);
        }
        let deg2rad = f64::from(std::f32::consts::PI) / 180.0;
        for &(i, j, k, ang, fk, s) in &self.terms.angle {
            let dr = [
                x[3 * i] - x[3 * j],
                x[3 * i + 1] - x[3 * j + 1],
                x[3 * i + 2] - x[3 * j + 2],
            ];
            let dr2 = [
                x[3 * k] - x[3 * j],
                x[3 * k + 1] - x[3 * j + 1],
                x[3 * k + 2] - x[3 * j + 2],
            ];
            let r2ij = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
            let r2jk = dr2[0] * dr2[0] + dr2[1] * dr2[1] + dr2[2] * dr2[2];
            let (rij, rjk) = (r2ij.sqrt(), r2jk.sqrt());
            let scp =
                ((dr[0] * dr2[0] + dr[1] * dr2[1] + dr[2] * dr2[2]) / (rij * rjk)).clamp(-1.0, 1.0);
            let theta = scp.acos();
            let db = theta - ang * deg2rad;
            let edum = 0.5 * fk * (db * db);
            let dv = wgt(s) * fk * db;
            let sn = theta.sin();
            let f1 = if sn.abs() < f64::from(1.0e-12f32) {
                -f64::from(1.0e12f32)
            } else {
                -1.0 / sn
            };
            let di: Vec<f64> = (0..3)
                .map(|c| f1 * (dr2[c] / (rij * rjk) - scp * dr[c] / r2ij))
                .collect();
            let dk: Vec<f64> = (0..3)
                .map(|c| f1 * (dr[c] / (rij * rjk) - scp * dr2[c] / r2jk))
                .collect();
            for c in 0..3 {
                d[3 * i + c] += dv * di[c];
            }
            for c in 0..3 {
                d[3 * k + c] += dv * dk[c];
            }
            for c in 0..3 {
                d[3 * j + c] -= dv * (di[c] + dk[c]);
            }
            book(&mut e, s, edum);
        }
        for &(a, b, dw, fk, am, dm, ih) in &self.terms.wall {
            for i in a..=b {
                if !(self.heavy[i] || ih) {
                    continue;
                }
                let dr = [
                    x[3 * i] - self.xwcent[0],
                    x[3 * i + 1] - self.xwcent[1],
                    x[3 * i + 2] - self.xwcent[2],
                ];
                let r = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
                let db = r - dw;
                let (erst, dv) = if db > 0.0 {
                    (0.5 * fk * (db * db) - dm, fk * db / r)
                } else {
                    let fexp = (am * db).exp();
                    (
                        dm * (fexp * fexp - 2.0 * fexp),
                        -2.0 * dm * am * (fexp - fexp * fexp) / r,
                    )
                };
                e.protein += erst;
                for k in 0..3 {
                    d[3 * i + k] += dv * dr[k];
                }
            }
        }
        e
    }
}

#[cfg(test)]
mod tests {
    use super::InputRestraints;

    fn group(mass: Vec<f64>, mode: i32, ih: bool, fk: f64) -> InputRestraints {
        InputRestraints {
            terms: super::Terms {
                seq: vec![(0, mass.len() - 1, fk, ih, mode)],
                ..Default::default()
            },
            heavy: mass.iter().map(|&m| m > 2.0).collect(),
            xtop: vec![0.5; 3 * mass.len()],
            mass,
            xwcent: [0.0; 3],
        }
    }

    #[test]
    fn centre_gradient_matches_energy() {
        // C, H, O displaced by +x, -2y, +3z respectively.
        let x = [1.5, 0.5, 0.5, 0.5, -1.5, 0.5, 0.5, 0.5, 3.5];
        for (mode, ih, delta) in [
            (1, false, [0.5, 0.0, 1.5]),
            (1, true, [1.0 / 3.0, -2.0 / 3.0, 1.0]),
            (2, false, [12.0 / 28.0, 0.0, 48.0 / 28.0]),
            (2, true, [12.0 / 29.0, -2.0 / 29.0, 48.0 / 29.0]),
        ] {
            let r = group(vec![12.0, 1.0, 16.0], mode, ih, 2.0);
            let mut d = [0.0; 9];
            let e = r.energy(&[0.25, 0.75], &x, &mut d);
            assert_eq!(e.states, [0.0, 0.0]);
            assert!((e.protein - delta.iter().map(|v| v * v).sum::<f64>()).abs() < 1e-12);
            if !ih {
                assert_eq!(&d[3..6], &[0.0; 3]);
            }
            for k in 0..3 {
                assert!((d[k] + d[k + 3] + d[k + 6] - 2.0 * delta[k]).abs() < 1e-12);
            }
            for i in 0..x.len() {
                let at = |step: f64| {
                    let mut y = x;
                    y[i] += step;
                    r.energy(&[], &y, &mut [0.0; 9]).protein
                };
                let h = 1e-5;
                let fd = (at(h) - at(-h)) / (2.0 * h);
                assert!(
                    (fd - d[i]).abs() < 1e-8,
                    "mode {mode}, ih={ih}, {i}: {fd} vs {}",
                    d[i]
                );
            }
        }
        for mode in [1, 2] {
            let r = group(vec![1.0], mode, false, 2.0);
            let mut d = [1.0; 3];
            assert_eq!(r.energy(&[], &x[..3], &mut d).protein, 0.0);
            assert_eq!(d, [1.0; 3]);
        }
    }

    #[test]
    fn geometric_centre_shares_one_spring() {
        // Recreate the water-leg audit (#48): unit spring, 54 heavy atoms.
        let r = group([14.0, 12.0, 79.9].repeat(18), 1, false, 1.0);
        let x = [1.5, 0.5, 0.5].repeat(54);
        let mut d = vec![0.0; x.len()];
        assert_eq!(r.energy(&[], &x, &mut d).protein, 0.5);
        for g in d.as_chunks::<3>().0 {
            assert_eq!(g, &[1.0 / 54.0, 0.0, 0.0]);
        }
    }
}
