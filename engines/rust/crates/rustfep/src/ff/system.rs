//! The resolved interaction model shared by all force-field readers.
//!
//! Units: Å, kcal/mol, e, dalton, degrees for stored angles. Energies:
//! - bond `½·k·(r − r0)²`, angle `½·k·(θ − θ0)²` (θ in radians);
//! - torsion and improper terms `k·(1 + cos(n·φ − δ))` per term, with `k`
//!   already divided by any `idivf`; impropers are stored in evaluation
//!   order (for SMIRNOFF the central atom first, three terms per centre);
//! - Lennard-Jones `4ε[(σ/r)¹² − (σ/r)⁶]` with Lorentz–Berthelot mixing,
//!   Coulomb `C·qi·qj/r`; 1-2 and 1-3 pairs excluded, 1-4 pairs scaled by
//!   `coulomb14_scale` and `lj14_scale` (bond-graph distances, so a pair
//!   reachable by a shorter path is never a 1-4 pair).

use std::collections::{BTreeSet, VecDeque};

#[derive(Debug, Clone, PartialEq)]
pub struct Atom {
    pub name: String,
    pub element: u8,
    pub mass: f64,
    pub charge: f64,
    pub sigma: f64,
    pub epsilon: f64,
    /// Force-field atom type (OpenMM type, or SMIRNOFF vdW id).
    pub type_name: String,
    /// Index into [`System::residues`].
    pub residue: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Residue {
    pub name: String,
    /// Residue number and chain from the input, for output.
    pub number: i32,
    pub chain: String,
    /// Index into [`System::molecules`] boundaries: first atom.
    pub start: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Bond {
    pub i: usize,
    pub j: usize,
    pub k: f64,
    pub r0: f64,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Angle {
    pub i: usize,
    pub j: usize,
    pub k_atom: usize,
    pub k: f64,
    /// Degrees.
    pub theta0: f64,
    pub id: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorsionTerm {
    pub periodicity: u32,
    /// Degrees.
    pub phase: f64,
    pub k: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Torsion {
    pub atoms: [usize; 4],
    pub terms: Vec<TorsionTerm>,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Constraint {
    pub i: usize,
    pub j: usize,
    pub distance: f64,
    pub id: String,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct System {
    pub atoms: Vec<Atom>,
    pub residues: Vec<Residue>,
    /// First atom of each molecule (connected component), ascending.
    pub molecules: Vec<usize>,
    pub bonds: Vec<Bond>,
    pub angles: Vec<Angle>,
    pub propers: Vec<Torsion>,
    pub impropers: Vec<Torsion>,
    pub constraints: Vec<Constraint>,
    pub coulomb14_scale: f64,
    pub lj14_scale: f64,
    /// Ångström.
    pub coords: Vec<[f64; 3]>,
    /// Periodic box edge lengths (Å), if the input had one (orthorhombic).
    pub box_lengths: Option<[f64; 3]>,
    /// Provenance: the force-field files used.
    pub sources: Vec<String>,
}

/// Pair classification from the bond graph.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PairLists {
    /// 1-2 and 1-3 pairs `(i < j)`, sorted.
    pub excluded: Vec<(usize, usize)>,
    /// 1-4 pairs `(i < j)`, sorted.
    pub pairs14: Vec<(usize, usize)>,
}

impl System {
    pub fn neighbours(&self) -> Vec<Vec<usize>> {
        let mut nb = vec![Vec::new(); self.atoms.len()];
        for b in &self.bonds {
            nb[b.i].push(b.j);
            nb[b.j].push(b.i);
        }
        for n in &mut nb {
            n.sort_unstable();
            n.dedup();
        }
        nb
    }

    /// 1-2/1-3 exclusions and 1-4 pairs by graph distance (≤ 3 bonds).
    pub fn pair_lists(&self) -> PairLists {
        let nb = self.neighbours();
        let mut excluded = BTreeSet::new();
        let mut pairs14 = BTreeSet::new();
        let mut dist = vec![usize::MAX; self.atoms.len()];
        let mut touched = Vec::new();
        for s in 0..self.atoms.len() {
            let mut queue = VecDeque::from([s]);
            dist[s] = 0;
            touched.push(s);
            while let Some(a) = queue.pop_front() {
                if dist[a] == 3 {
                    continue;
                }
                for &b in &nb[a] {
                    if dist[b] == usize::MAX {
                        dist[b] = dist[a] + 1;
                        touched.push(b);
                        queue.push_back(b);
                    }
                }
            }
            for &t in &touched {
                if t > s {
                    match dist[t] {
                        1 | 2 => {
                            excluded.insert((s, t));
                        }
                        3 => {
                            pairs14.insert((s, t));
                        }
                        _ => {}
                    }
                }
                dist[t] = usize::MAX;
            }
            touched.clear();
        }
        PairLists {
            excluded: excluded.into_iter().collect(),
            pairs14: pairs14.into_iter().collect(),
        }
    }

    /// Append `other`, offsetting its atom indices. Scale factors must agree
    /// within 1e-6 (Sage writes 0.8333333333, ff14SB 0.8333333333333334; Q
    /// stores one factor, the first system's is kept).
    pub fn append(&mut self, other: System) -> Result<(), String> {
        if !self.atoms.is_empty()
            && ((self.coulomb14_scale - other.coulomb14_scale).abs() > 1e-6
                || (self.lj14_scale - other.lj14_scale).abs() > 1e-6)
        {
            return Err(format!(
                "cannot combine force fields with different 1-4 scaling \
                 (Coulomb {} vs {}, LJ {} vs {})",
                self.coulomb14_scale, other.coulomb14_scale, self.lj14_scale, other.lj14_scale
            ));
        }
        if self.atoms.is_empty() {
            self.coulomb14_scale = other.coulomb14_scale;
            self.lj14_scale = other.lj14_scale;
        }
        let off = self.atoms.len();
        let roff = self.residues.len();
        self.atoms.extend(other.atoms.into_iter().map(|mut a| {
            a.residue += roff;
            a
        }));
        self.residues
            .extend(other.residues.into_iter().map(|mut r| {
                r.start += off;
                r
            }));
        self.molecules
            .extend(other.molecules.iter().map(|m| m + off));
        self.bonds.extend(other.bonds.into_iter().map(|mut b| {
            b.i += off;
            b.j += off;
            b
        }));
        self.angles.extend(other.angles.into_iter().map(|mut a| {
            a.i += off;
            a.j += off;
            a.k_atom += off;
            a
        }));
        let shift = |mut t: Torsion| {
            t.atoms.iter_mut().for_each(|a| *a += off);
            t
        };
        self.propers.extend(other.propers.into_iter().map(shift));
        self.impropers
            .extend(other.impropers.into_iter().map(shift));
        self.constraints
            .extend(other.constraints.into_iter().map(|mut c| {
                c.i += off;
                c.j += off;
                c
            }));
        self.coords.extend(other.coords);
        if self.box_lengths.is_none() {
            self.box_lengths = other.box_lengths;
        }
        for s in other.sources {
            if !self.sources.contains(&s) {
                self.sources.push(s);
            }
        }
        Ok(())
    }

    /// Select and reorder whole residues: `order` lists old residue indices
    /// in their new order; residues not listed are dropped with every term
    /// that involves their atoms. Atoms keep their order within a residue.
    pub fn reorder_residues(&self, order: &[usize]) -> System {
        let n = self.atoms.len();
        let end = |r: usize| self.residues.get(r + 1).map_or(n, |x| x.start);
        let mut atom_order = Vec::with_capacity(n);
        let mut residues = Vec::with_capacity(order.len());
        for &r in order {
            let mut res = self.residues[r].clone();
            res.start = atom_order.len();
            residues.push(res);
            atom_order.extend(self.residues[r].start..end(r));
        }
        let mut inv = vec![usize::MAX; n];
        for (new, &old) in atom_order.iter().enumerate() {
            inv[old] = new;
        }
        let mut res_inv = vec![usize::MAX; self.residues.len()];
        for (new, &old) in order.iter().enumerate() {
            res_inv[old] = new;
        }
        let keep = |a: usize| inv[a] != usize::MAX;
        let mut s = self.clone();
        s.atoms = atom_order
            .iter()
            .map(|&o| {
                let mut a = self.atoms[o].clone();
                a.residue = res_inv[a.residue];
                a
            })
            .collect();
        s.coords = atom_order.iter().map(|&o| self.coords[o]).collect();
        s.residues = residues;
        s.bonds = self
            .bonds
            .iter()
            .filter(|b| keep(b.i) && keep(b.j))
            .map(|b| {
                let (i, j) = (inv[b.i], inv[b.j]);
                Bond {
                    i: i.min(j),
                    j: i.max(j),
                    ..b.clone()
                }
            })
            .collect();
        s.angles = self
            .angles
            .iter()
            .filter(|a| keep(a.i) && keep(a.j) && keep(a.k_atom))
            .map(|a| Angle {
                i: inv[a.i],
                j: inv[a.j],
                k_atom: inv[a.k_atom],
                ..a.clone()
            })
            .collect();
        let tors = |list: &[Torsion]| -> Vec<Torsion> {
            list.iter()
                .filter(|t| t.atoms.iter().all(|&a| keep(a)))
                .map(|t| Torsion {
                    atoms: t.atoms.map(|a| inv[a]),
                    ..t.clone()
                })
                .collect()
        };
        s.propers = tors(&self.propers);
        s.impropers = tors(&self.impropers);
        s.constraints = self
            .constraints
            .iter()
            .filter(|c| keep(c.i) && keep(c.j))
            .map(|c| Constraint {
                i: inv[c.i],
                j: inv[c.j],
                ..c.clone()
            })
            .collect();
        s.molecules = Vec::new();
        s
    }

    /// Connected components of the bond graph, as first atoms. Requires
    /// each component to be a contiguous atom range.
    pub fn molecule_starts(&self) -> Result<Vec<usize>, String> {
        let nb = self.neighbours();
        let mut starts = Vec::new();
        let mut reach = 0usize; // highest atom index seen in the current molecule
        for (a, bonded) in nb.iter().enumerate() {
            if a > reach || a == 0 {
                starts.push(a);
            }
            reach = reach.max(a);
            for &b in bonded {
                if b < *starts.last().unwrap() {
                    return Err(format!(
                        "atoms {} and {} are bonded across molecules; molecules must be contiguous",
                        a + 1,
                        b + 1
                    ));
                }
                reach = reach.max(b);
            }
        }
        Ok(starts)
    }
}
