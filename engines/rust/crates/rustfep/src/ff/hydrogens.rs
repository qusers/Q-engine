//! Placing hydrogens that were missing from the input.
//!
//! Each missing hydrogen is placed at the force field's bond length from its
//! parent, in the ideal local geometry for the parent's number of bonds
//! (tetrahedral, trigonal, or bent with the force field's equilibrium angle),
//! then the new hydrogens of each parent are relaxed with every other atom
//! fixed. The relaxation uses the force field itself (bonds, angles,
//! torsions, impropers, Coulomb and Lennard-Jones with atoms within 10 Å),
//! so hydroxyl, thiol, ammonium and methyl rotors find hydrogen bonds and
//! avoid clashes; rotors are started from several dihedrals and the lowest
//! energy wins. This follows the approach of OpenMM's
//! `Modeller.addHydrogens` (ideal placement, then minimisation of the added
//! hydrogens) and is deterministic.

use super::energy::{OPENMM_COULOMB, dihedral};
use super::system::System;
use std::collections::{HashMap, HashSet, VecDeque};

type V = [f64; 3];

fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale(a: V, s: f64) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V, b: V) -> V {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn norm(a: V) -> V {
    let l = dot(a, a).sqrt();
    if l < 1e-12 {
        [1.0, 0.0, 0.0]
    } else {
        scale(a, 1.0 / l)
    }
}

/// A unit vector perpendicular to `u`, in the plane of `u` and `r` if
/// possible.
fn perpendicular(u: V, r: V) -> V {
    let p = sub(r, scale(u, dot(r, u)));
    if dot(p, p) > 1e-8 {
        return norm(p);
    }
    let t = if u[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    norm(sub(t, scale(u, dot(t, u))))
}

/// Position at distance `d` from `p`, making angle `theta` with the bond
/// p→`a` (unit `u` from p to a) and dihedral `phi` relative to `w` (a unit
/// vector perpendicular to u defining φ = 0).
fn polar(p: V, u: V, w: V, d: f64, theta: f64, phi: f64) -> V {
    let v = cross(u, w);
    let dir = add(
        scale(u, theta.cos()),
        scale(add(scale(w, phi.cos()), scale(v, phi.sin())), theta.sin()),
    );
    add(p, scale(dir, d))
}

struct Local<'a> {
    sys: &'a System,
    moving: Vec<usize>,
    env: Vec<usize>,
    /// (moving atom, env atom, Coulomb scale, LJ scale)
    pairs: Vec<(usize, usize, f64, f64)>,
    bonds: Vec<usize>,
    angles: Vec<usize>,
    propers: Vec<usize>,
    impropers: Vec<usize>,
}

impl Local<'_> {
    fn energy(&self, x: &HashMap<usize, V>, grad: &mut HashMap<usize, V>) -> f64 {
        let pos = |a: usize| x.get(&a).copied().unwrap_or(self.sys.coords[a]);
        let mut add_g = |a: usize, g: V, s: f64| {
            if let Some(e) = grad.get_mut(&a) {
                *e = add(*e, scale(g, s));
            }
        };
        let mut e = 0.0;
        for &k in &self.bonds {
            let b = &self.sys.bonds[k];
            let d = sub(pos(b.j), pos(b.i));
            let r = dot(d, d).sqrt().max(1e-9);
            let dr = r - b.r0;
            e += 0.5 * b.k * dr * dr;
            let g = b.k * dr / r;
            add_g(b.j, d, g);
            add_g(b.i, d, -g);
        }
        for &k in &self.angles {
            let a = &self.sys.angles[k];
            let u = sub(pos(a.i), pos(a.j));
            let v = sub(pos(a.k_atom), pos(a.j));
            let (lu, lv) = (dot(u, u).sqrt().max(1e-9), dot(v, v).sqrt().max(1e-9));
            let c = (dot(u, v) / (lu * lv)).clamp(-1.0, 1.0);
            let th = c.acos();
            let dth = th - a.theta0.to_radians();
            e += 0.5 * a.k * dth * dth;
            let s = (1.0 - c * c).sqrt().max(1e-6);
            let gi = [0, 1, 2].map(|q| -(v[q] / (lu * lv) - c * u[q] / (lu * lu)) / s);
            let gk = [0, 1, 2].map(|q| -(u[q] / (lu * lv) - c * v[q] / (lv * lv)) / s);
            let de = a.k * dth;
            add_g(a.i, gi, de);
            add_g(a.k_atom, gk, de);
            add_g(a.j, [0, 1, 2].map(|q| -(gi[q] + gk[q])), de);
        }
        for (list, idx) in [
            (&self.sys.propers, &self.propers),
            (&self.sys.impropers, &self.impropers),
        ] {
            for &k in idx {
                let t = &list[k];
                let xs: Vec<V> = t.atoms.iter().map(|&a| pos(a)).collect();
                let (phi, g) = dihedral(&xs, [0, 1, 2, 3]);
                let mut dedphi = 0.0;
                for term in &t.terms {
                    let n = f64::from(term.periodicity);
                    let arg = n * phi - term.phase.to_radians();
                    e += term.k * (1.0 + arg.cos());
                    dedphi -= term.k * n * arg.sin();
                }
                for (c, &a) in t.atoms.iter().enumerate() {
                    add_g(a, g[c], dedphi);
                }
            }
        }
        for &(i, j, sel, slj) in &self.pairs {
            let (ai, aj) = (&self.sys.atoms[i], &self.sys.atoms[j]);
            let d = sub(pos(j), pos(i));
            let r2 = dot(d, d).max(1e-6);
            let r = r2.sqrt();
            let ec = sel * OPENMM_COULOMB * ai.charge * aj.charge / r;
            let sig = 0.5 * (ai.sigma + aj.sigma);
            let eps = slj * (ai.epsilon * aj.epsilon).sqrt();
            let sr6 = (sig * sig / r2).powi(3);
            e += ec + 4.0 * eps * (sr6 * sr6 - sr6);
            let g = (-ec / r - 4.0 * eps * (12.0 * sr6 * sr6 - 6.0 * sr6) / r) / r;
            add_g(j, d, g);
            add_g(i, d, -g);
        }
        e
    }

    /// Steepest descent on the moving atoms; returns the final energy.
    fn relax(&self, x: &mut HashMap<usize, V>, steps: usize) -> f64 {
        let mut step = 0.02;
        let mut g: HashMap<usize, V> = self.moving.iter().map(|&a| (a, [0.0; 3])).collect();
        let mut e = self.energy(x, &mut g);
        for _ in 0..steps {
            let gmax = g.values().map(|v| dot(*v, *v).sqrt()).fold(0.0, f64::max);
            if gmax < 1e-3 {
                break;
            }
            let trial: HashMap<usize, V> = x
                .iter()
                .map(|(&a, &p)| (a, sub(p, scale(g[&a], step / gmax))))
                .collect();
            let mut g2: HashMap<usize, V> = self.moving.iter().map(|&a| (a, [0.0; 3])).collect();
            let e2 = self.energy(&trial, &mut g2);
            if e2 < e {
                *x = trial;
                g = g2;
                e = e2;
                step = (step * 1.2).min(0.2);
            } else {
                step *= 0.5;
                if step < 1e-5 {
                    break;
                }
            }
        }
        e
    }
}

fn graph_dist(nb: &[Vec<usize>], from: usize, max: usize) -> HashMap<usize, usize> {
    let mut d = HashMap::from([(from, 0)]);
    let mut q = VecDeque::from([from]);
    while let Some(a) = q.pop_front() {
        if d[&a] == max {
            continue;
        }
        for &b in &nb[a] {
            if !d.contains_key(&b) {
                d.insert(b, d[&a] + 1);
                q.push_back(b);
            }
        }
    }
    d
}

/// Place the hydrogens `built` (atom, parent) of a fully parameterised
/// system whose new hydrogens sit on their parents.
pub fn place(sys: &mut System, built: &[(usize, usize)]) {
    let nb = sys.neighbours();
    let mut unplaced: HashSet<usize> = built.iter().map(|&(h, _)| h).collect();
    let mut by_parent: Vec<(usize, Vec<usize>)> = Vec::new();
    for &(h, p) in built {
        match by_parent.iter_mut().find(|(q, _)| *q == p) {
            Some((_, v)) => v.push(h),
            None => by_parent.push((p, vec![h])),
        }
    }
    // Cell list for environments.
    let cell = 10.0;
    let key = |p: V| [0, 1, 2].map(|c| (p[c] / cell).floor() as i64);
    let mut grid: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for (a, &x) in sys.coords.iter().enumerate() {
        grid.entry(key(x)).or_default().push(a);
    }
    // Term index by atom.
    let mut term_of: HashMap<usize, [Vec<usize>; 4]> = HashMap::new();
    let mut note = |a: usize, kind: usize, k: usize| {
        if unplaced.contains(&a) {
            term_of
                .entry(a)
                .or_insert_with(|| [vec![], vec![], vec![], vec![]])[kind]
                .push(k);
        }
    };
    for (k, b) in sys.bonds.iter().enumerate() {
        note(b.i, 0, k);
        note(b.j, 0, k);
    }
    for (k, a) in sys.angles.iter().enumerate() {
        for x in [a.i, a.j, a.k_atom] {
            note(x, 1, k);
        }
    }
    for (k, t) in sys.propers.iter().enumerate() {
        for &x in &t.atoms {
            note(x, 2, k);
        }
    }
    for (k, t) in sys.impropers.iter().enumerate() {
        for &x in &t.atoms {
            note(x, 3, k);
        }
    }
    for (p, hs) in by_parent {
        let pp = sys.coords[p];
        let present: Vec<usize> = nb[p]
            .iter()
            .copied()
            .filter(|a| !unplaced.contains(a))
            .collect();
        let deg = nb[p].len();
        let r0 = |h: usize| {
            sys.bonds
                .iter()
                .find(|b| (b.i == h && b.j == p) || (b.j == h && b.i == p))
                .map_or(1.0, |b| if b.r0 > 0.5 { b.r0 } else { 1.0 })
        };
        let theta0 = |h: usize| {
            sys.angles
                .iter()
                .find(|a| a.j == p && (a.i == h || a.k_atom == h))
                .map_or(109.47, |a| a.theta0)
                .to_radians()
        };
        let units: Vec<V> = present
            .iter()
            .map(|&a| norm(sub(sys.coords[a], pp)))
            .collect();
        // A reference direction for dihedrals: a neighbour of the first
        // present neighbour.
        let reference = present.first().and_then(|&a| {
            nb[a]
                .iter()
                .find(|&&b| b != p && !unplaced.contains(&b))
                .map(|&b| sys.coords[b])
        });
        let k = units.len();
        let rotor = k == 1 && (deg == 4 || deg == 2);
        // Candidate placements: one per starting dihedral for rotors.
        let starts: Vec<f64> = if rotor {
            (0..12)
                .map(|s| f64::from(s) * 30.0f64.to_radians())
                .collect()
        } else {
            vec![0.0]
        };
        let initial = |phi0: f64| -> Vec<V> {
            let mut out = Vec::new();
            match (deg, k) {
                (_, 0) => {
                    for (i, &h) in hs.iter().enumerate() {
                        let dirs = [
                            [1.0, 0.0, 0.0],
                            [-0.33, 0.94, 0.0],
                            [-0.33, -0.47, 0.82],
                            [-0.33, -0.47, -0.82],
                        ];
                        out.push(add(pp, scale(dirs[i % 4], r0(h))));
                    }
                }
                (4, 1) | (3, 1) | (2, 1) => {
                    let u = units[0];
                    let w = perpendicular(u, reference.map_or([0.0, 0.0, 1.0], |r| sub(r, pp)));
                    let (theta, step) = match deg {
                        4 => (109.47f64.to_radians(), 120.0f64),
                        3 => (120.0f64.to_radians(), 180.0),
                        _ => (theta0(hs[0]), 360.0),
                    };
                    // Angle measured from the bond to the neighbour.
                    let theta = std::f64::consts::PI - theta;
                    for (i, &h) in hs.iter().enumerate() {
                        let phi = phi0 + std::f64::consts::PI + (i as f64) * step.to_radians();
                        out.push(polar(pp, scale(u, -1.0), w, r0(h), theta, phi));
                    }
                }
                (4, 2) => {
                    let b = norm(scale(add(units[0], units[1]), -1.0));
                    let nrm = norm(cross(units[0], units[1]));
                    let half = (109.47f64 / 2.0).to_radians();
                    for (i, &h) in hs.iter().enumerate() {
                        let s = if i == 0 { 1.0 } else { -1.0 };
                        out.push(add(
                            pp,
                            scale(
                                norm(add(scale(b, half.cos()), scale(nrm, s * half.sin()))),
                                r0(h),
                            ),
                        ));
                    }
                }
                _ => {
                    let b = norm(scale(units.iter().fold([0.0; 3], |s, &u| add(s, u)), -1.0));
                    for &h in &hs {
                        out.push(add(pp, scale(b, r0(h))));
                    }
                }
            }
            out
        };
        // Local environment.
        let kc = key(pp);
        let mut env: Vec<usize> = Vec::new();
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = grid.get(&[kc[0] + dx, kc[1] + dy, kc[2] + dz]) {
                        for &a in list {
                            let d = sub(sys.coords[a], pp);
                            if dot(d, d) < 100.0 && (!unplaced.contains(&a) || hs.contains(&a)) {
                                env.push(a);
                            }
                        }
                    }
                }
            }
        }
        let mut pairs = Vec::new();
        for &h in &hs {
            let gd = graph_dist(&nb, h, 3);
            for &j in &env {
                if j == h || (hs.contains(&j) && j < h) {
                    continue;
                }
                match gd.get(&j) {
                    Some(1 | 2) => {}
                    Some(3) => pairs.push((h, j, sys.coulomb14_scale, sys.lj14_scale)),
                    _ => pairs.push((h, j, 1.0, 1.0)),
                }
            }
        }
        let envset: HashSet<usize> = env.iter().copied().collect();
        let terms = |kind: usize| -> Vec<usize> {
            let mut v: Vec<usize> = hs
                .iter()
                .flat_map(|h| term_of.get(h).map_or(vec![], |t| t[kind].clone()))
                .collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let within = |atoms: &[usize]| atoms.iter().all(|a| envset.contains(a));
        let local = Local {
            sys,
            moving: hs.clone(),
            env: env.clone(),
            pairs,
            bonds: terms(0)
                .into_iter()
                .filter(|&k| within(&[sys.bonds[k].i, sys.bonds[k].j]))
                .collect(),
            angles: terms(1)
                .into_iter()
                .filter(|&k| within(&[sys.angles[k].i, sys.angles[k].j, sys.angles[k].k_atom]))
                .collect(),
            propers: terms(2)
                .into_iter()
                .filter(|&k| within(&sys.propers[k].atoms))
                .collect(),
            impropers: terms(3)
                .into_iter()
                .filter(|&k| within(&sys.impropers[k].atoms))
                .collect(),
        };
        let _ = &local.env;
        let mut best: Option<(f64, HashMap<usize, V>)> = None;
        for &phi0 in &starts {
            let pos = initial(phi0);
            let mut x: HashMap<usize, V> = hs.iter().copied().zip(pos).collect();
            let e = local.relax(&mut x, 200);
            if best.as_ref().is_none_or(|(b, _)| e < *b) {
                best = Some((e, x));
            }
        }
        let (_, x) = best.unwrap();
        for (a, p) in x {
            sys.coords[a] = p;
            unplaced.remove(&a);
        }
    }
}
