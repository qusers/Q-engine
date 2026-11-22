//! Reference f64 energies and forces of a [`System`] in vacuum without a
//! cutoff, for validating readers against OpenMM (`docs/forcefield-import.md`,
//! criterion F3). Not used for dynamics.

use super::system::System;

/// OpenMM 8.4's Coulomb constant `ONE_4PI_EPS0` (measured, see
/// `scripts/forcefield/openmm_reference.py`) in kcal·Å/mol/e².
pub const OPENMM_COULOMB: f64 = 332.063_713_299_192_16;

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Energies {
    pub bond: f64,
    pub angle: f64,
    pub proper: f64,
    pub improper: f64,
    pub coulomb: f64,
    pub lj: f64,
}

impl Energies {
    pub fn total(&self) -> f64 {
        self.bond + self.angle + self.proper + self.improper + self.coulomb + self.lj
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn add_to(f: &mut [[f64; 3]], i: usize, v: [f64; 3], s: f64) {
    for c in 0..3 {
        f[i][c] += s * v[c];
    }
}

/// Signed dihedral (radians, IUPAC/OpenMM convention) and its gradient
/// with respect to the four positions.
pub fn dihedral(x: &[[f64; 3]], a: [usize; 4]) -> (f64, [[f64; 3]; 4]) {
    let [i, j, k, l] = a;
    let b1 = sub(x[j], x[i]);
    let b2 = sub(x[k], x[j]);
    let b3 = sub(x[l], x[k]);
    let m = cross(b1, b2);
    let n = cross(b2, b3);
    let b2n = dot(b2, b2).sqrt();
    let phi = (b2n * dot(b1, n)).atan2(dot(m, n));
    let mm = dot(m, m);
    let nn = dot(n, n);
    // Blondel & Karplus gradient.
    let gi = m.map(|c| -b2n / mm * c);
    let gl = n.map(|c| b2n / nn * c);
    let p = dot(b1, b2) / (b2n * b2n);
    let q = dot(b3, b2) / (b2n * b2n);
    let gj = [0, 1, 2].map(|c| (-1.0 - p) * gi[c] + q * gl[c]);
    let gk = [0, 1, 2].map(|c| (-1.0 - q) * gl[c] + p * gi[c]);
    (phi, [gi, gj, gk, gl])
}

/// Energies and forces (−∇U, kcal/mol/Å) at `x` (Å).
pub fn evaluate(sys: &System, x: &[[f64; 3]], coulomb: f64) -> (Energies, Vec<[f64; 3]>) {
    let n = sys.atoms.len();
    let mut f = vec![[0.0; 3]; n];
    let mut e = Energies::default();
    for b in &sys.bonds {
        let d = sub(x[b.j], x[b.i]);
        let r = dot(d, d).sqrt();
        let dr = r - b.r0;
        e.bond += 0.5 * b.k * dr * dr;
        let g = b.k * dr / r;
        add_to(&mut f, b.i, d, g);
        add_to(&mut f, b.j, d, -g);
    }
    for a in &sys.angles {
        let u = sub(x[a.i], x[a.j]);
        let v = sub(x[a.k_atom], x[a.j]);
        let (lu, lv) = (dot(u, u).sqrt(), dot(v, v).sqrt());
        let c = (dot(u, v) / (lu * lv)).clamp(-1.0, 1.0);
        let th = c.acos();
        let dth = th - a.theta0.to_radians();
        e.angle += 0.5 * a.k * dth * dth;
        let s = (1.0 - c * c).sqrt().max(1e-12);
        // dθ/dxi = -(v/(lu lv) - c u/lu²)/s
        let dedth = a.k * dth;
        let gi = [0, 1, 2].map(|q| -(v[q] / (lu * lv) - c * u[q] / (lu * lu)) / s);
        let gk = [0, 1, 2].map(|q| -(u[q] / (lu * lv) - c * v[q] / (lv * lv)) / s);
        add_to(&mut f, a.i, gi, -dedth);
        add_to(&mut f, a.k_atom, gk, -dedth);
        add_to(&mut f, a.j, [0, 1, 2].map(|q| gi[q] + gk[q]), dedth);
    }
    for (list, out) in [
        (&sys.propers, &mut e.proper),
        (&sys.impropers, &mut e.improper),
    ] {
        for t in list {
            let (phi, g) = dihedral(x, t.atoms);
            let mut dedphi = 0.0;
            for term in &t.terms {
                let n = f64::from(term.periodicity);
                let arg = n * phi - term.phase.to_radians();
                *out += term.k * (1.0 + arg.cos());
                dedphi -= term.k * n * arg.sin();
            }
            for (c, &a) in t.atoms.iter().enumerate() {
                add_to(&mut f, a, g[c], -dedphi);
            }
        }
    }
    let lists = sys.pair_lists();
    let mut scale = std::collections::HashMap::new();
    for &p in &lists.excluded {
        scale.insert(p, (0.0, 0.0));
    }
    for &p in &lists.pairs14 {
        scale.insert(p, (sys.coulomb14_scale, sys.lj14_scale));
    }
    for i in 0..n {
        for j in i + 1..n {
            let (sel, slj) = scale.get(&(i, j)).copied().unwrap_or((1.0, 1.0));
            if sel == 0.0 && slj == 0.0 {
                continue;
            }
            let (ai, aj) = (&sys.atoms[i], &sys.atoms[j]);
            let d = sub(x[j], x[i]);
            let r2 = dot(d, d);
            let r = r2.sqrt();
            let ec = sel * coulomb * ai.charge * aj.charge / r;
            let sig = 0.5 * (ai.sigma + aj.sigma);
            let eps = slj * (ai.epsilon * aj.epsilon).sqrt();
            let sr6 = (sig * sig / r2).powi(3);
            let elj = 4.0 * eps * (sr6 * sr6 - sr6);
            e.coulomb += ec;
            e.lj += elj;
            // dU/dr · (1/r)
            let g = (-ec / r - 4.0 * eps * (12.0 * sr6 * sr6 - 6.0 * sr6) / r) / r;
            add_to(&mut f, i, d, g);
            add_to(&mut f, j, d, -g);
        }
    }
    (e, f)
}
