//! LINCS bond constraints (Q `dev` `74f4739c`, `lincs.f90`; Hess et al.,
//! J. Comput. Chem. 18, 1463 (1997)).
//!
//! A port of Q's sparse LINCS: the normalised coupling matrix is inverted by
//! a truncated Neumann series (order 8 in qdyn), with closed forms for
//! isolated two-constraint components (even/odd powers of `A²`) and
//! three-constraint components (Cayley–Hamilton), and the nonlinear
//! rotational correction is repeated (2 to 8 times in qdyn) until the
//! largest relative bond-length error is within the tolerance (1e-6).
//! Every floating-point operation follows `lincs.f90`'s order, so results
//! are bit-identical to serial Q.
//!
//! **Threads** (Q `dev` distributes LINCS over MPI ranks with overlapping
//! graph partitions, `lincs_mpi.f90`): here the per-constraint loops
//! (directions, couplings, right-hand sides, the Neumann products, which
//! read one vector and write another) run in parallel unchanged, and the
//! position update gathers per atom its constraints' corrections in
//! increasing constraint order, the order of Q's serial loop. Results are
//! therefore identical to the serial path on any number of threads.

// Index loops mirror the Fortran (and its operation order).
#![allow(clippy::needless_range_loop)]

use rayon::prelude::*;

/// Q `dev`'s qdyn settings (`init_lincs`): expansion order, minimum and
/// maximum nonlinear corrections, relative accuracy.
pub const EXPANSION_ORDER: usize = 8;
pub const ROTATIONS: usize = 2;
pub const MAX_ROTATIONS: usize = 8;
pub const TOLERANCE: f64 = 1.0e-6;
/// `apply_constraints` stops the run above this error even on success.
pub const FATAL_ERROR: f64 = 1.0e-4;
/// Constraints from which the threaded path is used (with threads > 1).
const PARALLEL_MIN: usize = 512;

/// Independent component solvers per LINCS call with more than one thread
/// (docs/perf-8threads.md): each part is a serial solver over whole
/// connected components; the parts run as one task each. Scheduling only.
const PARTS: usize = 8;

/// Why a LINCS call failed: the 1-based constraint (Q's numbering) and,
/// when Q reports it, the largest relative error.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LincsFailure {
    pub constraint: usize,
    pub error: Option<f64>,
}

/// Fortran `ES12.4` (as gfortran writes it).
pub fn es12_4(v: f64) -> String {
    let s = format!("{:.4E}", v.abs());
    let (mant, exp) = s.split_once('E').unwrap();
    let e: i32 = exp.parse().unwrap();
    let sign = if v.is_sign_negative() { "-" } else { "" };
    let exp = if e.abs() < 100 {
        format!("E{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
    } else {
        format!("{}{:03}", if e < 0 { '-' } else { '+' }, e.abs())
    };
    format!("{:>12}", format!("{sign}{mant}{exp}"))
}

impl LincsFailure {
    /// `apply_constraints`' message (Q dies with it).
    pub fn message(&self) -> String {
        match self.error {
            Some(e) => format!(
                "LINCS failed for constraint {}; maximum relative error = {}",
                self.constraint,
                es12_4(e)
            ),
            None => format!("LINCS failed for constraint {}", self.constraint),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Lincs {
    pub expansion_order: usize,
    pub rotations: usize,
    pub max_rotations: usize,
    pub tolerance: f64,
    /// HMR diagnostics only. Otherwise preserve Q dev's exact failure text.
    pub(crate) report_failure_atoms: bool,
    /// 0-based atoms of each constraint.
    pub atom_i: Vec<usize>,
    pub atom_j: Vec<usize>,
    pub target: Vec<f64>,
    pub inverse_mass: Vec<f64>,
    scale: Vec<f64>,
    coupled_start: Vec<usize>,
    coupled_index: Vec<usize>,
    coupled_prefactor: Vec<f64>,
    /// Rows solved by the Neumann series.
    complex_rows: Vec<usize>,
    pairs: Vec<(usize, usize)>,
    triples: Vec<[usize; 3]>,
    /// Per atom, its constraints in increasing order (CSR).
    atom_start: Vec<usize>,
    atom_constraints: Vec<usize>,
    /// Use the threaded per-constraint loops (`None`: serial; tests set
    /// `Some(true)` to check they give the same bits).
    pub parallel: Option<bool>,
    /// Number of independent parts for [`Lincs::positions`] (`None`:
    /// [`PARTS`] with more than one thread; 0 or 1: the single solver).
    pub parts: Option<usize>,
    /// The parts, built on first use: whole connected components, each a
    /// serial solver over its own atoms.
    split: Vec<Part>,
    /// What `split` was built from: (n, expansion order, rotations, maximum
    /// rotations, tolerance bits, target bits), checked before each use.
    split_key: Option<(usize, usize, usize, usize, u64, Vec<u64>)>,
    /// Nonlinear rotation steps performed by the last successful
    /// [`Lincs::positions`] (either path; compared in the tests).
    pub last_rotations: usize,
    // Work arrays.
    coupling: Vec<f64>,
    direction: Vec<[f64; 3]>,
    rhs_a: Vec<f64>,
    rhs_b: Vec<f64>,
    solution: Vec<f64>,
    pair_even: Vec<f64>,
    pair_odd: Vec<f64>,
    triple_polynomial: Vec<[[f64; 3]; 3]>,
}

fn dot(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn bond(x: &[f64], i: usize, j: usize) -> [f64; 3] {
    [
        x[3 * i] - x[3 * j],
        x[3 * i + 1] - x[3 * j + 1],
        x[3 * i + 2] - x[3 * j + 2],
    ]
}

/// One part of a split solver: a serial [`Lincs`] over whole connected
/// components, with its atoms (increasing global indices) and local copies
/// of their coordinates.
#[derive(Debug, Clone)]
struct Part {
    lincs: Lincs,
    atoms: Vec<usize>,
    x_old: Vec<f64>,
    x_new: Vec<f64>,
}

impl Part {
    fn gather(&mut self, x_old: &[f64], x_new: &[f64]) {
        for (l, &a) in self.atoms.iter().enumerate() {
            self.x_old[3 * l..3 * l + 3].copy_from_slice(&x_old[3 * a..3 * a + 3]);
            self.x_new[3 * l..3 * l + 3].copy_from_slice(&x_new[3 * a..3 * a + 3]);
        }
    }

    /// Rotation steps `from..=to` (after the linear step when `from` is 1
    /// and `linear`), then the measure if `measure`: `None` on any failure.
    fn advance(&mut self, linear: bool, from: usize, to: usize, measure: bool) -> Option<f64> {
        let l = &mut self.lincs;
        if linear && l.linear_step(&self.x_old, &mut self.x_new).is_err() {
            return None;
        }
        for _ in from..=to {
            if l.rotation_step(&mut self.x_new).is_err() {
                return None;
            }
        }
        if !measure {
            return Some(0.0);
        }
        let (e, _, finite) = l.measure(&self.x_new);
        finite.then_some(e)
    }
}

impl Lincs {
    /// `setup_lincs`: validates the constraints and builds the sparse
    /// coupling graph. Atoms are 0-based; `inverse_mass` covers all atoms.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        atom_i: &[usize],
        atom_j: &[usize],
        target: &[f64],
        inverse_mass: &[f64],
        expansion_order: usize,
        rotations: usize,
        tolerance: f64,
        max_rotations: usize,
    ) -> Result<Lincs, String> {
        let k_count = atom_i.len();
        let atoms = inverse_mass.len();
        if atom_j.len() != k_count || target.len() != k_count {
            return Err("LINCS constraint arrays have inconsistent sizes".into());
        }
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err("LINCS accuracy tolerance must be finite and positive".into());
        }
        if max_rotations < rotations {
            return Err("LINCS maximum rotations must be at least the requested rotations".into());
        }
        let mut scale = Vec::with_capacity(k_count);
        let mut degree = vec![0usize; atoms];
        for k in 0..k_count {
            let (i, j) = (atom_i[k], atom_j[k]);
            if i >= atoms || j >= atoms || i == j {
                return Err("LINCS constraint contains invalid atom indices".into());
            }
            if !target[k].is_finite() || target[k] <= 0.0 {
                return Err("LINCS target lengths must be finite and positive".into());
            }
            let (mi, mj) = (inverse_mass[i], inverse_mass[j]);
            if !mi.is_finite() || !mj.is_finite() || mi < 0.0 || mj < 0.0 {
                return Err("LINCS inverse masses must be finite and nonnegative".into());
            }
            let sum = mi + mj;
            if !sum.is_finite() || sum <= 0.0 {
                return Err("LINCS constraint must contain at least one mobile atom".into());
            }
            scale.push(1.0 / sum.sqrt());
            degree[i] += 1;
            degree[j] += 1;
        }
        let mut atom_start = vec![0usize; atoms + 1];
        for a in 0..atoms {
            atom_start[a + 1] = atom_start[a] + degree[a];
        }
        let mut atom_constraints = vec![0usize; 2 * k_count];
        let mut cursor = atom_start[..atoms].to_vec();
        for k in 0..k_count {
            for a in [atom_i[k], atom_j[k]] {
                atom_constraints[cursor[a]] = k;
                cursor[a] += 1;
            }
        }
        for k in 0..k_count {
            let (a, other) = (atom_i[k], atom_j[k]);
            for &m in &atom_constraints[atom_start[a]..atom_start[a + 1]] {
                if m >= k {
                    continue;
                }
                if (atom_i[m] == a && atom_j[m] == other) || (atom_j[m] == a && atom_i[m] == other)
                {
                    return Err("LINCS received a duplicate constraint atom pair".into());
                }
            }
        }
        let mut coupled_start = vec![0usize; k_count + 1];
        for k in 0..k_count {
            coupled_start[k + 1] = coupled_start[k] + degree[atom_i[k]] + degree[atom_j[k]] - 2;
        }
        let total = coupled_start[k_count];
        let mut coupled_index = Vec::with_capacity(total);
        let mut coupled_prefactor = Vec::with_capacity(total);
        for row in 0..k_count {
            for shared in [atom_i[row], atom_j[row]] {
                for &column in &atom_constraints[atom_start[shared]..atom_start[shared + 1]] {
                    if column == row {
                        continue;
                    }
                    coupled_index.push(column);
                    let row_first = atom_i[row] == shared;
                    let column_first = atom_i[column] == shared;
                    let sign: i32 = if row_first == column_first { -1 } else { 1 };
                    coupled_prefactor
                        .push(f64::from(sign) * inverse_mass[shared] * scale[row] * scale[column]);
                }
            }
            if coupled_index.len() != coupled_start[row + 1] {
                return Err("LINCS internal coupling-list size mismatch".into());
            }
        }
        let couplings = |k: usize| coupled_start[k + 1] - coupled_start[k];
        let mut pairs = Vec::new();
        let mut complex_rows = Vec::new();
        for k in 0..k_count {
            let n = couplings(k);
            if n == 0 {
                continue;
            }
            if n == 1 {
                let m = coupled_index[coupled_start[k]];
                if couplings(m) == 1 {
                    if k < m {
                        pairs.push((k, m));
                    }
                    continue;
                }
            }
            complex_rows.push(k);
        }
        // find_three_bond_components
        let mut triples = Vec::new();
        let mut member = vec![false; k_count];
        for k in 0..k_count {
            if couplings(k) > 2 {
                continue;
            }
            let mut queue = [k, 0, 0, 0];
            let (mut found, mut next) = (1usize, 0usize);
            while next < found && found < 4 {
                let row = queue[next];
                for &neighbor in &coupled_index[coupled_start[row]..coupled_start[row + 1]] {
                    if queue[..found].contains(&neighbor) {
                        continue;
                    }
                    queue[found] = neighbor;
                    found += 1;
                    if found == 4 {
                        break;
                    }
                }
                next += 1;
            }
            if found != 3 || queue[..3].iter().min() != Some(&k) {
                continue;
            }
            triples.push([queue[0], queue[1], queue[2]]);
            for &r in &queue[..3] {
                member[r] = true;
            }
        }
        complex_rows.retain(|&r| !member[r]);
        let npairs = pairs.len();
        let ntriples = triples.len();
        Ok(Lincs {
            expansion_order,
            rotations,
            max_rotations,
            tolerance,
            report_failure_atoms: false,
            atom_i: atom_i.to_vec(),
            atom_j: atom_j.to_vec(),
            target: target.to_vec(),
            inverse_mass: inverse_mass.to_vec(),
            scale,
            coupled_start,
            coupled_index,
            coupled_prefactor,
            complex_rows,
            pairs,
            triples,
            atom_start,
            atom_constraints,
            parallel: None,
            parts: None,
            split: Vec::new(),
            split_key: None,
            last_rotations: 0,
            coupling: vec![0.0; total],
            direction: vec![[0.0; 3]; k_count],
            rhs_a: vec![0.0; k_count],
            rhs_b: vec![0.0; k_count],
            solution: vec![0.0; k_count],
            pair_even: vec![0.0; npairs],
            pair_odd: vec![0.0; npairs],
            triple_polynomial: vec![[[0.0; 3]; 3]; ntriples],
        })
    }

    /// qdyn's settings (`init_lincs`).
    pub fn qdyn(
        atom_i: &[usize],
        atom_j: &[usize],
        target: &[f64],
        inverse_mass: &[f64],
    ) -> Result<Lincs, String> {
        Self::new(
            atom_i,
            atom_j,
            target,
            inverse_mass,
            EXPANSION_ORDER,
            ROTATIONS,
            TOLERANCE,
            MAX_ROTATIONS,
        )
    }

    pub fn len(&self) -> usize {
        self.atom_i.len()
    }

    pub fn is_empty(&self) -> bool {
        self.atom_i.is_empty()
    }

    /// Numbers of isolated pairs, triples and Neumann-series rows.
    pub fn components(&self) -> (usize, usize, usize) {
        (
            self.pairs.len(),
            self.triples.len(),
            self.complex_rows.len(),
        )
    }

    /// Formats Q's LINCS failure, adding the 1-based atom pair for HMR.
    pub fn failure_message(&self, failure: LincsFailure) -> String {
        let c = failure.constraint;
        match (self.failure_atoms(c), failure.error) {
            (Some((i, j)), Some(e)) => format!(
                "LINCS failed for constraint {c} (atoms {i} {j}); maximum relative error = {}",
                es12_4(e)
            ),
            (Some((i, j)), None) => format!("LINCS failed for constraint {c} (atoms {i} {j})"),
            (None, _) => failure.message(),
        }
    }

    pub(crate) fn failure_atoms(&self, c: usize) -> Option<(usize, usize)> {
        self.constraint_atoms(c)
            .filter(|_| self.report_failure_atoms)
    }

    /// 1-based atom numbers of the 1-based constraint `c` (`None` when out
    /// of range).
    pub fn constraint_atoms(&self, c: usize) -> Option<(usize, usize)> {
        let k = c.checked_sub(1)?;
        Some((self.atom_i.get(k)? + 1, self.atom_j.get(k)? + 1))
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn scale(&self) -> &[f64] {
        &self.scale
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn coupled_start(&self) -> &[usize] {
        &self.coupled_start
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn coupled_index(&self) -> &[usize] {
        &self.coupled_index
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn coupled_prefactor(&self) -> &[f64] {
        &self.coupled_prefactor
    }

    fn par(&self) -> bool {
        // The per-constraint loops of one solver run serially by default:
        // forking them per item cost more than the work at every thread count
        // measured (docs/perf-throughput.md T2.2, T2.7). Parallelism comes from
        // the independent parts instead. `Some(true)` keeps the threaded loops
        // for the identity tests.
        self.parallel.unwrap_or(false)
    }

    /// `initialize_lincs_positions`: SHAKE-like projection of `x` with the
    /// initial bond directions fixed, to relative error 1e-12 (at most 1000
    /// sweeps). Serial (Gauss–Seidel), as in Q.
    pub fn initialize_positions(&mut self, x: &mut [f64]) -> Result<f64, LincsFailure> {
        const MAX_ITER: usize = 1000;
        const TOL: f64 = 1.0e-12;
        let fail = |k: usize, error: Option<f64>| LincsFailure {
            constraint: k + 1,
            error,
        };
        if self.is_empty() {
            return Ok(0.0);
        }
        for k in 0..self.len() {
            let r = bond(x, self.atom_i[k], self.atom_j[k]);
            let l2 = dot(&r, &r);
            if !l2.is_finite() || l2 <= f64::MIN_POSITIVE {
                return Err(fail(k, Some(0.0)));
            }
            self.direction[k] = r;
        }
        let (mut max_error, mut worst) = (0.0, 0);
        for _ in 0..MAX_ITER {
            for k in 0..self.len() {
                let (i, j) = (self.atom_i[k], self.atom_j[k]);
                let current = bond(x, i, j);
                let reference = self.direction[k];
                let rdc = dot(&reference, &current);
                let sum = self.inverse_mass[i] + self.inverse_mass[j];
                if !rdc.is_finite() || rdc <= f64::MIN_POSITIVE || !sum.is_finite() || sum <= 0.0 {
                    return Err(fail(k, Some(0.0)));
                }
                let l2 = dot(&current, &current);
                let t = self.target[k];
                let difference = t * t - l2;
                let correction = difference / (2.0 * rdc * sum);
                if !l2.is_finite() || !difference.is_finite() || !correction.is_finite() {
                    return Err(fail(k, Some(0.0)));
                }
                let (mi, mj) = (self.inverse_mass[i], self.inverse_mass[j]);
                for c in 0..3 {
                    x[3 * i + c] += mi * reference[c] * correction;
                }
                for c in 0..3 {
                    x[3 * j + c] -= mj * reference[c] * correction;
                }
            }
            let (e, w, finite) = self.measure(x);
            (max_error, worst) = (e, w);
            if !finite {
                return Err(fail(worst, Some(max_error)));
            }
            if max_error <= TOL {
                return Ok(max_error);
            }
        }
        Err(fail(worst, Some(max_error)))
    }

    /// `measure_constraint_error`: the largest relative bond-length error,
    /// its (first) constraint and whether all lengths were finite.
    pub fn measure(&self, x: &[f64]) -> (f64, usize, bool) {
        let one = |k: usize| -> Option<f64> {
            let b = bond(x, self.atom_i[k], self.atom_j[k]);
            let l2 = dot(&b, &b);
            if !l2.is_finite() || l2 < 0.0 {
                None
            } else {
                Some((l2.sqrt() / self.target[k] - 1.0).abs())
            }
        };
        // Serial semantics: the first non-finite constraint stops the scan;
        // otherwise the first constraint with the largest error (strict >).
        let scan = |range: std::ops::Range<usize>| -> (f64, usize, bool) {
            let (mut max, mut worst) = (0.0, usize::MAX);
            for k in range {
                match one(k) {
                    None => return (f64::MAX, k, false),
                    Some(e) => {
                        if e > max {
                            (max, worst) = (e, k);
                        }
                    }
                }
            }
            (max, worst, true)
        };
        let (max, worst, finite) = if self.par() {
            const CHUNK: usize = 1024;
            let parts: Vec<(f64, usize, bool)> = (0..self.len().div_ceil(CHUNK))
                .into_par_iter()
                .map(|c| scan(c * CHUNK..((c + 1) * CHUNK).min(self.len())))
                .collect();
            let mut out = (0.0, usize::MAX, true);
            for p in parts {
                if !p.2 {
                    out = p;
                    break;
                }
                if p.0 > out.0 {
                    out = p;
                }
            }
            out
        } else {
            scan(0..self.len())
        };
        // Q starts from worst_constraint = 1 (index 0).
        (max, if worst == usize::MAX { 0 } else { worst }, finite)
    }

    /// `lincs_positions`: constrains the unconstrained update `x_new`
    /// (reference `x_old`). Returns the final largest relative error.
    pub fn positions(&mut self, x_old: &[f64], x_new: &mut [f64]) -> Result<f64, LincsFailure> {
        if self.is_empty() {
            return Ok(0.0);
        }
        let parts = self.parts.unwrap_or(PARTS);
        if parts > 1
            && self.len() >= PARALLEL_MIN
            && (crate::par::threads() > 1 || self.parts.is_some())
            && let Some(e) = self.positions_split(parts, x_old, x_new)
        {
            return Ok(e);
        }
        self.positions_whole(x_old, x_new)
    }

    /// The connected components of the constraint graph (constraints that
    /// share an atom), as lists of constraints in increasing order, ordered
    /// by their first constraint.
    pub(crate) fn connected(&self) -> Vec<Vec<usize>> {
        let n = self.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut k: usize) -> usize {
            while p[k] != k {
                p[k] = p[p[k]];
                k = p[k];
            }
            k
        }
        for a in 0..self.atom_start.len() - 1 {
            let cs = &self.atom_constraints[self.atom_start[a]..self.atom_start[a + 1]];
            for w in cs.windows(2) {
                let (r0, r1) = (find(&mut parent, w[0]), find(&mut parent, w[1]));
                if r0 != r1 {
                    parent[r0.max(r1)] = r0.min(r1);
                }
            }
        }
        let mut index = vec![usize::MAX; n];
        let mut out: Vec<Vec<usize>> = Vec::new();
        for k in 0..n {
            let r = find(&mut parent, k);
            if index[r] == usize::MAX {
                index[r] = out.len();
                out.push(Vec::new());
            }
            out[index[r]].push(k);
        }
        out
    }

    /// Builds `n` parts of nearly equal constraint counts from whole
    /// components; each part's constraints and atoms keep increasing global
    /// order, so every per-row coupling sum, every per-atom update sequence
    /// and the triple/pair classification are those of the whole solver.
    fn build_split(&mut self, n: usize) -> Result<(), String> {
        let comps = self.connected();
        let target = self.len().div_ceil(n);
        let mut groups: Vec<Vec<usize>> = vec![Vec::new()];
        for c in comps {
            if groups.last().unwrap().len() >= target && groups.len() < n {
                groups.push(Vec::new());
            }
            groups.last_mut().unwrap().extend(c);
        }
        let mut split = Vec::with_capacity(groups.len());
        for mut ks in groups {
            ks.sort_unstable();
            let mut atoms: Vec<usize> = ks
                .iter()
                .flat_map(|&k| [self.atom_i[k], self.atom_j[k]])
                .collect();
            atoms.sort_unstable();
            atoms.dedup();
            let local = |a: usize| atoms.binary_search(&a).unwrap();
            let ai: Vec<usize> = ks.iter().map(|&k| local(self.atom_i[k])).collect();
            let aj: Vec<usize> = ks.iter().map(|&k| local(self.atom_j[k])).collect();
            let target: Vec<f64> = ks.iter().map(|&k| self.target[k]).collect();
            let mass: Vec<f64> = atoms.iter().map(|&a| self.inverse_mass[a]).collect();
            let mut l = Lincs::new(
                &ai,
                &aj,
                &target,
                &mass,
                self.expansion_order,
                self.rotations,
                self.tolerance,
                self.max_rotations,
            )?;
            l.parallel = Some(false);
            l.parts = Some(1);
            let m = 3 * atoms.len();
            split.push(Part {
                lincs: l,
                atoms,
                x_old: vec![0.0; m],
                x_new: vec![0.0; m],
            });
        }
        self.split = split;
        Ok(())
    }

    /// [`Lincs::positions`] on independent parts, one task per part per
    /// batch (the linear step and the rotations up to the first measure,
    /// then one rotation and measure per batch), with the whole solver's
    /// iteration control on the global largest error. `None` (and `x_new`
    /// untouched) on any failure: the caller then runs the whole solver,
    /// which reproduces Q's error and message exactly.
    fn positions_split(&mut self, n: usize, x_old: &[f64], x_new: &mut [f64]) -> Option<f64> {
        use rayon::prelude::*;
        let key = (
            n,
            self.expansion_order,
            self.rotations,
            self.max_rotations,
            self.tolerance.to_bits(),
            self.target
                .iter()
                .map(|t| t.to_bits())
                .collect::<Vec<u64>>(),
        );
        if self.split_key.as_ref() != Some(&key) {
            // Public settings or targets changed since the parts were built.
            self.split.clear();
            self.split_key = None;
            if self.build_split(n).is_err() {
                return None;
            }
            self.split_key = Some(key);
        }
        let run =
            |split: &mut Vec<Part>, f: &(dyn Fn(&mut Part) -> Option<f64> + Sync)| -> Option<f64> {
                let r: Vec<Option<f64>> = split.par_iter_mut().with_max_len(1).map(f).collect();
                let mut max = 0.0f64;
                for e in r {
                    let e = e?;
                    if e > max {
                        max = e;
                    }
                }
                Some(max)
            };
        let (rot, max_rot, tol) = (self.rotations, self.max_rotations, self.tolerance);
        let mut rotations = 0;
        let x_cur: &[f64] = x_new;
        let max_error = if max_rot == 0 {
            run(&mut self.split, &|p| {
                p.gather(x_old, x_cur);
                p.advance(true, 1, 0, true)
            })?
        } else {
            let first = rot.max(1);
            let mut e = run(&mut self.split, &|p| {
                p.gather(x_old, x_cur);
                p.advance(true, 1, first, true)
            })?;
            let mut iteration = first;
            while e > tol && iteration < max_rot {
                iteration += 1;
                e = run(&mut self.split, &|p| p.advance(false, 1, 1, true))?;
            }
            rotations = iteration;
            e
        };
        if max_error.is_nan() || max_error > tol {
            return None;
        }
        for p in &self.split {
            for (l, &a) in p.atoms.iter().enumerate() {
                x_new[3 * a..3 * a + 3].copy_from_slice(&p.x_new[3 * l..3 * l + 3]);
            }
        }
        self.last_rotations = rotations;
        Some(max_error)
    }

    fn positions_whole(&mut self, x_old: &[f64], x_new: &mut [f64]) -> Result<f64, LincsFailure> {
        if let Err(k) = self.linear_step(x_old, x_new) {
            return Err(LincsFailure {
                constraint: k + 1,
                error: None,
            });
        }
        let (mut max_error, mut worst, mut finite) = (f64::MAX, 0usize, true);
        let mut rotations = 0;
        for iteration in 1..=self.max_rotations {
            rotations = iteration;
            if let Err(k) = self.rotation_step(x_new) {
                return Err(LincsFailure {
                    constraint: k + 1,
                    error: None,
                });
            }
            if iteration >= self.rotations {
                (max_error, worst, finite) = self.measure(x_new);
                if !finite {
                    return Err(LincsFailure {
                        constraint: worst + 1,
                        error: None,
                    });
                }
                if max_error <= self.tolerance {
                    break;
                }
            }
        }
        if self.max_rotations == 0 {
            (max_error, worst, finite) = self.measure(x_new);
        }
        if !finite || max_error > self.tolerance {
            return Err(LincsFailure {
                constraint: worst + 1,
                error: Some(max_error),
            });
        }
        self.last_rotations = rotations;
        Ok(max_error)
    }

    /// `lincs_linear_step`; `Err` holds the 0-based failing constraint.
    fn linear_step(&mut self, x_old: &[f64], x_new: &mut [f64]) -> Result<(), usize> {
        let par = self.par();
        {
            let (ai, aj) = (&self.atom_i, &self.atom_j);
            let dir = |k: usize| -> Result<[f64; 3], usize> {
                let b = bond(x_old, ai[k], aj[k]);
                let l2 = dot(&b, &b);
                if !l2.is_finite() || l2 <= f64::MIN_POSITIVE {
                    return Err(k);
                }
                let s = l2.sqrt();
                Ok([b[0] / s, b[1] / s, b[2] / s])
            };
            let directions: Vec<Result<[f64; 3], usize>> = if par {
                (0..ai.len()).into_par_iter().map(dir).collect()
            } else {
                (0..ai.len()).map(dir).collect()
            };
            for (k, d) in directions.into_iter().enumerate() {
                self.direction[k] = d?;
            }
        }
        self.update_coupling_matrix();
        let (ai, aj) = (&self.atom_i, &self.atom_j);
        if !self.coupling.iter().all(|c| c.is_finite()) {
            return Err(0);
        }
        let (dirs, target, scale) = (&self.direction, &self.target, &self.scale);
        let x: &[f64] = x_new;
        let rhs = |k: usize| -> f64 {
            let b = bond(x, ai[k], aj[k]);
            let projected = dot(&dirs[k], &b);
            scale[k] * (projected - target[k])
        };
        if self.par() {
            self.rhs_a
                .par_iter_mut()
                .enumerate()
                .for_each(|(k, r)| *r = rhs(k));
        } else {
            for k in 0..self.len() {
                self.rhs_a[k] = rhs(k);
            }
        }
        if let Some(k) = self.rhs_a.iter().position(|r| !r.is_finite()) {
            return Err(k);
        }
        self.solve_expansion();
        if !self.solution.iter().all(|s| s.is_finite()) {
            return Err(0);
        }
        self.apply_solution(x_new);
        Ok(())
    }

    /// `lincs_rotation_step`; `Err` holds the 0-based failing constraint.
    fn rotation_step(&mut self, x_new: &mut [f64]) -> Result<(), usize> {
        const DOMAIN_TOL: f64 = 1.0e-12;
        let (ai, aj, target, scale) = (&self.atom_i, &self.atom_j, &self.target, &self.scale);
        let x: &[f64] = x_new;
        let rhs = |k: usize| -> Result<f64, usize> {
            let b = bond(x, ai[k], aj[k]);
            let l2 = dot(&b, &b);
            let t = target[k];
            let radicand = 2.0 * (t * t) - l2;
            if !l2.is_finite() || !radicand.is_finite() || radicand < -(DOMAIN_TOL * (t * t)) {
                return Err(k);
            }
            let projected = radicand.max(0.0).sqrt();
            Ok(scale[k] * (t - projected))
        };
        if self.par() {
            let r: Vec<Result<f64, usize>> = (0..self.len()).into_par_iter().map(rhs).collect();
            for (k, v) in r.into_iter().enumerate() {
                self.rhs_a[k] = v?;
            }
        } else {
            for k in 0..self.len() {
                self.rhs_a[k] = rhs(k)?;
            }
        }
        self.solve_expansion();
        if !self.solution.iter().all(|s| s.is_finite()) {
            return Err(0);
        }
        self.apply_solution(x_new);
        Ok(())
    }

    fn update_coupling_matrix(&mut self) {
        let (start, index, pre, dirs) = (
            &self.coupled_start,
            &self.coupled_index,
            &self.coupled_prefactor,
            &self.direction,
        );
        let row_fill = |row: usize, out: &mut [f64]| {
            for (o, p) in out.iter_mut().zip(start[row]..start[row + 1]) {
                *o = pre[p] * dot(&dirs[row], &dirs[index[p]]);
            }
        };
        if self.par() {
            // Split the coupling array into rows.
            let mut rows: Vec<&mut [f64]> = Vec::with_capacity(self.len());
            let mut rest: &mut [f64] = &mut self.coupling;
            for row in 0..start.len() - 1 {
                let (head, tail) = rest.split_at_mut(start[row + 1] - start[row]);
                rows.push(head);
                rest = tail;
            }
            rows.into_par_iter()
                .enumerate()
                .for_each(|(row, out)| row_fill(row, out));
        } else {
            for row in 0..start.len() - 1 {
                let (a, b) = (start[row], start[row + 1]);
                row_fill(row, &mut self.coupling[a..b]);
            }
        }
        // update_three_bond_polynomials
        for (g, rows) in self.triples.iter().enumerate() {
            let mut a = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for p in start[rows[i]]..start[rows[i] + 1] {
                    for j in 0..3 {
                        if index[p] == rows[j] {
                            a[i][j] = self.coupling[p];
                        }
                    }
                }
            }
            let second = a[0][1] * a[1][0] + a[0][2] * a[2][0] + a[1][2] * a[2][1];
            let determinant = a[0][1] * a[1][2] * a[2][0] + a[0][2] * a[2][1] * a[1][0];
            let mut power = [1.0, 0.0, 0.0];
            let mut coef = power;
            for _ in 0..self.expansion_order {
                power = [
                    determinant * power[2],
                    power[0] + second * power[2],
                    power[1],
                ];
                for c in 0..3 {
                    coef[c] += power[c];
                }
            }
            let mut poly = [[0.0f64; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    // matmul(a, a), accumulated over k from zero.
                    let mut square = 0.0;
                    for k in 0..3 {
                        square += a[i][k] * a[k][j];
                    }
                    poly[i][j] = coef[1] * a[i][j] + coef[2] * square;
                }
            }
            for i in 0..3 {
                poly[i][i] += coef[0];
            }
            self.triple_polynomial[g] = poly;
        }
        for (p, &(row, column)) in self.pairs.iter().enumerate() {
            let square = self.coupling[start[row]] * self.coupling[start[column]];
            let mut power = 1.0;
            let (mut even, mut odd) = (1.0, 0.0);
            let mut order = 1;
            while order <= self.expansion_order {
                odd += power;
                if order < self.expansion_order {
                    power *= square;
                    even += power;
                }
                order += 2;
            }
            self.pair_even[p] = even;
            self.pair_odd[p] = odd;
        }
    }

    fn solve_expansion(&mut self) {
        self.solution.copy_from_slice(&self.rhs_a);
        let start = &self.coupled_start;
        for (p, &(i, j)) in self.pairs.iter().enumerate() {
            let (even, odd) = (self.pair_even[p], self.pair_odd[p]);
            self.solution[i] = even * self.rhs_a[i] + odd * self.coupling[start[i]] * self.rhs_a[j];
            self.solution[j] = even * self.rhs_a[j] + odd * self.coupling[start[j]] * self.rhs_a[i];
        }
        for (g, &[i, j, k]) in self.triples.iter().enumerate() {
            let p = &self.triple_polynomial[g];
            let r = [self.rhs_a[i], self.rhs_a[j], self.rhs_a[k]];
            for (row, out) in [i, j, k].into_iter().enumerate() {
                self.solution[out] = p[row][0] * r[0] + p[row][1] * r[1] + p[row][2] * r[2];
            }
        }
        if self.complex_rows.is_empty() {
            return;
        }
        let par = self.par();
        for order in 1..=self.expansion_order {
            let (input, output) = if order % 2 == 1 {
                (&self.rhs_a, &mut self.rhs_b)
            } else {
                (&self.rhs_b, &mut self.rhs_a)
            };
            let (index, coupling) = (&self.coupled_index, &self.coupling);
            let product = |row: usize| -> f64 {
                let mut value = 0.0;
                for p in start[row]..start[row + 1] {
                    value += coupling[p] * input[index[p]];
                }
                value
            };
            if par {
                let values: Vec<f64> = self.complex_rows.par_iter().map(|&r| product(r)).collect();
                for (&row, value) in self.complex_rows.iter().zip(values) {
                    output[row] = value;
                    self.solution[row] += value;
                }
            } else {
                for &row in &self.complex_rows {
                    let value = product(row);
                    output[row] = value;
                    self.solution[row] += value;
                }
            }
        }
    }

    fn apply_solution(&self, x: &mut [f64]) {
        let correction = |k: usize| -> [f64; 3] {
            let d = &self.direction[k];
            let f = self.solution[k];
            let s = self.scale[k];
            [d[0] * s * f, d[1] * s * f, d[2] * s * f]
        };
        if self.par() {
            // Gather per atom in increasing constraint order: the serial
            // loop's order of updates of each atom.
            let corrections: Vec<[f64; 3]> =
                (0..self.len()).into_par_iter().map(correction).collect();
            x.par_chunks_mut(3).enumerate().for_each(|(a, xa)| {
                let m = self.inverse_mass[a];
                for &k in &self.atom_constraints[self.atom_start[a]..self.atom_start[a + 1]] {
                    let c = &corrections[k];
                    if self.atom_i[k] == a {
                        for d in 0..3 {
                            xa[d] -= m * c[d];
                        }
                    } else {
                        for d in 0..3 {
                            xa[d] += m * c[d];
                        }
                    }
                }
            });
        } else {
            for k in 0..self.len() {
                let (i, j) = (self.atom_i[k], self.atom_j[k]);
                let c = correction(k);
                let (mi, mj) = (self.inverse_mass[i], self.inverse_mass[j]);
                for d in 0..3 {
                    x[3 * i + d] -= mi * c[d];
                }
                for d in 0..3 {
                    x[3 * j + d] += mj * c[d];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! Ported from Q `dev`'s `test_lincs.f90` (same cases and tolerances),
    //! plus serial-versus-threaded bit equality.
    use super::*;

    #[test]
    fn es12_4_matches_gfortran() {
        assert_eq!(es12_4(2.1605e-4), "  2.1605E-04");
        assert_eq!(es12_4(1.0), "  1.0000E+00");
        assert_eq!(es12_4(0.0), "  0.0000E+00");
    }

    /// Q's `setup_lincs(ai, aj, target, mass, order, rotations)` (tolerance
    /// 1e-4, maximum rotations = rotations); atoms 1-based.
    fn setup(
        ai: &[usize],
        aj: &[usize],
        target: &[f64],
        mass: &[f64],
        order: usize,
        rot: usize,
    ) -> Lincs {
        setup_full(ai, aj, target, mass, order, rot, 1.0e-4, rot)
    }

    #[allow(clippy::too_many_arguments)]
    fn setup_full(
        ai: &[usize],
        aj: &[usize],
        target: &[f64],
        mass: &[f64],
        order: usize,
        rot: usize,
        tol: f64,
        max_rot: usize,
    ) -> Lincs {
        let ai: Vec<usize> = ai.iter().map(|a| a - 1).collect();
        let aj: Vec<usize> = aj.iter().map(|a| a - 1).collect();
        Lincs::new(&ai, &aj, target, mass, order, rot, tol, max_rot).unwrap()
    }

    /// Every row through the general Neumann series.
    fn generic(l: &Lincs) -> Lincs {
        let mut g = l.clone();
        g.pairs.clear();
        g.pair_even.clear();
        g.pair_odd.clear();
        g.triples.clear();
        g.triple_polynomial.clear();
        g.complex_rows = (0..g.len()).collect();
        g
    }

    fn bond_length(x: &[f64], i: usize, j: usize) -> f64 {
        let b = bond(x, i - 1, j - 1);
        dot(&b, &b).sqrt()
    }

    fn max_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    }

    fn zigzag(n: usize) -> Vec<f64> {
        let mut x = vec![0.0; 3 * n];
        for a in 1..n {
            x[3 * a] = x[3 * (a - 1)] + 0.8;
            x[3 * a + 1] = x[3 * (a - 1) + 1] + if (a + 1) % 2 == 0 { 0.6 } else { -0.6 };
        }
        x
    }

    fn converged_shake(
        old: &[f64],
        new: &mut [f64],
        ai: &[usize],
        aj: &[usize],
        target: &[f64],
        m: &[f64],
    ) {
        for _ in 0..10000 {
            for k in 0..ai.len() {
                let (i, j) = (ai[k] - 1, aj[k] - 1);
                let current = bond(new, i, j);
                let reference = bond(old, i, j);
                let difference = target[k] * target[k] - dot(&current, &current);
                let correction = difference / (2.0 * dot(&current, &reference) * (m[i] + m[j]));
                for c in 0..3 {
                    new[3 * i + c] += reference[c] * correction * m[i];
                    new[3 * j + c] -= reference[c] * correction * m[j];
                }
            }
            let e = (0..ai.len())
                .map(|k| (bond_length(new, ai[k], aj[k]) / target[k] - 1.0).abs())
                .fold(0.0, f64::max);
            if e < 2.0e-14 {
                return;
            }
        }
        panic!("reference SHAKE failed to converge");
    }

    #[test]
    fn single_constraint() {
        let mass = [1.0 / 12.0, 1.0 / 1.008];
        let old = [0.0, 0.0, 0.0, 1.09, 0.0, 0.0];
        let d = [0.01, -0.02, 0.0, 0.04, 0.05, 0.01];
        let mut x: Vec<f64> = old.iter().zip(d).map(|(a, b)| a + b).collect();
        let mut l = setup(&[1], &[2], &[1.09], &mass, 4, 1);
        let e = l.positions(&old, &mut x).unwrap();
        assert!((bond_length(&x, 1, 2) - 1.09).abs() <= 2.0e-14);
        assert!(e.abs() <= 2.0e-14);
    }

    #[test]
    fn pair_polynomial_matches_series() {
        let mass = [1.0 / 12.0, 1.0, 1.0];
        let old = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.5, 0.75f64.sqrt(), 0.0];
        let d = [0.01, 0.02, 0.0, -0.03, 0.02, 0.01, 0.04, -0.01, -0.02];
        for order in 0..=9 {
            let mut fast = setup_full(&[1, 1], &[2, 3], &[1.0, 1.0], &mass, order, 0, f64::MAX, 0);
            assert_eq!(fast.components(), (1, 0, 0));
            let mut slow = generic(&fast);
            let mut a: Vec<f64> = old.iter().zip(d).map(|(x, y)| x + y).collect();
            let mut b = a.clone();
            fast.positions(&old, &mut a).unwrap();
            slow.positions(&old, &mut b).unwrap();
            assert!(max_diff(&a, &b) <= 2.0e-15, "order {order}");
        }
    }

    #[test]
    fn triple_polynomial_matches_series() {
        for shape in 1..=3 {
            let mut mass = [1.0 / 12.0, 1.0, 0.5, 0.25];
            let mut old = vec![
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                -0.5,
                0.75f64.sqrt(),
                0.0,
                -0.5,
                -(0.75f64.sqrt()),
                0.0,
            ];
            let (mut ai, mut aj) = (vec![1, 1, 1], vec![2, 3, 4]);
            if shape == 2 {
                (ai, aj) = (vec![1, 2, 3], vec![2, 3, 4]);
                old = zigzag(4);
            } else if shape == 3 {
                (ai, aj) = (vec![1, 2, 3], vec![2, 3, 1]);
                mass[0] = 0.0;
            }
            let target: Vec<f64> = (0..3).map(|k| bond_length(&old, ai[k], aj[k])).collect();
            for order in 0..=12 {
                let mut fast = setup_full(&ai, &aj, &target, &mass, order, 2, f64::MAX, 2);
                assert_eq!(fast.components().1, 1);
                let mut slow = generic(&fast);
                let mut a: Vec<f64> = (0..12)
                    .map(|k| old[k] + 0.01 * (1.7 * (k + 1) as f64).sin())
                    .collect();
                let mut b = a.clone();
                fast.positions(&old, &mut a).unwrap();
                slow.positions(&old, &mut b).unwrap();
                assert!(max_diff(&a, &b) <= 4.0e-15, "shape {shape} order {order}");
            }
        }
    }

    #[test]
    fn coupled_chain_agrees_with_shake() {
        let n = 8;
        let old = zigzag(n);
        let ai: Vec<usize> = (1..n).collect();
        let aj: Vec<usize> = (2..=n).collect();
        let target = vec![1.0; n - 1];
        let mass: Vec<f64> = (1..=n)
            .map(|a| if a % 2 == 0 { 1.0 } else { 1.0 / 12.0 })
            .collect();
        let mut by_lincs: Vec<f64> = (0..3 * n)
            .map(|k| old[k] + 0.015 * (1.7 * (k + 1) as f64).sin())
            .collect();
        let mut by_shake = by_lincs.clone();
        let mut l = setup(&ai, &aj, &target, &mass, 8, 2);
        let e = l.positions(&old, &mut by_lincs).unwrap();
        converged_shake(&old, &mut by_shake, &ai, &aj, &target, &mass);
        assert!(e < 5.0e-7);
        assert!(max_diff(&by_lincs, &by_shake) < 5.0e-7);
    }

    #[test]
    fn expansion_order_converges() {
        let n = 7;
        let old = zigzag(n);
        let ai: Vec<usize> = (1..n).collect();
        let aj: Vec<usize> = (2..=n).collect();
        let target = vec![1.0; n - 1];
        let mass = vec![1.0; n];
        let mut low: Vec<f64> = (0..3 * n)
            .map(|k| old[k] + 0.03 * (0.9 * (k + 1) as f64).cos())
            .collect();
        let mut high = low.clone();
        let el = setup_full(&ai, &aj, &target, &mass, 0, 1, f64::MAX, 1)
            .positions(&old, &mut low)
            .unwrap();
        let eh = setup_full(&ai, &aj, &target, &mass, 8, 1, f64::MAX, 1)
            .positions(&old, &mut high)
            .unwrap();
        assert!(eh < el && eh < 1.0e-5);
    }

    #[test]
    fn orientation_invariance() {
        let mass = [0.2, 1.0, 0.1, 0.5];
        let old = zigzag(4);
        let d = [
            0.01, 0.0, -0.01, -0.02, 0.03, 0.01, 0.02, -0.01, 0.0, 0.0, 0.02, -0.02,
        ];
        let mut fwd: Vec<f64> = old.iter().zip(d).map(|(a, b)| a + b).collect();
        let mut rev = fwd.clone();
        setup(&[1, 2, 3], &[2, 3, 4], &[1.0; 3], &mass, 8, 2)
            .positions(&old, &mut fwd)
            .unwrap();
        setup(&[2, 2, 4], &[1, 3, 3], &[1.0; 3], &mass, 8, 2)
            .positions(&old, &mut rev)
            .unwrap();
        assert!(max_diff(&fwd, &rev) <= 2.0e-14);
    }

    #[test]
    fn rigid_triangle() {
        let target = [0.9572f64, 0.9572, 1.5139];
        let mass = [1.0 / 15.9994, 1.0 / 1.008, 1.0 / 1.008];
        let h = (target[0] * target[0] - 0.25 * target[2] * target[2]).sqrt();
        let old = [
            0.0,
            0.0,
            0.0,
            -0.5 * target[2],
            -h,
            0.0,
            0.5 * target[2],
            -h,
            0.0,
        ];
        let d = [0.01, -0.01, 0.02, -0.02, 0.03, -0.01, 0.02, 0.01, 0.015];
        let mut x: Vec<f64> = old.iter().zip(d).map(|(a, b)| a + b).collect();
        let e = setup(&[1, 1, 2], &[2, 3, 3], &target, &mass, 12, 3)
            .positions(&old, &mut x)
            .unwrap();
        assert!(e < 1.0e-7);
    }

    #[test]
    fn momentum_conservation() {
        let mass = [1.0 / 12.0, 1.0, 1.0, 1.0];
        let s = 0.75f64.sqrt();
        let old = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.5, s, 0.0, -0.5, -s, 0.0];
        let d = [
            0.01, 0.02, -0.01, 0.03, -0.02, 0.01, -0.02, 0.01, 0.03, 0.01, -0.03, -0.02,
        ];
        let mut x: Vec<f64> = old.iter().zip(d).map(|(a, b)| a + b).collect();
        let momentum = |x: &[f64]| {
            let mut p = [0.0; 3];
            for a in 0..4 {
                for c in 0..3 {
                    p[c] += (1.0 / mass[a]) * (x[3 * a + c] - old[3 * a + c]);
                }
            }
            p
        };
        let before = momentum(&x);
        setup(&[1, 1, 1], &[2, 3, 4], &[1.0; 3], &mass, 8, 2)
            .positions(&old, &mut x)
            .unwrap();
        assert!(max_diff(&momentum(&x), &before) <= 2.0e-13);
    }

    #[test]
    fn large_sparse_chain_stays_exact() {
        let n = 10000;
        let mut old = vec![0.0; 3 * n];
        for k in 0..n {
            old[3 * k] = k as f64;
        }
        let ai: Vec<usize> = (1..n).collect();
        let aj: Vec<usize> = (2..=n).collect();
        let mut x = old.clone();
        let e = setup(&ai, &aj, &vec![1.0; n - 1], &vec![1.0; n], 4, 1)
            .positions(&old, &mut x)
            .unwrap();
        assert!(e.abs() <= 1.0e-15);
    }

    #[test]
    fn initial_projection_converges() {
        let mut x = vec![0.0, 0.0, 0.0, 1.25, 0.1, 0.0, 2.1, 0.3, 0.0, 3.3, 0.2, 0.1];
        let e = setup(&[1, 2, 3], &[2, 3, 4], &[1.0; 3], &[1.0; 4], 8, 2)
            .initialize_positions(&mut x)
            .unwrap();
        assert!(e < 1.0e-12);
    }

    #[test]
    fn rotation_domain_failure() {
        let old = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut x = vec![0.0, 0.0, 0.0, 1.0, 2.0, 0.0];
        let f = setup(&[1], &[2], &[1.0], &[1.0, 1.0], 4, 1)
            .positions(&old, &mut x)
            .unwrap_err();
        assert_eq!(f.constraint, 1);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn adaptive_rotation_refinement() {
        let mass = [1.0 / 12.0, 1.0, 1.0, 1.0];
        let s = 0.75f64.sqrt();
        let old = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.5, s, 0.0, -0.5, -s, 0.0];
        let start = vec![
            -1.8836441176543875e-1,
            1.9731317000383438e-2,
            1.8327986864404769e-1,
            9.3303947901961759e-1,
            -1.6602487971708749e-1,
            1.0974330431556945e-1,
            -3.6225476137665025e-1,
            7.2078666824476545e-1,
            -1.0031881575786837e-1,
            -3.2891021029101153e-1,
            -8.0979454289487307e-1,
            -1.8557986337921914e-1,
        ];
        let mut fixed = start.clone();
        let ef = setup_full(&[1, 1, 1], &[2, 3, 4], &[1.0; 3], &mass, 8, 2, f64::MAX, 2)
            .positions(&old, &mut fixed)
            .unwrap();
        assert!(ef > 1.0e-4);
        let mut adaptive = start;
        let ea = setup_full(&[1, 1, 1], &[2, 3, 4], &[1.0; 3], &mass, 8, 2, 1.0e-6, 8)
            .positions(&old, &mut adaptive)
            .unwrap();
        assert!(ea <= 1.0e-6);
    }

    #[test]
    fn nonfinite_candidate_failure() {
        let old = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let mut x = old.to_vec();
        x[0] = f64::NAN;
        let f = setup_full(&[1], &[2], &[1.0], &[1.0, 1.0], 4, 1, 1.0e-6, 4)
            .positions(&old, &mut x)
            .unwrap_err();
        assert_eq!(f.constraint, 1);
    }

    /// A random hydrogen-rich network (isolated bonds, pairs, triples,
    /// larger components): the threaded loops must give the serial bits.
    #[test]
    fn threaded_path_is_bit_identical() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        // Chains of 1-6 heavy atoms, each with 0-3 hydrogens.
        let (mut ai, mut aj, mut target, mut mass, mut x) =
            (vec![], vec![], vec![], vec![], vec![]);
        let mut atom = 0usize;
        while ai.len() < 3000 {
            let heavy = 1 + (rnd() * 6.0) as usize;
            let base = [rnd() * 40.0, rnd() * 40.0, rnd() * 40.0];
            let mut previous: Option<usize> = None;
            for h in 0..heavy {
                let c = atom;
                mass.push(1.0 / 12.011);
                x.extend([
                    base[0] + 1.5 * h as f64,
                    base[1] + 0.3 * (h % 2) as f64,
                    base[2],
                ]);
                atom += 1;
                if let Some(p) = previous {
                    ai.push(p);
                    aj.push(c);
                    let b = bond(&x, p, c);
                    target.push(dot(&b, &b).sqrt());
                }
                previous = Some(c);
                for k in 0..(rnd() * 4.0) as usize {
                    mass.push(1.0 / 1.008);
                    let ang = k as f64 * 2.1;
                    x.extend([
                        x[3 * c] + 0.3 * ang.cos(),
                        x[3 * c + 1] + 1.0,
                        x[3 * c + 2] + 0.9 * ang.sin(),
                    ]);
                    ai.push(c);
                    aj.push(atom);
                    let b = bond(&x, c, atom);
                    target.push(dot(&b, &b).sqrt());
                    atom += 1;
                }
            }
        }
        let old = x.clone();
        let cand: Vec<f64> = x.iter().map(|v| v + 0.01 * (rnd() - 0.5)).collect();
        let mut serial = Lincs::qdyn(&ai, &aj, &target, &mass).unwrap();
        let (p, t, c) = serial.components();
        assert!(p > 0 && t > 0 && c > 0, "{p} {t} {c}");
        let mut threaded = serial.clone();
        serial.parallel = Some(false);
        threaded.parallel = Some(true);
        // Whole solver on both sides, whatever RUSTFEP_THREADS is.
        serial.parts = Some(1);
        threaded.parts = Some(1);
        let cand2 = cand.clone();
        let (mut a, mut b) = (cand.clone(), cand);
        let ea = serial.positions(&old, &mut a).unwrap();
        let eb = threaded.positions(&old, &mut b).unwrap();
        assert_eq!(ea.to_bits(), eb.to_bits());
        assert!(a.iter().zip(&b).all(|(u, v)| u.to_bits() == v.to_bits()));
        // The initial projection is serial in both; the measure is shared.
        assert_eq!(serial.measure(&a), threaded.measure(&b));
        // Split into independent parts: the same bits and error value.
        for n in [2, 3, 8, 64] {
            let mut split = serial.clone();
            split.parts = Some(n);
            let mut c = cand2.clone();
            let ec = split.positions(&old, &mut c).unwrap();
            assert_eq!(ea.to_bits(), ec.to_bits(), "parts {n}");
            assert!(
                a.iter().zip(&c).all(|(u, v)| u.to_bits() == v.to_bits()),
                "parts {n}"
            );
            assert!(split.split.len() > 1);
        }
        // Changing settings or a target after a split solve rebuilds the
        // parts (Astra's review of fc826d5): compare with the whole solver.
        let mut split = serial.clone();
        split.parts = Some(2);
        let mut c = cand2.clone();
        split.positions(&old, &mut c).unwrap();
        for change in 0..3 {
            let mut whole = serial.clone();
            whole.parts = Some(1);
            match change {
                0 => {
                    split.target[5] *= 1.001;
                    whole.target[5] = split.target[5];
                }
                1 => {
                    split.expansion_order = 4;
                    whole.target[5] = split.target[5];
                    whole.expansion_order = 4;
                }
                _ => {
                    split.parts = Some(8);
                    whole.target[5] = split.target[5];
                    whole.expansion_order = 4;
                }
            }
            let (mut w, mut c) = (cand2.clone(), cand2.clone());
            let ew = whole.positions(&old, &mut w);
            let ec = split.positions(&old, &mut c);
            assert_eq!(
                ew.map(f64::to_bits),
                ec.map(f64::to_bits),
                "change {change}"
            );
            assert!(
                w.iter().zip(&c).all(|(u, v)| u.to_bits() == v.to_bits()),
                "change {change}"
            );
            assert_eq!(whole.measure(&w), split.measure(&c), "change {change}");
        }
        // A failure leaves the parts path to the whole solver: same error.
        let mut bad = cand2.clone();
        bad[3 * ai[7]] = f64::NAN;
        let mut whole = serial.clone();
        whole.parts = Some(1);
        let mut split = serial.clone();
        split.parts = Some(4);
        let (mut b1, mut b2) = (bad.clone(), bad);
        assert_eq!(
            whole.positions(&old, &mut b1).unwrap_err(),
            split.positions(&old, &mut b2).unwrap_err()
        );
        assert!(b1.iter().zip(&b2).all(|(u, v)| u.to_bits() == v.to_bits()));
    }

    /// A random hydrogen-rich network (isolated bonds, pairs, triples,
    /// larger components) with at least `n` constraints.
    #[allow(clippy::type_complexity)]
    fn network(mut seed: u64, n: usize) -> (Vec<usize>, Vec<usize>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let (mut ai, mut aj, mut target, mut mass, mut x) =
            (vec![], vec![], vec![], vec![], vec![]);
        let mut atom = 0usize;
        while ai.len() < n {
            let heavy = 1 + (rnd() * 6.0) as usize;
            let base = [rnd() * 40.0, rnd() * 40.0, rnd() * 40.0];
            let mut previous: Option<usize> = None;
            for h in 0..heavy {
                let c = atom;
                mass.push(1.0 / 12.011);
                x.extend([
                    base[0] + 1.5 * h as f64,
                    base[1] + 0.3 * (h % 2) as f64,
                    base[2],
                ]);
                atom += 1;
                if let Some(p) = previous {
                    ai.push(p);
                    aj.push(c);
                    let b = bond(&x, p, c);
                    target.push(dot(&b, &b).sqrt());
                }
                previous = Some(c);
                for k in 0..(rnd() * 4.0) as usize {
                    mass.push(1.0 / 1.008);
                    let ang = k as f64 * 2.1;
                    x.extend([
                        x[3 * c] + 0.3 * ang.cos(),
                        x[3 * c + 1] + 1.0,
                        x[3 * c + 2] + 0.9 * ang.sin(),
                    ]);
                    ai.push(c);
                    aj.push(atom);
                    let b = bond(&x, c, atom);
                    target.push(dot(&b, &b).sqrt());
                    atom += 1;
                }
            }
        }
        (ai, aj, target, mass, x)
    }

    fn jitter(x: &[f64], seed: u64, scale: f64) -> Vec<f64> {
        let mut s = seed;
        x.iter()
            .map(|v| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                v + scale * (((s >> 11) as f64) / ((1u64 << 53) as f64) - 0.5)
            })
            .collect()
    }

    fn whole_and_split(l: &Lincs, n: usize) -> (Lincs, Lincs) {
        let (mut w, mut s) = (l.clone(), l.clone());
        w.parts = Some(1);
        s.parts = Some(n);
        (w, s)
    }

    fn same_bits(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(u, v)| u.to_bits() == v.to_bits())
    }

    /// Astra's review of the split: every part holds whole connected
    /// components, the parts' atoms are disjoint, and together they cover
    /// every constraint and every constrained atom exactly once.
    #[test]
    fn split_parts_cover_disjoint_whole_components() {
        let (ai, aj, target, mass, _) = network(7, 3000);
        let l = Lincs::qdyn(&ai, &aj, &target, &mass).unwrap();
        for n in [2, 3, 8, 64, 10_000] {
            let mut s = l.clone();
            s.build_split(n).unwrap();
            assert!(
                s.split.len() > 1 && s.split.len() <= n,
                "n {n}: {} parts",
                s.split.len()
            );
            let mut owner = vec![usize::MAX; mass.len()];
            for (p, part) in s.split.iter().enumerate() {
                for &a in &part.atoms {
                    assert_eq!(owner[a], usize::MAX, "atom {a} in two parts");
                    owner[a] = p;
                }
                assert!(part.atoms.windows(2).all(|w| w[0] < w[1]));
            }
            assert_eq!(
                s.split.iter().map(|p| p.lincs.len()).sum::<usize>(),
                l.len()
            );
            for k in 0..l.len() {
                let (i, j) = (l.atom_i[k], l.atom_j[k]);
                assert!(
                    owner[i] != usize::MAX && owner[i] == owner[j],
                    "constraint {k} split"
                );
            }
            let constrained: std::collections::BTreeSet<usize> =
                ai.iter().chain(&aj).copied().collect();
            assert_eq!(
                owner.iter().filter(|&&o| o != usize::MAX).count(),
                constrained.len()
            );
        }
    }

    /// Per step over a short trajectory (each step starts from the previous
    /// result): coordinates, returned error, rotation count and the full
    /// measure (largest error, worst constraint, finiteness) equal the whole
    /// solver's, for several part counts and tolerances (so the rotation
    /// count varies between its minimum and its maximum).
    #[test]
    fn split_matches_whole_per_step_iterations_and_residuals() {
        let (ai, aj, target, mass, x0) = network(11, 2500);
        for (tol, rot, max_rot) in [
            (1.0e-6, 2, 8),
            (1.0e-9, 2, 8),
            (1.0e-12, 1, 4),
            (1.0e-4, 1, 8),
        ] {
            let l = Lincs::new(&ai, &aj, &target, &mass, 8, rot, tol, max_rot).unwrap();
            for n in [2, 3, 8, 64] {
                let (mut w, mut s) = whole_and_split(&l, n);
                let (mut xw, mut xs) = (x0.clone(), x0.clone());
                let mut seen = std::collections::BTreeSet::new();
                for step in 0..12u64 {
                    let cand = jitter(&xw, 1000 + step, 0.02);
                    assert!(same_bits(&xw, &xs));
                    let (mut nw, mut ns) = (cand.clone(), cand);
                    let rw = w.positions(&xw, &mut nw);
                    let rs = s.positions(&xs, &mut ns);
                    match (&rw, &rs) {
                        (Ok(a), Ok(b)) => {
                            assert_eq!(a.to_bits(), b.to_bits(), "tol {tol} n {n} step {step}");
                            assert_eq!(
                                w.last_rotations, s.last_rotations,
                                "tol {tol} n {n} step {step}"
                            );
                            seen.insert(w.last_rotations);
                        }
                        _ => assert_eq!(rw, rs, "tol {tol} n {n} step {step}"),
                    }
                    assert!(same_bits(&nw, &ns), "tol {tol} n {n} step {step}");
                    let (mw, ms) = (w.measure(&nw), s.measure(&ns));
                    assert_eq!((mw.0.to_bits(), mw.1, mw.2), (ms.0.to_bits(), ms.1, ms.2));
                    if rw.is_err() {
                        break;
                    }
                    (xw, xs) = (nw, ns);
                }
                eprintln!("tol {tol} rot {rot}..{max_rot} n {n}: rotation counts {seen:?}");
            }
        }
    }

    /// Failures: non-finite and signed-zero inputs, several failing
    /// components in different parts, and a tolerance not reached within the
    /// maximum rotations. The split path must leave `x` untouched when it
    /// gives up, and the public result must equal the whole solver's
    /// (first failing constraint, error value and coordinates).
    #[test]
    fn split_failures_fall_back_with_whole_solver_errors() {
        let (ai, aj, target, mass, x0) = network(23, 2000);
        let l = Lincs::qdyn(&ai, &aj, &target, &mass).unwrap();
        let cand = jitter(&x0, 5, 0.01);
        let mut s0 = l.clone();
        s0.build_split(8).unwrap();
        // Constraints of the first and last parts (different components).
        let first_atom = s0.split[0].atoms[0];
        let last_atom = *s0.split.last().unwrap().atoms.last().unwrap();
        type Edit = Box<dyn Fn(&mut Vec<f64>)>;
        let cases: Vec<(&str, Edit)> = vec![
            (
                "nan in one part",
                Box::new(move |c: &mut Vec<f64>| c[3 * last_atom] = f64::NAN),
            ),
            (
                "nan in two parts",
                Box::new(move |c: &mut Vec<f64>| {
                    c[3 * first_atom + 1] = f64::NAN;
                    c[3 * last_atom] = f64::NAN;
                }),
            ),
            (
                "inf",
                Box::new(move |c: &mut Vec<f64>| c[3 * first_atom + 2] = f64::INFINITY),
            ),
            (
                "negative nan payload",
                Box::new(move |c: &mut Vec<f64>| c[3 * last_atom + 1] = -f64::NAN),
            ),
            (
                "huge displacement",
                Box::new(move |c: &mut Vec<f64>| {
                    c[3 * first_atom] += 1.0e6;
                    c[3 * last_atom] -= 1.0e6;
                }),
            ),
        ];
        for (name, edit) in &cases {
            for n in [2, 8, 64] {
                let mut bad = cand.clone();
                edit(&mut bad);
                let (mut w, mut s) = whole_and_split(&l, n);
                let mut direct = s.clone();
                let mut untouched = bad.clone();
                if direct.positions_split(n, &x0, &mut untouched).is_none() {
                    assert!(
                        same_bits(&untouched, &bad),
                        "{name}: split modified x before falling back"
                    );
                }
                let (mut bw, mut bs) = (bad.clone(), bad);
                let rw = w.positions(&x0, &mut bw);
                let rs = s.positions(&x0, &mut bs);
                assert_eq!(rw, rs, "{name} n {n}");
                assert!(same_bits(&bw, &bs), "{name} n {n}");
            }
        }
        // Signed zeros (coordinates at the origin) must give the same bits.
        let mut z = cand.clone();
        for v in z.iter_mut().step_by(7) {
            *v = -0.0;
        }
        let mut zo = x0.clone();
        for v in zo.iter_mut().step_by(7) {
            *v = 0.0;
        }
        let (mut w, mut s) = whole_and_split(&l, 8);
        let (mut a, mut b) = (z.clone(), z);
        assert_eq!(w.positions(&zo, &mut a), s.positions(&zo, &mut b));
        assert!(same_bits(&a, &b));
        // Tolerance unreachable within the rotation limit: whole solver's
        // error (constraint and value), split falls back on untouched x.
        let tight = Lincs::new(&ai, &aj, &target, &mass, 1, 1, 1.0e-15, 1).unwrap();
        let (mut w, mut s) = whole_and_split(&tight, 8);
        let big = jitter(&x0, 99, 0.3);
        let (mut a, mut b) = (big.clone(), big.clone());
        let (rw, rs) = (w.positions(&x0, &mut a), s.positions(&x0, &mut b));
        assert!(rw.is_err(), "expected the tight tolerance to fail");
        assert_eq!(rw, rs);
        assert!(same_bits(&a, &b));
    }
}
