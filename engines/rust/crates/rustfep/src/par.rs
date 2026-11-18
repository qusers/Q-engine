//! Deterministic multithreading.
//!
//! rustFEP must give the same bits as Q's serial code on any number of
//! threads. The pair kernels therefore split into phases:
//!
//! 1. **Terms** (parallel): every *unit* (one pair, or one pair in one FEP
//!    state) yields its `dv` and energy terms independently. `dv` is written
//!    to the unit's two places in the per-atom rows; each place is written
//!    once, so the schedule does not matter.
//! 2. **Accumulation** in Q's order: [`Rows`] lists, per atom, the updates
//!    Q's serial loop makes to that atom's gradient, in that loop's order.
//!    Atoms are split across threads; each atom's sum is formed by one
//!    thread in that order, so every gradient component gets exactly Q's
//!    sequence of floating-point operations. Q's update of atom `i` is
//!    `d − dv·(x_j − x_i)` and of `j` is `d + dv·(x_j − x_i)`; with `a` the
//!    row's atom and `o` its partner both equal `d + dv·(x_a − x_o)` bit for
//!    bit (`x_a − x_o` is exactly `−(x_o − x_a)`, and `d − p` is by
//!    definition `d + (−p)`; only a NaN's sign could differ).
//! 3. **Energies**: each kernel replays its energy sums in Q's order over
//!    the stored terms, alongside phase 2.
//!
//! With one thread the kernels run Q's serial loops directly.

use rayon::prelude::*;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The number of worker threads: `RUSTFEP_THREADS` (default 1). The global
/// pool is built on first use.
pub fn threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        let n = std::env::var("RUSTFEP_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1);
        if n > 1 {
            // Ignore an already-built pool (tests may initialise it first).
            let _ = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build_global();
        }
        n
    })
}

/// One gradient update in Q's serial order: the row's atom, its partner
/// and the unit (pair, or pair and state) whose `dv` it uses.
#[derive(Debug, Clone, Copy)]
pub struct Update {
    pub atom: u32,
    pub other: u32,
    pub unit: u32,
}

/// Per-atom gradient updates in Q's serial order (compressed rows).
#[derive(Debug, Clone, Default)]
pub struct Rows {
    /// Row `a` is `other[start[a]..start[a + 1]]`.
    start: Vec<u32>,
    other: Vec<u32>,
    /// Per unit, the row positions of its updates (`[i side, j side]`).
    at: Vec<[u32; 2]>,
}

impl Rows {
    /// From the updates of `nunits` units in Q's serial order; each unit has
    /// exactly two updates, its `i` side first. A stable counting sort keeps
    /// the serial order within each row.
    pub fn new(natom: usize, nunits: usize, serial: &[Update]) -> Rows {
        let mut start = vec![0u32; natom + 1];
        for u in serial {
            start[u.atom as usize + 1] += 1;
        }
        for a in 0..natom {
            start[a + 1] += start[a];
        }
        let mut fill = start.clone();
        let mut other = vec![0u32; serial.len()];
        let mut at = vec![[u32::MAX; 2]; nunits];
        for u in serial {
            let k = fill[u.atom as usize];
            fill[u.atom as usize] += 1;
            other[k as usize] = u.other;
            let slot = &mut at[u.unit as usize];
            if slot[0] == u32::MAX {
                slot[0] = k;
            } else {
                slot[1] = k;
            }
        }
        Rows { start, other, at }
    }

    /// Number of updates.
    pub fn len(&self) -> usize {
        self.other.len()
    }

    pub fn is_empty(&self) -> bool {
        self.other.is_empty()
    }

    /// Phase 1: for every unit `u`, `(dv, e) = f(u)`; `e` goes to `terms[u]`
    /// and `dv` to the unit's row places. Units run in parallel.
    pub fn compute<E, F>(&self, terms: &mut Vec<E>, dv: &mut Scalars, f: F)
    where
        E: Send + Copy + Default,
        F: Fn(usize) -> (f64, E) + Sync,
    {
        let n = self.at.len();
        terms.resize(n, E::default());
        dv.resize(self.other.len());
        let dv = &*dv;
        const CHUNK: usize = 2048;
        terms[..n]
            .par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(c, chunk)| {
                for (k, slot) in chunk.iter_mut().enumerate() {
                    let u = c * CHUNK + k;
                    let (v, e) = f(u);
                    *slot = e;
                    let [pi, pj] = self.at[u];
                    dv.set(pi as usize, v);
                    dv.set(pj as usize, v);
                }
            });
    }

    /// Phase 2: adds `dv·(x_a − x_o)` to each atom's gradient in row order
    /// (see the module notes); rows run in parallel.
    pub fn apply(&self, dv: &Scalars, x: &[f64], d: &mut [f64]) {
        const BLOCK: usize = 64;
        let natom = self.start.len() - 1;
        let start = &self.start;
        d[..3 * natom]
            .par_chunks_mut(3 * BLOCK)
            .enumerate()
            .for_each(|(b, chunk)| {
                for (k, dout) in chunk.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    let a = b * BLOCK + k;
                    let (lo, hi) = (start[a] as usize, start[a + 1] as usize);
                    if lo == hi {
                        continue;
                    }
                    let xa = [x[3 * a], x[3 * a + 1], x[3 * a + 2]];
                    // The running sum stays in registers (one store per atom).
                    let mut da = *dout;
                    for (k, &o) in (lo..hi).zip(&self.other[lo..hi]) {
                        let v = dv.get(k);
                        let o = o as usize;
                        let xo: &[f64; 3] = x[3 * o..3 * o + 3].try_into().unwrap();
                        da[0] += v * (xa[0] - xo[0]);
                        da[1] += v * (xa[1] - xo[1]);
                        da[2] += v * (xa[2] - xo[2]);
                    }
                    *dout = da;
                }
            });
    }

    /// Phases 1–3: `f` gives each unit's `dv` and energy terms; `energies`
    /// replays Q's energy sums over the terms while the gradient rows are
    /// applied.
    pub fn run<E, R, F, G>(
        &self,
        buf: &mut Buffers<E>,
        x: &[f64],
        d: &mut [f64],
        f: F,
        energies: G,
    ) -> R
    where
        E: Send + Sync + Copy + Default,
        R: Send,
        F: Fn(usize) -> (f64, E) + Sync,
        G: FnOnce(&[E]) -> R + Send,
    {
        self.compute(&mut buf.terms, &mut buf.dv, f);
        let n = self.at.len();
        let (terms, dv) = (&buf.terms[..n], &buf.dv);
        rayon::join(|| energies(terms), || self.apply(dv, x, d)).0
    }
}

/// Reusable buffers of one kernel: per unit its energy terms, per update
/// its `dv`.
#[derive(Debug, Default)]
pub struct Buffers<E> {
    pub terms: Vec<E>,
    pub dv: Scalars,
}

/// A buffer of `f64` that parallel tasks write by position (each position
/// once) without `unsafe` (relaxed atomic stores and loads are plain stores
/// and loads; the pool's fork–join orders writes before reads).
#[derive(Debug, Default)]
pub struct Scalars {
    cells: Vec<AtomicU64>,
}

impl Scalars {
    pub fn resize(&mut self, n: usize) {
        if self.cells.len() < n {
            self.cells.resize_with(n, || AtomicU64::new(0));
        }
    }

    #[inline(always)]
    pub fn set(&self, k: usize, v: f64) {
        self.cells[k].store(v.to_bits(), Relaxed);
    }

    #[inline(always)]
    pub fn get(&self, k: usize) -> f64 {
        f64::from_bits(self.cells[k].load(Relaxed))
    }
}
