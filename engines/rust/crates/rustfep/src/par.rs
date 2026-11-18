//! Deterministic multithreading.
//!
//! rustFEP must give the same bits as Q's serial code on any number of
//! threads. The force kernels therefore split into two phases:
//!
//! 1. **Terms** (parallel): every pair's gradient increments (Q's
//!    `dv·dx` products) and energy terms are computed independently into
//!    slots of a buffer. Each slot is written once, so the schedule does not
//!    matter.
//! 2. **Accumulation** in Q's order: an [`Scatter`] lists, per atom, the
//!    slots that Q adds to (or subtracts from) that atom's gradient, in the
//!    order of Q's serial loop. Atoms are split across threads; each atom's
//!    sum is formed by one thread in that order, so every gradient component
//!    gets exactly Q's sequence of floating-point operations. Energy sums are
//!    replayed in Q's order by one pass over the buffer.
//!
//! With one thread the kernels run Q's serial loop directly.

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

/// Per-atom accumulation rows in Q's serial order (compressed rows).
///
/// Built from the atoms of a kernel's gradient updates in serial order; for
/// each update it gives the position in its atom's row. A kernel writes
/// each update's signed increment (`−g` for Q's `d = d − g`, which is the
/// same IEEE operation as `d + (−g)`) to that position, and
/// [`Scatter::apply`] then adds every row's values to its atom in order.
#[derive(Debug, Clone, Default)]
pub struct Scatter {
    /// Row `a` is `values[start[a]..start[a + 1]]`.
    start: Vec<u32>,
    /// For the `k`-th update in serial order, its position in the rows.
    pub pos: Vec<u32>,
}

impl Scatter {
    /// `atoms[k]` is the atom of the `k`-th gradient update in Q's serial
    /// order. A stable counting sort keeps that order within each row.
    pub fn new(natom: usize, atoms: &[u32]) -> Scatter {
        let mut start = vec![0u32; natom + 1];
        for &a in atoms {
            start[a as usize + 1] += 1;
        }
        for a in 0..natom {
            start[a + 1] += start[a];
        }
        let mut fill = start.clone();
        let pos = atoms
            .iter()
            .map(|&a| {
                let k = fill[a as usize];
                fill[a as usize] += 1;
                k
            })
            .collect();
        Scatter { start, pos }
    }

    /// Row starts (`natom + 1` entries).
    pub fn start(&self) -> &[u32] {
        &self.start
    }

    /// Number of updates.
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }
}

/// A buffer of `f64` that parallel tasks write by position (each position
/// once) without `unsafe` (relaxed atomic stores and loads are plain stores
/// and loads; the pool's fork–join orders writes before reads).
#[derive(Debug, Default)]
pub struct Scalars {
    cells: Vec<AtomicU64>,
}

impl Clone for Scalars {
    fn clone(&self) -> Scalars {
        Scalars::default()
    }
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
