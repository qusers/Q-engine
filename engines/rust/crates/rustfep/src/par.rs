//! Deterministic multithreading.
//!
//! rustFEP must give the same bits as Q's serial code on any number of
//! threads. The pair kernels therefore split into phases:
//!
//! 1. **Terms** (parallel): every *unit* (one pair, or one pair in one FEP
//!    state) yields its `dv` and energy terms independently into its own
//!    slot, so the schedule does not matter.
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

static DEFAULT_THREADS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
static THREADS: OnceLock<usize> = OnceLock::new();

/// Sets the thread count used when `RUSTFEP_THREADS` is not set (the
/// Python API's `set_threads`). Effective only before the first
/// [`threads`]; [`threads_if_started`] tells whether the pool exists.
pub fn set_default_threads(n: usize) {
    DEFAULT_THREADS.store(n.max(1), std::sync::atomic::Ordering::Relaxed);
}

/// The thread count, if the pool has been built (by a first [`threads`]).
pub fn threads_if_started() -> Option<usize> {
    THREADS.get().copied()
}

/// The number of worker threads: `RUSTFEP_THREADS` (default 1, or the
/// count given to [`set_default_threads`]). The global pool is built on
/// first use.
pub fn threads() -> usize {
    *THREADS.get_or_init(|| {
        let n = std::env::var("RUSTFEP_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| DEFAULT_THREADS.load(std::sync::atomic::Ordering::Relaxed));
        {
            // Also with one thread: code shared with the threaded paths (the
            // LRF field build) then runs on a single worker instead of
            // rayon's default pool. Ignore an already-built pool (tests may
            // initialise it first).
            let mut pool = rayon::ThreadPoolBuilder::new().num_threads(n);
            // Linux: one worker per allowed CPU, as `mpirun` binds its
            // processes. Unpinned workers can share a core for long
            // stretches when the allowed CPUs span sockets (measured on a
            // two-socket node: runs of 16 or 25 ms/step at random).
            // `RUSTFEP_PIN=0` leaves placement to the scheduler. Scheduling
            // only; results are unaffected.
            if cfg!(target_os = "linux")
                && n > 1
                && std::env::var("RUSTFEP_PIN").as_deref() != Ok("0")
                && let Some(cpus) = core_affinity::get_core_ids().filter(|c| c.len() >= n)
            {
                pool = pool.start_handler(move |i| {
                    core_affinity::set_for_current(cpus[i % cpus.len()]);
                });
            }
            let _ = pool.build_global();
        }
        n
    })
}

static DEFAULT_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Sets the mode used when `RUSTFEP_FAST` is not set. The library default
/// is the exact mode (bit-identical to serial Q, which the oracles need);
/// the `rustfep qdyn` command selects the fast mode (user, 2026-11-19).
/// Call before the first [`fast`].
pub fn set_default_fast(fast: bool) {
    DEFAULT_FAST.store(fast, std::sync::atomic::Ordering::Relaxed);
}

static FAST: OnceLock<bool> = OnceLock::new();

/// The mode, if it has been fixed (by a first [`fast`]).
pub fn fast_if_started() -> Option<bool> {
    FAST.get().copied()
}

/// Whether the fast threaded mode is selected (see [`run_blocks`]):
/// `RUSTFEP_FAST=0` selects the exact mode, any other value the fast mode;
/// unset, the default of [`set_default_fast`].
pub fn fast() -> bool {
    *FAST.get_or_init(|| match std::env::var("RUSTFEP_FAST") {
        Ok(v) if !v.is_empty() => v != "0",
        _ => DEFAULT_FAST.load(std::sync::atomic::Ordering::Relaxed),
    })
}

/// Whether the Metal GPU path is requested: `RUSTFEP_METAL` set to anything
/// but `0` (opt-in; it implies the fast mode; `docs/metal.md`). A build
/// without the `metal` feature refuses the request (`System::new`).
pub fn metal() -> bool {
    static METAL: OnceLock<bool> = OnceLock::new();
    *METAL.get_or_init(|| std::env::var("RUSTFEP_METAL").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Number of pair blocks of the fast mode: 32 unless `RUSTFEP_BLOCKS` sets
/// another. It does not depend on the number of threads, so results do not
/// either; a different block count changes the rounding of the sums.
pub fn blocks() -> usize {
    static BLOCKS: OnceLock<usize> = OnceLock::new();
    *BLOCKS.get_or_init(|| {
        std::env::var("RUSTFEP_BLOCKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(32)
    })
}

/// Block `b` of `n` items split into [`blocks`] nearly equal ranges.
pub fn block_range(n: usize, b: usize) -> std::ops::Range<usize> {
    let nb = blocks();
    b * n / nb..(b + 1) * n / nb
}

/// Fast mode: task `k` runs `f(k, buffer_k)` with its private (zeroed)
/// gradient buffer; tasks run on the pool (or in turn with one thread).
/// Each task's result depends only on `k`, so the schedule does not matter.
#[allow(clippy::type_complexity)]
pub fn run_blocks<R, F>(bufs: &mut [Vec<f64>], f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize, &mut [f64]) -> R + Sync,
{
    let task = |(k, b): (usize, &mut Vec<f64>)| {
        let t = profile::start();
        b.fill(0.0);
        let t = profile::lap(profile::FILL, t);
        let r = f(k, b);
        profile::lap(profile::KERNELS, t);
        r
    };
    if threads() > 1 {
        // Longest-first: the blocks are started in decreasing order of their
        // time at the previous call (index order the first time), and each
        // worker takes the next block from a shared counter. Which thread
        // runs a block, and when, does not change its result.
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};
        static COST: Mutex<Vec<u64>> = Mutex::new(Vec::new());
        let n = bufs.len();
        let order: Vec<usize> = {
            let cost = COST.lock().unwrap_or_else(|e| e.into_inner());
            let mut order: Vec<usize> = (0..n).collect();
            if cost.len() == n {
                order.sort_by_key(|&k| std::cmp::Reverse(cost[k]));
            }
            order
        };
        let slots: Vec<Mutex<(&mut Vec<f64>, Option<R>, u64)>> =
            bufs.iter_mut().map(|b| Mutex::new((b, None, 0))).collect();
        let next = AtomicUsize::new(0);
        let work = || {
            loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&k) = order.get(i) else { break };
                let mut slot = slots[k].lock().unwrap_or_else(|e| e.into_inner());
                let t = std::time::Instant::now();
                let r = task((k, &mut *slot.0));
                slot.2 = t.elapsed().as_nanos() as u64;
                slot.1 = Some(r);
            }
        };
        rayon::scope(|s| {
            for _ in 1..threads().min(n) {
                s.spawn(|_| work());
            }
            work();
        });
        let mut cost = Vec::with_capacity(n);
        let out = slots
            .into_iter()
            .map(|m| {
                let (_, r, ns) = m.into_inner().unwrap_or_else(|e| e.into_inner());
                cost.push(ns);
                r.expect("every block ran")
            })
            .collect();
        *COST.lock().unwrap_or_else(|e| e.into_inner()) = cost;
        out
    } else {
        bufs.iter_mut().enumerate().map(task).collect()
    }
}

/// Fast mode: `d[k] = ((bufs[0][k] + bufs[1][k]) + …)`, in buffer order for
/// every component (elements in parallel).
pub fn reduce_blocks(bufs: &[Vec<f64>], d: &mut [f64]) {
    const CHUNK: usize = 1536;
    let part = |(c, out): (usize, &mut [f64])| {
        let (lo, hi) = (c * CHUNK, c * CHUNK + out.len());
        out.copy_from_slice(&bufs[0][lo..hi]);
        for b in &bufs[1..] {
            for (o, v) in out.iter_mut().zip(&b[lo..hi]) {
                *o += v;
            }
        }
    };
    if threads() > 1 {
        d.par_chunks_mut(CHUNK).enumerate().for_each(part);
    } else {
        d.chunks_mut(CHUNK).enumerate().for_each(part);
    }
}

/// Whether workers poll between the parallel regions of the MD steps
/// (`RUSTFEP_SPIN` set to anything but `0`; opt-in, see [`keep_awake`]).
pub fn spin() -> bool {
    static SPIN: OnceLock<bool> = OnceLock::new();
    *SPIN.get_or_init(|| std::env::var("RUSTFEP_SPIN").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Keeps the pool's workers awake for the next `ms` milliseconds: each runs
/// a job that polls for work instead of sleeping (as MPI processes do), so
/// the short parallel regions of an MD step start without wake-up delays.
/// Scheduling only; results are unaffected. No-op with one thread.
pub fn keep_awake(ms: u64) {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
    static UNTIL: AtomicU64 = AtomicU64::new(0);
    static LIVE: AtomicUsize = AtomicUsize::new(0);
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    let n = threads();
    if n < 2 {
        return;
    }
    let now = || {
        EPOCH
            .get_or_init(std::time::Instant::now)
            .elapsed()
            .as_micros() as u64
    };
    UNTIL.store(now() + 1000 * ms, Relaxed);
    while LIVE.load(Relaxed) < n {
        LIVE.fetch_add(1, Relaxed);
        rayon::spawn(move || {
            while now() < UNTIL.load(Relaxed) {
                for _ in 0..64 {
                    if rayon::yield_now() != Some(rayon::Yield::Executed) {
                        std::hint::spin_loop();
                    }
                }
            }
            LIVE.fetch_sub(1, Relaxed);
        });
    }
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
    /// Row `a` is `other[start[a]..start[a + 1]]` (with `unit` alongside).
    start: Vec<u32>,
    other: Vec<u32>,
    unit: Vec<u32>,
    /// Number of units.
    nunits: usize,
    /// Atom boundaries of the parallel chunks of [`Rows::apply`], chosen
    /// for about equal numbers of updates (rows of Q atoms can be long).
    chunks: Vec<u32>,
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
        Self::from_counts(start, nunits, serial.len(), |push| {
            for &u in serial {
                push(u);
            }
        })
    }

    /// Build rows directly from the force list. Within a block Q visits
    /// every i side before any j side (two solute pairs or one water pair).
    pub(crate) fn from_pairs<const BLOCK: usize>(
        natom: usize,
        pairs: &[crate::nonbonded::Pair],
    ) -> Rows {
        let mut start = vec![0; natom + 1];
        for p in pairs {
            start[p.i() + 1] += 1;
            start[p.j() + 1] += 1;
        }
        Self::from_counts(start, pairs.len(), 2 * pairs.len(), |push| {
            for (b, block) in pairs.chunks(BLOCK).enumerate() {
                for (offset, p) in block.iter().enumerate() {
                    push(Update {
                        atom: p.ai,
                        other: p.aj,
                        unit: (b * BLOCK + offset) as u32,
                    });
                }
                for (offset, p) in block.iter().enumerate() {
                    push(Update {
                        atom: p.aj,
                        other: p.ai,
                        unit: (b * BLOCK + offset) as u32,
                    });
                }
            }
        })
    }

    fn from_counts(
        mut start: Vec<u32>,
        nunits: usize,
        updates: usize,
        write: impl FnOnce(&mut dyn FnMut(Update)),
    ) -> Rows {
        let natom = start.len() - 1;
        for a in 0..natom {
            start[a + 1] += start[a];
        }
        let mut fill = start.clone();
        let mut other = vec![0; updates];
        let mut unit = vec![0; updates];
        write(&mut |u| {
            let slot = &mut fill[u.atom as usize];
            let k = *slot as usize;
            *slot += 1;
            other[k] = u.other;
            unit[k] = u.unit;
        });
        // About 256 chunks of equal update counts (whole rows each).
        let total = updates.max(1);
        let target = total.div_ceil(256).max(1);
        let mut chunks = vec![0u32];
        let mut next = target;
        for a in 0..natom {
            if start[a + 1] as usize >= next {
                chunks.push(a as u32 + 1);
                next = start[a + 1] as usize + target;
            }
        }
        if *chunks.last().unwrap() as usize != natom {
            chunks.push(natom as u32);
        }
        Rows {
            start,
            other,
            unit,
            nunits,
            chunks,
        }
    }

    /// Number of units.
    pub fn units(&self) -> usize {
        self.nunits
    }

    /// Number of updates.
    pub fn len(&self) -> usize {
        self.other.len()
    }

    pub fn is_empty(&self) -> bool {
        self.other.is_empty()
    }

    /// Phase 1 for kernels whose units come in groups of `g` consecutive
    /// units sharing work (a pair in all its FEP states): `f(group, terms,
    /// dv)` fills the group's `g` slots. Groups run in parallel.
    pub fn compute_groups<E, F>(&self, g: usize, terms: &mut Vec<E>, dv: &mut Vec<f64>, f: F)
    where
        E: Send + Copy + Default,
        F: Fn(usize, &mut [E], &mut [f64]) + Sync,
    {
        let n = self.nunits;
        terms.resize(n, E::default());
        dv.resize(n, 0.0);
        const GROUPS: usize = 1024;
        terms[..n]
            .par_chunks_mut(GROUPS * g)
            .zip(dv[..n].par_chunks_mut(GROUPS * g))
            .enumerate()
            .for_each(|(c, (tc, vc))| {
                for (k, (t, v)) in tc.chunks_mut(g).zip(vc.chunks_mut(g)).enumerate() {
                    f(c * GROUPS + k, t, v);
                }
            });
    }

    /// Phase 1 with units handled two at a time (`f2(u)` gives units `u` and
    /// `u + 1`; `f(u)` the last unit when their number is odd). Each unit's
    /// values are the same as from `f`; only the loop shape differs.
    pub fn compute2<E, F, F2>(&self, terms: &mut Vec<E>, dv: &mut Vec<f64>, f: F, f2: F2)
    where
        E: Send + Copy + Default,
        F: Fn(usize) -> (f64, E) + Sync,
        F2: Fn(usize) -> ([f64; 2], [E; 2]) + Sync,
    {
        let n = self.nunits;
        terms.resize(n, E::default());
        dv.resize(n, 0.0);
        const CHUNK: usize = 2048;
        terms[..n]
            .par_chunks_mut(CHUNK)
            .zip(dv[..n].par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(c, (tc, vc))| {
                let base = c * CHUNK;
                let (t2, trest) = tc.as_chunks_mut::<2>();
                let (v2, vrest) = vc.as_chunks_mut::<2>();
                for (k, (t, v)) in t2.iter_mut().zip(v2.iter_mut()).enumerate() {
                    (*v, *t) = f2(base + 2 * k);
                }
                if let ([t], [v]) = (trest, vrest) {
                    (*v, *t) = f(base + 2 * t2.len());
                }
            });
    }

    /// Same two-pair loop and `dv` slots as `compute2`, but no energy
    /// stream. Unit is zero-sized: neither `Vec<()>` nor `[(); 2]` stores
    /// any bytes, and the unused tuple components can be dropped by LLVM.
    pub(crate) fn compute2_dv<E, F, F2>(&self, dv: &mut Vec<f64>, f: F, f2: F2)
    where
        F: Fn(usize) -> (f64, E) + Sync,
        F2: Fn(usize) -> ([f64; 2], [E; 2]) + Sync,
    {
        self.compute2(
            &mut Vec::new(),
            dv,
            |k| (f(k).0, ()),
            |k| (f2(k).0, [(); 2]),
        );
    }

    /// Phase 2: adds `dv·(x_a − x_o)` to each atom's gradient in row order
    /// (see the module notes); rows run in parallel.
    pub fn apply(&self, dv: &[f64], x: &[f64], d: &mut [f64]) {
        let start = &self.start;
        // Disjoint slices of `d`, one per chunk of whole rows.
        let mut parts = Vec::with_capacity(self.chunks.len());
        let mut rest = &mut d[..3 * (start.len() - 1)];
        for w in self.chunks.windows(2) {
            let (head, tail) = rest.split_at_mut(3 * (w[1] - w[0]) as usize);
            parts.push((w[0] as usize, head));
            rest = tail;
        }
        let x3 = x.as_chunks::<3>().0;
        parts.into_par_iter().for_each(|(first, chunk)| {
            for (k, dout) in chunk.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let a = first + k;
                let (lo, hi) = (start[a] as usize, start[a + 1] as usize);
                if lo == hi {
                    continue;
                }
                let xa = x3[a];
                // The running sum stays in registers (one store per atom).
                let mut da = *dout;
                let mut add = |o: u32, u: u32| {
                    let v = dv[u as usize];
                    let xo = &x3[o as usize];
                    da[0] += v * (xa[0] - xo[0]);
                    da[1] += v * (xa[1] - xo[1]);
                    da[2] += v * (xa[2] - xo[2]);
                };
                let (partner_groups, partner_tail) = self.other[lo..hi].as_chunks::<4>();
                let (unit_groups, unit_tail) = self.unit[lo..hi].as_chunks::<4>();
                for (partners, units) in partner_groups.iter().zip(unit_groups) {
                    for k in 0..4 {
                        add(partners[k], units[k]);
                    }
                }
                for (&o, &u) in partner_tail.iter().zip(unit_tail) {
                    add(o, u);
                }
                *dout = da;
            }
        });
    }
}

/// Reusable buffers of one kernel: per unit its energy terms, per update
/// its `dv`.
#[derive(Debug, Default)]
pub struct Buffers<E> {
    pub terms: Vec<E>,
    pub dv: Vec<f64>,
}

/// Wall-clock phase timers, reported when `RUSTFEP_PROFILE` is set (for
/// performance work; they do not affect results).
pub mod profile {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;

    /// Sub-phases of the fast force region (`fast_terms`); the task
    /// sums add up time over all workers.
    pub const REGION: usize = 10;
    pub const FILL: usize = 11;
    pub const KERNELS: usize = 12;
    pub const REST: usize = 13;
    pub const REDUCE: usize = 14;

    pub const CLASSIFY: usize = 15;
    pub const PP_LIST: usize = 16;
    pub const PW_LIST: usize = 17;
    pub const WW_LIST: usize = 18;
    pub const ROWS: usize = 19;
    pub const WW_BLOCKS: usize = 20;
    pub const WW_KERNEL: usize = 21;
    pub const QP_KERNEL: usize = 22;
    pub const QW_KERNEL: usize = 23;
    pub const QQ_KERNEL: usize = 24;
    pub const FOREIGN: usize = 25;
    pub const BONDED_KERNEL: usize = 26;
    pub const TORSION_KERNEL: usize = 27;
    pub const LRF_KERNEL: usize = 28;
    pub const NEQ_TABLES: usize = 29;
    pub const NEQ_WORK: usize = 30;

    pub const NAMES: [&str; 31] = [
        "pair lists and LRF fields",
        "  of which LRF fields",
        "nonbonded forces",
        "energy sums and bonded terms",
        "restraints and Q terms",
        "integration and temperature",
        "outputs",
        "  of integration: SHAKE",
        "  of integration: updates",
        "  of integration: temperature",
        "  of forces: block region wall",
        "  of forces: zeroing, task sum",
        "  of forces: kernels, task sum",
        "  of forces: rest task",
        "  of forces: reduction wall",
        "  of lists: pw classification",
        "  of lists: pp",
        "  of lists: pw",
        "  of lists: ww",
        "  of lists: exact rows",
        "  of lists: fast water blocks",
        "  of kernels: ww, task sum",
        "  of kernels: qp, task sum",
        "  of kernels: qw, task sum",
        "  of rest task: qq",
        "foreign work (energy steps)",
        "  of kernels: bonded, task sum",
        "    of bonded: torsions",
        "  of kernels: LRF energy, task sum",
        "NEQ: soft-core tables to lambda",
        "NEQ: work increment",
    ];
    static NS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

    pub fn enabled() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("RUSTFEP_PROFILE").is_some())
    }

    /// Adds the time since `t` to phase `k` (when enabled).
    pub fn add(k: usize, t: Instant) {
        if enabled() {
            NS[k].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        }
    }

    /// The current time, only when profiling (the clock read is skipped
    /// otherwise).
    pub fn start() -> Option<Instant> {
        enabled().then(Instant::now)
    }

    /// Adds the time since `t` to phase `k` and returns the current time.
    pub fn lap(k: usize, t: Option<Instant>) -> Option<Instant> {
        let t = t?;
        let now = Instant::now();
        NS[k].fetch_add((now - t).as_nanos() as u64, Relaxed);
        Some(now)
    }

    /// Event counters shown after the phase table (when enabled).
    pub const COUNT_NAMES: [&str; 3] = [
        "NEQ work increments from the near lists",
        "NEQ work increments by the full scan",
        "fast Q-water soft-core tables built",
    ];
    static COUNTS: [AtomicU64; COUNT_NAMES.len()] =
        [const { AtomicU64::new(0) }; COUNT_NAMES.len()];

    pub fn count(k: usize) {
        if enabled() {
            COUNTS[k].fetch_add(1, Relaxed);
        }
    }

    /// Per-phase milliseconds per step over `steps` steps.
    pub fn report(steps: usize) -> String {
        let mut s = String::from("Phase times (ms/step):\n");
        for (k, n) in NAMES.iter().enumerate() {
            let ms = NS[k].load(Relaxed) as f64 / 1e6 / steps.max(1) as f64;
            s.push_str(&format!("  {n:<30} {ms:8.2}\n"));
        }
        for (k, n) in COUNT_NAMES.iter().enumerate() {
            let c = COUNTS[k].load(Relaxed);
            if c > 0 {
                s.push_str(&format!("  {n}: {c}\n"));
            }
        }
        s
    }
}
