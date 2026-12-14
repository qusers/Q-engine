//! Force evaluation (`pot_energy`, `make_pair_lists`): the pair lists, the
//! pair kernels in Q's order (serial, threaded or in fast-mode blocks), the
//! bonded terms, restraints and Q-atom terms.

use super::*;
use crate::par::profile;
use crate::softcore::Nonlinear;

/// Which threaded kernels left their energy sums for
/// `System::deferred_energies`.
#[derive(Debug, Default)]
struct Deferred {
    pp: bool,
    pw: bool,
    ww: bool,
    qp: bool,
    qw: bool,
}

/// The pair kernels of `pot_energy_nonbonds` (`md.f90`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PairKernel {
    /// Solute–solute.
    Pp,
    /// Solute–solvent.
    Pw,
    /// Q-atom–ordinary atom.
    Qp,
    /// Solvent–solvent.
    Ww,
    /// Q-atom–solvent.
    Qw,
}

impl PairKernel {
    /// Q's call order, which fixes the gradient's summation order.
    fn q_order(geometric: bool) -> [PairKernel; 5] {
        use PairKernel::*;
        if geometric {
            [Pp, Pw, Qp, Ww, Qw]
        } else {
            [Pp, Qp, Pw, Qw, Ww]
        }
    }

    /// The order within one block of the fast mode (any fixed order gives
    /// thread-count invariance; this one keeps the results of earlier
    /// versions).
    fn fast_order(geometric: bool) -> [PairKernel; 5] {
        use PairKernel::*;
        if geometric {
            [Pp, Qp, Pw, Ww, Qw]
        } else {
            [Pp, Qp, Pw, Qw, Ww]
        }
    }
}

/// The lists (or one fast-mode block of them) the pair kernels run over,
/// and the periodic box with this call's group shifts (pp, pw, qp).
struct PairWork<'a> {
    pp: &'a [Pair],
    pw: &'a [Pair],
    qp: &'a [QPPair],
    qw: &'a [usize],
    /// The whole `nbwwlist`; the kernel covers `ww_block` (see
    /// `Solvent::ww_blocks`).
    ww: &'a [Option<usize>],
    ww_block: (usize, usize, usize),
    pbc: Option<&'a PbcBox>,
    /// FEP `[PBC] switching_atom` (0-based), the Q lists' centre in a box.
    qswitch: usize,
    shifts: Option<&'a [Vec<[f64; 3]>; 3]>,
}

/// What the pair kernels read; each kernel serves both combination rules
/// (and SPC or three-atom solvent) and the sphere or a box.
#[derive(Clone, Copy)]
struct PairKernels<'a> {
    sp: &'a SolutePairs,
    sv: &'a Solvent,
    qp: Option<&'a QPairs>,
    lambdas: &'a [f64],
    rest_scale: RestScale,
}

impl PairKernels<'_> {
    /// Whether kernel `k` applies: Q-atom kernels need an FEP file, the
    /// solvent kernels water.
    fn runs(&self, k: PairKernel) -> bool {
        let water = self.sv.nwat > 0;
        match k {
            PairKernel::Pp => true,
            PairKernel::Qp => self.qp.is_some(),
            PairKernel::Pw | PairKernel::Ww => water,
            PairKernel::Qw => water && self.qp.is_some(),
        }
    }

    /// Kernel `k` over `w` with Q's serial loop: adds the gradient to `d`
    /// and its energies to `e` (`e.q` must have one entry per state).
    fn run(
        &self,
        k: PairKernel,
        w: &PairWork,
        x: &[f64],
        d: &mut [f64],
        e: &mut Energies,
        exterior: Option<&Nonlinear>,
    ) {
        let (sp, sv, lambdas) = (self.sp, self.sv, self.lambdas);
        let shift = |i: usize| w.shifts.map(|s| s[i].as_slice());
        match k {
            PairKernel::Pp => (e.pp_el, e.pp_vdw) = sp.energy(w.pp, shift(0), x, d),
            PairKernel::Pw => (e.pw_el, e.pw_vdw) = sv.pw_energy(sp, w.pw, shift(1), x, d),
            PairKernel::Ww => {
                (e.ww_el, e.ww_vdw) = sv.ww_energy_range(sp, w.ww, w.pbc, w.ww_block, x, d)
            }
            PairKernel::Qp => {
                if let Some(qp) = self.qp {
                    if let Some(nl) = exterior {
                        nl.exterior_qp(qp, sp, w.qp, lambdas, x, d, &mut e.q);
                    } else if self.rest_scale.is_scaled() {
                        qp.qp_energy_rest(
                            sp,
                            w.qp,
                            shift(2),
                            lambdas,
                            self.rest_scale.half,
                            x,
                            d,
                            &mut e.q,
                        );
                    } else {
                        qp.qp_energy(sp, w.qp, shift(2), lambdas, x, d, &mut e.q);
                    }
                }
            }
            PairKernel::Qw => {
                if let Some(qp) = self.qp {
                    e.qw = if let Some(nl) = exterior {
                        nl.exterior_qw(qp, sp, sv, w.qw, lambdas, x, d)
                    } else {
                        let qbox = w.pbc.map(|b| (b, w.qswitch));
                        if self.rest_scale.is_scaled() {
                            sv.qw_energy_rest(
                                sp,
                                qp,
                                w.qw,
                                qbox,
                                lambdas,
                                self.rest_scale.half,
                                x,
                                d,
                            )
                        } else {
                            sv.qw_energy(sp, qp, w.qw, qbox, lambdas, x, d)
                        }
                    };
                }
            }
        }
    }
}

/// State of the threaded kernels: whether threads are used, the
/// accumulation order of each list (rebuilt with the lists) and buffers.
#[derive(Debug, Default)]
pub(super) struct ParState {
    pub(super) on: bool,
    /// The opt-in fast mode (`par::run_blocks`): block buffers and the
    /// water blocks of the current `nbwwlist`.
    pub(super) fast: bool,
    pub(super) fast_bufs: Vec<Vec<f64>>,
    pub(super) ww_blocks: Vec<(usize, usize, usize)>,
    /// Fast-mode CPU compact `i`-grouped pair lists (one per block).
    pub(super) fast_pp: Vec<crate::nonbonded::FastPairs>,
    pub(super) fast_pw: Vec<crate::solvent::FastPw>,
    pub(super) fast_pw_pairs: Vec<crate::nonbonded::FastPairs>,
    pub(super) fast_ww: Option<crate::solvent::FastWw>,
    /// The coordinates of the last sphere list build: a mode switch
    /// rebuilds the lists from them, and so does a reader of the legacy
    /// lists when the direct fast build left them out.
    pub(super) list_x: Vec<f64>,
    /// The last build made only the compact lists (`pairs`, `pw` and, with
    /// the compact water–water list, `ww` are empty).
    pub(super) legacy_absent: bool,
    /// Metal path: the neighbour table of the current lists.
    pub(super) gpu_table: crate::neighbours::NeighbourTable,
    /// Metal path: Q-atom pairs left on the f64 CPU kernels (1-4 partners,
    /// non-code-1 pairs, partial runs).
    pub(super) gpu_qp_cpu_fallback: Vec<QPPair>,
    pub(super) gpu_qw_cpu_fallback: Vec<usize>,
    /// Incremented whenever `self.lrf` is rebuilt so GPU LRF upload tracks rebuilds.
    pub(super) lrf_gen: u64,
    pub(super) pp: Option<crate::par::Rows>,
    pub(super) pp_buf: std::cell::RefCell<crate::par::Buffers<[f64; 3]>>,
    /// Solute–water, and arithmetic-rule water–water (sphere): rows, and
    /// the water–water pairs in Q's loop order.
    pub(super) pw: Option<crate::par::Rows>,
    pub(super) ww: Option<(crate::par::Rows, Vec<Pair>)>,
    /// Q–ordinary pairs (sphere).
    pub(super) qp: Option<crate::par::Rows>,
    pub(super) qp_buf: std::cell::RefCell<crate::par::Buffers<[f64; 3]>>,
    /// Arithmetic-rule Q–water (sphere).
    pub(super) qw: Option<crate::par::Rows>,
    pub(super) qw_buf: std::cell::RefCell<crate::par::Buffers<[f64; 9]>>,
    pub(super) pw_buf: std::cell::RefCell<crate::par::Buffers<[f64; 3]>>,
    pub(super) ww_buf: std::cell::RefCell<crate::par::Buffers<[f64; 3]>>,
}

impl System {
    /// `make_pair_lists` (sphere).
    pub fn make_pair_lists(&mut self, x: &[f64]) {
        self.work_near = None;
        self.gpu_lists_dirty = false;
        self.last_gpu_rebuild_x = None;
        if let Some(b) = self.pbc {
            (self.pairs, self.pp_refs) = self.sp.list_pbc(x, self.rcpp, Some(&b));
            self.par.pp = self.par.on.then(|| self.sp.rows(&self.pairs));
            (self.par.pw, self.par.ww) = (None, None);
            (self.pw, self.pw_refs) = self.sv.pw_list_pbc(&self.sp, x, self.rcpw, Some(&b));
            self.ww = self.sv.ww_list_pbc(&self.sp, x, self.rcww, Some(&b));
            if let Some((qp, _)) = &self.q {
                let qs = self.pbc_opts.qswitch;
                (self.qp_list, self.qp_refs) =
                    qp.qp_list_pbc(&self.sp, x, self.rcq, Some((&b, qs)));
                self.qw_list = self.sv.qw_list_box(x, &b, qs, self.rcq, qp.iqseq.len());
            }
            if let Some(rc) = self.rc_lrf {
                self.lrf = Some(Lrf::build_pbc(
                    &self.sp,
                    &self.sv,
                    x,
                    self.rcpp,
                    self.rcpw,
                    self.rcww,
                    rc,
                    Some(&b),
                ));
            } else {
                self.lrf = None;
            }
            return;
        }
        self.par.list_x.clear();
        self.par.list_x.extend_from_slice(x);
        // The pair lists (with their accumulation rows) and the LRF fields
        // depend only on `x`; with threads they are built concurrently.
        let (sp, sv, natom, on) = (&self.sp, &self.sv, self.natom, self.par.on);
        let (rcpp, rcpw, rcww, rc_lrf) = (self.rcpp, self.rcpw, self.rcww, self.rc_lrf);
        // The fast mode needs no accumulation rows.
        let rows = on && !self.par.fast;
        // With LRF, one solute–solute and one solute–water distance pass serve
        // both the force lists and the field sources (also on one thread: the
        // tiled field build is the faster one).
        let t = profile::start();
        let shells = rc_lrf.map(|rc| {
            let (pp, (pw, ww)) = if on {
                rayon::join(
                    || crate::nonbonded::PpShells::new(sp, x, rcpp, rc),
                    || {
                        rayon::join(
                            || crate::solvent::PwShells::new(sp, sv, x, rcpw, rc),
                            || crate::solvent::WwShells::new(sp, sv, x, rcww, rc),
                        )
                    },
                )
            } else {
                (
                    crate::nonbonded::PpShells::new(sp, x, rcpp, rc),
                    (
                        crate::solvent::PwShells::new(sp, sv, x, rcpw, rc),
                        crate::solvent::WwShells::new(sp, sv, x, rcww, rc),
                    ),
                )
            };
            (pp, pw, ww)
        });
        profile::lap(profile::CLASSIFY, t);
        let fast = self.par.fast;
        let direct_fast = fast && self.gpu.is_none() && shells.is_some();
        let nb = crate::par::blocks();
        let lists = || {
            let t = profile::start();
            if direct_fast {
                let (pp_s, pw_s, ww_s) = shells.as_ref().unwrap();
                let fast_pp = pp_s.fast_pairs_blocks(sp, nb);
                let t = profile::lap(profile::PP_LIST, t);
                let (fast_pw, fast_pw_pairs) = match pw_s.fast_pw_blocks(sp, sv, nb) {
                    Some(b) => (b, Vec::new()),
                    None => {
                        use rayon::prelude::*;
                        let pw = pw_s.pairs(sp, sv);
                        let block = crate::par::block_range;
                        let fp = (0..nb)
                            .into_par_iter()
                            .map(|k| {
                                crate::nonbonded::FastPairs::from_slice(&pw[block(pw.len(), k)])
                            })
                            .collect();
                        (Vec::new(), fp)
                    }
                };
                let t = profile::lap(profile::PW_LIST, t);
                let (ww, fast_ww) = if sv.ww_fast_applies(sp) {
                    (Vec::new(), Some(ww_s.fast_ww(nb)))
                } else {
                    (ww_s.ww_list(sv), None)
                };
                profile::lap(profile::WW_LIST, t);
                return (
                    Vec::new(),
                    None,
                    Vec::new(),
                    ww,
                    (None, None),
                    Some((fast_pp, fast_pw, fast_pw_pairs, fast_ww)),
                );
            }
            let pairs = match &shells {
                Some((pp, _, _)) => pp.pairs(sp),
                None => sp.list(x, rcpp),
            };
            let t = profile::lap(profile::PP_LIST, t);
            let pp_rows = rows.then(|| sp.rows(&pairs));
            let t = profile::lap(profile::ROWS, t);
            let pw = match &shells {
                Some((_, pw, _)) => pw.pairs(sp, sv),
                None => sv.pw_list(sp, x, rcpw),
            };
            let t = profile::lap(profile::PW_LIST, t);
            let ww = match &shells {
                Some((_, _, ww)) => ww.ww_list(sv),
                None => sv.ww_list(sp, x, rcww),
            };
            let t = profile::lap(profile::WW_LIST, t);
            // Solute–water: one kernel for both rules. Water–water: the
            // arithmetic `nonbon2_ww` only (the geometric kernels go per
            // water molecule).
            // Threaded for the arithmetic rule only, as on `main`: with the
            // geometric rule a short list cost about 3% on 4 threads
            // (docs/refactor-simplify.md, review follow-up).
            let pw_rows = (rows && !sp.geometric).then(|| Solvent::sequential_rows(natom, &pw));
            let ww_rows = (rows && !sp.geometric).then(|| {
                let ww_pairs = sv.ww_pairs(sp, &ww);
                (Solvent::sequential_rows(natom, &ww_pairs), ww_pairs)
            });
            profile::lap(profile::ROWS, t);
            (pairs, pp_rows, pw, ww, (pw_rows, ww_rows), None)
        };
        let fields = || {
            let t_lrf = std::time::Instant::now();
            let lrf = (shells.as_ref())
                .map(|(pp, pw, ww)| Lrf::build_with_shells(sp, sv, x, pp, pw, ww, fast));
            crate::par::profile::add(1, t_lrf);
            lrf
        };
        let ((pairs, pp_rows, pw, ww, solvent_rows, direct), lrf) = if on {
            rayon::join(lists, fields)
        } else {
            (lists(), fields())
        };
        (self.pairs, self.par.pp, self.pw, self.ww) = (pairs, pp_rows, pw, ww);
        self.par.legacy_absent = direct.is_some();
        let need_cpu_fast = self.gpu.is_none()
            || self
                .foreign
                .as_ref()
                .is_some_and(|f| f.mode != crate::input::ForeignMode::Correction);
        if !(self.par.fast && need_cpu_fast) {
            // No compact list outlives the mode it was built for.
            self.par.fast_pp.clear();
            self.par.fast_pw.clear();
            self.par.fast_pw_pairs.clear();
        }
        if let Some((fast_pp, fast_pw, fast_pw_pairs, fast_ww)) = direct {
            self.par.fast_pp = fast_pp;
            self.par.fast_pw = fast_pw;
            self.par.fast_pw_pairs = fast_pw_pairs;
            self.par.fast_ww = fast_ww;
            if self.par.fast_ww.is_none() {
                let t = profile::start();
                self.par.ww_blocks = self.sv.ww_blocks(&self.ww);
                profile::lap(profile::WW_BLOCKS, t);
            } else {
                self.par.ww_blocks.clear();
            }
        } else if self.par.fast {
            let t = profile::start();
            self.par.ww_blocks = self.sv.ww_blocks(&self.ww);
            profile::lap(profile::WW_BLOCKS, t);
            if need_cpu_fast {
                if let Some((pp_s, pw_s, ww_s)) = shells.as_ref() {
                    // Match `direct_fast` pair ordering bit-for-bit so `ForeignMode::Direct`
                    // and `Validate` produce 0-ULP bit-identical CPU fast-mode energies.
                    self.par.fast_pp = pp_s.fast_pairs_blocks(&self.sp, nb);
                    let (fast_pw, fast_pw_pairs) = match pw_s.fast_pw_blocks(&self.sp, &self.sv, nb)
                    {
                        Some(b) => (b, Vec::new()),
                        None => {
                            use rayon::prelude::*;
                            let block = crate::par::block_range;
                            let pw = &self.pw;
                            let fp = (0..nb)
                                .into_par_iter()
                                .map(|k| {
                                    crate::nonbonded::FastPairs::from_slice(&pw[block(pw.len(), k)])
                                })
                                .collect();
                            (Vec::new(), fp)
                        }
                    };
                    self.par.fast_pw = fast_pw;
                    self.par.fast_pw_pairs = fast_pw_pairs;
                    self.par.fast_ww = self.sv.ww_fast_applies(&self.sp).then(|| ww_s.fast_ww(nb));
                } else {
                    use rayon::prelude::*;
                    let block = crate::par::block_range;
                    let pairs = &self.pairs;
                    let pw = &self.pw;
                    let use_spc_pw =
                        self.sv.pw_spc_zero_h_lj(&self.sp) && pw.len().is_multiple_of(3);
                    self.par.fast_pp = (0..nb)
                        .into_par_iter()
                        .map(|k| {
                            crate::nonbonded::FastPairs::from_slice(&pairs[block(pairs.len(), k)])
                        })
                        .collect();
                    if use_spc_pw {
                        let n_triples = pw.len() / 3;
                        self.par.fast_pw = (0..nb)
                            .into_par_iter()
                            .map(|k| {
                                let r = block(n_triples, k);
                                crate::solvent::FastPw::from_pw_triples(&pw[3 * r.start..3 * r.end])
                            })
                            .collect();
                        self.par.fast_pw_pairs.clear();
                    } else {
                        self.par.fast_pw.clear();
                        self.par.fast_pw_pairs = (0..nb)
                            .into_par_iter()
                            .map(|k| {
                                crate::nonbonded::FastPairs::from_slice(&pw[block(pw.len(), k)])
                            })
                            .collect();
                    }
                    self.par.fast_ww = self.sv.ww_fast_applies(&self.sp).then(|| {
                        crate::solvent::FastWw::from_ww_list(
                            &self.ww,
                            self.nat_solute,
                            self.sv.nwat,
                            nb,
                        )
                    });
                }
            } else {
                self.par.fast_ww = None;
            }
        } else {
            self.par.fast_ww = None;
        }
        if let Some(gpu) = &mut self.gpu {
            // After the lists (building it inside the list task, beside the
            // LRF fields, was not faster: docs/metal.md, P1).
            gpu.build_lists(&mut self.par.gpu_table, &self.pairs, &self.pw, &self.ww);
        }
        (self.par.pw, self.par.ww) = solvent_rows;
        if self.rc_lrf.is_some() {
            self.lrf = lrf;
            self.par.lrf_gen += 1;
        } else if self.lrf.take().is_some() {
            self.par.lrf_gen += 1;
        }
        if let Some(gpu) = &mut self.gpu {
            let _ = gpu.sync_lrf(self.lrf.as_ref(), &self.sp, self.par.lrf_gen);
        }
        self.make_pair_lists_q_tail(x, rows);
    }

    /// Builds `qp_list` and `qw_list` (and uploads GPU Q-pair tables) when
    /// `!self.qlists_built || self.rcq <= self.rexcl_o`.
    fn make_pair_lists_q_tail(&mut self, x: &[f64], rows: bool) {
        if let Some((qp, _)) = &self.q {
            // nbqplist/nbqwlist are built once when rcq exceeds the
            // exclusion radius.
            if !self.qlists_built || self.rcq <= self.rexcl_o {
                // GPU setup can reach this without make_pair_lists. Even
                // equal-length lists can contain different pairs.
                self.work_near = None;
                self.qp_list = qp.qp_list(&self.sp, x, self.rcq);
                // Nonlinear kernels don't use per-atom accumulation rows.
                let rows = rows && qp.nonlinear.is_none();
                self.par.qp = rows.then(|| qp.qp_rows(self.natom, &self.qp_list));
                self.qw_list = self
                    .sv
                    .qw_list(&self.sp, x, self.xpcent, self.rcq, qp.iqseq.len());
                self.par.qw = (rows && !self.sp.geometric)
                    .then(|| self.sv.qw_rows(self.natom, qp, &self.qw_list));
                self.qlists_built = true;
                if let Some(gpu) = &mut self.gpu {
                    let (cpu_qp, cpu_qw) = gpu.build_q_lists(
                        qp,
                        &self.sp,
                        &self.sv,
                        &self.qp_list,
                        &self.qw_list,
                        &self.lambdas,
                    );
                    self.par.gpu_qp_cpu_fallback = cpu_qp;
                    self.par.gpu_qw_cpu_fallback = cpu_qw;
                }
            }
        }
    }

    /// Builds only `qp_list` and `qw_list` (and uploads GPU Q-pair tables) at step 0
    /// when on-GPU pair-list rebuilds bypass CPU `make_pair_lists`.
    pub fn ensure_q_lists_for_gpu(&mut self, x: &[f64]) {
        self.make_pair_lists_q_tail(x, false);
    }

    /// Gradient of the nonbonded part of `pot_energy` alone (Q's
    /// `pot_energy_nonbonds`, accumulated in Q's order), with the current
    /// lists.
    pub fn nonbonded_gradient(&mut self, x: &[f64]) -> Vec<f64> {
        self.ensure_legacy_lists();
        let ns = self.lambdas.len();
        let mut e = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            ..Energies::default()
        };
        let mut d = vec![0.0; x.len()];
        self.nonbonded_terms(x, &mut d, &mut e);
        d
    }

    /// The nonbonded part of `pot_energy` (and of `new_potential`): pair
    /// kernels in Q's order, then LRF.
    pub(super) fn nonbonded_terms(&self, x: &[f64], d: &mut [f64], e: &mut Energies) {
        let deferred = self.nonbonded_forces::<true>(x, d, e, None, false);
        self.deferred_energies(&deferred, e, || {});
    }

    // Only pot_energy_at can opt in. Validation/box readers, general-radius
    // direct work (even at the source), fast block fallbacks and NEQ must
    // continue to use their existing kernels.
    pub(super) fn exterior_source(&self) -> Option<&Nonlinear> {
        if self.par.fast
            || self.pbc.is_some()
            || self.neq.is_some()
            || self.gpu.is_some()
            || self.rest_scale.is_scaled()
        {
            return None;
        }
        let (qp, _) = self.q.as_ref()?;
        qp.nonlinear
            .as_deref()
            .filter(|nl| qp.nstates == 2 && nl.exterior_at(&self.lambdas))
    }

    /// The nonbonded part of `pot_energy` without the energy sums of the
    /// threaded kernels (see [`Self::deferred_energies`]): the pair kernels
    /// in Q's order, each threaded when it can be, then LRF.
    fn nonbonded_forces<const RECORD: bool>(
        &self,
        x: &[f64],
        d: &mut [f64],
        e: &mut Energies,
        exterior: Option<&Nonlinear>,
        ordinary_step: bool,
    ) -> Deferred {
        // Box: per-call group shifts (`nb*_cgp%x/y/z`) and Q-list centres.
        let shifts = self.pbc.as_ref().map(|b| {
            let qs = self.pbc_opts.qswitch;
            let qp_pairs: Vec<(usize, usize)> = self.qp_refs.iter().map(|&a| (qs, a)).collect();
            [
                b.group_shifts(x, &self.pp_refs),
                b.group_shifts(x, &self.pw_refs),
                b.group_shifts(x, &qp_pairs),
            ]
        });
        let work = self.pair_work(shifts.as_ref());
        let kernels = self.kernels();
        // Threaded kernels apply their gradients here and leave their energy
        // terms in their buffers; the sums are replayed at the end, together.
        let mut deferred = Deferred::default();
        for k in PairKernel::q_order(self.sp.geometric) {
            if kernels.runs(k) && !self.threaded_kernel::<RECORD>(k, x, d, e, &mut deferred) {
                if ordinary_step
                    && k == PairKernel::Qw
                    && let Some(qw) = self.step_qw(x, d)
                {
                    e.qw = qw;
                } else {
                    kernels.run(k, &work, x, d, e, exterior);
                }
            }
        }
        if let Some(lrf) = &self.lrf {
            e.lrf = lrf.energy(&self.sp, x, d);
        }
        deferred
    }

    fn pair_work<'a>(&'a self, shifts: Option<&'a [Vec<[f64; 3]>; 3]>) -> PairWork<'a> {
        PairWork {
            pp: &self.pairs,
            pw: &self.pw,
            qp: &self.qp_list,
            qw: &self.qw_list,
            ww: &self.ww,
            ww_block: (0, self.sv.nwat, 0),
            pbc: self.pbc.as_ref(),
            qswitch: self.pbc_opts.qswitch,
            shifts,
        }
    }

    // Exercise the production exact serial dispatch on JUST one real force
    // list with controlled incoming accumulators. Never built into the wheel.
    #[cfg(test)]
    pub(super) fn shadow_q_kernel(&self, water: bool, x: &[f64], d: &mut [f64], e: &mut Energies) {
        let k = if water {
            PairKernel::Qw
        } else {
            PairKernel::Qp
        };
        self.kernels()
            .run(k, &self.pair_work(None), x, d, e, self.exterior_source());
    }

    /// Only the ordinary MD source-force call opts in. No changes to
    /// general/direct diagnostics, minimizers, NEQ or fast block fallbacks.
    pub(super) fn step_qw(&self, x: &[f64], d: &mut [f64]) -> Option<Vec<(f64, f64)>> {
        if !self.par.on
            || self.par.fast
            || self.pbc.is_some()
            || self.gpu.is_some()
            || self.neq.is_some()
            || self.rest_scale.is_scaled()
            || self.sv.nwat == 0
        {
            return None;
        }
        let (qp, _) = self.q.as_ref()?;
        let nl = qp.nonlinear.as_deref()?;
        if qp.nstates != 2
            || !nl.qw_replay_at(&self.lambdas)
            || self.qw_list.len().checked_mul(qp.iqseq.len())? < 4096
            || rayon::current_num_threads() <= 1
        {
            return None;
        }
        let (sp, sv, list, lam) = (&self.sp, &self.sv, &self.qw_list, &self.lambdas);
        Some(
            nl.try_qw_replay(qp, sp, sv, list, lam, x, d)
                .unwrap_or_else(|| nl.qw_energy(qp, sp, sv, list, lam, x, d)),
        )
    }

    /// The pair kernels with the data they read, borrowed apart from the
    /// rest of the system.
    fn kernels(&self) -> PairKernels<'_> {
        PairKernels {
            sp: &self.sp,
            sv: &self.sv,
            qp: self.q.as_ref().map(|(qp, _)| qp),
            lambdas: &self.lambdas,
            rest_scale: self.rest_scale,
        }
    }

    /// Kernel `k` on the thread pool, bit-identical to Q's serial loop
    /// (`par`), when its accumulation rows exist (threads, default mode,
    /// sphere): applies the gradient, leaves the energy terms for
    /// [`Self::deferred_energies`] and returns `true`.
    fn threaded_kernel<const RECORD: bool>(
        &self,
        k: PairKernel,
        x: &[f64],
        d: &mut [f64],
        e: &mut Energies,
        deferred: &mut Deferred,
    ) -> bool {
        if self.pbc.is_some() {
            return false;
        }
        let (sp, par) = (&self.sp, &self.par);
        let qp = self.q.as_ref().map(|(qp, _)| qp);
        match (k, qp) {
            (PairKernel::Pp, _) if let Some(rows) = &par.pp => {
                sp.forces_par_with::<RECORD>(&self.pairs, rows, &mut par.pp_buf.borrow_mut(), x, d);
                deferred.pp = RECORD;
            }
            (PairKernel::Pw, _) if let Some(rows) = &par.pw => {
                let mut buf = par.pw_buf.borrow_mut();
                Solvent::pair_forces_with::<RECORD>(sp, &self.pw, rows, &mut buf, x, d);
                deferred.pw = RECORD;
            }
            (PairKernel::Ww, _) if let Some((rows, pairs)) = &par.ww => {
                let mut buf = par.ww_buf.borrow_mut();
                Solvent::pair_forces_with::<RECORD>(sp, pairs, rows, &mut buf, x, d);
                deferred.ww = RECORD;
            }
            (PairKernel::Qp, Some(qp))
                if par.on
                    && !par.fast
                    && let Some(nl) = &qp.nonlinear =>
            {
                nl.qp_energy_parallel_rest(
                    qp,
                    sp,
                    &self.qp_list,
                    &self.lambdas,
                    self.rest_scale.half,
                    x,
                    d,
                    &mut e.q,
                    &mut par.qp_buf.borrow_mut().terms,
                );
            }
            (PairKernel::Qp, Some(qp)) if let Some(rows) = &par.qp => {
                let mut buf = par.qp_buf.borrow_mut();
                if self.rest_scale.is_scaled() {
                    let eff: Vec<f64> = self
                        .lambdas
                        .iter()
                        .map(|&l| l * self.rest_scale.half)
                        .collect();
                    qp.qp_forces_with::<RECORD>(sp, &self.qp_list, rows, &mut buf, &eff, x, d);
                } else {
                    qp.qp_forces_with::<RECORD>(
                        sp,
                        &self.qp_list,
                        rows,
                        &mut buf,
                        &self.lambdas,
                        x,
                        d,
                    );
                }
                deferred.qp = RECORD;
            }
            (PairKernel::Qw, Some(qp)) if let Some(rows) = &par.qw => {
                let mut buf = par.qw_buf.borrow_mut();
                let sv = &self.sv;
                if self.rest_scale.is_scaled() {
                    let eff: Vec<f64> = self
                        .lambdas
                        .iter()
                        .map(|&l| l * self.rest_scale.half)
                        .collect();
                    sv.qw_forces_with::<RECORD>(qp, &self.qw_list, rows, &mut buf, &eff, x, d);
                } else {
                    sv.qw_forces_with::<RECORD>(
                        qp,
                        &self.qw_list,
                        rows,
                        &mut buf,
                        &self.lambdas,
                        x,
                        d,
                    );
                }
                deferred.qw = RECORD;
            }
            _ => return false,
        }
        true
    }

    /// The energy sums of the threaded kernels, each replayed in Q's order;
    /// the independent sums run concurrently.
    /// `meanwhile` runs on the calling thread while the sums proceed (it
    /// must not depend on them).
    fn deferred_energies(
        &self,
        deferred: &Deferred,
        e: &mut Energies,
        meanwhile: impl FnOnce() + Send,
    ) {
        if !(deferred.pp || deferred.pw || deferred.ww || deferred.qp || deferred.qw) {
            meanwhile();
            return;
        }
        let pp = self.par.pp_buf.borrow();
        let pw = self.par.pw_buf.borrow();
        let ww = self.par.ww_buf.borrow();
        let qpb = self.par.qp_buf.borrow();
        let qwb = self.par.qw_buf.borrow();
        let qwt = &qwb.terms;
        let mut qwsum = vec![[0.0f64; 2]; self.lambdas.len()];
        let (pp, pw, ww, qpt) = (&pp.terms, &pw.terms, &ww.terms, &qpb.terms);
        let ns = self.lambdas.len();
        let mut qsum = vec![[0.0f64; 2]; ns];
        let start: Vec<[f64; 2]> = e.q.iter().map(|q| [q.qp_el, q.qp_vdw]).collect();
        let (sp, q) = (&self.sp, self.q.as_ref().map(|(qp, _)| qp));
        let (mut ppr, mut pwr, mut wwr) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
        rayon::scope(|sc| {
            if deferred.pp {
                sc.spawn(|_| ppr = sp.pp_sums(pp));
            }
            if deferred.pw {
                sc.spawn(|_| pwr = Solvent::pair_sums(pw));
            }
            if deferred.ww {
                sc.spawn(|_| wwr = Solvent::pair_sums(ww));
            }
            if deferred.qp
                && let Some(qp) = q
            {
                let (out, st) = (&mut qsum, &start);
                sc.spawn(move |_| *out = qp.qp_sums(qpt, st));
            }
            if deferred.qw {
                let out = &mut qwsum;
                sc.spawn(move |_| {
                    *out = Solvent::qw_sums(qwt, ns)
                        .into_iter()
                        .map(|(a, b)| [a, b])
                        .collect()
                });
            }
            meanwhile();
        });
        let ((pp_el, pp_vdw), (pw_el, pw_vdw), (ww_el, ww_vdw)) = (ppr, pwr, wwr);
        if deferred.pp {
            (e.pp_el, e.pp_vdw) = (pp_el, pp_vdw);
        }
        if deferred.pw {
            (e.pw_el, e.pw_vdw) = (pw_el, pw_vdw);
        }
        if deferred.ww {
            (e.ww_el, e.ww_vdw) = (ww_el, ww_vdw);
        }
        if deferred.qp {
            for (q, [el, vdw]) in e.q.iter_mut().zip(qsum) {
                (q.qp_el, q.qp_vdw) = (el, vdw);
            }
        }
        if deferred.qw {
            e.qw = qwsum.into_iter().map(|[el, vdw]| (el, vdw)).collect();
        }
    }

    /// `pot_energy` at step `istep` (water polarisation needs it).
    pub fn pot_energy(&mut self, istep: usize, x: &[f64]) -> (Energies, Vec<f64>) {
        self.pot_energy_for(istep, x, false)
    }

    pub(super) fn pot_energy_for(
        &mut self,
        istep: usize,
        x: &[f64],
        ordinary_step: bool,
    ) -> (Energies, Vec<f64>) {
        self.pot_energy_for_energies(istep, x, ordinary_step, true)
    }

    pub(super) fn pot_energy_for_energies(
        &mut self,
        istep: usize,
        x: &[f64],
        ordinary_step: bool,
        need_energies: bool,
    ) -> (Energies, Vec<f64>) {
        // Q main NEQ: the schedule's λ for this call (restored afterwards)
        // and the λ step of the work integral.
        let Some(neq) = self.neq else {
            return self.pot_energy_at_with_energies::<true>(
                istep,
                x,
                ordinary_step,
                need_energies,
            );
        };
        let old = self.lambdas.clone();
        let lam = neq.schedule(istep, old[0]);
        let next = neq.schedule(istep + 1, old[0]);
        self.lambdas = lam.to_vec();
        self.dlambda = next[0] - lam[0];
        // Gapsys NEQ: the radius tables follow the schedule (they stay at
        // this λ after the call; docs/neq.md, "Gapsys NEQ").
        let t = profile::start();
        self.neq_tables(&lam);
        profile::lap(profile::NEQ_TABLES, t);
        let (e, d) = self.pot_energy_at(istep, x, false);
        let state = |s: usize| {
            let q = e.q_bonded.get(s).copied().unwrap_or([0.0; 4]);
            let p = e.q.get(s).copied().unwrap_or_default();
            let w = e.qw.get(s).copied().unwrap_or((0.0, 0.0));
            let r = e.restraints.states.get(s).copied().unwrap_or(0.0);
            (q, p.qq_el + p.qp_el + w.0, p.qq_vdw + p.qp_vdw + w.1, r)
        };
        let ((q1, el1, vdw1, r1), (q2, el2, vdw2, r2)) = (state(0), state(1));
        let du = (q2[0] - q1[0])
            + (q2[1] - q1[1])
            + (q2[2] - q1[2])
            + (q2[3] - q1[3])
            + (el2 - el1)
            + (vdw2 - vdw1)
            + (r2 - r1);
        // Q branch: the per-state Born term enters dU (with the term on).
        let du = if let [b1, b2] = self.born[..] {
            du + b2 - b1
        } else {
            du
        };
        self.du_dlambda_linear = -du;
        // The work increment of this step. Linear Hamiltonians: Q's
        // dU/dλ·Δλ (unchanged). Gapsys: H is not linear in λ, so the exact
        // H(λ_{i+1}, x_i) − H(λ_i, x_i), and dU/dλ reported as its slope.
        let t = profile::start();
        self.neq_work_near(x);
        let increment = self.neq_work_increment(x, &e, next[1]);
        profile::lap(profile::NEQ_WORK, t);
        match increment {
            Some(dw) => {
                self.dwork = dw;
                self.du_dlambda = if self.dlambda != 0.0 {
                    dw / self.dlambda
                } else {
                    -du
                };
            }
            None => {
                self.du_dlambda = -du;
                self.dwork = self.du_dlambda * self.dlambda;
            }
        }
        self.lambdas = old;
        (e, d)
    }

    pub(super) fn pot_energy_at(
        &mut self,
        istep: usize,
        x: &[f64],
        ordinary_step: bool,
    ) -> (Energies, Vec<f64>) {
        self.pot_energy_at_with::<true>(istep, x, ordinary_step)
    }

    /// Without RECORD, threaded kernels still apply their gradient in Q's
    /// order but leave no terms for `deferred_energies` to replay. Such an
    /// `Energies` is incomplete and must not be reported or used for work.
    pub(super) fn pot_energy_at_with<const RECORD: bool>(
        &mut self,
        istep: usize,
        x: &[f64],
        ordinary_step: bool,
    ) -> (Energies, Vec<f64>) {
        self.pot_energy_at_with_energies::<RECORD>(istep, x, ordinary_step, true)
    }

    fn pot_energy_at_with_energies<const RECORD: bool>(
        &mut self,
        istep: usize,
        x: &[f64],
        ordinary_step: bool,
        need_energies: bool,
    ) -> (Energies, Vec<f64>) {
        let n = x.len();
        let mut d = vec![0.0; n];
        let ns = self.lambdas.len();
        let mut e = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            born: self.born.clone(),
            rest_scale: self.rest_scale,
            ..Energies::default()
        };
        // Q main: bonded-only minimisation skips nonbonds, restraints and Q-Q.
        let full = !self.min_bonded_only;
        if full && self.par.fast && self.pbc.is_none() {
            let t = std::time::Instant::now();
            self.fast_terms(istep, x, &mut d, &mut e, need_energies);
            crate::par::profile::add(2, t);
            return (e, d);
        }
        let t = std::time::Instant::now();
        let deferred = if full {
            self.nonbonded_forces::<RECORD>(
                x,
                &mut d,
                &mut e,
                self.exterior_source(),
                ordinary_step,
            )
        } else {
            Deferred::default()
        };
        crate::par::profile::add(2, t);
        let t = std::time::Instant::now();
        // The ordinary bonded terms (Q's order, after the nonbonded
        // gradient) run while the threaded kernels' energy sums are replayed.
        let mut be = [0.0f64; 8];
        let mut rest_tor = 0.0f64;
        let rest_full = self.rest_scale.full;
        let track_rest_tor = self.rest_scale.is_scaled() || self.has_foreign_rest();
        {
            let (b, dd, out, rtor) = (&self.bonded, &mut d, &mut be, &mut rest_tor);
            self.deferred_energies(&deferred, &mut e, move || {
                let (ps, pw) = (0..b.nbonds_solute, b.nbonds_solute..b.bonds.len());
                out[0] = b.bond(ps, x, dd);
                out[1] = b.bond(pw, x, dd);
                let (ps, pw) = (0..b.nangles_solute, b.nangles_solute..b.angles.len());
                out[2] = b.angle(ps.clone(), x, dd);
                out[3] = b.angle(pw.clone(), x, dd);
                if b.ff_type == FF_CHARMM {
                    out[2] += b.urey_bradley(ps, x, dd);
                    out[3] += b.urey_bradley(pw, x, dd);
                }
                (out[4], *rtor) = b.torsion_mode_rest::<false>(
                    0..b.ntors_solute,
                    x,
                    dd,
                    rest_full,
                    track_rest_tor,
                );
                out[5] = b.torsion(b.ntors_solute..b.torsions.len(), x, dd);
                out[6] = b.improper(0..b.nimps_solute, x, dd);
                out[7] = b.improper(b.nimps_solute..b.impropers.len(), x, dd);
            });
        }
        [
            e.bond,
            e.w_bond,
            e.angle,
            e.w_angle,
            e.torsion,
            e.w_torsion,
            e.improper,
            e.w_improper,
        ] = be;
        e.rest_tor = track_rest_tor.then_some(rest_tor);
        crate::par::profile::add(3, t);
        self.pot_energy_rest(istep, x, &mut d, &mut e);
        (e, d)
    }

    /// Coverage gate for the Increment 6 full-GPU-force path (`f_tot` on every
    /// covered Gapsys sphere step). Returns `true` iff every per-step force term
    /// is covered and synced on the GPU; returns `false` without mutating
    /// Increment 5 state for uncovered systems (Beutler, linear, `seq` mode 1/2,
    /// non-empty `q_bonded`, unconstrained water bonds, `ForeignMode::Direct` /
    /// `Validate` on observed steps, or `set_metal_full_forces(false)`).
    pub(super) fn prepare_full_gpu(&mut self, need_energies: bool) -> bool {
        self.prepare_full_gpu_inner(need_energies, false, false)
    }

    pub(super) fn prepare_full_gpu_inner(
        &mut self,
        need_energies: bool,
        gpu_lists: bool,
        allow_c1: bool,
    ) -> bool {
        if self.gpu.is_none()
            || self.pbc.is_some()
            || self.linear_foreign()
            || !(self.metal_full_forces && self.metal_q && self.metal_bonded)
            || (!allow_c1 && self.neq.is_some())
            || self.min_bonded_only
            || self.restraints.foreign
        {
            return false;
        }
        let b = &self.bonded;
        let has_water_bonded = b.bonds.len() != b.nbonds_solute
            || b.angles.len() != b.nangles_solute
            || b.torsions.len() != b.ntors_solute
            || b.impropers.len() != b.nimps_solute;
        if !allow_c1 && has_water_bonded {
            return false;
        }
        if !allow_c1 && !self.input_restraints.gpu_covered() {
            return false;
        }
        if self.restraints.wpol_restr
            && self.sv.nwat > 0
            && (self.restraints.shells.is_empty() || self.restraints.shells.len() > 16)
        {
            return false;
        }
        if need_energies
            && self
                .foreign
                .as_ref()
                .is_some_and(|f| f.mode != crate::input::ForeignMode::Correction)
        {
            return false;
        }
        let neq_mode = self.neq.is_some();
        if neq_mode && (self.q.is_none() || self.lambdas.len() != 2) {
            return false;
        }
        if let Some((qp, qb)) = &self.q {
            if !self.par.gpu_qw_cpu_fallback.is_empty() {
                return false;
            }
            let qb_non_empty = !qb.bonds.is_empty()
                || !qb.angles.is_empty()
                || !qb.torsions.is_empty()
                || !qb.impropers.is_empty();
            if !allow_c1 && qb_non_empty {
                return false;
            }
            if qb_non_empty && !Self::q_bonded_is_valid(qb, self.natom, self.lambdas.len()) {
                return false;
            }
            let has_qq_code2 = qp.qq.iter().any(|v| v.iter().any(|p| p.ljcod == 2));
            let gapsys_ok = qp.nonlinear.as_deref().is_some_and(|nl| {
                matches!(nl.method, crate::fep::SoftcoreMethod::Gapsys { .. })
                    && !nl.general
                    && !has_qq_code2
                    && nl.nstates == 2
                    && self.lambdas.len() == 2
                    && !qp.iqseq.is_empty()
            });
            let c1_ok = allow_c1
                && (qp.nonlinear.as_deref().is_some_and(|nl| {
                    !neq_mode
                        && matches!(nl.method, crate::fep::SoftcoreMethod::Beutler { .. })
                        && !nl.general
                        && !has_qq_code2
                        && nl.nstates == 2
                        && self.lambdas.len() == 2
                        && !qp.iqseq.is_empty()
                }) || (qp.nonlinear.is_none()
                    && (1..=crate::fep::MAX_STATES).contains(&qp.nstates)
                    && (!neq_mode || qp.nstates == 2)
                    && self.lambdas.len() == qp.nstates
                    && !qp.iqseq.is_empty()));
            if !gapsys_ok && !c1_ok {
                return false;
            }
            if !c1_ok && !self.par.gpu_qp_cpu_fallback.is_empty() {
                return false;
            }
            if c1_ok {
                let is_nonlinear = qp.nonlinear.is_some();
                if self
                    .par
                    .gpu_qp_cpu_fallback
                    .iter()
                    .any(|p| p.ljcod < 1 || p.ljcod > 3 || (is_nonlinear && p.ljcod == 2))
                {
                    return false;
                }
            }
        }
        let gpu = self.gpu.as_mut().unwrap();
        gpu.sync(&self.sp, &self.sv)
            .unwrap_or_else(|e| panic!("{e}"));
        if let Some((qp, _)) = &self.q {
            if allow_c1 && neq_mode {
                if !gpu
                    .sync_q_batch_neq(&self.sp, &self.sv, Some(qp), &self.lambdas)
                    .unwrap_or_else(|e| panic!("{e}"))
                {
                    return false;
                }
            } else if allow_c1 {
                if !gpu
                    .sync_q_batch(&self.sp, &self.sv, Some(qp), &self.lambdas)
                    .unwrap_or_else(|e| panic!("{e}"))
                {
                    return false;
                }
            } else {
                gpu.sync_q(&self.sp, &self.sv, Some(qp), &self.lambdas)
                    .unwrap_or_else(|e| panic!("{e}"));
                if !gpu.q_active() {
                    return false;
                }
            }
        } else if allow_c1 {
            let _ = gpu
                .sync_q_batch(&self.sp, &self.sv, None, &self.lambdas)
                .unwrap_or_else(|e| panic!("{e}"));
        }
        if !gpu
            .sync_bonded(&self.bonded)
            .unwrap_or_else(|e| panic!("{e}"))
        {
            return false;
        }
        if gpu_lists {
            if !gpu
                .sync_lrf_topology(&self.sp, self.rc_lrf.is_some())
                .unwrap_or_else(|e| panic!("{e}"))
            {
                return false;
            }
            if !gpu
                .sync_list_topology(
                    &self.sp,
                    &self.sv,
                    self.rcpp,
                    self.rcpw,
                    self.rcww,
                    self.rc_lrf,
                )
                .unwrap_or_else(|e| panic!("{e}"))
            {
                return false;
            }
        } else if !gpu
            .sync_lrf(self.lrf.as_ref(), &self.sp, self.par.lrf_gen)
            .unwrap_or_else(|e| panic!("{e}"))
        {
            return false;
        }
        let gpu = self.gpu.as_mut().unwrap();
        if allow_c1 && neq_mode {
            gpu.sync_full_terms_batch_neq(
                &self.sp,
                &self.sv,
                &self.restraints,
                &self.input_restraints,
                &self.bonded,
                self.q.as_ref().map(|(qp, _)| qp),
                self.q.as_ref().map(|(_, qb)| qb),
                &self.lambdas,
            )
            .unwrap_or_else(|e| panic!("{e}"))
        } else if allow_c1 {
            gpu.sync_full_terms_batch(
                &self.sp,
                &self.sv,
                &self.restraints,
                &self.input_restraints,
                &self.bonded,
                self.q.as_ref().map(|(qp, _)| qp),
                self.q.as_ref().map(|(_, qb)| qb),
                &self.lambdas,
            )
            .unwrap_or_else(|e| panic!("{e}"))
        } else {
            gpu.sync_full_terms(
                &self.sp,
                &self.sv,
                &self.restraints,
                &self.input_restraints,
                self.q.as_ref().map(|(qp, _)| qp),
                &self.lambdas,
            )
            .unwrap_or_else(|e| panic!("{e}"))
        }
    }

    pub(super) fn q_bonded_is_valid(
        qb: &crate::qbonded::QBonded,
        natom: usize,
        nstates: usize,
    ) -> bool {
        if !(1..=crate::fep::MAX_STATES).contains(&nstates) {
            return false;
        }
        let check_terms = |list: &[crate::qbonded::Term], arity: usize, ntypes: usize| {
            list.iter().all(|t| {
                t.atoms.len() == arity
                    && t.cod.len() >= nstates
                    && t.atoms.iter().all(|&a| a < natom)
                    && t.cod[..nstates]
                        .iter()
                        .all(|&c| c <= 0 || (c as usize) <= ntypes)
            })
        };
        let nb = qb.bonds.len();
        check_terms(&qb.bonds, 2, qb.bond_types.len())
            && check_terms(&qb.angles, 3, qb.angle_types.len())
            && check_terms(&qb.torsions, 4, qb.torsion_types.len())
            && check_terms(&qb.impropers, 4, qb.improper_types.len())
            && qb.angle_couplings.iter().all(|c| c.bond < nb)
            && qb.torsion_couplings.iter().all(|c| c.bond < nb)
            && qb.improper_couplings.iter().all(|c| c.bond < nb)
    }

    /// Keep the validated parallel snapshot scope: each coupled term has
    /// a bond in this or an earlier state. Other layouts still run serially,
    /// although #47 makes the coupling independent of prior states too.
    fn q_bonded_pure_morse(qb: &crate::qbonded::QBonded, nstates: usize) -> bool {
        let bond_ready = |ib: usize, s: usize| (0..=s).any(|k| qb.bonds[ib].cod[k] > 0);
        for c in &qb.angle_couplings {
            if let Some(t) = qb.angles.get(c.term)
                && (0..nstates).any(|s| t.cod[s] > 0 && !bond_ready(c.bond, s))
            {
                return false;
            }
        }
        for c in &qb.torsion_couplings {
            if let Some(t) = qb.torsions.get(c.term)
                && (0..nstates).any(|s| t.cod[s] > 0 && !bond_ready(c.bond, s))
            {
                return false;
            }
        }
        for c in &qb.improper_couplings {
            if let Some(t) = qb.impropers.get(c.term)
                && (0..nstates).any(|s| t.cod[s] > 0 && !bond_ready(c.bond, s))
            {
                return false;
            }
        }
        true
    }

    fn has_water_bonded(b: &BondedTerms) -> bool {
        b.bonds.len() > b.nbonds_solute
            || b.angles.len() > b.nangles_solute
            || b.torsions.len() > b.ntors_solute
            || b.impropers.len() > b.nimps_solute
    }

    /// Evaluates solvent/flexible-water bonded terms (`nbonds_solute..`, etc.)
    /// in the exact `0..nb` block order of CPU fast mode (`fast_terms`),
    /// returning `[w_bond, w_angle, w_torsion, w_improper]` and adding the
    /// gradient to `d`.
    pub(super) fn eval_solvent_bonded_fast(b: &BondedTerms, x: &[f64], d: &mut [f64]) -> [f64; 4] {
        if !Self::has_water_bonded(b) {
            return [0.0; 4];
        }
        let nb = crate::par::blocks();
        let block = crate::par::block_range;
        let mut out = [0.0f64; 4];
        for k in 0..nb {
            let piece = |r: std::ops::Range<usize>| {
                let p = block(r.len(), k);
                r.start + p.start..r.start + p.end
            };
            out[0] += b.bond(piece(b.nbonds_solute..b.bonds.len()), x, d);
            let rw = b.nangles_solute..b.angles.len();
            out[1] += b.angle_mode::<true>(piece(rw.clone()), x, d);
            if b.ff_type == FF_CHARMM {
                out[1] += b.urey_bradley(piece(rw), x, d);
            }
            out[2] += b.torsion_mode::<true>(piece(b.ntors_solute..b.torsions.len()), x, d);
            out[3] += b.improper_mode::<true>(piece(b.nimps_solute..b.impropers.len()), x, d);
        }
        out
    }

    /// CPU oracle for solvent/flexible-water bonded terms (adds gradient to `d`).
    pub(super) fn cpu_solvent_bonded_terms(&self, x: &[f64], d: &mut [f64]) -> [f64; 4] {
        Self::eval_solvent_bonded_fast(&self.bonded, x, d)
    }

    /// Fast structural pre-check for GPU-resident multi-step batching (does not
    /// require pair lists to have been built yet).
    pub fn can_gpu_batch(&self) -> bool {
        if !self.metal_gpu_resident
            || self.gpu.is_none()
            || self.pbc.is_some()
            || !(self.metal_full_forces && self.metal_q && self.metal_bonded)
            || self.min_bonded_only
            || self.restraints.foreign
        {
            return false;
        }
        let neq_mode = self.neq.is_some();
        if neq_mode && (self.q.is_none() || self.lambdas.len() != 2) {
            return false;
        }
        let b = &self.bonded;
        if !matches!(
            b.ff_type,
            crate::bonded::FF_GROMOS | crate::bonded::FF_AMBER | crate::bonded::FF_CHARMM
        ) || b.nbonds_solute > b.bonds.len()
            || b.nangles_solute > b.angles.len()
            || b.ntors_solute > b.torsions.len()
            || b.nimps_solute > b.impropers.len()
        {
            return false;
        }
        if self.restraints.wpol_restr
            && self.sv.nwat > 0
            && (self.restraints.shells.is_empty() || self.restraints.shells.len() > 16)
        {
            return false;
        }
        if let Some((qp, qb)) = &self.q {
            let qb_non_empty = !qb.bonds.is_empty()
                || !qb.angles.is_empty()
                || !qb.torsions.is_empty()
                || !qb.impropers.is_empty();
            if qb_non_empty && !Self::q_bonded_is_valid(qb, self.natom, self.lambdas.len()) {
                return false;
            }
            let has_qq_code2 = qp.qq.iter().any(|v| v.iter().any(|p| p.ljcod == 2));
            let q_ok = match qp.nonlinear.as_deref() {
                Some(nl) => {
                    let method_ok = if neq_mode {
                        matches!(nl.method, crate::fep::SoftcoreMethod::Gapsys { .. })
                    } else {
                        matches!(
                            nl.method,
                            crate::fep::SoftcoreMethod::Gapsys { .. }
                                | crate::fep::SoftcoreMethod::Beutler { .. }
                        )
                    };
                    method_ok
                        && !nl.general
                        && !has_qq_code2
                        && nl.nstates == 2
                        && self.lambdas.len() == 2
                        && !qp.iqseq.is_empty()
                }
                None => {
                    (1..=crate::fep::MAX_STATES).contains(&qp.nstates)
                        && (!neq_mode || qp.nstates == 2)
                        && self.lambdas.len() == qp.nstates
                        && !qp.iqseq.is_empty()
                }
            };
            if !q_ok {
                return false;
            }
        }
        true
    }

    /// Whether on-GPU sphere pair-list, neighbour-table, and LRF rebuilds
    /// (Increment 8 multi-epoch GPU batches) cover this system.
    pub fn can_gpu_rebuild(&self) -> bool {
        self.can_gpu_batch()
            && self.metal_gpu_lists
            && self.pbc.is_none()
            && self.nb_cycle > 0
            && self
                .foreign
                .as_ref()
                .is_none_or(|f| f.mode == crate::input::ForeignMode::Correction)
            && self.q.as_ref().is_none_or(|_| self.rcq > self.rexcl_o)
            && self.sp.ncgp_solute + self.sv.nwat == self.sp.groups.len()
            && (self.rc_lrf.is_none() || self.sp.groups.len() <= 65_536)
    }

    /// Syncs static integrator, LINCS connected-component, and SETTLE tables
    /// onto the GPU. Returns `false` if any parameter or component bound is
    /// outside the GPU-resident contract.
    pub(super) fn sync_gpu_integrator(&mut self) -> bool {
        if self.gpu.is_none() {
            return false;
        }
        let split_excl = self.nexats > 0 && self.excluded_thermostat != ExcludedThermostat::Legacy;
        let params = IntegratorParams {
            dt: self.dt,
            tau_t: self.tau_t,
            temp0: self.temp0,
            ekinmax: self.ekinmax(),
            separate_scaling: self.separate_scaling,
            detail_temps: self.detail_temps,
            split_excl,
            excluded_thermostat: self.excluded_thermostat,
            shake: &self.shake,
            mass: &self.mass,
            excl: &self.sp.excl,
            restraints: &self.restraints,
            lincs: self.constraints.lincs.as_ref(),
            settle: self.constraints.settle.as_ref(),
        };
        self.gpu
            .as_mut()
            .unwrap()
            .sync_integrator(&params)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Full coverage gate for Increment 7/8 GPU-resident multi-step batching.
    fn prepare_gpu_batch(&mut self, gpu_lists: bool) -> bool {
        if !self.metal_gpu_resident {
            return false;
        }
        if !self.prepare_full_gpu_inner(false, gpu_lists, true) {
            return false;
        }
        self.sync_gpu_integrator()
    }

    /// Computes per-step NEQ λ and Gapsys scaling uniforms for GPU step `istep`.
    pub(super) fn neq_step_params_at(&self, istep: usize) -> Option<NeqStepParams> {
        let neq = self.neq?;
        let lam = neq.schedule(istep, self.lambdas[0]);
        let (lj_scale, q_factor) = if let Some((qp, _)) = &self.q
            && let Some(nl) = qp.nonlinear.as_deref()
            && let crate::fep::SoftcoreMethod::Gapsys { alpha_q, .. } = nl.method
        {
            let f0 = (1.0 - lam[0]).max(0.0).powf(1.0 / 6.0);
            let f1 = (1.0 - lam[1]).max(0.0).powf(1.0 / 6.0);
            (
                [f0 as f32, f1 as f32],
                [(alpha_q * f0) as f32, (alpha_q * f1) as f32],
            )
        } else {
            ([0.0, 0.0], [0.0, 0.0])
        };
        let lam0_hi = lam[0] as f32;
        let lam1_hi = lam[1] as f32;
        Some(NeqStepParams {
            lam: [lam0_hi, lam1_hi],
            lam_lo: [
                (lam[0] - f64::from(lam0_hi)) as f32,
                (lam[1] - f64::from(lam1_hi)) as f32,
            ],
            lj_scale,
            q_factor,
        })
    }

    /// Updates a pipelined next-batch handle's rollback snapshots (`saved_neq`,
    /// `saved_morse`) after the previous batch's CPU snapshot evaluation finishes.
    pub fn sync_pending_post_eval(&self, pending: &mut PendingGpuBatch) {
        pending.saved_morse = self.morse.clone();
        pending.saved_neq = NeqStepState {
            work: self.work,
            dwork: self.dwork,
            du_dlambda: self.du_dlambda,
            du_dlambda_linear: self.du_dlambda_linear,
            dlambda: self.dlambda,
        };
    }

    /// Pure snapshot evaluator for parallel post-batch Rayon processing
    /// (nonlinear Gapsys/Beutler energy-only + pure-Morse `q_bonded` +
    /// `ForeignMode::Correction`): takes only `Sync` references to immutable
    /// system data and runs the exact `0..nb` block loop serially inside each
    /// snapshot task so outputs are bit-identical across CPU thread counts
    /// (`m1` == `m4` == `m10`).
    #[allow(clippy::too_many_arguments)]
    fn eval_observed_snapshot_sync(
        sp: &SolutePairs,
        sv: &Solvent,
        bonded: &BondedTerms,
        qp: &QPairs,
        qb: &crate::qbonded::QBonded,
        nl: &Nonlinear,
        qp_list: &[crate::qnonbonded::QPPair],
        qw_list: &[usize],
        lambdas: &[f64],
        input_restraints: &crate::prestrain::InputRestraints,
        born: &[f64],
        off_diagonals: &[(i32, i32, usize, usize, f64, f64)],
        foreign: Option<&Foreign>,
        fast: bool,
        fe: FullGpuEnergies,
        snap_x: &[f64],
        want_foreign: bool,
        rest_d: &mut [f64],
    ) -> Result<Energies, String> {
        let nb = crate::par::blocks();
        let block = crate::par::block_range;
        let ns = lambdas.len();
        let mut e = Energies {
            pp_el: fe.pairs[0],
            pp_vdw: fe.pairs[1],
            pw_el: fe.pairs[2],
            pw_vdw: fe.pairs[3],
            ww_el: fe.pairs[4],
            ww_vdw: fe.pairs[5],
            bond: fe.bonded[0],
            angle: fe.bonded[1],
            torsion: fe.bonded[2],
            improper: fe.bonded[3],
            lrf: fe.lrf,
            fix: fe.fix,
            shell: fe.shell,
            radial: fe.radial,
            water_pol: fe.water_pol,
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            born: born.to_vec(),
            ..Energies::default()
        };
        if Self::has_water_bonded(bonded) {
            [e.w_bond, e.w_angle, e.w_torsion, e.w_improper] =
                Self::eval_solvent_bonded_fast(bonded, snap_x, rest_d);
        }
        e.restraints = input_restraints.energy(lambdas, snap_x, rest_d);
        for k in 0..nb {
            let mut o_q = vec![QEnergies::default(); ns];
            nl.qp_energies_only_fast(
                qp,
                sp,
                &qp_list[block(qp_list.len(), k)],
                &qp.has_q14,
                lambdas,
                snap_x,
                &mut o_q,
            );
            let o_qw = if sv.nwat > 0 {
                nl.qw_energies_only_fast(
                    qp,
                    sp,
                    sv,
                    &qw_list[block(qw_list.len(), k)],
                    lambdas,
                    snap_x,
                )
            } else {
                vec![(0.0, 0.0); ns]
            };
            for (a, v) in e.q.iter_mut().zip(&o_q) {
                a.qp_el += v.qp_el;
                a.qp_vdw += v.qp_vdw;
            }
            for (a, v) in e.qw.iter_mut().zip(&o_qw) {
                a.0 += v.0;
                a.1 += v.1;
            }
        }
        let mut er_q = vec![QEnergies::default(); ns];
        qp.qq_energy(sp, lambdas, snap_x, rest_d, &mut er_q);
        for (a, v) in e.q.iter_mut().zip(&er_q) {
            (a.qq_el, a.qq_vdw) = (v.qq_el, v.qq_vdw);
            a.qp_el += v.qp_el;
            a.qp_vdw += v.qp_vdw;
        }
        if qb.bonds.is_empty()
            && qb.angles.is_empty()
            && qb.torsions.is_empty()
            && qb.impropers.is_empty()
        {
            e.q_bonded.resize(ns, [0.0; 4]);
        } else {
            let mut local_morse = crate::qbonded::MorseState::new(qb.bonds.len());
            for (s, &l) in lambdas.iter().enumerate() {
                e.q_bonded
                    .push(qb.state(s, l, snap_x, rest_d, &mut local_morse));
            }
        }
        e.offd = off_diagonals
            .iter()
            .map(|&(i, j, k, l, a, mu)| {
                let d = |c: usize| snap_x[3 * l + c] - snap_x[3 * k + c];
                let r = (d(0) * d(0) + d(1) * d(1) + d(2) * d(2)).sqrt();
                crate::energy_file::OffDiagonal {
                    i,
                    j,
                    hij: a * (-mu * r).exp(),
                    rkl: r,
                }
            })
            .collect();
        if want_foreign {
            let fw = foreign.expect("foreign targets");
            let totals: Vec<f64> = crate::energy_file::q_state_energies(&e, lambdas)
                .iter()
                .map(|s| s.total)
                .collect();
            let work = if fast {
                nl.correction_work_serial_blocks(
                    qp,
                    sp,
                    sv,
                    qp_list,
                    qw_list,
                    lambdas,
                    &totals,
                    &fw.targets,
                    snap_x,
                )
            } else {
                nl.correction_work(
                    qp,
                    sp,
                    sv,
                    qp_list,
                    qw_list,
                    lambdas,
                    &totals,
                    &fw.targets,
                    snap_x,
                    false,
                    None,
                )
            };
            if !work.iter().all(|v| v.is_finite()) {
                return Err("non-finite foreign Hamiltonian work".into());
            }
            e.foreign = Some(ForeignRow {
                source: [lambdas[0], lambdas[1]],
                work,
                max_difference: None,
            });
        }
        Ok(e)
    }

    /// Pure snapshot evaluator for parallel post-batch Rayon processing on
    /// linear Q-atom systems (pure-Morse `q_bonded`, no foreign work):
    /// runs the exact `0..nb` block loop of `qp_energy_fast` and `qw_energy_fast`
    /// in fixed block order so `e.q`, `e.qw`, `e.q_bonded`, and `e.restraints`
    /// are bit-identical to CPU fast mode across CPU thread counts (`m1` == `m4` == `m10`).
    #[allow(clippy::too_many_arguments)]
    fn eval_observed_snapshot_linear_sync(
        sp: &SolutePairs,
        sv: &Solvent,
        bonded: &BondedTerms,
        qp: &QPairs,
        qb: &crate::qbonded::QBonded,
        qp_list: &[crate::qnonbonded::QPPair],
        qw_list: &[usize],
        lambdas: &[f64],
        input_restraints: &crate::prestrain::InputRestraints,
        born: &[f64],
        off_diagonals: &[(i32, i32, usize, usize, f64, f64)],
        fe: FullGpuEnergies,
        snap_x: &[f64],
        scratch_d: &mut [f64],
    ) -> Energies {
        let nb = crate::par::blocks();
        let block = crate::par::block_range;
        let ns = lambdas.len();
        let mut e = Energies {
            pp_el: fe.pairs[0],
            pp_vdw: fe.pairs[1],
            pw_el: fe.pairs[2],
            pw_vdw: fe.pairs[3],
            ww_el: fe.pairs[4],
            ww_vdw: fe.pairs[5],
            bond: fe.bonded[0],
            angle: fe.bonded[1],
            torsion: fe.bonded[2],
            improper: fe.bonded[3],
            lrf: fe.lrf,
            fix: fe.fix,
            shell: fe.shell,
            radial: fe.radial,
            water_pol: fe.water_pol,
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            born: born.to_vec(),
            ..Energies::default()
        };
        if Self::has_water_bonded(bonded) {
            [e.w_bond, e.w_angle, e.w_torsion, e.w_improper] =
                Self::eval_solvent_bonded_fast(bonded, snap_x, scratch_d);
        }
        e.restraints = input_restraints.energy(lambdas, snap_x, scratch_d);
        for k in 0..nb {
            let mut o_q = vec![QEnergies::default(); ns];
            qp.qp_energy_fast(
                sp,
                &qp_list[block(qp_list.len(), k)],
                lambdas,
                snap_x,
                scratch_d,
                &mut o_q,
            );
            let o_qw = if sv.nwat > 0 {
                sv.qw_energy_fast(
                    sp,
                    qp,
                    &qw_list[block(qw_list.len(), k)],
                    lambdas,
                    snap_x,
                    scratch_d,
                )
            } else {
                vec![(0.0, 0.0); ns]
            };
            for (a, v) in e.q.iter_mut().zip(&o_q) {
                a.qp_el += v.qp_el;
                a.qp_vdw += v.qp_vdw;
            }
            for (a, v) in e.qw.iter_mut().zip(&o_qw) {
                a.0 += v.0;
                a.1 += v.1;
            }
        }
        let mut er_q = vec![QEnergies::default(); ns];
        qp.qq_energy(sp, lambdas, snap_x, scratch_d, &mut er_q);
        for (a, v) in e.q.iter_mut().zip(&er_q) {
            (a.qq_el, a.qq_vdw) = (v.qq_el, v.qq_vdw);
            a.qp_el += v.qp_el;
            a.qp_vdw += v.qp_vdw;
        }
        if qb.bonds.is_empty()
            && qb.angles.is_empty()
            && qb.torsions.is_empty()
            && qb.impropers.is_empty()
        {
            e.q_bonded.resize(ns, [0.0; 4]);
        } else {
            let mut local_morse = crate::qbonded::MorseState::new(qb.bonds.len());
            for (s, &l) in lambdas.iter().enumerate() {
                e.q_bonded
                    .push(qb.state(s, l, snap_x, scratch_d, &mut local_morse));
            }
        }
        e.offd = off_diagonals
            .iter()
            .map(|&(i, j, k, l, a, mu)| {
                let d = |c: usize| snap_x[3 * l + c] - snap_x[3 * k + c];
                let r = (d(0) * d(0) + d(1) * d(1) + d(2) * d(2)).sqrt();
                crate::energy_file::OffDiagonal {
                    i,
                    j,
                    hij: a * (-mu * r).exp(),
                    rkl: r,
                }
            })
            .collect();
        e
    }

    /// Submits `specs` (`1 <= K <= MAX_GPU_BATCH_STEPS`) to the Metal GPU
    /// asynchronously and returns immediately after `command.commit()`. Call
    /// [`Self::complete_gpu_batch`] to wait for completion and download final state.
    pub fn begin_gpu_batch(
        &mut self,
        start_step: usize,
        specs: Vec<GpuBatchStepSpec>,
        x: &[f64],
        v: &[f64],
    ) -> Result<Option<PendingGpuBatch>, String> {
        if specs.is_empty() {
            return Ok(None);
        }
        let any_rebuild = specs.iter().any(|s| s.rebuild_lists);
        if any_rebuild && !self.can_gpu_rebuild() {
            return Ok(None);
        }
        let gpu_lists = any_rebuild || self.gpu_lists_dirty;
        if gpu_lists && !self.qlists_built {
            self.ensure_q_lists_for_gpu(x);
        }
        if specs.len() > MAX_GPU_BATCH_STEPS || !self.prepare_gpu_batch(gpu_lists) {
            return Ok(None);
        }
        if crate::par::spin() {
            crate::par::keep_awake(20);
        }
        let saved_x = x.to_vec();
        let saved_v = v.to_vec();
        let saved_tscale = self.tscale;
        let saved_tscale_excl = self.tscale_excl;
        let saved_last_tfree = self.last_tfree;
        let saved_shells = self.restraints.shells.clone();
        let saved_morse = self.morse.clone();
        let saved_neq = NeqStepState {
            work: self.work,
            dwork: self.dwork,
            du_dlambda: self.du_dlambda,
            du_dlambda_linear: self.du_dlambda_linear,
            dlambda: self.dlambda,
        };

        let is_neq = self.neq.is_some();
        let inject_at = self.metal_inject_batch_error_step.take();
        let requests: Vec<BatchStepRequest> = specs
            .iter()
            .enumerate()
            .map(|(s, sp)| {
                let istep = start_step + s;
                let observed = sp.observed || sp.foreign;
                BatchStepRequest {
                    istep,
                    observed,
                    want_snap_x: observed || is_neq,
                    want_trj: sp.want_trj,
                    want_grms: sp.want_grms,
                    rebuild_lists: sp.rebuild_lists,
                    inject_error: inject_at == Some(s),
                    neq_step: self.neq_step_params_at(istep),
                }
            })
            .collect();
        let with_q = self.q.is_some();

        {
            let gpu = self.gpu.as_mut().expect("Metal active");
            gpu.submit_gpu_batch(
                x,
                v,
                self.tscale,
                self.tscale_excl,
                self.last_tfree,
                &self.restraints,
                &self.morse,
                with_q,
                &requests,
            )?;
        }
        Ok(Some(PendingGpuBatch {
            start_step,
            specs,
            requests,
            saved_x,
            saved_v,
            saved_tscale,
            saved_tscale_excl,
            saved_last_tfree,
            saved_shells,
            saved_morse,
            saved_neq,
            any_rebuild,
            with_q,
        }))
    }

    /// Discards an in-flight GPU batch cleanly (only used on error paths during
    /// overlapped CPU snapshot evaluation or I/O).
    pub fn discard_pending_gpu_batch(&mut self, _pending: PendingGpuBatch) {
        if let Some(gpu) = &mut self.gpu {
            gpu.discard_pending_gpu_batch();
        }
    }

    /// Waits for a batch submitted by [`Self::begin_gpu_batch`], updates `(x, v)`
    /// and thermostat/shell state, handling `neigh` capacity overflow and mid-batch
    /// rollback transparently. On success returns [`CompletedGpuBatch::Raw`] so the
    /// caller may immediately submit the next GPU batch before evaluating CPU
    /// observed snapshots via [`Self::eval_gpu_batch_snapshots`].
    pub fn complete_gpu_batch(
        &mut self,
        pending: PendingGpuBatch,
        x: &mut [f64],
        v: &mut [f64],
    ) -> Result<CompletedGpuBatch, String> {
        let PendingGpuBatch {
            start_step,
            specs,
            requests,
            saved_x,
            saved_v,
            saved_tscale,
            saved_tscale_excl,
            saved_last_tfree,
            saved_shells,
            saved_morse,
            saved_neq,
            any_rebuild,
            with_q,
        } = pending;

        let t_gpu = std::time::Instant::now();
        let mut outcome_opt = None;
        for attempt in 0..2 {
            if attempt > 0 {
                let gpu = self.gpu.as_mut().expect("Metal active");
                gpu.submit_gpu_batch(
                    x,
                    v,
                    self.tscale,
                    self.tscale_excl,
                    self.last_tfree,
                    &self.restraints,
                    &self.morse,
                    with_q,
                    &requests,
                )?;
            }
            let finish = {
                let gpu = self.gpu.as_mut().expect("Metal active");
                gpu.finish_gpu_batch(x, v, &mut self.restraints.shells, &mut self.morse)
            };
            match finish {
                BatchFinish::Ok(out) => {
                    outcome_opt = Some(out);
                    break;
                }
                BatchFinish::CapacityOverflow(needed) => {
                    x.copy_from_slice(&saved_x);
                    v.copy_from_slice(&saved_v);
                    self.tscale = saved_tscale;
                    self.tscale_excl = saved_tscale_excl;
                    self.last_tfree = saved_last_tfree;
                    self.restraints.shells = saved_shells.clone();
                    self.morse = saved_morse.clone();
                    self.work = saved_neq.work;
                    self.dwork = saved_neq.dwork;
                    self.du_dlambda = saved_neq.du_dlambda;
                    self.du_dlambda_linear = saved_neq.du_dlambda_linear;
                    self.dlambda = saved_neq.dlambda;
                    if attempt == 1 {
                        break;
                    }
                    {
                        let gpu = self.gpu.as_mut().expect("Metal active");
                        gpu.grow_neigh(needed)?;
                        if !specs[0].rebuild_lists
                            && let Some(ex) = self.last_gpu_rebuild_x.as_deref()
                        {
                            gpu.rebuild_lists_at(ex)?;
                        }
                    }
                    if !specs[0].rebuild_lists && self.last_gpu_rebuild_x.is_none() {
                        self.make_pair_lists(&saved_x);
                    }
                }
                BatchFinish::Error => break,
            }
        }
        profile::add(2, t_gpu);

        let Some(outcome) = outcome_opt else {
            // Mid-batch rollback: restore pre-batch state, rebuild CPU lists if
            // needed, and replay single-step.
            x.copy_from_slice(&saved_x);
            v.copy_from_slice(&saved_v);
            self.tscale = saved_tscale;
            self.tscale_excl = saved_tscale_excl;
            self.last_tfree = saved_last_tfree;
            self.restraints.shells = saved_shells;
            self.morse = saved_morse;
            self.work = saved_neq.work;
            self.dwork = saved_neq.dwork;
            self.du_dlambda = saved_neq.du_dlambda;
            self.du_dlambda_linear = saved_neq.du_dlambda_linear;
            self.dlambda = saved_neq.dlambda;
            self.hot_atoms.clear();
            if (self.gpu_lists_dirty || any_rebuild) && !specs[0].rebuild_lists {
                let ex = if self.gpu_lists_dirty {
                    self.last_gpu_rebuild_x
                        .clone()
                        .unwrap_or_else(|| saved_x.clone())
                } else if !self.par.list_x.is_empty() {
                    self.par.list_x.clone()
                } else {
                    saved_x.clone()
                };
                self.make_pair_lists(&ex);
            }
            let is_neq = self.neq.is_some();
            let mut outs = Vec::with_capacity(specs.len());
            for (s, sp) in specs.iter().enumerate() {
                let istep = start_step + s;
                let obs = sp.observed || sp.foreign;
                let (e, t) = self.step_impl_inner(istep, x, v, obs, sp.rebuild_lists)?;
                let trj_x = sp.want_trj.then(|| x.to_vec());
                let hot_atoms = self.hot_atoms.clone();
                let neq_state = is_neq.then_some(NeqStepState {
                    work: self.work,
                    dwork: self.dwork,
                    du_dlambda: self.du_dlambda,
                    du_dlambda_linear: self.du_dlambda_linear,
                    dlambda: self.dlambda,
                });
                outs.push(GpuBatchStepOut {
                    energies: obs.then_some(e),
                    temperatures: t,
                    trj_x,
                    grms: self.last_grms,
                    hot_atoms,
                    neq_state,
                });
            }
            return Ok(CompletedGpuBatch::Replayed(outs));
        };

        self.tscale = outcome.tscale;
        self.tscale_excl = outcome.tscale_excl;
        self.last_tfree = outcome.last_tfree;
        self.hot_atoms.clear();
        if any_rebuild {
            self.gpu_lists_dirty = true;
            if let Some(last_reb) = specs.iter().rposition(|sp| sp.rebuild_lists) {
                let step_res = &outcome.steps[last_reb];
                self.last_gpu_rebuild_x = step_res
                    .obs_x
                    .clone()
                    .or_else(|| {
                        (step_res.obs_slot >= 0).then(|| {
                            self.gpu
                                .as_ref()
                                .expect("Metal active")
                                .download_snap_x_from(outcome.snap_buf, step_res.obs_slot as usize)
                        })
                    })
                    .or_else(|| (last_reb == 0).then(|| saved_x.clone()));
            }
        }
        for (sp, res) in specs.iter().zip(&outcome.steps) {
            if sp.want_grms {
                self.last_grms = res.grms;
            }
        }
        Ok(CompletedGpuBatch::Raw {
            start_step,
            specs,
            outcome,
            pre_last_tfree: saved_last_tfree,
        })
    }

    /// Evaluates CPU f64 observed energies and foreign works for a raw GPU batch
    /// outcome (bit-identical to CPU fast mode across thread counts; safe to run
    /// concurrently while the next GPU batch executes on Metal).
    pub fn eval_gpu_batch_snapshots(
        &mut self,
        start_step: usize,
        specs: &[GpuBatchStepSpec],
        outcome: BatchOutcome,
        pre_last_tfree: f64,
    ) -> Result<Vec<GpuBatchStepOut>, String> {
        if let Some(neq) = self.neq {
            return self.eval_neq_batch_snapshots(neq, start_step, specs, outcome);
        }
        let obs_indices: Vec<usize> = specs
            .iter()
            .enumerate()
            .filter_map(|(s, sp)| (sp.observed || sp.foreign).then_some(s))
            .collect();
        let can_par_obs_nl = obs_indices.len() > 1
            && crate::par::threads() > 1
            && self.q.as_ref().is_some_and(|(qp, qb)| {
                qp.nonlinear.as_deref().is_some_and(|nl| !nl.general)
                    && Self::q_bonded_pure_morse(qb, self.lambdas.len())
            })
            && self
                .foreign
                .as_ref()
                .is_none_or(|f| f.mode == crate::input::ForeignMode::Correction);
        let can_par_obs_lin = obs_indices.len() > 1
            && crate::par::threads() > 1
            && self.foreign.is_none()
            && self.q.as_ref().is_some_and(|(qp, qb)| {
                qp.nonlinear.is_none() && Self::q_bonded_pure_morse(qb, self.lambdas.len())
            });

        let n_coords = 3 * self.natom;
        if can_par_obs_nl {
            use rayon::prelude::*;
            let t_obs = std::time::Instant::now();
            let steps = outcome.steps;
            let (sp, sv, bonded, lambdas, qp_list, qw_list, input_restraints, born, off_diagonals) = (
                &self.sp,
                &self.sv,
                &self.bonded,
                &self.lambdas,
                &self.qp_list,
                &self.qw_list,
                &self.input_restraints,
                &self.born,
                &self.off_diagonals,
            );
            let (qp, qb) = self.q.as_ref().expect("Q atoms");
            let nl = qp.nonlinear.as_deref().expect("nonlinear");
            let foreign = self.foreign.as_ref();
            let fast = self.fast();
            let eval_results: Result<Vec<(usize, Energies)>, String> = obs_indices
                .into_par_iter()
                .map_init(
                    || vec![0.0; n_coords],
                    |rest_d, s| {
                        let fe = steps[s].energies.expect("GPU observed energies");
                        let snap_x = steps[s].obs_x.as_deref().expect("GPU observed snapshot");
                        let e = Self::eval_observed_snapshot_sync(
                            sp,
                            sv,
                            bonded,
                            qp,
                            qb,
                            nl,
                            qp_list,
                            qw_list,
                            lambdas,
                            input_restraints,
                            born,
                            off_diagonals,
                            foreign,
                            fast,
                            fe,
                            snap_x,
                            specs[s].foreign,
                            rest_d,
                        )?;
                        Ok((s, e))
                    },
                )
                .collect();
            profile::add(4, t_obs);
            let mut obs_map: Vec<Option<Energies>> = vec![None; specs.len()];
            for (s, e) in eval_results? {
                obs_map[s] = Some(e);
            }
            let outs = steps
                .into_iter()
                .zip(obs_map)
                .map(|(res, energies)| GpuBatchStepOut {
                    energies,
                    temperatures: res.temperatures,
                    trj_x: res.trj_x,
                    grms: res.grms,
                    hot_atoms: Vec::new(),
                    neq_state: None,
                })
                .collect();
            return Ok(outs);
        }

        if can_par_obs_lin {
            use rayon::prelude::*;
            let t_obs = std::time::Instant::now();
            let steps = outcome.steps;
            let (sp, sv, bonded, lambdas, qp_list, qw_list, input_restraints, born, off_diagonals) = (
                &self.sp,
                &self.sv,
                &self.bonded,
                &self.lambdas,
                &self.qp_list,
                &self.qw_list,
                &self.input_restraints,
                &self.born,
                &self.off_diagonals,
            );
            let (qp, qb) = self.q.as_ref().expect("Q atoms");
            let eval_results: Vec<(usize, Energies)> = obs_indices
                .into_par_iter()
                .map_init(
                    || vec![0.0; n_coords],
                    |scratch_d, s| {
                        let fe = steps[s].energies.expect("GPU observed energies");
                        let snap_x = steps[s].obs_x.as_deref().expect("GPU observed snapshot");
                        let e = Self::eval_observed_snapshot_linear_sync(
                            sp,
                            sv,
                            bonded,
                            qp,
                            qb,
                            qp_list,
                            qw_list,
                            lambdas,
                            input_restraints,
                            born,
                            off_diagonals,
                            fe,
                            snap_x,
                            scratch_d,
                        );
                        (s, e)
                    },
                )
                .collect();
            profile::add(4, t_obs);
            let mut obs_map: Vec<Option<Energies>> = vec![None; specs.len()];
            for (s, e) in eval_results {
                obs_map[s] = Some(e);
            }
            let outs = steps
                .into_iter()
                .zip(obs_map)
                .map(|(res, energies)| GpuBatchStepOut {
                    energies,
                    temperatures: res.temperatures,
                    trj_x: res.trj_x,
                    grms: res.grms,
                    hot_atoms: Vec::new(),
                    neq_state: None,
                })
                .collect();
            return Ok(outs);
        }

        let ns = self.lambdas.len();
        let direct_foreign_mode = self
            .foreign
            .as_ref()
            .is_some_and(|f| f.mode != crate::input::ForeignMode::Correction);
        let mut outs = Vec::with_capacity(specs.len());
        let mut step_prev_tfree = pre_last_tfree;
        for (s, (sp, res)) in specs.iter().zip(outcome.steps).enumerate() {
            let istep = start_step + s;
            let obs = sp.observed || sp.foreign;
            let energies = if obs {
                let snap_x = res.obs_x.expect("GPU observed snapshot");
                if sp.foreign && direct_foreign_mode {
                    // ForeignMode::Direct / Validate: evaluate both the source
                    // Hamiltonian and every foreign target on pure CPU f64
                    // (fast mode) with frozen polarisation statistics and the
                    // exact pre-step `last_tfree` so the background cancels
                    // identically and every energy-table row is bit-identical
                    // to CPU fast mode at `snap_x` and across batch sizes.
                    let t_f = std::time::Instant::now();
                    let saved_gpu = self.gpu.take();
                    let saved_shells = self.restraints.shells.clone();
                    let saved_morse = self.morse.clone();
                    let saved_tfree = self.last_tfree;
                    self.last_tfree = step_prev_tfree;
                    self.restraints.foreign = true;
                    let (mut e_cpu, _) = self.pot_energy_at(istep, &snap_x, false);
                    self.restraints.foreign = false;
                    let row = self.foreign_row(istep, &snap_x, &e_cpu);
                    self.last_tfree = saved_tfree;
                    self.restraints.shells = saved_shells;
                    self.morse = saved_morse;
                    self.gpu = saved_gpu;
                    e_cpu.offd = self.offdiag(&snap_x);
                    e_cpu.foreign = Some(row?);
                    profile::add(profile::FOREIGN, t_f);
                    Some(e_cpu)
                } else {
                    let fe = res.energies.expect("GPU observed energies");
                    let mut e = Energies {
                        pp_el: fe.pairs[0],
                        pp_vdw: fe.pairs[1],
                        pw_el: fe.pairs[2],
                        pw_vdw: fe.pairs[3],
                        ww_el: fe.pairs[4],
                        ww_vdw: fe.pairs[5],
                        bond: fe.bonded[0],
                        angle: fe.bonded[1],
                        torsion: fe.bonded[2],
                        improper: fe.bonded[3],
                        lrf: fe.lrf,
                        fix: fe.fix,
                        shell: fe.shell,
                        radial: fe.radial,
                        water_pol: fe.water_pol,
                        q: vec![QEnergies::default(); ns],
                        qw: vec![(0.0, 0.0); ns],
                        born: self.born.clone(),
                        ..Energies::default()
                    };
                    let t_q = std::time::Instant::now();
                    self.eval_f64_q_and_restraint_energies(&snap_x, &mut e);
                    e.offd = self.offdiag(&snap_x);
                    profile::add(4, t_q);
                    if sp.foreign {
                        let t_f = std::time::Instant::now();
                        e.foreign = Some(self.foreign_row(istep, &snap_x, &e)?);
                        profile::add(profile::FOREIGN, t_f);
                    }
                    Some(e)
                }
            } else {
                None
            };
            step_prev_tfree = res.temperatures.tfree;
            outs.push(GpuBatchStepOut {
                energies,
                temperatures: res.temperatures,
                trj_x: res.trj_x,
                grms: res.grms,
                hot_atoms: Vec::new(),
                neq_state: None,
            });
        }
        Ok(outs)
    }

    /// Per-step NEQ snapshot evaluation in f64 CPU arithmetic (P2): computes
    /// every step's Q energies, exact work increment (`dwork`), and observed
    /// energies from the GPU snapshot coordinates, bit-identical to CPU fast
    /// mode at the GPU's positions and across thread counts (`m1` == `m4` == `m10`).
    fn eval_neq_batch_snapshots(
        &mut self,
        neq: Neq,
        start_step: usize,
        specs: &[GpuBatchStepSpec],
        outcome: BatchOutcome,
    ) -> Result<Vec<GpuBatchStepOut>, String> {
        let t_obs = std::time::Instant::now();
        let base_lam0 = self.lambdas[0];
        let nsteps = specs.len();
        let natom = self.natom;
        let n_coords = 3 * natom;
        let snap_buf = outcome.snap_buf;
        let steps = outcome.steps;
        let any_deferred = steps.iter().any(|st| st.obs_x.is_none());
        let snap_raw = if any_deferred {
            Some(
                self.gpu
                    .as_ref()
                    .expect("Metal active")
                    .snap_x_slices(snap_buf),
            )
        } else {
            None
        };
        let unpack_step = |s: usize, dst: &mut [f64]| {
            if let Some(sx) = steps[s].obs_x.as_deref() {
                dst.copy_from_slice(sx);
            } else {
                let (sh, sl, origin) = snap_raw.expect("NEQ GPU snap_x slices");
                let slot = steps[s].obs_slot as usize;
                let base = slot * natom;
                for ((h, l), out) in sh[base..base + natom]
                    .iter()
                    .zip(&sl[base..base + natom])
                    .zip(dst.as_chunks_mut::<3>().0)
                {
                    for c in 0..3 {
                        out[c] = f64::from(h[c]) + f64::from(l[c]) + origin[c];
                    }
                }
            }
        };

        // 1. Evaluate the Q-bonded terms in step order, reusing scratch.
        // Each qb.state writes its own Morse factors before consuming them.
        let mut qb_all: Vec<[[f64; 4]; 2]> = vec![[[0.0; 4]; 2]; nsteps];
        if let Some((_, qb)) = &self.q {
            let qb_non_empty = !qb.bonds.is_empty()
                || !qb.angles.is_empty()
                || !qb.torsions.is_empty()
                || !qb.impropers.is_empty();
            if qb_non_empty {
                let mut scratch_d = vec![0.0; n_coords];
                let mut snap_buf_x = vec![0.0; n_coords];
                for s in 0..nsteps {
                    let lam = neq.schedule(start_step + s, base_lam0);
                    let snap_x: &[f64] = if let Some(sx) = steps[s].obs_x.as_deref() {
                        sx
                    } else {
                        unpack_step(s, &mut snap_buf_x);
                        &snap_buf_x
                    };
                    for st in 0..2 {
                        qb_all[s][st] =
                            qb.state(st, lam[st], snap_x, &mut scratch_d, &mut self.morse);
                    }
                }
            }
        }

        // 2. Per-step independent Q-nonbonded, restraint, solvent-bonded, and
        // Gapsys correction-work evaluation (identical block order per step).
        struct NeqSnapEval {
            q: [QEnergies; 2],
            qw: [(f64, f64); 2],
            restraints: RestraintEnergies,
            w_bonded: [f64; 4],
            offd: Vec<crate::energy_file::OffDiagonal>,
            nl_dwork: Option<f64>,
        }
        let nb = crate::par::blocks();
        let (sp, sv, bonded, qp_list, qw_list, input_restraints, born, off_diagonals) = (
            &self.sp,
            &self.sv,
            &self.bonded,
            &self.qp_list,
            &self.qw_list,
            &self.input_restraints,
            &self.born,
            &self.off_diagonals,
        );
        let (qp, _) = self.q.as_ref().expect("NEQ requires Q atoms");
        let base_nl = qp.nonlinear.as_deref();

        let eval_one = |s: usize,
                        local_nl: &mut Option<Nonlinear>,
                        scratch_d: &mut [f64],
                        snap_buf_x: &mut [f64]|
         -> NeqSnapEval {
            let istep = start_step + s;
            let lam = neq.schedule(istep, base_lam0);
            let next = neq.schedule(istep + 1, base_lam0);
            let snap_x: &[f64] = if let Some(sx) = steps[s].obs_x.as_deref() {
                sx
            } else {
                unpack_step(s, snap_buf_x);
                snap_buf_x
            };
            let mut q = [QEnergies::default(); 2];
            let mut qw = [(0.0, 0.0); 2];
            let restraints = input_restraints.energy(&lam, snap_x, scratch_d);
            let nl_dwork = if let Some(nl) = local_nl.as_mut() {
                nl.set_lambdas(&lam);
                nl.prepare_fast_qw(qp, sp, sv, &lam);
                nl.qp_energies_only_fast_blocks(
                    qp,
                    sp,
                    qp_list,
                    nb,
                    &qp.has_q14,
                    &lam,
                    snap_x,
                    &mut q,
                );
                if sv.nwat > 0 {
                    let o_qw =
                        nl.qw_energies_only_fast_blocks(qp, sp, sv, qw_list, nb, &lam, snap_x);
                    for st in 0..2 {
                        qw[st].0 += o_qw[st].0;
                        qw[st].1 += o_qw[st].1;
                    }
                }
                let mut er_q = [QEnergies::default(); 2];
                nl.qq_energy(qp, sp, &lam, snap_x, scratch_d, &mut er_q);
                for st in 0..2 {
                    (q[st].qq_el, q[st].qq_vdw) = (er_q[st].qq_el, er_q[st].qq_vdw);
                    q[st].qp_el += er_q[st].qp_el;
                    q[st].qp_vdw += er_q[st].qp_vdw;
                }
                let totals: [f64; 2] = std::array::from_fn(|st| {
                    let qb = qb_all[s][st];
                    let qx_el = q[st].qq_el + q[st].qp_el + qw[st].0;
                    let qx_vdw = q[st].qq_vdw + q[st].qp_vdw + qw[st].1;
                    let r = restraints.states.get(st).copied().unwrap_or(0.0);
                    let mut tot = qb[0] + qb[1] + qb[2] + qb[3] + qx_el + qx_vdw + r;
                    if let Some(&b) = born.get(st) {
                        tot += b;
                    }
                    tot
                });
                let w = nl.correction_work_serial_blocks(
                    qp,
                    sp,
                    sv,
                    qp_list,
                    qw_list,
                    &lam,
                    &totals,
                    &[next[1]],
                    snap_x,
                );
                Some(w[0])
            } else {
                qp.qp_energies_only_fast_blocks(sp, qp_list, nb, &lam, snap_x, &mut q);
                if sv.nwat > 0 {
                    let o_qw = sv.qw_energies_only_fast_blocks(sp, qp, qw_list, nb, &lam, snap_x);
                    for st in 0..2 {
                        qw[st].0 += o_qw[st].0;
                        qw[st].1 += o_qw[st].1;
                    }
                }
                let mut er_q = [QEnergies::default(); 2];
                qp.qq_energy(sp, &lam, snap_x, scratch_d, &mut er_q);
                for st in 0..2 {
                    (q[st].qq_el, q[st].qq_vdw) = (er_q[st].qq_el, er_q[st].qq_vdw);
                    q[st].qp_el += er_q[st].qp_el;
                    q[st].qp_vdw += er_q[st].qp_vdw;
                }
                None
            };
            let w_bonded = if specs[s].observed && Self::has_water_bonded(bonded) {
                Self::eval_solvent_bonded_fast(bonded, snap_x, scratch_d)
            } else {
                [0.0; 4]
            };
            let offd = if specs[s].observed {
                off_diagonals
                    .iter()
                    .map(|&(i, j, k, l, a, mu)| {
                        let d = |c: usize| snap_x[3 * l + c] - snap_x[3 * k + c];
                        let r = (d(0) * d(0) + d(1) * d(1) + d(2) * d(2)).sqrt();
                        crate::energy_file::OffDiagonal {
                            i,
                            j,
                            hij: a * (-mu * r).exp(),
                            rkl: r,
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
            NeqSnapEval {
                q,
                qw,
                restraints,
                w_bonded,
                offd,
                nl_dwork,
            }
        };

        let evals: Vec<NeqSnapEval> = if nsteps > 1 && crate::par::threads() > 1 {
            use rayon::prelude::*;
            (0..nsteps)
                .into_par_iter()
                .map_init(
                    || {
                        (
                            base_nl.cloned(),
                            vec![0.0; n_coords],
                            if any_deferred {
                                vec![0.0; n_coords]
                            } else {
                                Vec::new()
                            },
                        )
                    },
                    |(local_nl, scratch_d, snap_buf_x), s| {
                        eval_one(s, local_nl, scratch_d, snap_buf_x)
                    },
                )
                .collect()
        } else {
            let mut local_nl = base_nl.cloned();
            let mut scratch_d = vec![0.0; n_coords];
            let mut snap_buf_x = if any_deferred {
                vec![0.0; n_coords]
            } else {
                Vec::new()
            };
            (0..nsteps)
                .map(|s| eval_one(s, &mut local_nl, &mut scratch_d, &mut snap_buf_x))
                .collect()
        };
        profile::add(4, t_obs);

        // 3. Accumulate work strictly sequentially in step order (matching
        // `pot_energy_for_energies` + `step_impl_inner` bit-for-bit).
        let mut outs = Vec::with_capacity(nsteps);
        for (s, ((sp, res), ev)) in specs.iter().zip(steps).zip(evals).enumerate() {
            let istep = start_step + s;
            let lam = neq.schedule(istep, base_lam0);
            let next = neq.schedule(istep + 1, base_lam0);
            self.dlambda = next[0] - lam[0];
            let q1 = qb_all[s][0];
            let q2 = qb_all[s][1];
            let el1 = ev.q[0].qq_el + ev.q[0].qp_el + ev.qw[0].0;
            let vdw1 = ev.q[0].qq_vdw + ev.q[0].qp_vdw + ev.qw[0].1;
            let el2 = ev.q[1].qq_el + ev.q[1].qp_el + ev.qw[1].0;
            let vdw2 = ev.q[1].qq_vdw + ev.q[1].qp_vdw + ev.qw[1].1;
            let r1 = ev.restraints.states.first().copied().unwrap_or(0.0);
            let r2 = ev.restraints.states.get(1).copied().unwrap_or(0.0);
            let du = (q2[0] - q1[0])
                + (q2[1] - q1[1])
                + (q2[2] - q1[2])
                + (q2[3] - q1[3])
                + (el2 - el1)
                + (vdw2 - vdw1)
                + (r2 - r1);
            let du = if let [b1, b2] = self.born[..] {
                du + b2 - b1
            } else {
                du
            };
            self.du_dlambda_linear = -du;
            match ev.nl_dwork {
                Some(dw) => {
                    self.dwork = dw;
                    self.du_dlambda = if self.dlambda != 0.0 {
                        dw / self.dlambda
                    } else {
                        -du
                    };
                }
                None => {
                    self.du_dlambda = -du;
                    self.dwork = self.du_dlambda * self.dlambda;
                }
            }
            if neq.in_window(istep) {
                self.work += self.dwork;
            }
            let neq_state = Some(NeqStepState {
                work: self.work,
                dwork: self.dwork,
                du_dlambda: self.du_dlambda,
                du_dlambda_linear: self.du_dlambda_linear,
                dlambda: self.dlambda,
            });
            let energies = if sp.observed || sp.foreign {
                let fe = res.energies.expect("GPU observed energies");
                Some(Energies {
                    pp_el: fe.pairs[0],
                    pp_vdw: fe.pairs[1],
                    pw_el: fe.pairs[2],
                    pw_vdw: fe.pairs[3],
                    ww_el: fe.pairs[4],
                    ww_vdw: fe.pairs[5],
                    bond: fe.bonded[0],
                    angle: fe.bonded[1],
                    torsion: fe.bonded[2],
                    improper: fe.bonded[3],
                    w_bond: ev.w_bonded[0],
                    w_angle: ev.w_bonded[1],
                    w_torsion: ev.w_bonded[2],
                    w_improper: ev.w_bonded[3],
                    lrf: fe.lrf,
                    fix: fe.fix,
                    shell: fe.shell,
                    radial: fe.radial,
                    water_pol: fe.water_pol,
                    restraints: ev.restraints,
                    q: ev.q.to_vec(),
                    qw: ev.qw.to_vec(),
                    q_bonded: qb_all[s].to_vec(),
                    born: self.born.clone(),
                    offd: ev.offd,
                    ..Energies::default()
                })
            } else {
                None
            };
            outs.push(GpuBatchStepOut {
                energies,
                temperatures: res.temperatures,
                trj_x: res.trj_x,
                grms: res.grms,
                hot_atoms: Vec::new(),
                neq_state,
            });
        }
        if nsteps > 0 {
            let last_lam = neq.schedule(start_step + nsteps - 1, base_lam0);
            self.neq_tables(&last_lam);
        }
        Ok(outs)
    }

    /// Executes `specs.len()` (`1 <= K <= MAX_GPU_BATCH_STEPS`) consecutive MD
    /// steps inside ONE GPU-resident Metal command buffer, optionally spanning
    /// multiple pair-list epochs via on-GPU list + LRF rebuilds (`spec.rebuild_lists`).
    ///
    /// Returns `Ok(None)` when GPU-resident batching does not cover this system
    /// (caller runs the single-step path). On bit-16 `neigh` capacity overflow,
    /// grows `neigh` transparently and retries once. On any mid-batch physics
    /// error (nonfinite value, constraint failure, or hot atom), rolls back
    /// cleanly to pre-batch state and replays the `K` steps one by one on the
    /// single-step path.
    pub fn step_gpu_batch(
        &mut self,
        start_step: usize,
        specs: &[GpuBatchStepSpec],
        x: &mut [f64],
        v: &mut [f64],
    ) -> Result<Option<Vec<GpuBatchStepOut>>, String> {
        if specs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let Some(pending) = self.begin_gpu_batch(start_step, specs.to_vec(), x, v)? else {
            return Ok(None);
        };
        match self.complete_gpu_batch(pending, x, v)? {
            CompletedGpuBatch::Replayed(outs) => Ok(Some(outs)),
            CompletedGpuBatch::Raw {
                start_step,
                specs,
                outcome,
                pre_last_tfree,
            } => Ok(Some(self.eval_gpu_batch_snapshots(
                start_step,
                &specs,
                outcome,
                pre_last_tfree,
            )?)),
        }
    }

    fn poison_unobserved_energies(e: &mut Energies) {
        e.pp_el = f64::NAN;
        e.pp_vdw = f64::NAN;
        e.pw_el = f64::NAN;
        e.pw_vdw = f64::NAN;
        e.ww_el = f64::NAN;
        e.ww_vdw = f64::NAN;
        e.lrf = f64::NAN;
        e.bond = f64::NAN;
        e.angle = f64::NAN;
        e.torsion = f64::NAN;
        e.improper = f64::NAN;
        e.fix = f64::NAN;
        e.shell = f64::NAN;
        e.radial = f64::NAN;
        e.water_pol = f64::NAN;
        e.restraints.protein = f64::NAN;
        e.restraints.states.fill(f64::NAN);
        for a in &mut e.q {
            a.qq_el = f64::NAN;
            a.qq_vdw = f64::NAN;
            a.qp_el = f64::NAN;
            a.qp_vdw = f64::NAN;
        }
        e.qw.fill((f64::NAN, f64::NAN));
    }

    /// Evaluates f64 `input_restraints` and Q-atom state energies (`e.q`,
    /// `e.qw`, `e.q_bonded`) in the exact `nb`-block fast-mode order
    /// (bit-identical to CPU fast mode at the same positions), leaving the GPU
    /// gradient `d` untouched. For nonlinear soft-core (`!general`), uses the
    /// energy-only `qp`/`qw` kernels with zero gradient-buffer zeroing or scatter.
    pub(super) fn eval_f64_q_and_restraint_energies(&mut self, x: &[f64], e: &mut Energies) {
        let nb = crate::par::blocks();
        let block = crate::par::block_range;
        let ns = self.lambdas.len();
        let nonlinear_energy_only = self
            .q
            .as_ref()
            .is_some_and(|(qp, _)| qp.nonlinear.as_deref().is_some_and(|nl| !nl.general));
        if nonlinear_energy_only {
            use rayon::prelude::*;
            let mut rest_d = vec![0.0; x.len()];
            if Self::has_water_bonded(&self.bonded) {
                [e.w_bond, e.w_angle, e.w_torsion, e.w_improper] =
                    Self::eval_solvent_bonded_fast(&self.bonded, x, &mut rest_d);
            }
            e.restraints = self.input_restraints.energy(&self.lambdas, x, &mut rest_d);
            let (qp, qb) = self.q.as_ref().expect("Q atoms");
            let nl = qp.nonlinear.as_deref().expect("nonlinear");
            let (sp, sv, lambdas, qp_list, qw_list) = (
                &self.sp,
                &self.sv,
                &self.lambdas,
                &self.qp_list,
                &self.qw_list,
            );
            let eval_block = |k: usize| {
                let mut o_q = vec![QEnergies::default(); ns];
                nl.qp_energies_only_fast(
                    qp,
                    sp,
                    &qp_list[block(qp_list.len(), k)],
                    &qp.has_q14,
                    lambdas,
                    x,
                    &mut o_q,
                );
                let o_qw = if sv.nwat > 0 {
                    nl.qw_energies_only_fast(
                        qp,
                        sp,
                        sv,
                        &qw_list[block(qw_list.len(), k)],
                        lambdas,
                        x,
                    )
                } else {
                    vec![(0.0, 0.0); ns]
                };
                (o_q, o_qw)
            };
            let outs: Vec<_> = if crate::par::threads() > 1 {
                (0..nb).into_par_iter().map(eval_block).collect()
            } else {
                (0..nb).map(eval_block).collect()
            };
            for (o_q, o_qw) in &outs {
                for (a, v) in e.q.iter_mut().zip(o_q) {
                    a.qp_el += v.qp_el;
                    a.qp_vdw += v.qp_vdw;
                }
                for (a, v) in e.qw.iter_mut().zip(o_qw) {
                    a.0 += v.0;
                    a.1 += v.1;
                }
            }
            let mut er_q = vec![QEnergies::default(); ns];
            qp.qq_energy(sp, lambdas, x, &mut rest_d, &mut er_q);
            for (a, v) in e.q.iter_mut().zip(&er_q) {
                (a.qq_el, a.qq_vdw) = (v.qq_el, v.qq_vdw);
                a.qp_el += v.qp_el;
                a.qp_vdw += v.qp_vdw;
            }
            for (s, &l) in lambdas.iter().enumerate() {
                e.q_bonded
                    .push(qb.state(s, l, x, &mut rest_d, &mut self.morse));
            }
            return;
        }
        let mut bufs = std::mem::take(&mut self.par.fast_bufs);
        if bufs.len() < nb + 1 {
            bufs.resize(nb + 1, Vec::new());
        }
        for b in &mut bufs[..nb + 1] {
            b.resize(x.len(), 0.0);
        }
        let (bufs_blocks, bufs_rest) = bufs.split_at_mut(nb);
        bufs_rest[0].fill(0.0);
        if Self::has_water_bonded(&self.bonded) {
            [e.w_bond, e.w_angle, e.w_torsion, e.w_improper] =
                Self::eval_solvent_bonded_fast(&self.bonded, x, &mut bufs_rest[0]);
        }
        e.restraints = self
            .input_restraints
            .energy(&self.lambdas, x, &mut bufs_rest[0]);
        if let Some((qp, qb)) = &self.q {
            let (sp, sv, lambdas, qp_list, qw_list) = (
                &self.sp,
                &self.sv,
                &self.lambdas,
                &self.qp_list,
                &self.qw_list,
            );
            let outs = crate::par::run_blocks(bufs_blocks, |k, dd| {
                let mut o_q = vec![QEnergies::default(); ns];
                qp.qp_energy_fast(
                    sp,
                    &qp_list[block(qp_list.len(), k)],
                    lambdas,
                    x,
                    dd,
                    &mut o_q,
                );
                let o_qw = if sv.nwat > 0 {
                    sv.qw_energy_fast(sp, qp, &qw_list[block(qw_list.len(), k)], lambdas, x, dd)
                } else {
                    vec![(0.0, 0.0); ns]
                };
                (o_q, o_qw)
            });
            for (o_q, o_qw) in &outs[..nb] {
                for (a, v) in e.q.iter_mut().zip(o_q) {
                    a.qp_el += v.qp_el;
                    a.qp_vdw += v.qp_vdw;
                }
                for (a, v) in e.qw.iter_mut().zip(o_qw) {
                    a.0 += v.0;
                    a.1 += v.1;
                }
            }
            let mut er_q = vec![QEnergies::default(); ns];
            qp.qq_energy(sp, lambdas, x, &mut bufs_rest[0], &mut er_q);
            for (a, v) in e.q.iter_mut().zip(&er_q) {
                (a.qq_el, a.qq_vdw) = (v.qq_el, v.qq_vdw);
                a.qp_el += v.qp_el;
                a.qp_vdw += v.qp_vdw;
            }
            for (s, &l) in lambdas.iter().enumerate() {
                e.q_bonded
                    .push(qb.state(s, l, x, &mut bufs_rest[0], &mut self.morse));
            }
        }
        self.par.fast_bufs = bufs;
    }

    /// Clean full f64 CPU fallback when `finish_full_step` detects a nonfinite
    /// GPU result (or `watpol` shell overflow), and full CPU oracle for
    /// [`System::metal_full_force_check`].
    pub(super) fn cpu_full_step_fallback(
        &mut self,
        istep: usize,
        x: &[f64],
        d: &mut [f64],
        e: &mut Energies,
        need_energies: bool,
    ) {
        let nb = crate::par::blocks();
        let block = crate::par::block_range;
        let ns = self.lambdas.len();
        d.fill(0.0);
        for a in &mut e.q {
            *a = QEnergies::default();
        }
        e.qw.fill((0.0, 0.0));
        e.q_bonded.clear();
        e.born = self.born.clone();
        [e.pp_el, e.pp_vdw, e.pw_el, e.pw_vdw, e.ww_el, e.ww_vdw] = self.cpu_pair_terms(x, d);
        e.lrf = self
            .lrf
            .as_ref()
            .map_or(0.0, |lrf| lrf.energy(&self.sp, x, d));
        [e.bond, e.angle, e.torsion, e.improper] = self.cpu_solute_bonded_terms(x, d);
        [e.w_bond, e.w_angle, e.w_torsion, e.w_improper] = self.cpu_solvent_bonded_terms(x, d);
        (e.fix, e.shell) = self.restraints.fix_shell(x, d);
        e.restraints = self.input_restraints.energy(&self.lambdas, x, d);
        if self.sv.nwat > 0 {
            e.radial = self.restraints.radial(self.last_tfree, x, d);
            if self.restraints.wpol_restr {
                e.water_pol = self.restraints.watpol(istep, x, d);
            }
        }
        if let Some((qp, qb)) = &self.q {
            let mut bufs = std::mem::take(&mut self.par.fast_bufs);
            if bufs.len() < nb {
                bufs.resize(nb, Vec::new());
            }
            for b in &mut bufs[..nb] {
                b.resize(x.len(), 0.0);
            }
            let (sp, sv, lambdas, qp_list, qw_list) = (
                &self.sp,
                &self.sv,
                &self.lambdas,
                &self.qp_list,
                &self.qw_list,
            );
            let outs = crate::par::run_blocks(&mut bufs[..nb], |k, dd| {
                let mut o_q = vec![QEnergies::default(); ns];
                qp.qp_energy_fast(
                    sp,
                    &qp_list[block(qp_list.len(), k)],
                    lambdas,
                    x,
                    dd,
                    &mut o_q,
                );
                let o_qw = if sv.nwat > 0 {
                    sv.qw_energy_fast(sp, qp, &qw_list[block(qw_list.len(), k)], lambdas, x, dd)
                } else {
                    vec![(0.0, 0.0); ns]
                };
                (o_q, o_qw)
            });
            for buf in &bufs[..nb] {
                for (o, &v) in d.iter_mut().zip(buf) {
                    *o += v;
                }
            }
            for (o_q, o_qw) in &outs[..nb] {
                for (a, v) in e.q.iter_mut().zip(o_q) {
                    a.qp_el += v.qp_el;
                    a.qp_vdw += v.qp_vdw;
                }
                for (a, v) in e.qw.iter_mut().zip(o_qw) {
                    a.0 += v.0;
                    a.1 += v.1;
                }
            }
            self.par.fast_bufs = bufs;
            let mut er_q = vec![QEnergies::default(); ns];
            qp.qq_energy(sp, lambdas, x, d, &mut er_q);
            for (a, v) in e.q.iter_mut().zip(&er_q) {
                (a.qq_el, a.qq_vdw) = (v.qq_el, v.qq_vdw);
                a.qp_el += v.qp_el;
                a.qp_vdw += v.qp_vdw;
            }
            for (s, &l) in lambdas.iter().enumerate() {
                e.q_bonded.push(qb.state(s, l, x, d, &mut self.morse));
            }
        }
        if !need_energies {
            Self::poison_unobserved_energies(e);
        }
    }

    /// Executes one Increment 6 full-GPU step: submits and waits (CPU idle
    /// during GPU), reads `f_tot`, updates `restraints.shells`, and on observed
    /// steps evaluates f64 Q & input-restraint energies into a throwaway buffer.
    pub(super) fn run_full_gpu_step(
        &mut self,
        istep: usize,
        x: &[f64],
        d: &mut [f64],
        e: &mut Energies,
        need_energies: bool,
    ) {
        let with_q = self.q.is_some();
        let gpu = self.gpu.as_mut().expect("Metal active");
        gpu.submit_full_step(
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            need_energies,
            true,
            with_q,
        );
        let res = gpu.finish_full_step(d, &mut self.restraints.shells);
        match res {
            None => {
                self.cpu_full_step_fallback(istep, x, d, e, need_energies);
            }
            Some(fe_opt) => {
                if need_energies {
                    let fe = fe_opt.expect("GPU observed energies");
                    [e.pp_el, e.pp_vdw, e.pw_el, e.pw_vdw, e.ww_el, e.ww_vdw] = fe.pairs;
                    [e.bond, e.angle, e.torsion, e.improper] = fe.bonded;
                    [e.w_bond, e.w_angle, e.w_torsion, e.w_improper] = [0.0; 4];
                    e.lrf = fe.lrf;
                    e.fix = fe.fix;
                    e.shell = fe.shell;
                    e.radial = fe.radial;
                    e.water_pol = fe.water_pol;
                    e.born = self.born.clone();
                    self.eval_f64_q_and_restraint_energies(x, e);
                } else {
                    Self::poison_unobserved_energies(e);
                }
            }
        }
    }

    /// The opt-in fast threaded mode (sphere): the pair kernels in
    /// `par::blocks` blocks of each list, with the same piece of the ordinary
    /// bonded terms and of the LRF energy, each task with Q's serial kernels
    /// into a private gradient buffer; beside them the restraints and Q-atom terms (the end of
    /// `pot_energy`) into one more. Buffers and per-block energies are
    /// combined in a fixed order, so
    /// the result is the same on any number of threads; it differs from the
    /// serial order of Q (and of the default mode) in rounding only.
    fn fast_terms(
        &mut self,
        istep: usize,
        x: &[f64],
        d: &mut [f64],
        e: &mut Energies,
        need_energies: bool,
    ) {
        if self.prepare_full_gpu(need_energies) {
            self.run_full_gpu_step(istep, x, d, e, need_energies);
            return;
        }
        #[derive(Default)]
        struct Out {
            /// Pair-kernel energies and LRF.
            e: Energies,
            bonded: [f64; 8],
            rest_tor: f64,
        }
        let nb = crate::par::blocks();
        let mut bufs = std::mem::take(&mut self.par.fast_bufs);
        // Metal: decide whether this unobserved step uses the Increment 5
        // CPU-idle-during-GPU schedule (Case A: Gapsys or no-Q sphere) or the
        // Increment 2 overlapped schedule (observed steps, or Case B: Beutler,
        // linear, or `set_metal_q(false)`).
        let on_gpu = self.gpu.is_some();
        let (mut gpu_quiet_schedule, mut bonded_on_gpu, mut q_on_gpu) = (false, false, false);
        // REST2 scales the Q-atom pairs and the solute torsions; the Metal
        // Q-atom and bonded kernels do not, so a scaled (or foreign-REST2)
        // run keeps them on the CPU. At unit scale this is the old schedule.
        let rest_on_cpu = self.rest_scale.is_scaled() || self.has_foreign_rest();
        if let Some(gpu) = &mut self.gpu {
            gpu.sync(&self.sp, &self.sv)
                .unwrap_or_else(|e| panic!("{e}"));
            if !need_energies && !rest_on_cpu {
                let q_covered = if self.metal_q {
                    if let Some((qp, _)) = &self.q {
                        gpu.sync_q(&self.sp, &self.sv, Some(qp), &self.lambdas)
                            .unwrap_or_else(|e| panic!("{e}"));
                        let active = gpu.q_active();
                        q_on_gpu = active;
                        active
                    } else {
                        true
                    }
                } else {
                    false
                };
                if q_covered {
                    gpu_quiet_schedule = true;
                    if self.metal_bonded {
                        bonded_on_gpu = gpu
                            .sync_bonded(&self.bonded)
                            .unwrap_or_else(|e| panic!("{e}"));
                    }
                }
            }
        }
        bufs.resize(
            nb + 1 + usize::from(on_gpu) + usize::from(bonded_on_gpu) + usize::from(q_on_gpu),
            Vec::new(),
        );
        for b in &mut bufs {
            b.resize(x.len(), 0.0);
        }
        let mut gpu_finish: Option<Finish> = None;
        if let Some(gpu) = &mut self.gpu {
            gpu.submit_step(x, need_energies, bonded_on_gpu, q_on_gpu);
            if gpu_quiet_schedule {
                // Increment 5 (Case A): wait for GPU completion BEFORE spawning
                // any Rayon worker threads so the CPU stays idle during the GPU
                // pass.
                let (pair_buf, rest_bufs) = bufs[nb + 1..].split_at_mut(1);
                let (bonded_buf, q_buf) = match (bonded_on_gpu, q_on_gpu) {
                    (true, true) => {
                        let (b, q) = rest_bufs.split_at_mut(1);
                        (Some(b[0].as_mut_slice()), Some(q[0].as_mut_slice()))
                    }
                    (true, false) => (Some(rest_bufs[0].as_mut_slice()), None),
                    (false, true) => (None, Some(rest_bufs[0].as_mut_slice())),
                    (false, false) => (None, None),
                };
                gpu_finish = Some(gpu.finish_step(&mut pair_buf[0], bonded_buf, q_buf));
            }
        }
        let (sp, sv, b, lambdas) = (&self.sp, &self.sv, &self.bonded, &self.lambdas);
        let rest_scale = self.rest_scale;
        let track_rest_tor = rest_scale.is_scaled() || self.has_foreign_rest();
        // Field by field: the restraints below borrow other fields mutably.
        let kernels = PairKernels {
            sp,
            sv,
            qp: self.q.as_ref().map(|(qp, _)| qp),
            lambdas,
            rest_scale,
        };
        let (pairs, pw, ww, wwb) = (&self.pairs, &self.pw, &self.ww, &self.par.ww_blocks);
        let (fast_pp, fast_pw, fast_pw_pairs, fast_ww) = (
            &self.par.fast_pp,
            &self.par.fast_pw,
            &self.par.fast_pw_pairs,
            &self.par.fast_ww,
        );
        let (qp_list, qw_list, lrf) = (&self.qp_list, &self.qw_list, &self.lrf);
        let (gpu_qp_fallback, gpu_qw_fallback) =
            (&self.par.gpu_qp_cpu_fallback, &self.par.gpu_qw_cpu_fallback);
        let order = PairKernel::fast_order(sp.geometric);
        let ns = lambdas.len();
        let block = crate::par::block_range;
        let (bufs_blocks, bufs_rest) = bufs.split_at_mut(nb);
        // The end of `pot_energy` (as `pot_energy_rest`) on its own buffer.
        let (restraints, input_restraints) = (&mut self.restraints, &self.input_restraints);
        let (morse, qall, last_tfree) = (&mut self.morse, &self.q, self.last_tfree);
        let mut er = Energies {
            q: vec![QEnergies::default(); ns],
            ..Energies::default()
        };
        let mut rest = |dd: &mut Vec<f64>, e: &mut Energies| {
            let t = profile::start();
            dd.fill(0.0);
            (e.fix, e.shell) = restraints.fix_shell(x, dd);
            e.restraints = input_restraints.energy(lambdas, x, dd);
            if sv.nwat > 0 {
                e.radial = restraints.radial(last_tfree, x, dd);
                if restraints.wpol_restr {
                    e.water_pol = restraints.watpol(istep, x, dd);
                }
            }
            if let Some((qp, qb)) = qall {
                let tq = profile::start();
                qp.qq_energy_rest(sp, lambdas, rest_scale, x, dd, &mut e.q);
                profile::lap(profile::QQ_KERNEL, tq);
                // When the GPU evaluates the dense Gapsys Q-atom pairs, the few
                // pairs it does not take (1-4, non-code-1, partial runs) stay in
                // the f64 CPU kernel so every pair is evaluated exactly once.
                if q_on_gpu {
                    if !gpu_qp_fallback.is_empty() {
                        let mut dummy = vec![QEnergies::default(); ns];
                        qp.qp_energy(sp, gpu_qp_fallback, None, lambdas, x, dd, &mut dummy);
                    }
                    if !gpu_qw_fallback.is_empty() && sv.nwat > 0 {
                        let _ = sv.qw_energy(sp, qp, gpu_qw_fallback, None, lambdas, x, dd);
                    }
                }
                for (s, &l) in lambdas.iter().enumerate() {
                    e.q_bonded
                        .push(qb.state_rest(s, l, rest_scale.full, x, dd, morse));
                }
            }
            profile::lap(profile::REST, t);
        };
        let mut blocks = || {
            crate::par::run_blocks(bufs_blocks, |k, dd| {
                let mut o = Out::default();
                // Piece `k` of every ordinary bonded range and of the LRF
                // atoms, so no task is longer than the others.
                let piece = |r: std::ops::Range<usize>| {
                    let p = block(r.len(), k);
                    r.start + p.start..r.start + p.end
                };
                let tb = profile::start();
                let (rs, rw) = (0..b.nbonds_solute, b.nbonds_solute..b.bonds.len());
                if !bonded_on_gpu {
                    o.bonded[0] = b.bond(piece(rs), x, dd);
                }
                o.bonded[1] = b.bond(piece(rw), x, dd);
                let (rs, rw) = (0..b.nangles_solute, b.nangles_solute..b.angles.len());
                if !bonded_on_gpu {
                    o.bonded[2] = b.angle_mode::<true>(piece(rs.clone()), x, dd);
                }
                o.bonded[3] = b.angle_mode::<true>(piece(rw.clone()), x, dd);
                if b.ff_type == FF_CHARMM {
                    if !bonded_on_gpu {
                        o.bonded[2] += b.urey_bradley(piece(rs), x, dd);
                    }
                    o.bonded[3] += b.urey_bradley(piece(rw), x, dd);
                }
                let tt = profile::start();
                if !bonded_on_gpu {
                    (o.bonded[4], o.rest_tor) = b.torsion_mode_rest::<true>(
                        piece(0..b.ntors_solute),
                        x,
                        dd,
                        rest_scale.full,
                        track_rest_tor,
                    );
                }
                o.bonded[5] =
                    b.torsion_mode::<true>(piece(b.ntors_solute..b.torsions.len()), x, dd);
                profile::lap(profile::TORSION_KERNEL, tt);
                if !bonded_on_gpu {
                    o.bonded[6] = b.improper_mode::<true>(piece(0..b.nimps_solute), x, dd);
                }
                o.bonded[7] =
                    b.improper_mode::<true>(piece(b.nimps_solute..b.impropers.len()), x, dd);
                let tb = profile::lap(profile::BONDED_KERNEL, tb);
                if let Some(lrf) = lrf {
                    o.e.lrf = lrf.energy_range(sp, piece(0..x.len() / 3), x, dd);
                }
                profile::lap(profile::LRF_KERNEL, tb);
                // Block `k` of every pair list.
                let work = PairWork {
                    pp: &pairs[block(pairs.len(), k)],
                    pw: &pw[block(pw.len(), k)],
                    qp: &qp_list[block(qp_list.len(), k)],
                    qw: &qw_list[block(qw_list.len(), k)],
                    ww,
                    ww_block: wwb.get(k).copied().unwrap_or((0, 0, 0)),
                    pbc: None,
                    qswitch: 0,
                    shifts: None,
                };
                if kernels.qp.is_some() {
                    o.e.q = vec![QEnergies::default(); ns];
                }
                // Metal: solute–solute, solute–water and water–water run on
                // the GPU; on unobserved Gapsys steps (`q_on_gpu`), dense
                // Q-solute and Q-water pairs run on the GPU as well.
                let on_cpu = |k: PairKernel| {
                    if !on_gpu {
                        true
                    } else if matches!(k, PairKernel::Qp | PairKernel::Qw) {
                        !q_on_gpu
                    } else {
                        false
                    }
                };
                for kernel in order {
                    if kernels.runs(kernel) && on_cpu(kernel) {
                        let t = profile::start();
                        match kernel {
                            PairKernel::Pp => {
                                (o.e.pp_el, o.e.pp_vdw) =
                                    sp.energy_fast::<true>(&fast_pp[k], x, dd);
                            }
                            PairKernel::Pw => {
                                (o.e.pw_el, o.e.pw_vdw) = if !fast_pw.is_empty() {
                                    sv.pw_energy_fast(sp, &fast_pw[k], x, dd)
                                } else {
                                    sp.energy_fast::<false>(&fast_pw_pairs[k], x, dd)
                                };
                            }
                            PairKernel::Ww => {
                                (o.e.ww_el, o.e.ww_vdw) = if let Some(fw) = fast_ww {
                                    sv.ww_energy_fast_compact(sp, fw, k, x, dd)
                                } else {
                                    sv.ww_energy_fast(sp, work.ww, work.ww_block, x, dd)
                                };
                            }
                            PairKernel::Qp => {
                                kernels.qp.unwrap().qp_energy_fast_rest(
                                    sp,
                                    work.qp,
                                    lambdas,
                                    rest_scale.half,
                                    x,
                                    dd,
                                    &mut o.e.q,
                                );
                            }
                            PairKernel::Qw => {
                                o.e.qw = sv.qw_energy_fast_rest(
                                    sp,
                                    kernels.qp.unwrap(),
                                    work.qw,
                                    lambdas,
                                    rest_scale.half,
                                    x,
                                    dd,
                                );
                            }
                        }
                        let slot = match kernel {
                            PairKernel::Ww => profile::WW_KERNEL,
                            PairKernel::Qp => profile::QP_KERNEL,
                            PairKernel::Qw => profile::QW_KERNEL,
                            _ => continue,
                        };
                        profile::lap(slot, t);
                    }
                }
                o
            })
        };
        let t = profile::start();
        let outs = if crate::par::threads() > 1 {
            rayon::join(blocks, || rest(&mut bufs_rest[0], &mut er)).0
        } else {
            let outs = blocks();
            rest(&mut bufs_rest[0], &mut er);
            outs
        };
        profile::lap(profile::REGION, t);
        // Metal: reduce CPU buffers in fixed order; on overlapped steps
        // (observed steps and Case B), collect the ordinary GPU pass afterwards.
        let t = profile::start();
        crate::par::reduce_blocks(&bufs[..nb + 1], d);
        profile::lap(profile::REDUCE, t);
        if on_gpu && !gpu_quiet_schedule {
            gpu_finish = self
                .gpu
                .as_mut()
                .map(|gpu| gpu.finish_step(&mut bufs[nb + 1], None, None));
        }
        // Independent P7 fallbacks: a nonfinite GPU result in ordinary pairs,
        // solute bonded, or Gapsys Q-pairs is recomputed in f64 on the CPU
        // into its own dedicated buffer. On unobserved steps, skipped energy
        // fields are poisoned with NaN so stale or plausible zeros cannot leak.
        let gpu_energies = gpu_finish.map(|f| {
            if bonded_on_gpu && f.bonded_nonfinite {
                let buf = &mut bufs[nb + 2];
                buf.fill(0.0);
                self.cpu_solute_bonded_terms(x, buf);
            }
            if q_on_gpu && f.q_nonfinite {
                let q_idx = nb + 2 + usize::from(bonded_on_gpu);
                let buf = &mut bufs[q_idx];
                buf.fill(0.0);
                self.cpu_gpu_q_terms(x, buf);
            }
            match f.pairs {
                Some(en) => en.unwrap_or([f64::NAN; 6]),
                None => {
                    let buf = &mut bufs[nb + 1];
                    buf.fill(0.0);
                    let en = self.cpu_pair_terms(x, buf);
                    if need_energies { en } else { [f64::NAN; 6] }
                }
            }
        });
        if on_gpu {
            let t = profile::start();
            for (o, v) in d.iter_mut().zip(&bufs[nb + 1]) {
                *o += v;
            }
            if bonded_on_gpu {
                for (o, v) in d.iter_mut().zip(&bufs[nb + 2]) {
                    *o += v;
                }
            }
            if q_on_gpu {
                let q_idx = nb + 2 + usize::from(bonded_on_gpu);
                for (o, v) in d.iter_mut().zip(&bufs[q_idx]) {
                    *o += v;
                }
            }
            profile::lap(profile::REDUCE, t);
        }
        self.par.fast_bufs = bufs;
        let mut bonded = [0.0f64; 8];
        let mut rest_tor = 0.0f64;
        for o in &outs[..nb] {
            for (a, v) in bonded.iter_mut().zip(o.bonded) {
                *a += v;
            }
            rest_tor += o.rest_tor;
            let o = &o.e;
            e.lrf += o.lrf;
            e.pp_el += o.pp_el;
            e.pp_vdw += o.pp_vdw;
            e.pw_el += o.pw_el;
            e.pw_vdw += o.pw_vdw;
            e.ww_el += o.ww_el;
            e.ww_vdw += o.ww_vdw;
            for (a, v) in e.q.iter_mut().zip(&o.q) {
                a.qp_el += v.qp_el;
                a.qp_vdw += v.qp_vdw;
            }
            for (a, v) in e.qw.iter_mut().zip(&o.qw) {
                a.0 += v.0;
                a.1 += v.1;
            }
        }
        e.rest_tor = track_rest_tor.then_some(rest_tor);
        [
            e.bond,
            e.w_bond,
            e.angle,
            e.w_angle,
            e.torsion,
            e.w_torsion,
            e.improper,
            e.w_improper,
        ] = bonded;
        if bonded_on_gpu {
            e.bond = f64::NAN;
            e.angle = f64::NAN;
            e.torsion = f64::NAN;
            e.improper = f64::NAN;
        }
        if let Some(g) = gpu_energies {
            [e.pp_el, e.pp_vdw, e.pw_el, e.pw_vdw, e.ww_el, e.ww_vdw] = g;
        }
        (e.fix, e.shell, e.radial, e.water_pol) = (er.fix, er.shell, er.radial, er.water_pol);
        e.restraints = er.restraints;
        e.q_bonded = er.q_bonded;
        // The Q-Q kernel also adds its Q-solute entries to `EQ%qp` (after
        // the Q-ordinary kernel, as in Q's order).
        for (a, v) in e.q.iter_mut().zip(&er.q) {
            (a.qq_el, a.qq_vdw) = (v.qq_el, v.qq_vdw);
            a.qp_el += v.qp_el;
            a.qp_vdw += v.qp_vdw;
        }
        if q_on_gpu {
            for a in &mut e.q {
                a.qp_el = f64::NAN;
                a.qp_vdw = f64::NAN;
            }
            e.qw.fill((f64::NAN, f64::NAN));
        }
    }

    /// The end of `pot_energy`: restraints and the Q-atom terms.
    fn pot_energy_rest(&mut self, istep: usize, x: &[f64], d: &mut [f64], e: &mut Energies) {
        let full = !self.min_bonded_only;
        let t = std::time::Instant::now();
        // Q: fix_shell, restrain_solvent and watpol only without PBC. Q dev's
        // FIRE keeps fix_shell in its bonded-only phase (e47d5f17); Q main's
        // steepest descent skips it.
        if (full || self.fire_fix_shell) && self.pbc.is_none() {
            (e.fix, e.shell) = self.restraints.fix_shell(x, d);
        }
        if full {
            e.restraints = self.input_restraints.energy(&self.lambdas, x, d);
            if self.sv.nwat > 0 && self.pbc.is_none() {
                e.radial = self.restraints.radial(self.last_tfree, x, d);
                if self.restraints.wpol_restr {
                    e.water_pol = self.restraints.watpol(istep, x, d);
                }
            }
        }
        if let Some((qp, qb)) = &self.q {
            if full {
                qp.qq_energy_rest(&self.sp, &self.lambdas, self.rest_scale, x, d, &mut e.q);
            }
            let rest_full = self.rest_scale.full;
            for (s, &l) in self.lambdas.iter().enumerate() {
                e.q_bonded
                    .push(qb.state_rest(s, l, rest_full, x, d, &mut self.morse));
            }
        }
        crate::par::profile::add(4, t);
    }

    /// The current pair lists: solute–solute and solute–water pairs, and
    /// `nbwwlist` (per water its partners' first atoms, each list ended by
    /// `None`). Read-only, for diagnostics and validation.
    pub fn pair_lists(&mut self) -> (&[Pair], &[Pair], &[Option<usize>]) {
        self.ensure_legacy_lists();
        (&self.pairs, &self.pw, &self.ww)
    }

    /// Diagnostics of the last fast-mode force call, for error bounds: per
    /// gradient component the sum of the absolute block sums (a lower bound
    /// of the sum of absolute contributions), and per atom the number of
    /// pair contributions from the current lists.
    pub fn fast_diagnostics(&self) -> (Vec<f64>, Vec<usize>) {
        let n = 3 * self.natom;
        let mut abs = vec![0.0; n];
        for b in &self.par.fast_bufs {
            for (a, v) in abs.iter_mut().zip(b) {
                *a += v.abs();
            }
        }
        let mut count = vec![0usize; self.natom];
        if self.pairs.is_empty() && !self.par.fast_pp.is_empty() {
            for fp in &self.par.fast_pp {
                fp.add_counts(&mut count);
            }
        } else {
            for p in &self.pairs {
                count[p.i()] += 1;
                count[p.j()] += 1;
            }
        }
        if self.pw.is_empty() && !self.par.fast_pw.is_empty() {
            for fp in &self.par.fast_pw {
                fp.add_counts(&mut count);
            }
        } else if self.pw.is_empty() && !self.par.fast_pw_pairs.is_empty() {
            for fp in &self.par.fast_pw_pairs {
                fp.add_counts(&mut count);
            }
        } else {
            for p in &self.pw {
                count[p.i()] += 1;
                count[p.j()] += 1;
            }
        }
        if let Some(fw) = &self.par.fast_ww {
            fw.add_counts(self.nat_solute, &mut count);
        } else {
            let mut iw = 0;
            for o in &self.ww {
                match o {
                    Some(o) => {
                        for a in 0..3 {
                            count[self.nat_solute + 3 * iw + a] += 3;
                            count[o + a] += 3;
                        }
                    }
                    None => iw += 1,
                }
            }
        }
        if let Some((qp, _)) = &self.q {
            for p in &self.qp_list {
                count[qp.iqseq[p.iq]] += 1;
                count[p.j] += 1;
            }
            for &o in &self.qw_list {
                for &i in &qp.iqseq {
                    count[i] += 3;
                }
                for a in 0..3 {
                    count[o + a] += qp.iqseq.len();
                }
            }
        }
        (abs, count)
    }

    /// Whether the fast threaded mode is in effect (sphere only; a
    /// periodic box always runs the default kernels).
    pub fn fast(&self) -> bool {
        self.par.fast && self.pbc.is_none()
    }

    /// Builds `pairs`, `pw` and `ww` as the default mode builds them (same
    /// pairs, Q's order) when the direct fast build left them out; the
    /// compact lists stay in use for the fast force call.
    fn ensure_legacy_lists(&mut self) {
        if !self.par.legacy_absent {
            return;
        }
        let Some(rc) = self.rc_lrf else {
            unreachable!("the direct fast build needs LRF shells");
        };
        let (sp, sv, x) = (&self.sp, &self.sv, &self.par.list_x);
        self.pairs = crate::nonbonded::PpShells::new(sp, x, self.rcpp, rc).pairs(sp);
        self.pw = crate::solvent::PwShells::new(sp, sv, x, self.rcpw, rc).pairs(sp, sv);
        if self.par.fast_ww.is_some() {
            self.ww = crate::solvent::WwShells::new(sp, sv, x, self.rcww, rc).ww_list(sv);
        }
        self.par.legacy_absent = false;
    }

    /// The lists (and LRF fields) of the last build again, for the mode now
    /// in effect, from that build's coordinates. The Q-atom lists are kept
    /// (both modes read the same ones).
    fn rebuild_lists(&mut self) {
        if self.pbc.is_none() && !self.par.list_x.is_empty() {
            let x = std::mem::take(&mut self.par.list_x);
            self.make_pair_lists(&x);
        }
    }

    /// Switches the fast threaded mode (default: `par::fast`). Lists built
    /// before the switch are rebuilt for the new mode from the coordinates
    /// of that build, so the next force call is the new mode's. Leaving the
    /// fast mode also leaves the Metal path.
    pub fn set_fast(&mut self, fast: bool) {
        let changed = self.par.fast != fast || (!fast && self.gpu.is_some());
        self.par.fast = fast;
        if !fast {
            self.gpu = None;
            self.par.gpu_qp_cpu_fallback.clear();
            self.par.gpu_qw_cpu_fallback.clear();
        }
        if changed {
            self.rebuild_lists();
        }
    }

    /// Whether the Metal GPU path is in effect (sphere only).
    pub fn metal(&self) -> bool {
        self.gpu.is_some() && self.fast()
    }

    /// Whether GPU solute bonded evaluation on unobserved Metal steps is
    /// enabled (default `true`).
    pub fn metal_bonded(&self) -> bool {
        self.metal_bonded
    }

    /// Enables or disables GPU solute bonded evaluation on unobserved Metal
    /// steps (default `true`). When `false`, solute bonded terms stay on the
    /// CPU in f64 on every step.
    pub fn set_metal_bonded(&mut self, on: bool) {
        self.metal_bonded = on;
    }

    /// Whether GPU Gapsys Q-pair evaluation on unobserved Metal steps is
    /// enabled (default `true`).
    pub fn metal_q(&self) -> bool {
        self.metal_q
    }

    /// Enables or disables GPU Gapsys Q-pair evaluation on unobserved Metal
    /// steps (default `true`). When `false`, Q-pair terms stay on the CPU in
    /// f64 on every step (and the force schedule reverts to the overlapped
    /// ordinary-pair pass).
    pub fn set_metal_q(&mut self, on: bool) {
        self.metal_q = on;
    }

    /// Whether the Increment 6 full-GPU-force path (`f_tot` on every covered
    /// Gapsys step) is enabled (default `true`).
    pub fn metal_full_forces(&self) -> bool {
        self.metal_full_forces
    }

    /// Enables or disables the Increment 6 full-GPU-force path (default
    /// `true`). When `false`, Metal reverts to the Increment 5 schedule.
    pub fn set_metal_full_forces(&mut self, on: bool) {
        self.metal_full_forces = on;
    }

    /// Whether the Increment 7 GPU-resident multi-step batch path is enabled
    /// (default `true`).
    pub fn metal_gpu_resident(&self) -> bool {
        self.metal_gpu_resident
    }

    /// Enables or disables the Increment 7 GPU-resident multi-step batch path
    /// (default `true`). When `false`, Metal reverts to single-step execution.
    pub fn set_metal_gpu_resident(&mut self, on: bool) {
        self.metal_gpu_resident = on;
        if let Some(gpu) = &mut self.gpu {
            gpu.invalidate_resident_state();
        }
    }

    /// Whether the Increment 8 on-GPU pair-list, neighbour-table, and LRF
    /// rebuild path is enabled (default `true`).
    pub fn metal_gpu_lists(&self) -> bool {
        self.metal_gpu_lists
    }

    /// Enables or disables the Increment 8 on-GPU pair-list + LRF rebuild path
    /// (default `true`). When `false`, Metal reverts to per-epoch CPU list
    /// rebuilds (Increment 7 behavior).
    pub fn set_metal_gpu_lists(&mut self, on: bool) {
        self.metal_gpu_lists = on;
        if let Some(gpu) = &mut self.gpu {
            gpu.invalidate_resident_state();
        }
    }

    /// Whether the Increment 9 fast Gapsys GPU force kernels (`pair_forces_fast`)
    /// are enabled (default `true`).
    pub fn metal_gpu_fast_kernels(&self) -> bool {
        self.metal_gpu_fast_kernels
    }

    /// Enables or disables the Increment 9 fast Gapsys GPU force kernels
    /// (default `true`). Leaving `submit_step` (Beutler / linear) untouched.
    pub fn set_metal_gpu_fast_kernels(&mut self, on: bool) {
        self.metal_gpu_fast_kernels = on;
        if let Some(gpu) = &mut self.gpu {
            gpu.set_fast_kernels(on);
        }
    }

    /// Maximum steps per GPU-resident batch (0 = default/unlimited up to
    /// `nb_cycle` and [`MAX_GPU_BATCH_STEPS`]).
    pub fn metal_max_batch(&self) -> usize {
        self.metal_max_batch
    }

    /// Caps the number of steps per GPU-resident batch (`0` = default/unlimited,
    /// `1` = 1-step GPU-resident batches for batch-size invariance checks).
    pub fn set_metal_max_batch(&mut self, max_steps: usize) {
        self.metal_max_batch = max_steps;
    }

    /// Test-only deterministic mid-batch rollback injection hook (R3b): arms the
    /// next [`Self::step_gpu_batch`] call to raise the GPU `batch_error_flag` at
    /// local step `local_step` (`0 <= local_step < specs.len()`), then disarms
    /// itself automatically. Inert and zero-cost in production.
    #[doc(hidden)]
    pub fn metal_arm_inject_batch_error_at(&mut self, local_step: usize) {
        self.metal_inject_batch_error_step = Some(local_step);
    }

    /// Diagnostic breakdown of observed-snapshot CPU evaluation (C1b).
    #[doc(hidden)]
    pub fn metal_c1b_obs_breakdown(&self, x: &[f64], n_snaps: usize) -> String {
        use rayon::prelude::*;
        use std::time::Instant;
        let nb = crate::par::blocks();
        let block = crate::par::block_range;
        let ns = self.lambdas.len();
        let (qp, _) = self.q.as_ref().expect("Q atoms");
        let reps = 10usize;
        let (mut t_rest, mut t_qp, mut t_qw, mut t_qq) = (0.0, 0.0, 0.0, 0.0);
        let (mut t_fw_blocks, mut t_fw_serial) = (0.0, 0.0);
        let totals = vec![0.0; ns];

        for _ in 0..reps {
            let t0 = Instant::now();
            let mut scratch_d = vec![0.0; x.len()];
            let _ = self
                .input_restraints
                .energy(&self.lambdas, x, &mut scratch_d);
            t_rest += t0.elapsed().as_secs_f64();

            let mut eq = vec![QEnergies::default(); ns];
            let mut eqw = vec![(0.0, 0.0); ns];
            if let Some(nl) = qp.nonlinear.as_deref() {
                let t0 = Instant::now();
                for k in 0..nb {
                    let mut oq = vec![QEnergies::default(); ns];
                    nl.qp_energies_only_fast(
                        qp,
                        &self.sp,
                        &self.qp_list[block(self.qp_list.len(), k)],
                        &qp.has_q14,
                        &self.lambdas,
                        x,
                        &mut oq,
                    );
                    for (a, b) in eq.iter_mut().zip(&oq) {
                        a.qp_el += b.qp_el;
                        a.qp_vdw += b.qp_vdw;
                    }
                }
                t_qp += t0.elapsed().as_secs_f64();

                let t0 = Instant::now();
                for k in 0..nb {
                    let oqw = nl.qw_energies_only_fast(
                        qp,
                        &self.sp,
                        &self.sv,
                        &self.qw_list[block(self.qw_list.len(), k)],
                        &self.lambdas,
                        x,
                    );
                    for (a, b) in eqw.iter_mut().zip(&oqw) {
                        a.0 += b.0;
                        a.1 += b.1;
                    }
                }
                t_qw += t0.elapsed().as_secs_f64();
            } else {
                let t0 = Instant::now();
                for k in 0..nb {
                    let mut oq = vec![QEnergies::default(); ns];
                    qp.qp_energy_fast(
                        &self.sp,
                        &self.qp_list[block(self.qp_list.len(), k)],
                        &self.lambdas,
                        x,
                        &mut scratch_d,
                        &mut oq,
                    );
                    for (a, b) in eq.iter_mut().zip(&oq) {
                        a.qp_el += b.qp_el;
                        a.qp_vdw += b.qp_vdw;
                    }
                }
                t_qp += t0.elapsed().as_secs_f64();

                let t0 = Instant::now();
                for k in 0..nb {
                    let oqw = self.sv.qw_energy_fast(
                        &self.sp,
                        qp,
                        &self.qw_list[block(self.qw_list.len(), k)],
                        &self.lambdas,
                        x,
                        &mut scratch_d,
                    );
                    for (a, b) in eqw.iter_mut().zip(&oqw) {
                        a.0 += b.0;
                        a.1 += b.1;
                    }
                }
                t_qw += t0.elapsed().as_secs_f64();
            }

            let t0 = Instant::now();
            let mut er_q = vec![QEnergies::default(); ns];
            qp.qq_energy(&self.sp, &self.lambdas, x, &mut scratch_d, &mut er_q);
            t_qq += t0.elapsed().as_secs_f64();

            if let (Some(nl), Some(fw)) = (qp.nonlinear.as_deref(), self.foreign.as_ref()) {
                let t0 = Instant::now();
                let _ = nl.correction_work(
                    qp,
                    &self.sp,
                    &self.sv,
                    &self.qp_list,
                    &self.qw_list,
                    &self.lambdas,
                    &totals,
                    &fw.targets,
                    x,
                    true,
                    None,
                );
                t_fw_blocks += t0.elapsed().as_secs_f64();

                let t0 = Instant::now();
                let _ = nl.correction_work(
                    qp,
                    &self.sp,
                    &self.sv,
                    &self.qp_list,
                    &self.qw_list,
                    &self.lambdas,
                    &totals,
                    &fw.targets,
                    x,
                    false,
                    None,
                );
                t_fw_serial += t0.elapsed().as_secs_f64();
            }
        }
        let ms = |s: f64| 1000.0 * s / reps as f64;
        let (
            sp,
            sv,
            bonded,
            lambdas,
            qp_list,
            qw_list,
            input_restraints,
            born,
            off_diagonals,
            foreign,
            fast,
        ) = (
            &self.sp,
            &self.sv,
            &self.bonded,
            &self.lambdas,
            &self.qp_list,
            &self.qw_list,
            &self.input_restraints,
            &self.born,
            &self.off_diagonals,
            self.foreign.as_ref(),
            self.par.fast,
        );
        let (_, qb) = self.q.as_ref().expect("Q atoms");
        let t_par = Instant::now();
        let fe = FullGpuEnergies::default();
        let n_coords = x.len();
        if let Some(nl) = qp.nonlinear.as_deref() {
            let _: Vec<_> = (0..n_snaps)
                .into_par_iter()
                .map_init(
                    || vec![0.0; n_coords],
                    |rest_d, idx| {
                        Self::eval_observed_snapshot_sync(
                            sp,
                            sv,
                            bonded,
                            qp,
                            qb,
                            nl,
                            qp_list,
                            qw_list,
                            lambdas,
                            input_restraints,
                            born,
                            off_diagonals,
                            foreign,
                            fast,
                            fe,
                            x,
                            idx < 50 && foreign.is_some(),
                            rest_d,
                        )
                        .unwrap()
                    },
                )
                .collect();
        } else {
            let _: Vec<_> = (0..n_snaps)
                .into_par_iter()
                .map_init(
                    || vec![0.0; n_coords],
                    |scratch_d, _| {
                        Self::eval_observed_snapshot_linear_sync(
                            sp,
                            sv,
                            bonded,
                            qp,
                            qb,
                            qp_list,
                            qw_list,
                            lambdas,
                            input_restraints,
                            born,
                            off_diagonals,
                            fe,
                            x,
                            scratch_d,
                        )
                    },
                )
                .collect();
        }
        let par_ms = t_par.elapsed().as_secs_f64() * 1000.0;
        format!(
            "  single-snap (ms/obs_step, qp_list={}, qw_list={}): rest={:.3}, qp={:.3}, qw={:.3}, \
             qq={:.3}, fw(blocks=true)={:.3}, fw(blocks=false)={:.3}\n  \
             {n_snaps}-snap parallel batch (threads={}, nb={nb}): total={par_ms:.2} ms \
             ({:.3} ms/obs_step, {:.3} ms/MD_step @ 500 steps)",
            self.qp_list.len(),
            self.qw_list.len(),
            ms(t_rest),
            ms(t_qp),
            ms(t_qw),
            ms(t_qq),
            ms(t_fw_blocks),
            ms(t_fw_serial),
            crate::par::threads(),
            par_ms / n_snaps as f64,
            par_ms / 500.0,
        )
    }

    /// Switches the Metal path (default: `par::metal`), which implies the
    /// fast mode; lists built before the switch are rebuilt from the
    /// coordinates of that build. Fails in a build
    /// without Metal support or for a periodic box.
    pub fn set_metal(&mut self, on: bool) -> Result<(), String> {
        if !on {
            if self.gpu.take().is_some() {
                self.par.gpu_qp_cpu_fallback.clear();
                self.par.gpu_qw_cpu_fallback.clear();
                self.rebuild_lists();
            }
            return Ok(());
        }
        // Resident integration and constraints have not been validated
        // with repartitioned masses. Reject before constructing the GPU.
        if self.hmr_report.is_some() {
            return Err("the Metal path does not support HMR; use the CPU".into());
        }
        if self.rest_scale.is_scaled() || self.has_foreign_rest() {
            return Err("the Metal path does not support REST2; use the CPU".into());
        }
        if self.linear_foreign() {
            return Err("the Metal path does not support linear foreign work; use the CPU".into());
        }
        if self.pbc.is_some() {
            return Err("the Metal path covers sphere runs only".into());
        }
        if self.gpu.is_none() {
            self.ensure_legacy_lists();
            let mut gpu = Self::new_gpu(&self.sp, &self.sv, self.xpcent)?;
            gpu.set_fast_kernels(self.metal_gpu_fast_kernels);
            // The current lists go to the GPU before it takes over, so a
            // step before the next rebuild has all its pair terms (before
            // the first rebuild the lists are empty, as the table is).
            crate::neighbours::NeighbourTable::validate(
                self.natom,
                self.nat_solute,
                &self.pairs,
                &self.pw,
                &self.ww,
            )?;
            if !(self.pairs.is_empty() && self.pw.is_empty() && self.ww.is_empty()) {
                gpu.build_lists(&mut self.par.gpu_table, &self.pairs, &self.pw, &self.ww);
            }
            if let Some((qp, _)) = &self.q {
                let (cpu_qp, cpu_qw) = gpu.build_q_lists(
                    qp,
                    &self.sp,
                    &self.sv,
                    &self.qp_list,
                    &self.qw_list,
                    &self.lambdas,
                );
                self.par.gpu_qp_cpu_fallback = cpu_qp;
                self.par.gpu_qw_cpu_fallback = cpu_qw;
            }
            gpu.sync_bonded(&self.bonded)?;
            self.gpu = Some(gpu);
            self.par.fast = true;
            // The LRF fields in the fast mode's form as well.
            self.rebuild_lists();
        }
        self.par.fast = true;
        Ok(())
    }

    /// Name of the GPU and the Metal path's timings (`RUSTFEP_PROFILE`).
    pub fn metal_report(&self) -> Option<(String, String)> {
        self.gpu.as_ref().map(|g| (g.device_name(), g.report()))
    }

    /// Diagnostic per-kernel GPU timing breakdown (requires an initialized
    /// GPU-resident state after at least one batch).
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub fn metal_phase_breakdown(&mut self, n_rep: usize) -> Option<String> {
        self.gpu.as_mut().map(|g| g.phase_breakdown(n_rep))
    }

    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    pub fn metal_phase_breakdown(&mut self, _n_rep: usize) -> Option<String> {
        None
    }

    /// The GPU kernels for this system, or why they cannot be had.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn new_gpu(sp: &SolutePairs, sv: &Solvent, origin: [f64; 3]) -> Result<MetalPairs, String> {
        MetalPairs::new(sp, sv, sv.three_atom, origin)
    }

    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    fn new_gpu(_: &SolutePairs, _: &Solvent, _: [f64; 3]) -> Result<MetalPairs, String> {
        Err("RUSTFEP_METAL is set, but this build has no Metal support \
             (build with `--features metal` on macOS)"
            .into())
    }

    /// Which fast-mode pair kernels the current lists enter on the CPU
    /// (coverage diagnostic for tests; `None` outside the CPU fast mode).
    pub fn fast_kernels(&self) -> Option<FastKernels> {
        if !self.fast() || self.gpu.is_some() {
            return None;
        }
        let count = |v: &[crate::nonbonded::FastPairs]| v.iter().map(|f| f.len()).sum();
        let q = self.q.as_ref();
        Some(FastKernels {
            pp_pairs: count(&self.par.fast_pp),
            pw_spc_waters: self.par.fast_pw.iter().map(|f| f.waters.len()).sum(),
            pw_pairs: count(&self.par.fast_pw_pairs),
            // With the compact list the legacy `ww` list is not built.
            ww_fast: match &self.par.fast_ww {
                Some(fw) => !fw.partners.is_empty(),
                None => self.sv.ww_fast_applies(&self.sp) && !self.ww.is_empty(),
            },
            qp_runs: q.and_then(|(qp, _)| qp.fast_qp_runs(&self.sp, &self.qp_list)),
            qw_fast: q.is_some_and(|(qp, _)| match &qp.nonlinear {
                Some(nl) => !nl.general,
                None => !self.sp.geometric && qp.fast_qw_spc,
            }) && !self.qw_list.is_empty(),
        })
    }

    /// Sizes of the current lists as Q's dump counts them: `nbpp`,
    /// `nbpw`, `nbww` (with terminators), `nbww_true`, `nbqp`, `nbqw`.
    pub fn list_sizes(&self) -> [usize; 6] {
        let pp = if self.pairs.is_empty() && !self.par.fast_pp.is_empty() {
            self.par
                .fast_pp
                .iter()
                .map(crate::nonbonded::FastPairs::len)
                .sum()
        } else {
            self.pairs.len()
        };
        let pw = if self.pw.is_empty() && !self.par.fast_pw.is_empty() {
            self.par
                .fast_pw
                .iter()
                .map(crate::solvent::FastPw::pair_count)
                .sum()
        } else if self.pw.is_empty() && !self.par.fast_pw_pairs.is_empty() {
            self.par
                .fast_pw_pairs
                .iter()
                .map(crate::nonbonded::FastPairs::len)
                .sum()
        } else {
            self.pw.len()
        };
        let (ww_len, true_pairs) = if let Some(fw) = &self.par.fast_ww {
            let p = fw.pair_count();
            (p + fw.row_end.len(), p)
        } else {
            (
                self.ww.len(),
                self.ww.iter().filter(|e| e.is_some()).count(),
            )
        };
        [
            pp,
            pw,
            ww_len,
            9 * true_pairs,
            self.qp_list.len(),
            self.qw_list.len(),
        ]
    }
}

/// See [`System::fast_kernels`]: what the fast-mode CPU pair kernels of
/// the current lists evaluate themselves rather than hand to a fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastKernels {
    /// Solute–solute pairs in [`crate::nonbonded::FastPairs`].
    pub pp_pairs: usize,
    /// Solute–water triples in the SPC kernel ([`crate::solvent::FastPw`]).
    pub pw_spc_waters: usize,
    /// Solute–water pairs in the generic `FastPairs` kernel.
    pub pw_pairs: usize,
    /// The 2-lane SPC water–water kernel runs (not the fallback).
    pub ww_fast: bool,
    /// Q–ordinary: `None` if the whole call falls back, else the runs
    /// evaluated by the fast kernel and those handed to the serial one.
    pub qp_runs: Option<(usize, usize)>,
    /// The SPC Q–water kernel runs (not the fallback).
    pub qw_fast: bool,
}
