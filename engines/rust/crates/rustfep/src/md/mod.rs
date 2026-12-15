//! Force assembly and leap-frog dynamics (`md.f90`: `pot_energy`,
//! `md_run`, `temperature`), Q main `ebb00769`, for simulation-sphere
//! systems.
//!
//! `pot_energy` order, which fixes the gradient's summation order:
//! 1. **Nonbonded.** Geometric rule: solute pairs, solute–water,
//!    Q–ordinary, then (with water) water–water and Q–water, SPC or
//!    three-atom kernels by the topology's `solvent_type`. Arithmetic rule:
//!    solute pairs, Q–ordinary, solute–water, Q–water, water–water. Then
//!    LRF.
//! 2. **Bonded:** solute and solvent per type (Urey–Bradley for CHARMM).
//! 3. **Restraints:** fix/shell, input restraints, then (with water) the
//!    radial restraint and water polarisation.
//! 4. **Q–Q pairs**, then Q bonded terms per state.
//!
//! `md_run`: lists (and LRF fields) are rebuilt every `NBcycle` steps. The
//! leap-frog update is `v = (v − d·winv·dt)·Tscale`, `x += v·dt`, then
//! SHAKE with `v = (x − x_old)/dt`, and `temperature` gives Tfree and the
//! next Tscale. The radial restraint uses the last Tfree.
//!
//! Q main (since `c783d270`): `temperature` zeroes the velocity of any atom
//! whose kinetic energy exceeds `Ekinmax` (and takes it back out of the
//! sums), and excluded atoms follow `[MD] excluded_thermostat`: `separate`
//! (default, own Berendsen bath over `Ndegf − Ndegfree`), `none` or `legacy`
//! (Q dev `344d17cc` removed Q main's `frozen`; the input reader rejects it)
//! (the free-atom factor, as before).
//!
//! Periodic boxes (T7.5): box lists and kernels, `put_back_in_box`, LRF,
//! and constant pressure (`MC_volume`, `new_potential`) with Q's single
//! `randm` state.
//!
//! Not covered: `solvent_type 2` (refused, as Q does).

// Index loops mirror Q's atom loops over parallel arrays.
#![allow(clippy::needless_range_loop)]

use crate::bonded::{BondedTerms, FF_CHARMM};
use crate::constraints::Constraints;
use crate::fep::Fep;
use crate::input::QdynInput;
use crate::lrf::Lrf;
use crate::nonbonded::{Pair, SolutePairs};
use crate::pbc::PbcBox;
use crate::prestrain::{InputRestraints, RestraintEnergies};
use crate::qbonded::{MorseState, QBonded};
use crate::qnonbonded::{QEnergies, QPPair, QPairs};
use crate::restraints::{SphereRestraints, SphereSettings};
use crate::shake::Shake;
use crate::solvent::Solvent;
use crate::topology::{Boundary, Topology};

#[cfg(test)]
mod exterior_tests;
mod fire;
mod forces;
mod minimize;
mod nonlinear;
mod periodic;
#[cfg(test)]
mod qw_replay_tests;

pub use fire::{ConstraintProjector, FS_TO_INTERNAL, Fire};
pub use forces::FastKernels;
use forces::ParState;
pub use minimize::Minimize;
pub use nonlinear::{Foreign, ForeignRow};
use periodic::PbcOptions;
pub use periodic::{Npt, VolumeMove};

#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::metal::{
    BatchFinish, BatchOutcome, BatchStepRequest, Finish, FullGpuEnergies, IntegratorParams,
    MetalPairs, NeqStepParams,
};

/// Maximum MD steps in one GPU-resident batch (up to 20 × 25-step epochs).
pub const MAX_GPU_BATCH_STEPS: usize = 500;
/// Maximum pre-integration observed + post-integration trajectory snapshots in one batch.
pub const MAX_GPU_BATCH_SNAPS: usize = 80;

/// Per-step observation specification for [`System::step_gpu_batch`].
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuBatchStepSpec {
    /// Whether potential energies are needed on this step (log block, energy sample, or foreign row).
    pub observed: bool,
    /// Whether a foreign-Hamiltonian work row is evaluated on this step.
    pub foreign: bool,
    /// Whether post-integration coordinates must be captured for an intermediate trajectory frame.
    pub want_trj: bool,
    /// Whether the RMS gradient (`force_rms`) is needed on this step.
    pub want_grms: bool,
    /// Whether GPU pair-list, neighbour-table, and LRF rebuild kernels must run before this step.
    pub rebuild_lists: bool,
}

/// Per-step NEQ switching state snapshot returned on [`GpuBatchStepOut`].
#[derive(Debug, Clone, Copy, Default)]
pub struct NeqStepState {
    pub work: f64,
    pub dwork: f64,
    pub du_dlambda: f64,
    pub du_dlambda_linear: f64,
    pub dlambda: f64,
}

/// Per-step outcome returned by [`System::step_gpu_batch`].
#[derive(Debug, Clone)]
pub struct GpuBatchStepOut {
    pub energies: Option<Energies>,
    pub temperatures: Temperatures,
    pub trj_x: Option<Vec<f64>>,
    pub grms: f64,
    pub hot_atoms: Vec<(usize, f64)>,
    pub neq_state: Option<NeqStepState>,
}

/// Handle to an in-flight GPU-resident batch submitted by [`System::begin_gpu_batch`].
pub struct PendingGpuBatch {
    pub(super) start_step: usize,
    pub(super) specs: Vec<GpuBatchStepSpec>,
    pub(super) requests: Vec<BatchStepRequest>,
    pub(super) saved_x: Vec<f64>,
    pub(super) saved_v: Vec<f64>,
    pub(super) saved_tscale: (f64, f64),
    pub(super) saved_tscale_excl: f64,
    pub(super) saved_last_tfree: f64,
    pub(super) saved_shells: Vec<crate::restraints::Shell>,
    pub(super) saved_morse: MorseState,
    pub(super) saved_neq: NeqStepState,
    pub(super) any_rebuild: bool,
    pub(super) with_q: bool,
}

/// Result of [`System::complete_gpu_batch`]: either raw GPU snapshots awaiting
/// CPU observed evaluation (can overlap with the next GPU batch), or already
/// replayed single-step outputs after a mid-batch rollback.
pub enum CompletedGpuBatch {
    Raw {
        start_step: usize,
        specs: Vec<GpuBatchStepSpec>,
        outcome: BatchOutcome,
        pre_last_tfree: f64,
    },
    Replayed(Vec<GpuBatchStepOut>),
}

/// Without the `metal` feature (or off macOS) the GPU path does not exist:
/// an uninhabited stand-in keeps the call sites free of `cfg`, and
/// `Option<MetalPairs>` is always `None`.
#[cfg(not(all(feature = "metal", target_os = "macos")))]
#[allow(dead_code)]
mod no_metal {
    use crate::neighbours::NeighbourTable;

    #[derive(Debug)]
    pub enum MetalPairs {}

    pub struct Finish {
        pub pairs: Option<Option<[f64; 6]>>,
        pub bonded_nonfinite: bool,
        pub q_nonfinite: bool,
    }

    #[derive(Clone, Copy, Default)]
    pub struct FullGpuEnergies {
        pub pairs: [f64; 6],
        pub bonded: [f64; 4],
        pub lrf: f64,
        pub fix: f64,
        pub shell: f64,
        pub radial: f64,
        pub water_pol: f64,
    }

    pub struct IntegratorParams<'a> {
        pub dt: f64,
        pub tau_t: f64,
        pub temp0: f64,
        pub ekinmax: f64,
        pub separate_scaling: bool,
        pub detail_temps: bool,
        pub split_excl: bool,
        pub excluded_thermostat: super::ExcludedThermostat,
        pub shake: &'a crate::shake::Shake,
        pub mass: &'a [f64],
        pub excl: &'a [bool],
        pub restraints: &'a crate::restraints::SphereRestraints,
        pub lincs: Option<&'a crate::lincs::Lincs>,
        pub settle: Option<&'a crate::settle::Settle>,
    }

    #[derive(Debug, Clone, Copy, Default)]
    pub struct NeqStepParams {
        pub lam: [f32; 2],
        pub lam_lo: [f32; 2],
        pub lj_scale: [f32; 2],
        pub q_factor: [f32; 2],
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BatchStepRequest {
        pub istep: usize,
        pub observed: bool,
        pub want_snap_x: bool,
        pub want_trj: bool,
        pub want_grms: bool,
        pub rebuild_lists: bool,
        pub neq_step: Option<NeqStepParams>,
        pub inject_error: bool,
    }

    pub enum BatchFinish {
        Ok(BatchOutcome),
        CapacityOverflow(usize),
        Error,
    }

    pub struct BatchStepResult {
        pub temperatures: super::Temperatures,
        pub energies: Option<FullGpuEnergies>,
        pub obs_x: Option<Vec<f64>>,
        pub obs_slot: i32,
        pub trj_x: Option<Vec<f64>>,
        pub grms: f64,
    }

    pub struct BatchOutcome {
        pub steps: Vec<BatchStepResult>,
        pub tscale: (f64, f64),
        pub tscale_excl: f64,
        pub last_tfree: f64,
        pub snap_buf: usize,
    }

    impl MetalPairs {
        pub fn build_lists(
            &mut self,
            _: &mut NeighbourTable,
            _: &[crate::nonbonded::Pair],
            _: &[crate::nonbonded::Pair],
            _: &[Option<usize>],
        ) {
            match *self {}
        }
        pub fn q_active(&self) -> bool {
            match *self {}
        }
        pub fn build_q_lists(
            &mut self,
            _: &crate::qnonbonded::QPairs,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
            _: &[crate::qnonbonded::QPPair],
            _: &[usize],
            _: &[f64],
        ) -> (Vec<crate::qnonbonded::QPPair>, Vec<usize>) {
            match *self {}
        }
        pub fn sync(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
        ) -> Result<(), String> {
            match *self {}
        }
        pub fn sync_q(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
            _: Option<&crate::qnonbonded::QPairs>,
            _: &[f64],
        ) -> Result<(), String> {
            match *self {}
        }
        pub fn sync_q_batch(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
            _: Option<&crate::qnonbonded::QPairs>,
            _: &[f64],
        ) -> Result<bool, String> {
            match *self {}
        }
        pub fn sync_q_batch_neq(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
            _: Option<&crate::qnonbonded::QPairs>,
            _: &[f64],
        ) -> Result<bool, String> {
            match *self {}
        }
        pub fn sync_bonded(&mut self, _: &crate::bonded::BondedTerms) -> Result<bool, String> {
            match *self {}
        }
        pub fn sync_lrf(
            &mut self,
            _: Option<&crate::lrf::Lrf>,
            _: &crate::nonbonded::SolutePairs,
            _: u64,
        ) -> Result<bool, String> {
            match *self {}
        }
        pub fn sync_lrf_topology(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: bool,
        ) -> Result<bool, String> {
            match *self {}
        }
        #[allow(clippy::too_many_arguments)]
        pub fn sync_list_topology(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
            _: f64,
            _: f64,
            _: f64,
            _: Option<f64>,
        ) -> Result<bool, String> {
            match *self {}
        }
        pub fn grow_neigh(&mut self, _: usize) -> Result<(), String> {
            match *self {}
        }
        pub fn rebuild_lists_at(&mut self, _: &[f64]) -> Result<usize, String> {
            match *self {}
        }
        #[allow(clippy::too_many_arguments)]
        pub fn sync_full_terms(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
            _: &crate::restraints::SphereRestraints,
            _: &crate::prestrain::InputRestraints,
            _: Option<&crate::qnonbonded::QPairs>,
            _: &[f64],
        ) -> Result<bool, String> {
            match *self {}
        }
        #[allow(clippy::too_many_arguments)]
        pub fn sync_full_terms_batch(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
            _: &crate::restraints::SphereRestraints,
            _: &crate::prestrain::InputRestraints,
            _: &crate::bonded::BondedTerms,
            _: Option<&crate::qnonbonded::QPairs>,
            _: Option<&crate::qbonded::QBonded>,
            _: &[f64],
        ) -> Result<bool, String> {
            match *self {}
        }
        #[allow(clippy::too_many_arguments)]
        pub fn sync_full_terms_batch_neq(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
            _: &crate::restraints::SphereRestraints,
            _: &crate::prestrain::InputRestraints,
            _: &crate::bonded::BondedTerms,
            _: Option<&crate::qnonbonded::QPairs>,
            _: Option<&crate::qbonded::QBonded>,
            _: &[f64],
        ) -> Result<bool, String> {
            match *self {}
        }
        pub fn submit_step(&mut self, _: &[f64], _: bool, _: bool, _: bool) {
            match *self {}
        }
        pub fn finish_step(
            &mut self,
            _: &mut [f64],
            _: Option<&mut [f64]>,
            _: Option<&mut [f64]>,
        ) -> Finish {
            match *self {}
        }
        #[allow(clippy::too_many_arguments)]
        pub fn submit_full_step(
            &mut self,
            _: &[f64],
            _: usize,
            _: f64,
            _: &crate::restraints::SphereRestraints,
            _: bool,
            _: bool,
            _: bool,
        ) {
            match *self {}
        }
        pub fn finish_full_step(
            &mut self,
            _: &mut [f64],
            _: &mut [crate::restraints::Shell],
        ) -> Option<Option<FullGpuEnergies>> {
            match *self {}
        }
        pub fn invalidate_resident_state(&mut self) {
            match *self {}
        }
        pub fn sync_integrator(&mut self, _: &IntegratorParams<'_>) -> Result<bool, String> {
            match *self {}
        }
        #[allow(clippy::too_many_arguments)]
        pub fn submit_gpu_batch(
            &mut self,
            _: &[f64],
            _: &[f64],
            _: (f64, f64),
            _: f64,
            _: f64,
            _: &crate::restraints::SphereRestraints,
            _: &crate::qbonded::MorseState,
            _: bool,
            _: &[BatchStepRequest],
        ) -> Result<(), String> {
            match *self {}
        }
        pub fn finish_gpu_batch(
            &mut self,
            _: &mut [f64],
            _: &mut [f64],
            _: &mut [crate::restraints::Shell],
            _: &mut crate::qbonded::MorseState,
        ) -> BatchFinish {
            match *self {}
        }
        pub fn set_fast_kernels(&mut self, _: bool) {
            match *self {}
        }
        pub fn report(&self) -> String {
            match *self {}
        }
        pub fn device_name(&self) -> String {
            match *self {}
        }
        pub fn discard_pending_gpu_batch(&mut self) {
            match *self {}
        }
        pub fn snap_x_slices(&self, _: usize) -> (&[[f32; 4]], &[[f32; 4]], [f64; 3]) {
            match *self {}
        }
        pub fn download_snap_x_from(&self, _: usize, _: usize) -> Vec<f64> {
            match *self {}
        }
    }
}
#[cfg(not(all(feature = "metal", target_os = "macos")))]
use no_metal::{
    BatchFinish, BatchOutcome, BatchStepRequest, Finish, FullGpuEnergies, IntegratorParams,
    MetalPairs, NeqStepParams,
};

/// Q's `boltz` (default `REAL`).
pub const BOLTZ: f32 = 0.001986;

/// REST2 Hamiltonian scaling factor `s = T_0 / T_eff ∈ (0, 1]` (QGPU PR #144).
///
/// Q–Q nonbonded pairs, Q torsions, and topology torsions whose four atoms are
/// all in the Q region scale by `full = s`; Q–P and Q–W nonbonded pairs scale
/// by `half = sqrt(s)`. At `s = 1` every term is untouched.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RestScale {
    pub full: f64,
    pub half: f64,
}

impl Default for RestScale {
    fn default() -> Self {
        Self {
            full: 1.0,
            half: 1.0,
        }
    }
}

impl RestScale {
    pub fn new(scale: f64) -> Self {
        if scale == 1.0 {
            Self::default()
        } else {
            Self {
                full: scale,
                half: scale.sqrt(),
            }
        }
    }

    #[inline]
    pub fn is_scaled(self) -> bool {
        self.full != 1.0
    }

    /// Q-X in the order used for the simulation potential. At unit
    /// scale preserve Q's (QQ + QP) + QW, even under cancellation.
    #[inline]
    pub(crate) fn qx(self, p: QEnergies, qw: (f64, f64)) -> (f64, f64) {
        if self.is_scaled() {
            (
                self.full * p.qq_el + self.half * (p.qp_el + qw.0),
                self.full * p.qq_vdw + self.half * (p.qp_vdw + qw.1),
            )
        } else {
            (p.qq_el + p.qp_el + qw.0, p.qq_vdw + p.qp_vdw + qw.1)
        }
    }

    /// Factor for an interaction involving `n_q` Q atoms (0, 1, or 2).
    #[inline]
    pub fn pair(self, n_q: u8) -> f64 {
        match n_q {
            2 => self.full,
            1 => self.half,
            _ => 1.0,
        }
    }
}

/// Energies of one force evaluation (Q's `E` and `EQ`).
#[derive(Debug, Clone, Default)]
pub struct Energies {
    pub pp_el: f64,
    pub pp_vdw: f64,
    pub pw_el: f64,
    pub pw_vdw: f64,
    pub ww_el: f64,
    pub ww_vdw: f64,
    pub lrf: f64,
    pub bond: f64,
    pub angle: f64,
    pub torsion: f64,
    pub improper: f64,
    pub w_bond: f64,
    pub w_angle: f64,
    pub w_torsion: f64,
    pub w_improper: f64,
    pub fix: f64,
    pub shell: f64,
    pub radial: f64,
    pub water_pol: f64,
    pub restraints: RestraintEnergies,
    pub q: Vec<QEnergies>,
    pub qw: Vec<(f64, f64)>,
    pub q_bonded: Vec<[f64; 4]>,
    /// `offdiag` (Q's `offd`): EVB off-diagonal elements for the energy
    /// file, from the positions of this force call.
    pub offd: Vec<crate::energy_file::OffDiagonal>,
    /// Q branch `perstate_born_correction`: `born_self_state` per state
    /// (empty when off), in `EQ%total` and λ-weighted in `E%potential`.
    pub born: Vec<f64>,
    /// Q branch foreign-Hamiltonian work of an energy step (energy-table
    /// columns `W_k`, specifications/foreign-work-table.md).
    pub foreign: Option<ForeignRow>,
    /// Unscaled energy of topology torsions whose four atoms are all Q atoms
    /// (REST2, QGPU PR #144). Included in `torsion` scaled by `rest_scale.full`.
    /// Absent if this run tracked no scaled source or foreign Hamiltonian.
    pub rest_tor: Option<f64>,
    /// Active REST2 scale of this evaluation (`1.0` when unscaled).
    pub rest_scale: RestScale,
}

/// The λ-weighted totals `pot_energy` forms at its end (`E%q`, `E%qx`,
/// `E%restraint`, `E%potential`), in Q's order.
#[derive(Debug, Clone, Copy, Default)]
pub struct Totals {
    /// `E%q`: bond, angle, torsion, improper.
    pub q: [f64; 4],
    /// `E%qx`: electrostatic, van der Waals.
    pub qx: (f64, f64),
    /// `E%restraint%protein` including the λ-weighted state restraints.
    pub protein: f64,
    /// `E%restraint%total`.
    pub restraint: f64,
    /// `E%potential`.
    pub potential: f64,
}

impl Energies {
    /// Per-state Q energy evaluated at REST2 scale `rest` (unweighted by λ;
    /// matches `q_state_energies` at the source scale).
    pub fn state_energy(&self, s: usize, rest: RestScale) -> f64 {
        let q = self.q_bonded.get(s).copied().unwrap_or([0.0; 4]);
        let p = self.q.get(s).copied().unwrap_or_default();
        let qw = self.qw.get(s).copied().unwrap_or((0.0, 0.0));
        let restraint = self.restraints.states.get(s).copied().unwrap_or(0.0);
        let (qx0, qx1) = rest.qx(p, qw);
        let mut total = q[0] + q[1] + rest.full * q[2] + q[3] + qx0 + qx1 + restraint;
        if let Some(&b) = self.born.get(s) {
            total += b;
        }
        total
    }

    /// The end of `pot_energy`: Q-state summary and total energy.
    pub fn totals(&self, lambdas: &[f64]) -> Totals {
        let mut t = Totals {
            protein: self.restraints.protein,
            ..Totals::default()
        };
        let r = self.rest_scale;
        if !r.is_scaled() {
            for (s, &l) in lambdas.iter().enumerate() {
                let q = self.q_bonded.get(s).copied().unwrap_or([0.0; 4]);
                let p = self.q.get(s).copied().unwrap_or_default();
                let qw = self.qw.get(s).copied().unwrap_or((0.0, 0.0));
                let qx = r.qx(p, qw);
                for k in 0..4 {
                    t.q[k] += q[k] * l;
                }
                t.qx.0 += qx.0 * l;
                t.qx.1 += qx.1 * l;
                t.protein += self.restraints.states.get(s).copied().unwrap_or(0.0) * l;
            }
        } else {
            for (s, &l) in lambdas.iter().enumerate() {
                let q = self.q_bonded.get(s).copied().unwrap_or([0.0; 4]);
                let p = self.q.get(s).copied().unwrap_or_default();
                let qw = self.qw.get(s).copied().unwrap_or((0.0, 0.0));
                let qx = r.qx(p, qw);
                t.q[0] += q[0] * l;
                t.q[1] += q[1] * l;
                t.q[2] += r.full * q[2] * l;
                t.q[3] += q[3] * l;
                t.qx.0 += qx.0 * l;
                t.qx.1 += qx.1 * l;
                t.protein += self.restraints.states.get(s).copied().unwrap_or(0.0) * l;
            }
        }
        t.restraint = self.fix + self.shell + t.protein + self.radial + self.water_pol;
        t.potential = self.bond
            + self.w_bond
            + self.angle
            + self.w_angle
            + self.torsion
            + self.improper
            + self.pp_el
            + self.pp_vdw
            + self.pw_el
            + self.pw_vdw
            + self.ww_el
            + self.ww_vdw
            + t.q[0]
            + t.q[1]
            + t.q[2]
            + t.q[3]
            + t.qx.0
            + t.qx.1
            + t.restraint
            + self.lrf;
        if !self.born.is_empty() {
            // dot_product(EQ%lambda, born_self_state)
            let dot = lambdas
                .iter()
                .zip(&self.born)
                .fold(0.0, |a, (&l, &b)| a + l * b);
            t.potential += dot;
        }
        t
    }
}

/// Temperatures from `temperature`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Temperatures {
    /// Q's `Temp`: all atoms over `Ndegf`.
    pub temp: f64,
    pub tfree: f64,
    pub tfree_solute: f64,
    pub tfree_solvent: f64,
    pub kinetic: f64,
    /// Kinetic energy of the non-excluded atoms.
    pub kinetic_free: f64,
    /// Q main's `Texcl` (0 without excluded degrees of freedom).
    pub texcl: f64,
    pub tscale_solute: f64,
    pub tscale_solvent: f64,
}

pub struct System {
    pub natom: usize,
    pub nat_solute: usize,
    pub sp: SolutePairs,
    pub sv: Solvent,
    pub bonded: BondedTerms,
    pub q: Option<(QPairs, QBonded)>,
    pub morse: MorseState,
    pub restraints: SphereRestraints,
    pub input_restraints: InputRestraints,
    pub shake: Shake,
    /// LINCS and SETTLE (Q `dev` rules; empty under Q main's).
    pub constraints: Constraints,
    pub lambdas: Vec<f64>,
    pub mass: Vec<f64>,
    /// HMR summary when `[MD] hmr on` (`None` when off, so N0 logs stay unchanged).
    hmr_report: Option<crate::hmr::HmrReport>,
    pub rcpp: f64,
    pub rcpw: f64,
    pub rcww: f64,
    pub rcq: f64,
    pub rc_lrf: Option<f64>,
    pub nb_cycle: usize,
    pub dt: f64,
    pub tau_t: f64,
    pub temp0: f64,
    pub separate_scaling: bool,
    pub detail_temps: bool,
    pub rexcl_o: f64,
    pub xpcent: [f64; 3],
    /// Tfree of the last `temperature` call (radial restraint).
    pub last_tfree: f64,
    pairs: Vec<Pair>,
    pw: Vec<Pair>,
    ww: Vec<Option<usize>>,
    qp_list: Vec<QPPair>,
    qw_list: Vec<usize>,
    lrf: Option<Lrf>,
    qlists_built: bool,
    tscale: (f64, f64),
    /// Q main's `excluded_thermostat`.
    pub excluded_thermostat: ExcludedThermostat,
    /// Periodic box (`use_PBC`), with the FEP `[PBC] switching_atom`
    /// (0-based) for the Q lists, the put-back flags and the reference
    /// pairs of the current lists.
    pub pbc: Option<PbcBox>,
    pbc_opts: PbcOptions,
    pp_refs: Vec<(usize, usize)>,
    pw_refs: Vec<(usize, usize)>,
    qp_refs: Vec<usize>,
    /// FEP `[off_diagonals]`: states i, j; Q atoms k, l (topology atoms,
    /// 0-based); A, mu.
    off_diagonals: Vec<(i32, i32, usize, usize, f64, f64)>,
    /// `Tscale_excl`: Berendsen factor of the excluded atoms.
    tscale_excl: f64,
    nexats: usize,
    /// Atoms the last `temperature` call found hot: (index, kinetic energy).
    pub hot_atoms: Vec<(usize, f64)>,
    /// Q's single `randm` state (seeded at its first call: Maxwell's
    /// `iseed`, or `pressure_seed` at the first volume move).
    pub randm: Option<Randm>,
    /// Constant pressure (`[PBC] constant_pressure on`).
    pub npt: Option<Npt>,
    /// Q main's `min_bonded_only` (phase 1 of the minimisation).
    min_bonded_only: bool,
    /// Q dev's FIRE phase 1: `fix_shell` stays on with `min_bonded_only`.
    fire_fix_shell: bool,
    /// Per FIRE phase of the last `fire_minimize`: the largest relative
    /// residuals of the gradient projection (|J W g|/|J W g_raw|) and of the
    /// velocity projection (|J v|/|v|max) over its steps (validation only).
    pub fire_residuals: Vec<(f64, f64)>,
    /// Per FIRE phase of the last `fire_minimize`: the largest constraint
    /// violation after any `apply_constraints` of the phase, per solver:
    /// LINCS and SETTLE relative length error, SHAKE |d² − d0²|/d0²
    /// (validation only; docs/minimise-constraints.md M4).
    pub fire_violations: Vec<[f64; 3]>,
    /// Q's `heavy` (FIRE's bonds to hydrogen).
    heavy: Vec<bool>,
    /// Threaded kernels (`par`): accumulation orders and buffers.
    par: ParState,
    /// Q main's non-equilibrium switching (`[lambda_scaling]`), with the
    /// last call's λ step and dU/dλ and the accumulated work.
    pub neq: Option<Neq>,
    pub dlambda: f64,
    /// dU/dλ of the last call: Q's `EQ(2) − EQ(1)` form (negated) for
    /// linear Hamiltonians; with Gapsys soft-core the slope `dwork/dλ`.
    pub du_dlambda: f64,
    /// Q's linear `−(EQ(2) − EQ(1))` of the last call (equal to
    /// `du_dlambda` for linear Hamiltonians; validation for Gapsys).
    pub du_dlambda_linear: f64,
    /// The last call's work increment `H(λ_{i+1}, x_i) − H(λ_i, x_i)`
    /// (linear Hamiltonians: `du_dlambda · dlambda`, as Q).
    pub dwork: f64,
    /// Gapsys NEQ: the work increment's near lists for the current pair
    /// lists (`softcore::WorkNear`); dropped by every pair-list update.
    pub(crate) work_near: Option<crate::softcore::WorkNear>,
    pub work: f64,
    /// RMS of the last step's gradient (`force_rms`).
    pub last_grms: f64,
    /// Q branch per-state exterior Born energies (empty when off).
    pub born: Vec<f64>,
    /// Q branch foreign-Hamiltonian targets (`[foreign_lambdas]`).
    pub(crate) foreign: Option<Foreign>,
    /// REST2 Hamiltonian scaling factor (`[MD] rest_scale`, default 1.0).
    rest_scale: RestScale,
    /// The opt-in Metal path (`docs/metal.md`): the solute–solute,
    /// solute–water and water–water kernels of the fast mode on the GPU.
    gpu: Option<MetalPairs>,
    /// Whether the Metal path evaluates solute bonded forces on the GPU on
    /// unobserved steps (default `true`; switchable via
    /// [`Self::set_metal_bonded`]).
    metal_bonded: bool,
    /// Whether the Metal path evaluates Gapsys Q-pair forces on the GPU on
    /// unobserved steps (default `true`; switchable via [`Self::set_metal_q`]).
    metal_q: bool,
    /// Whether the Metal path evaluates all per-step forces into a single GPU
    /// `f_tot` buffer on every covered Gapsys step (default `true`; switchable
    /// via [`Self::set_metal_full_forces`]).
    pub(crate) metal_full_forces: bool,
    /// Whether the Metal path keeps dynamics state GPU-resident across multi-step
    /// batches (default `true`; switchable via [`Self::set_metal_gpu_resident`]).
    pub(crate) metal_gpu_resident: bool,
    /// Whether the Metal path rebuilds sphere pair lists, neighbour tables, and
    /// 20-component LRF fields directly on the GPU inside multi-epoch batches
    /// (default `true`; switchable via [`Self::set_metal_gpu_lists`]).
    pub(crate) metal_gpu_lists: bool,
    /// Whether the Metal path uses fast Gapsys GPU force kernels (`pair_forces_fast`,
    /// fused `combine_and_leap_grad`, etc.; default `true`, switchable via
    /// [`Self::set_metal_gpu_fast_kernels`]).
    pub(crate) metal_gpu_fast_kernels: bool,
    /// `true` once on-GPU list/LRF rebuilds have superseded CPU `pairs`/`pw`/`ww`/`lrf`.
    pub(crate) gpu_lists_dirty: bool,
    /// Coordinates of the most recent on-GPU list/LRF rebuild (for exact recovery
    /// if a mid-epoch batch overflows `neigh` capacity or rolls back).
    pub(crate) last_gpu_rebuild_x: Option<Vec<f64>>,
    /// Maximum steps per GPU-resident batch (0 = default/unlimited up to
    /// [`MAX_GPU_BATCH_STEPS`]; switchable via [`Self::set_metal_max_batch`]).
    pub(crate) metal_max_batch: usize,
    /// Test-only one-shot rollback injection step (R3b); always `None` in production.
    pub(crate) metal_inject_batch_error_step: Option<usize>,
}

/// The Metal path against the CPU kernels on the same positions and lists
/// ([`System::metal_check`]; validation only).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug, Clone)]
pub struct MetalCheck {
    /// Ordinary pair gradient (`pp`, `pw`, `ww`) and `E_pp`, `E_pw`, `E_ww`
    /// (el, vdW each) from the GPU.
    pub gpu: Vec<f64>,
    pub gpu_energies: [f64; 6],
    /// The gradient of the pass without energy sums (the steps whose
    /// energies nothing reads); the gate requires it to equal `gpu` in bits.
    pub gpu_gradient_only: Vec<f64>,
    /// The same from Q's serial kernels (`nonbond_pp`, `nonbon2_pw`, …).
    pub cpu: Vec<f64>,
    pub cpu_energies: [f64; 6],
    /// The neighbour table evaluated in f64, with the absolute sums of
    /// the error bounds.
    pub reference: crate::metal::Reference,
    /// Whether the GPU Q-atom pair kernels were active for this call.
    pub q_active: bool,
    /// GPU Q-pair gradient (`qp` + `qw`, GPU-covered pairs only).
    pub q_gpu: Vec<f64>,
    /// Existing f64 CPU kernels evaluated on the GPU-covered Q pairs.
    pub q_cpu: Vec<f64>,
    /// Contract f64 error-bound sums for the GPU Q pairs.
    pub q_reference: crate::metal::QReference,
}

/// The Metal solute bonded pass against the CPU f64 kernels on the same
/// positions ([`System::metal_bonded_check`]; validation only, Increments 4 & 5).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug, Clone)]
pub struct MetalBondedCheck {
    /// Gradient of the solute bonded terms from the GPU.
    pub gpu: Vec<f64>,
    /// The same solute bonded terms from the CPU f64 fast-mode kernels.
    pub cpu: Vec<f64>,
    /// Per gradient component: `Σ |t|` over solute bonds and angles (+ UB).
    pub ba_abs: Vec<f64>,
    /// Per gradient component: `Σ |F|` over solute bonds and angles (+ UB).
    pub ba_norm: Vec<f64>,
    /// Per gradient component: `Σ |t|` over solute torsions and impropers.
    pub di_abs: Vec<f64>,
    /// Per gradient component: `Σ fk·|v|·|∂v/∂x|` over solute bonds, angles
    /// (and Urey-Bradley), with v the bond length or angle: the scale of the
    /// f32 rounding of `v` in `fk·(v − v0)` (I4.a amendment, 1c1df9c).
    pub ba_eq: Vec<f64>,
    /// Whether the GPU solute bonded kernels ran (`false` if P7 left them on the CPU).
    pub gpu_ran: bool,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl System {
    /// Evaluates the GPU pair terms (and GPU Gapsys Q-pair terms, when active)
    /// at `x` with the current lists, and the same terms with Q's serial CPU
    /// kernels. `None` when the Metal path is off.
    pub fn metal_check(&mut self, x: &[f64]) -> Option<MetalCheck> {
        let mut g = vec![0.0; x.len()];
        let mut gpu_gradient_only = vec![0.0; x.len()];
        let mut q_gpu = vec![0.0; x.len()];
        let (gpu_energies, reference, q_active, q_reference) = {
            let gpu = self.gpu.as_mut()?;
            gpu.sync(&self.sp, &self.sv)
                .unwrap_or_else(|e| panic!("{e}"));
            gpu.sync_q(
                &self.sp,
                &self.sv,
                self.q.as_ref().map(|(qp, _)| qp),
                &self.lambdas,
            )
            .unwrap_or_else(|e| panic!("{e}"));
            let q_active = gpu.q_active();
            gpu.submit_check(x, true, q_active);
            let gpu_energies = gpu.finish(&mut g).flatten().unwrap_or([f64::NAN; 6]);
            gpu.submit_check(x, false, q_active);
            if gpu.finish(&mut gpu_gradient_only).is_none() {
                gpu_gradient_only.fill(f64::NAN);
            }
            let reference = gpu.reference(x);
            let q_reference = if q_active {
                let _ = gpu.check_q(x, &mut q_gpu);
                let (qp, _) = self.q.as_ref().expect("Q atoms");
                gpu.q_reference(qp, &self.sp, &self.sv, &self.lambdas, x)
            } else {
                crate::metal::QReference::default()
            };
            (gpu_energies, reference, q_active, q_reference)
        };
        let mut d = vec![0.0; x.len()];
        let cpu_energies = self.cpu_pair_terms(x, &mut d);
        let mut q_cpu = vec![0.0; x.len()];
        if q_active {
            self.cpu_gpu_q_terms(x, &mut q_cpu);
        }
        Some(MetalCheck {
            gpu: g,
            gpu_energies,
            gpu_gradient_only,
            cpu: d,
            cpu_energies,
            reference,
            q_active,
            q_gpu,
            q_cpu,
            q_reference,
        })
    }

    /// Evaluates the GPU solute bonded terms at `x`, together with the CPU f64
    /// fast-mode bonded kernels and per-term magnitude sums for I4.a's bound.
    /// `None` when the Metal path is off.
    pub fn metal_bonded_check(&mut self, x: &[f64]) -> Option<MetalBondedCheck> {
        let gpu = self.gpu.as_mut()?;
        let mut gpu_grad = vec![0.0; x.len()];
        let active = gpu
            .sync_bonded(&self.bonded)
            .unwrap_or_else(|e| panic!("{e}"));
        let gpu_ran = active && gpu.check_bonded(x, &mut gpu_grad);

        let mut cpu = vec![0.0; x.len()];
        self.cpu_solute_bonded_terms(x, &mut cpu);

        let b = &self.bonded;
        let mut tmp = vec![0.0; x.len()];
        let mut ba_abs = vec![0.0; x.len()];
        let mut ba_norm = vec![0.0; x.len()];
        let mut di_abs = vec![0.0; x.len()];

        let record_ba =
            |atoms: &[usize], tmp: &mut [f64], ba_abs: &mut [f64], ba_norm: &mut [f64]| {
                for &atom in atoms {
                    let g = [tmp[3 * atom], tmp[3 * atom + 1], tmp[3 * atom + 2]];
                    let norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                    for c in 0..3 {
                        ba_abs[3 * atom + c] += g[c].abs();
                        ba_norm[3 * atom + c] += norm;
                        tmp[3 * atom + c] = 0.0;
                    }
                }
            };
        let record_di = |atoms: &[usize], tmp: &mut [f64], di_abs: &mut [f64]| {
            for &atom in atoms {
                for c in 0..3 {
                    di_abs[3 * atom + c] += tmp[3 * atom + c].abs();
                    tmp[3 * atom + c] = 0.0;
                }
            }
        };

        let mut ba_eq = vec![0.0; x.len()];
        let sub = |a: usize, c: usize| -> [f64; 3] {
            [
                x[3 * a] - x[3 * c],
                x[3 * a + 1] - x[3 * c + 1],
                x[3 * a + 2] - x[3 * c + 2],
            ]
        };
        let norm = |r: [f64; 3]| (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        // A distance term: fk·|r|·|r_c|/|r| = fk·|r_c| on both atoms.
        let add_dist = |ba_eq: &mut [f64], i: usize, j: usize, fk: f64| {
            let r = sub(j, i);
            for c in 0..3 {
                ba_eq[3 * i + c] += fk.abs() * r[c].abs();
                ba_eq[3 * j + c] += fk.abs() * r[c].abs();
            }
        };
        for idx in 0..b.nbonds_solute {
            let t = b.bonds[idx];
            add_dist(&mut ba_eq, t.i, t.j, b.bond_params[t.cod as usize - 1].0);
        }
        for idx in 0..b.nangles_solute {
            let t = b.angles[idx];
            let p = b.angle_params[t.cod as usize - 1];
            let (ra, rb) = (sub(t.i, t.j), sub(t.k, t.j));
            let (la, lb) = (norm(ra), norm(rb));
            let cs = ((ra[0] * rb[0] + ra[1] * rb[1] + ra[2] * rb[2]) / (la * lb)).clamp(-1.0, 1.0);
            let theta = cs.acos();
            let s = (1.0 - cs * cs).sqrt().max(1e-12);
            for c in 0..3 {
                let di = -(rb[c] / (la * lb) - cs * ra[c] / (la * la)) / s;
                let dk = -(ra[c] / (la * lb) - cs * rb[c] / (lb * lb)) / s;
                let k = p.fk.abs() * theta.abs();
                ba_eq[3 * t.i + c] += k * di.abs();
                ba_eq[3 * t.k + c] += k * dk.abs();
                ba_eq[3 * t.j + c] += k * (di + dk).abs();
            }
            if b.ff_type == crate::bonded::FF_CHARMM && p.ureyfk > 0.0 {
                add_dist(&mut ba_eq, t.i, t.k, 2.0 * p.ureyfk);
            }
        }
        for idx in 0..b.nbonds_solute {
            let t = b.bonds[idx];
            b.bond(idx..idx + 1, x, &mut tmp);
            record_ba(&[t.i, t.j], &mut tmp, &mut ba_abs, &mut ba_norm);
        }
        for idx in 0..b.nangles_solute {
            let t = b.angles[idx];
            b.angle_mode::<true>(idx..idx + 1, x, &mut tmp);
            record_ba(&[t.i, t.j, t.k], &mut tmp, &mut ba_abs, &mut ba_norm);
            if b.ff_type == crate::bonded::FF_CHARMM {
                b.urey_bradley(idx..idx + 1, x, &mut tmp);
                record_ba(&[t.i, t.k], &mut tmp, &mut ba_abs, &mut ba_norm);
            }
        }
        for idx in 0..b.ntors_solute {
            let t = b.torsions[idx];
            b.torsion_mode::<true>(idx..idx + 1, x, &mut tmp);
            record_di(&[t.i, t.j, t.k, t.l], &mut tmp, &mut di_abs);
        }
        for idx in 0..b.nimps_solute {
            let t = b.impropers[idx];
            b.improper_mode::<true>(idx..idx + 1, x, &mut tmp);
            record_di(&[t.i, t.j, t.k, t.l], &mut tmp, &mut di_abs);
        }

        Some(MetalBondedCheck {
            gpu: gpu_grad,
            cpu,
            ba_abs,
            ba_norm,
            di_abs,
            ba_eq,
            gpu_ran,
        })
    }

    /// Evaluates the Increment 6 full-GPU `f_tot` path (with and without
    /// energies) plus each new Increment 6 term (`LRF`, `fix_shell + radial +
    /// input_restraints`, `watpol`, Gapsys `Q–Q`) in isolation against an f64
    /// CPU evaluation on identical positions, lists, `last_tfree` and shell
    /// state. Restores `self.restraints.shells` and `gpu.stats` before
    /// returning so calling this on an oracle system leaves its state intact.
    pub fn metal_full_force_check(
        &mut self,
        istep: usize,
        x: &[f64],
    ) -> Option<MetalFullForceCheck> {
        let _ = self.gpu.as_ref()?;
        let saved_shells = self.restraints.shells.clone();
        let saved_stats = self.gpu.as_ref().unwrap().stats;

        let active = self.prepare_full_gpu(false);
        let n = x.len();
        let ns = self.lambdas.len();
        if !active {
            self.gpu.as_mut().unwrap().stats = saved_stats;
            self.restraints.shells = saved_shells;
            return Some(MetalFullForceCheck {
                full_gpu_active: false,
                gpu_grad: vec![0.0; n],
                gpu_grad_only: vec![0.0; n],
                cpu_grad: vec![0.0; n],
                gpu_energies: Energies::default(),
                cpu_energies: Energies::default(),
                gpu_shells: Vec::new(),
                cpu_shells: Vec::new(),
                lrf_gpu: vec![0.0; n],
                lrf_cpu: vec![0.0; n],
                lrf_e_gpu: 0.0,
                lrf_e_cpu: 0.0,
                restraints_gpu: vec![0.0; n],
                restraints_cpu: vec![0.0; n],
                watpol_gpu: vec![0.0; n],
                watpol_cpu: vec![0.0; n],
                watpol_e_gpu: 0.0,
                watpol_e_cpu: 0.0,
                qq_gpu: vec![0.0; n],
                qq_cpu: vec![0.0; n],
            });
        }

        // 1. Full GPU pass (observed: with energies).
        let mut gpu_grad = vec![0.0; n];
        let mut gpu_energies = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            born: self.born.clone(),
            ..Energies::default()
        };
        self.restraints.shells = saved_shells.clone();
        self.run_full_gpu_step(istep, x, &mut gpu_grad, &mut gpu_energies, true);
        let gpu_shells = self.restraints.shells.clone();

        // 2. Full GPU pass (unobserved: gradient-only) from the same pre-step shells.
        let mut gpu_grad_only = vec![0.0; n];
        let mut dummy_e = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            born: self.born.clone(),
            ..Energies::default()
        };
        self.restraints.shells = saved_shells.clone();
        self.run_full_gpu_step(istep, x, &mut gpu_grad_only, &mut dummy_e, false);

        // 3. Full f64 CPU oracle from the exact same pre-step shells & lists.
        let mut cpu_grad = vec![0.0; n];
        let mut cpu_energies = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            born: self.born.clone(),
            ..Energies::default()
        };
        self.restraints.shells = saved_shells.clone();
        self.cpu_full_step_fallback(istep, x, &mut cpu_grad, &mut cpu_energies, true);
        let cpu_shells = self.restraints.shells.clone();

        // 4. Per-term isolation checks on GPU vs CPU f64.
        let mut lrf_gpu = vec![0.0; n];
        let mut lrf_cpu = vec![0.0; n];
        let mut dummy_sh = saved_shells.clone();
        let lrf_fe = self.gpu.as_mut().unwrap().check_full_isolated(
            crate::metal::FullTerm::Lrf,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut lrf_gpu,
            &mut dummy_sh,
        );
        let lrf_e_cpu = self
            .lrf
            .as_ref()
            .map_or(0.0, |lrf| lrf.energy(&self.sp, x, &mut lrf_cpu));

        let mut restraints_gpu = vec![0.0; n];
        let mut restraints_cpu = vec![0.0; n];
        let mut dummy_sh = saved_shells.clone();
        let _ = self.gpu.as_mut().unwrap().check_full_isolated(
            crate::metal::FullTerm::Restraints,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut restraints_gpu,
            &mut dummy_sh,
        );
        let _ = self.restraints.fix_shell(x, &mut restraints_cpu);
        let _ = self
            .input_restraints
            .energy(&self.lambdas, x, &mut restraints_cpu);
        if self.sv.nwat > 0 {
            let _ = self
                .restraints
                .radial(self.last_tfree, x, &mut restraints_cpu);
        }

        let mut watpol_gpu = vec![0.0; n];
        let mut watpol_cpu = vec![0.0; n];
        let mut wpol_sh_gpu = saved_shells.clone();
        let wpol_fe = self.gpu.as_mut().unwrap().check_full_isolated(
            crate::metal::FullTerm::Watpol,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut watpol_gpu,
            &mut wpol_sh_gpu,
        );
        self.restraints.shells = saved_shells.clone();
        let watpol_e_cpu = if self.sv.nwat > 0 && self.restraints.wpol_restr {
            self.restraints.watpol(istep, x, &mut watpol_cpu)
        } else {
            0.0
        };

        let mut qq_gpu = vec![0.0; n];
        let mut qq_cpu = vec![0.0; n];
        let mut dummy_sh = saved_shells.clone();
        let _ = self.gpu.as_mut().unwrap().check_full_isolated(
            crate::metal::FullTerm::Qq,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut qq_gpu,
            &mut dummy_sh,
        );
        if let Some((qp, _)) = &self.q {
            let mut eq = vec![QEnergies::default(); ns];
            qp.qq_energy(&self.sp, &self.lambdas, x, &mut qq_cpu, &mut eq);
        }

        // Restore pre-check state.
        self.restraints.shells = saved_shells;
        self.gpu.as_mut().unwrap().stats = saved_stats;

        Some(MetalFullForceCheck {
            full_gpu_active: true,
            gpu_grad,
            gpu_grad_only,
            cpu_grad,
            gpu_energies,
            cpu_energies,
            gpu_shells,
            cpu_shells,
            lrf_gpu,
            lrf_cpu,
            lrf_e_gpu: lrf_fe.lrf,
            lrf_e_cpu,
            restraints_gpu,
            restraints_cpu,
            watpol_gpu,
            watpol_cpu,
            watpol_e_gpu: wpol_fe.water_pol,
            watpol_e_cpu,
            qq_gpu,
            qq_cpu,
        })
    }

    /// Evaluates ONE GPU-resident integrator step (`leap_frog + LINCS + SETTLE +
    /// velocity + Berendsen temperature`) from `(x, v, f_tot)` against CPU `f64`
    /// `integrate()` from the exact same `(x, v, f_tot)`, restoring all `System`
    /// state before returning (`I7.a(1)` validation).
    pub fn metal_integrate_check(
        &mut self,
        x: &[f64],
        v: &[f64],
        f_tot: &[f64],
    ) -> Option<MetalIntegrateCheck> {
        let _ = self.gpu.as_ref()?;
        let saved_tscale = self.tscale;
        let saved_tscale_excl = self.tscale_excl;
        let saved_last_tfree = self.last_tfree;
        let saved_hot = self.hot_atoms.clone();
        let saved_stats = self.gpu.as_ref().unwrap().stats;

        let active = self.sync_gpu_integrator();
        if !active {
            self.gpu.as_mut().unwrap().stats = saved_stats;
            return Some(MetalIntegrateCheck {
                gpu_active: false,
                gpu_x: vec![0.0; x.len()],
                gpu_v: vec![0.0; v.len()],
                gpu_temps: Temperatures::default(),
                cpu_x: vec![0.0; x.len()],
                cpu_v: vec![0.0; v.len()],
                cpu_temps: Temperatures::default(),
            });
        }
        let (gpu_x, gpu_v, gpu_temps) = self
            .gpu
            .as_mut()
            .unwrap()
            .check_integrate_step(
                x,
                v,
                f_tot,
                saved_tscale,
                saved_tscale_excl,
                saved_last_tfree,
                self.restraints.rwat,
                self.restraints.fk_wsphere,
            )
            .unwrap_or_else(|e| panic!("metal_integrate_check GPU failed: {e}"));

        let mut cpu_x = x.to_vec();
        let mut cpu_v = v.to_vec();
        let (_, cpu_temps) = self
            .integrate(&mut cpu_x, &mut cpu_v, f_tot)
            .unwrap_or_else(|e| panic!("metal_integrate_check CPU failed: {e}"));

        self.tscale = saved_tscale;
        self.tscale_excl = saved_tscale_excl;
        self.last_tfree = saved_last_tfree;
        self.hot_atoms = saved_hot;
        self.gpu.as_mut().unwrap().stats = saved_stats;

        Some(MetalIntegrateCheck {
            gpu_active: true,
            gpu_x,
            gpu_v,
            gpu_temps,
            cpu_x,
            cpu_v,
            cpu_temps,
        })
    }

    /// Diagnostic hook for `I8.a(1)`: compares an isolated GPU pair-list +
    /// neighbour-table + 20-component LRF rebuild at `x` against CPU
    /// `NeighbourTable::build` and `Lrf::build_with_shells` (plus isolated GPU
    /// vs CPU LRF force/energy evaluation from the GPU-built LRF fields).
    pub fn metal_gpu_rebuild_check(&mut self, x: &[f64]) -> Option<MetalGpuRebuildCheck> {
        let _ = self.gpu.as_ref()?;
        let saved_stats = self.gpu.as_ref().unwrap().stats;
        let has_lrf = self.rc_lrf.is_some();

        // 1. CPU reference pair lists, NeighbourTable, and LRF.
        let (pairs, pw, ww, cpu_lrf) = if let Some(rc) = self.rc_lrf {
            let pp = crate::nonbonded::PpShells::new(&self.sp, x, self.rcpp, rc);
            let pw_s = crate::solvent::PwShells::new(&self.sp, &self.sv, x, self.rcpw, rc);
            let ww_s = crate::solvent::WwShells::new(&self.sp, &self.sv, x, self.rcww, rc);
            let lrf =
                crate::lrf::Lrf::build_with_shells(&self.sp, &self.sv, x, &pp, &pw_s, &ww_s, true);
            (
                pp.pairs(&self.sp),
                pw_s.pairs(&self.sp, &self.sv),
                ww_s.ww_list(&self.sv),
                Some(lrf),
            )
        } else {
            (
                self.sp.list(x, self.rcpp),
                self.sv.pw_list(&self.sp, x, self.rcpw),
                self.sv.ww_list(&self.sp, x, self.rcww),
                None,
            )
        };
        let mut cpu_table = crate::neighbours::NeighbourTable::default();
        cpu_table.build(self.natom, self.nat_solute, &pairs, &pw, &ww);
        let mut lrf_cpu_grad = vec![0.0; x.len()];
        let lrf_cpu_energy = cpu_lrf
            .as_ref()
            .map_or(0.0, |lrf| lrf.energy(&self.sp, x, &mut lrf_cpu_grad));

        // 2. GPU rebuild (lists + LRF) and isolated LRF force/energy evaluation.
        let gpu = self.gpu.as_mut().unwrap();
        gpu.sync(&self.sp, &self.sv)
            .unwrap_or_else(|e| panic!("{e}"));
        let topo_ok = gpu
            .sync_lrf_topology(&self.sp, has_lrf)
            .unwrap_or_else(|e| panic!("{e}"))
            && gpu
                .sync_list_topology(
                    &self.sp,
                    &self.sv,
                    self.rcpp,
                    self.rcpw,
                    self.rcww,
                    self.rc_lrf,
                )
                .unwrap_or_else(|e| panic!("{e}"));
        assert!(
            topo_ok,
            "metal_gpu_rebuild_check: GPU list topology rejected"
        );
        let gpu_reb = gpu
            .rebuild_lists_isolated(x)
            .unwrap_or_else(|e| panic!("metal_gpu_rebuild_check GPU rebuild failed: {e}"));
        let mut lrf_gpu_grad = vec![0.0; x.len()];
        let mut dummy_shells = self.restraints.shells.clone();
        let lrf_gpu_energy = if has_lrf {
            gpu.check_full_isolated(
                crate::metal::FullTerm::Lrf,
                x,
                0,
                self.last_tfree,
                &self.restraints,
                &mut lrf_gpu_grad,
                &mut dummy_shells,
            )
            .lrf
        } else {
            0.0
        };
        gpu.stats = saved_stats;

        Some(MetalGpuRebuildCheck {
            gpu: gpu_reb,
            cpu_offsets: cpu_table.offsets().to_vec(),
            cpu_neigh: cpu_table.entries().to_vec(),
            cpu_lrf,
            lrf_gpu_grad,
            lrf_cpu_grad,
            lrf_gpu_energy,
            lrf_cpu_energy,
        })
    }

    /// Test helper: sets the GPU `neigh` buffer capacity (pinned until bit-16
    /// overflow triggers transparent growth + retry).
    pub fn set_metal_neigh_capacity_for_test(&mut self, cap: usize) -> Result<(), String> {
        let gpu = self
            .gpu
            .as_mut()
            .ok_or_else(|| "Metal is not active".to_string())?;
        gpu.set_neigh_capacity_for_test(cap)
    }

    /// C1 diagnostic hook: evaluates the GPU Q-pair kernels (Beutler, linear, or
    /// Gapsys) against the f64 CPU oracle and returns the a priori f32 error
    /// bound (`QReference`) without mutating `System` stats or single-step state.
    pub fn metal_c1_q_check(&mut self, x: &[f64]) -> Option<MetalC1QCheck> {
        let _ = self.gpu.as_ref()?;
        let (qp, _) = self.q.as_ref()?;
        let saved_stats = self.gpu.as_ref().unwrap().stats;
        let gpu = self.gpu.as_mut().unwrap();
        gpu.sync(&self.sp, &self.sv)
            .unwrap_or_else(|e| panic!("{e}"));
        let active = gpu
            .sync_q_batch(&self.sp, &self.sv, Some(qp), &self.lambdas)
            .unwrap_or_else(|e| panic!("{e}"));
        let n = 3 * self.natom;
        let mut gpu_grad = vec![0.0; n];
        let mut cpu_grad = vec![0.0; n];
        let reference = if active {
            assert!(gpu.check_q_batch(x, &mut gpu_grad));
            gpu.q_reference_c1(qp, &self.sp, &self.sv, &self.lambdas, x)
        } else {
            crate::metal::QReference::default()
        };
        if active {
            self.cpu_gpu_q_terms(x, &mut cpu_grad);
        }
        self.gpu.as_mut().unwrap().stats = saved_stats;
        Some(MetalC1QCheck {
            active,
            gpu_grad,
            cpu_grad,
            reference,
        })
    }

    /// C1 diagnostic hook: runs the full GPU-resident force + non-Q energy pass
    /// and isolated term checks (`Lrf`, `Restraints`, `Watpol`, `Qq`) for
    /// Beutler, linear, or Gapsys systems against the f64 CPU oracle, restoring
    /// all `System` state and `gpu.stats`.
    pub fn metal_c1_force_check(&mut self, istep: usize, x: &[f64]) -> Option<MetalFullForceCheck> {
        let _ = self.gpu.as_ref()?;
        let saved_shells = self.restraints.shells.clone();
        let saved_morse = self.morse.clone();
        let saved_stats = self.gpu.as_ref().unwrap().stats;
        let n = 3 * self.natom;
        let ns = self.lambdas.len();

        let active = self.prepare_full_gpu_inner(true, false, true);
        if !active {
            self.restraints.shells = saved_shells;
            self.morse = saved_morse;
            self.gpu.as_mut().unwrap().stats = saved_stats;
            return Some(MetalFullForceCheck {
                full_gpu_active: false,
                gpu_grad: vec![0.0; n],
                gpu_grad_only: vec![0.0; n],
                cpu_grad: vec![0.0; n],
                gpu_energies: Energies::default(),
                cpu_energies: Energies::default(),
                gpu_shells: Vec::new(),
                cpu_shells: Vec::new(),
                lrf_gpu: vec![0.0; n],
                lrf_cpu: vec![0.0; n],
                lrf_e_gpu: 0.0,
                lrf_e_cpu: 0.0,
                restraints_gpu: vec![0.0; n],
                restraints_cpu: vec![0.0; n],
                watpol_gpu: vec![0.0; n],
                watpol_cpu: vec![0.0; n],
                watpol_e_gpu: 0.0,
                watpol_e_cpu: 0.0,
                qq_gpu: vec![0.0; n],
                qq_cpu: vec![0.0; n],
            });
        }

        let mut gpu_grad = vec![0.0; n];
        let mut gpu_shells = saved_shells.clone();
        let neq_step = self.neq_step_params_at(istep);
        let fe = self
            .gpu
            .as_mut()
            .unwrap()
            .check_c1_full_force(
                x,
                istep,
                self.last_tfree,
                &self.restraints,
                &saved_morse,
                true,
                self.q.is_some(),
                neq_step,
                &mut gpu_grad,
                &mut gpu_shells,
            )
            .expect("C1 full-force check produced nonfinite");
        let saved_lambdas = self.lambdas.clone();
        let saved_nl_lams = self
            .q
            .as_ref()
            .and_then(|(qp, _)| qp.nonlinear.as_deref())
            .map(|nl| {
                nl.table_lambdas
                    .iter()
                    .copied()
                    .map(f64::from_bits)
                    .collect::<Vec<_>>()
            });
        if let Some(neq) = self.neq {
            let lam = neq.schedule(istep, saved_lambdas[0]);
            self.lambdas = lam.to_vec();
            self.neq_tables(&lam);
        }
        let mut gpu_energies = Energies {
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
        self.morse = saved_morse.clone();
        self.eval_f64_q_and_restraint_energies(x, &mut gpu_energies);
        gpu_energies.offd = self.offdiag(x);
        if self
            .foreign
            .as_ref()
            .is_some_and(|f| istep > 0 && istep.is_multiple_of(f.iene_cycle))
        {
            gpu_energies.foreign = Some(
                self.foreign_row(istep, x, &gpu_energies)
                    .unwrap_or_else(|e| panic!("metal_c1_force_check foreign_row failed: {e}")),
            );
        }

        let mut cpu_grad = vec![0.0; n];
        let mut cpu_energies = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            born: self.born.clone(),
            ..Energies::default()
        };
        self.restraints.shells = saved_shells.clone();
        self.morse = saved_morse.clone();
        self.cpu_full_step_fallback(istep, x, &mut cpu_grad, &mut cpu_energies, true);
        let cpu_shells = self.restraints.shells.clone();
        self.lambdas = saved_lambdas;
        if self.neq.is_some()
            && let Some(nl_lams) = saved_nl_lams
        {
            self.neq_tables(&nl_lams);
        }

        let mut lrf_gpu = vec![0.0; n];
        let mut lrf_cpu = vec![0.0; n];
        let mut dummy_sh = saved_shells.clone();
        let lrf_fe = self.gpu.as_mut().unwrap().check_c1_isolated(
            crate::metal::FullTerm::Lrf,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut lrf_gpu,
            &mut dummy_sh,
        );
        let lrf_e_cpu = self
            .lrf
            .as_ref()
            .map_or(0.0, |lrf| lrf.energy(&self.sp, x, &mut lrf_cpu));

        let mut restraints_gpu = vec![0.0; n];
        let mut restraints_cpu = vec![0.0; n];
        let mut dummy_sh = saved_shells.clone();
        let _ = self.gpu.as_mut().unwrap().check_c1_isolated(
            crate::metal::FullTerm::Restraints,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut restraints_gpu,
            &mut dummy_sh,
        );
        let _ = self.restraints.fix_shell(x, &mut restraints_cpu);
        let _ = self
            .input_restraints
            .energy(&self.lambdas, x, &mut restraints_cpu);
        if self.sv.nwat > 0 {
            let _ = self
                .restraints
                .radial(self.last_tfree, x, &mut restraints_cpu);
        }

        let mut watpol_gpu = vec![0.0; n];
        let mut watpol_cpu = vec![0.0; n];
        let mut wpol_sh_gpu = saved_shells.clone();
        let wpol_fe = self.gpu.as_mut().unwrap().check_c1_isolated(
            crate::metal::FullTerm::Watpol,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut watpol_gpu,
            &mut wpol_sh_gpu,
        );
        self.restraints.shells = saved_shells.clone();
        let watpol_e_cpu = if self.sv.nwat > 0 && self.restraints.wpol_restr {
            self.restraints.watpol(istep, x, &mut watpol_cpu)
        } else {
            0.0
        };

        let mut qq_gpu = vec![0.0; n];
        let mut qq_cpu = vec![0.0; n];
        let mut dummy_sh = saved_shells.clone();
        let _ = self.gpu.as_mut().unwrap().check_c1_isolated(
            crate::metal::FullTerm::Qq,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut qq_gpu,
            &mut dummy_sh,
        );
        if let Some((qp, _)) = &self.q {
            let mut eq = vec![QEnergies::default(); ns];
            qp.qq_energy(&self.sp, &self.lambdas, x, &mut qq_cpu, &mut eq);
            if !self.par.gpu_qp_cpu_fallback.is_empty() {
                qp.qp_energy(
                    &self.sp,
                    &self.par.gpu_qp_cpu_fallback,
                    None,
                    &self.lambdas,
                    x,
                    &mut qq_cpu,
                    &mut eq,
                );
            }
        }

        self.restraints.shells = saved_shells;
        self.morse = saved_morse;
        self.gpu.as_mut().unwrap().stats = saved_stats;

        Some(MetalFullForceCheck {
            full_gpu_active: true,
            gpu_grad_only: gpu_grad.clone(),
            gpu_grad,
            cpu_grad,
            gpu_energies,
            cpu_energies,
            gpu_shells,
            cpu_shells,
            lrf_gpu,
            lrf_cpu,
            lrf_e_gpu: lrf_fe.lrf,
            lrf_e_cpu,
            restraints_gpu,
            restraints_cpu,
            watpol_gpu,
            watpol_cpu,
            watpol_e_gpu: wpol_fe.water_pol,
            watpol_e_cpu,
            qq_gpu,
            qq_cpu,
        })
    }

    /// C2 diagnostic hook: evaluates one C2 term (`QBonded`, `WaterBonded`,
    /// `QqExp`, or `SeqCenter`) in isolation on GPU vs f64 CPU, returning
    /// `Some((gpu_grad, cpu_grad))` (or `None` if GPU is inactive or flagged
    /// nonfinite), without modifying `System` state.
    pub fn metal_c2_term_check(
        &mut self,
        term: crate::metal::C2Term,
        x: &[f64],
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let _ = self.gpu.as_ref()?;
        let saved_shells = self.restraints.shells.clone();
        let saved_morse = self.morse.clone();
        let saved_stats = self.gpu.as_ref().unwrap().stats;
        let active = self.prepare_full_gpu_inner(false, false, true);
        if !active {
            self.restraints.shells = saved_shells;
            self.morse = saved_morse;
            self.gpu.as_mut().unwrap().stats = saved_stats;
            return None;
        }
        let n = 3 * self.natom;
        let mut gpu_grad = vec![0.0; n];
        let ok = self
            .gpu
            .as_mut()
            .unwrap()
            .check_c2_isolated(term, x, &saved_morse, &mut gpu_grad);
        let mut cpu_grad = vec![0.0; n];
        match term {
            crate::metal::C2Term::QBonded => {
                if let Some((_, qb)) = &self.q {
                    let mut m = saved_morse.clone();
                    for (s, &l) in self.lambdas.iter().enumerate() {
                        let _ = qb.state(s, l, x, &mut cpu_grad, &mut m);
                    }
                }
            }
            crate::metal::C2Term::WaterBonded => {
                let _ = self.cpu_solvent_bonded_terms(x, &mut cpu_grad);
            }
            crate::metal::C2Term::QqExp => {
                if let Some((qp, _)) = &self.q {
                    let mut eq = vec![QEnergies::default(); self.lambdas.len()];
                    qp.qq_energy(&self.sp, &self.lambdas, x, &mut cpu_grad, &mut eq);
                }
            }
            crate::metal::C2Term::SeqCenter => {
                let _ = self
                    .input_restraints
                    .energy(&self.lambdas, x, &mut cpu_grad);
            }
        }
        self.restraints.shells = saved_shells;
        self.morse = saved_morse;
        self.gpu.as_mut().unwrap().stats = saved_stats;
        ok.then_some((gpu_grad, cpu_grad))
    }

    /// C1 diagnostic hook: runs isolated GPU SHAKE vs f64 CPU `Shake::shake`
    /// on `(x_old, x_unconstrained)` and returns both positions and iteration
    /// counts, without modifying `System` state.
    pub fn metal_c1_shake_check(
        &mut self,
        x_old: &[f64],
        x_unconstrained: &[f64],
    ) -> Option<Result<MetalC1ShakeCheck, String>> {
        let _ = self.gpu.as_ref()?;
        let saved_stats = self.gpu.as_ref().unwrap().stats;
        if !self.sync_gpu_integrator() {
            self.gpu.as_mut().unwrap().stats = saved_stats;
            return None;
        }
        let gpu_res = self
            .gpu
            .as_mut()
            .unwrap()
            .check_shake_step(x_old, x_unconstrained);
        self.gpu.as_mut().unwrap().stats = saved_stats;
        let (gpu_x, gpu_comp_iters) = match gpu_res {
            Ok(v) => v,
            Err(e) => return Some(Err(e)),
        };
        let mut cpu_x = x_unconstrained.to_vec();
        let cpu_total_iters = match self.shake.shake(x_old, &mut cpu_x) {
            Ok(n) => n,
            Err(e) => return Some(Err(format!("CPU SHAKE failed: {e}"))),
        };
        Some(Ok(MetalC1ShakeCheck {
            gpu_x,
            cpu_x,
            gpu_comp_iters,
            cpu_total_iters,
        }))
    }

    #[cfg(test)]
    pub(crate) fn inspect_metal_restart_ds_loss(&mut self, v_re: &[f64]) -> Option<String> {
        let saved = (
            self.tscale,
            self.tscale_excl,
            self.last_tfree,
            self.hot_atoms.clone(),
        );
        self.tscale = (1.0, 1.0);
        self.tscale_excl = 1.0;
        self.last_tfree = 0.0;
        let mut v_copy = v_re.to_vec();
        self.temperature(&mut v_copy);
        let (cpu_tscale, cpu_tscale_excl, cpu_last_tfree) =
            (self.tscale, self.tscale_excl, self.last_tfree);
        (
            self.tscale,
            self.tscale_excl,
            self.last_tfree,
            self.hot_atoms,
        ) = saved;
        let gpu = self.gpu.as_ref()?;
        Some(gpu.inspect_restart_ds_loss(
            cpu_tscale,
            cpu_tscale_excl,
            cpu_last_tfree,
            self.restraints.rwat,
            self.restraints.fk_wsphere,
        ))
    }
}

/// P0 per-term GPU vs f64 CPU force-error diagnostic payload
/// ([`System::metal_term_force_breakdown`], `docs/metal-precision.md`).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug, Clone)]
pub struct MetalTermForceBreakdown {
    pub gpu_total: Vec<f64>,
    pub cpu_total: Vec<f64>,
    pub pp_gpu: Vec<f64>,
    pub pp_cpu: Vec<f64>,
    pub pw_gpu: Vec<f64>,
    pub pw_cpu: Vec<f64>,
    pub ww_gpu: Vec<f64>,
    pub ww_cpu: Vec<f64>,
    pub qp_gpu: Vec<f64>,
    pub qp_cpu: Vec<f64>,
    pub qw_gpu: Vec<f64>,
    pub qw_cpu: Vec<f64>,
    pub qq_gpu: Vec<f64>,
    pub qq_cpu: Vec<f64>,
    pub bonds_gpu: Vec<f64>,
    pub bonds_cpu: Vec<f64>,
    pub angles_gpu: Vec<f64>,
    pub angles_cpu: Vec<f64>,
    pub torsions_gpu: Vec<f64>,
    pub torsions_cpu: Vec<f64>,
    pub impropers_gpu: Vec<f64>,
    pub impropers_cpu: Vec<f64>,
    pub lrf_gpu: Vec<f64>,
    pub lrf_cpu: Vec<f64>,
    pub restraints_radial_gpu: Vec<f64>,
    pub restraints_radial_cpu: Vec<f64>,
    pub watpol_gpu: Vec<f64>,
    pub watpol_cpu: Vec<f64>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl System {
    /// P0 diagnostic hook: evaluates the full GPU force and each individual
    /// term class (`pp`, `pw`, `ww`, `Q-P`, `Q-W`, `Q-Q`, `bonds`, `angles`,
    /// `torsions`, `impropers`, `LRF`, `restraints+radial`, `watpol`) in
    /// isolation on the production GPU kernels against the f64 CPU code at
    /// identical positions, lists, `last_tfree`, and shell state. Restores all
    /// `System` state and `gpu.stats` before returning.
    pub fn metal_term_force_breakdown(
        &mut self,
        istep: usize,
        x: &[f64],
    ) -> Option<MetalTermForceBreakdown> {
        let _ = self.gpu.as_ref()?;
        let saved_shells = self.restraints.shells.clone();
        let saved_morse = self.morse.clone();
        let saved_stats = self.gpu.as_ref().unwrap().stats;
        let n = 3 * self.natom;
        let ns = self.lambdas.len();

        let active = self.prepare_full_gpu_inner(true, false, true);
        if !active {
            self.restraints.shells = saved_shells;
            self.morse = saved_morse;
            self.gpu.as_mut().unwrap().stats = saved_stats;
            return None;
        }
        assert!(
            self.par.gpu_qw_cpu_fallback.is_empty(),
            "P0 breakdown: unexpected Q-W CPU fallback"
        );
        let b_ref = &self.bonded;
        assert!(
            b_ref.bonds.len() == b_ref.nbonds_solute
                && b_ref.angles.len() == b_ref.nangles_solute
                && b_ref.torsions.len() == b_ref.ntors_solute
                && b_ref.impropers.len() == b_ref.nimps_solute,
            "P0 breakdown: unexpected solvent bonded terms"
        );
        if let Some((_, qb)) = &self.q {
            assert!(
                qb.bonds.is_empty()
                    && qb.angles.is_empty()
                    && qb.torsions.is_empty()
                    && qb.impropers.is_empty(),
                "P0 breakdown: unexpected Q-bonded terms"
            );
        }

        // 1. Total GPU & f64 CPU gradients.
        let mut gpu_total = vec![0.0; n];
        let mut gpu_shells = saved_shells.clone();
        let neq_step = self.neq_step_params_at(istep);
        self.gpu
            .as_mut()
            .unwrap()
            .check_c1_full_force(
                x,
                istep,
                self.last_tfree,
                &self.restraints,
                &saved_morse,
                true,
                self.q.is_some(),
                neq_step,
                &mut gpu_total,
                &mut gpu_shells,
            )
            .expect("P0 full-force check produced nonfinite");

        let mut cpu_total = vec![0.0; n];
        let mut cpu_e = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            born: self.born.clone(),
            ..Energies::default()
        };
        self.restraints.shells = saved_shells.clone();
        self.morse = saved_morse.clone();
        self.cpu_full_step_fallback(istep, x, &mut cpu_total, &mut cpu_e, true);

        // 2. Ordinary pair classes: pp, pw, ww.
        let (mut pp_gpu, mut pw_gpu, mut ww_gpu) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        assert!(
            self.gpu.as_mut().unwrap().check_pair_classes_isolated(
                x,
                &mut pp_gpu,
                &mut pw_gpu,
                &mut ww_gpu
            ),
            "P0 pair-class check produced nonfinite"
        );
        let (mut pp_cpu, mut pw_cpu, mut ww_cpu) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let _ = self.sp.energy(&self.pairs, None, x, &mut pp_cpu);
        if self.sv.nwat > 0 {
            let _ = self.sv.pw_energy(&self.sp, &self.pw, None, x, &mut pw_cpu);
            let _ = self.sv.ww_energy(&self.sp, &self.ww, None, x, &mut ww_cpu);
        }

        // 3. Q-pair classes: Q-P (1-pass), Q-W (1-pass), Q-Q (+ any Q-P fallback).
        let (mut qp_gpu, mut qw_gpu, mut qq_gpu) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut qp_cpu, mut qw_cpu, mut qq_cpu) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        if let Some((qp, _)) = &self.q {
            assert!(
                self.gpu.as_mut().unwrap().check_q_batch_part(
                    crate::metal::QPairPart::Qp,
                    x,
                    &mut qp_gpu
                ),
                "P0 Q-P check failed or nonfinite"
            );
            assert!(
                self.gpu.as_mut().unwrap().check_q_batch_part(
                    crate::metal::QPairPart::Qw,
                    x,
                    &mut qw_gpu
                ),
                "P0 Q-W check failed or nonfinite"
            );
            let mut dummy_sh = saved_shells.clone();
            let _ = self.gpu.as_mut().unwrap().check_c1_isolated(
                crate::metal::FullTerm::Qq,
                x,
                istep,
                self.last_tfree,
                &self.restraints,
                &mut qq_gpu,
                &mut dummy_sh,
            );

            let nqat = qp.iqseq.len();
            let partners = self.gpu.as_ref().unwrap().gpu_qp_partners().to_vec();
            let waters = self.gpu.as_ref().unwrap().gpu_qw_waters().to_vec();
            let mut eq = vec![QEnergies::default(); ns];
            if !partners.is_empty() && nqat > 0 {
                let mut pairs = Vec::with_capacity(partners.len() * nqat);
                for &j in &partners {
                    for iq in 0..nqat {
                        pairs.push(crate::qnonbonded::QPPair {
                            iq,
                            j: j as usize,
                            ljcod: 1,
                            qljcod: 1,
                            cgp: 0,
                        });
                    }
                }
                qp.qp_energy(
                    &self.sp,
                    &pairs,
                    None,
                    &self.lambdas,
                    x,
                    &mut qp_cpu,
                    &mut eq,
                );
            }
            if !waters.is_empty() && self.sv.nwat > 0 {
                let list: Vec<usize> = waters.iter().map(|&w| w as usize).collect();
                let _ = self
                    .sv
                    .qw_energy(&self.sp, qp, &list, None, &self.lambdas, x, &mut qw_cpu);
            }
            qp.qq_energy(&self.sp, &self.lambdas, x, &mut qq_cpu, &mut eq);
            if !self.par.gpu_qp_cpu_fallback.is_empty() {
                qp.qp_energy(
                    &self.sp,
                    &self.par.gpu_qp_cpu_fallback,
                    None,
                    &self.lambdas,
                    x,
                    &mut qq_cpu,
                    &mut eq,
                );
            }
        }

        // 4. Bonded classes: bonds, angles, torsions, impropers.
        let mut bonds_gpu = vec![0.0; n];
        let mut angles_gpu = vec![0.0; n];
        let mut torsions_gpu = vec![0.0; n];
        let mut impropers_gpu = vec![0.0; n];
        assert!(
            self.gpu.as_mut().unwrap().check_bonded_class_isolated(
                crate::metal::BondedClass::Bonds,
                x,
                &mut bonds_gpu
            ),
            "P0 bonds check failed"
        );
        assert!(
            self.gpu.as_mut().unwrap().check_bonded_class_isolated(
                crate::metal::BondedClass::Angles,
                x,
                &mut angles_gpu
            ),
            "P0 angles check failed"
        );
        assert!(
            self.gpu.as_mut().unwrap().check_bonded_class_isolated(
                crate::metal::BondedClass::Torsions,
                x,
                &mut torsions_gpu
            ),
            "P0 torsions check failed"
        );
        assert!(
            self.gpu.as_mut().unwrap().check_bonded_class_isolated(
                crate::metal::BondedClass::Impropers,
                x,
                &mut impropers_gpu
            ),
            "P0 impropers check failed"
        );
        let mut bonds_cpu = vec![0.0; n];
        let mut angles_cpu = vec![0.0; n];
        let mut torsions_cpu = vec![0.0; n];
        let mut impropers_cpu = vec![0.0; n];
        let b = &self.bonded;
        let _ = b.bond(0..b.nbonds_solute, x, &mut bonds_cpu);
        let ar = 0..b.nangles_solute;
        let _ = b.angle_mode::<true>(ar.clone(), x, &mut angles_cpu);
        if b.ff_type == crate::bonded::FF_CHARMM {
            let _ = b.urey_bradley(ar, x, &mut angles_cpu);
        }
        let _ = b.torsion_mode::<true>(0..b.ntors_solute, x, &mut torsions_cpu);
        let _ = b.improper_mode::<true>(0..b.nimps_solute, x, &mut impropers_cpu);

        // 5. LRF (at the oracle's synced LRF coefficients, matching `metal_dense_oracle`).
        let mut lrf_gpu = vec![0.0; n];
        let mut lrf_cpu = vec![0.0; n];
        let mut dummy_sh = saved_shells.clone();
        let _ = self.gpu.as_mut().unwrap().check_c1_isolated(
            crate::metal::FullTerm::Lrf,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut lrf_gpu,
            &mut dummy_sh,
        );
        let _ = self
            .lrf
            .as_ref()
            .map_or(0.0, |lrf| lrf.energy(&self.sp, x, &mut lrf_cpu));

        // 6. Restraints + water radial boundary, and water polarisation boundary.
        let mut restraints_radial_gpu = vec![0.0; n];
        let mut restraints_radial_cpu = vec![0.0; n];
        let mut dummy_sh = saved_shells.clone();
        let _ = self.gpu.as_mut().unwrap().check_c1_isolated(
            crate::metal::FullTerm::Restraints,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut restraints_radial_gpu,
            &mut dummy_sh,
        );
        let _ = self.restraints.fix_shell(x, &mut restraints_radial_cpu);
        let _ = self
            .input_restraints
            .energy(&self.lambdas, x, &mut restraints_radial_cpu);
        if self.sv.nwat > 0 {
            let _ = self
                .restraints
                .radial(self.last_tfree, x, &mut restraints_radial_cpu);
        }

        let mut watpol_gpu = vec![0.0; n];
        let mut watpol_cpu = vec![0.0; n];
        let mut wpol_sh_gpu = saved_shells.clone();
        let _ = self.gpu.as_mut().unwrap().check_c1_isolated(
            crate::metal::FullTerm::Watpol,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut watpol_gpu,
            &mut wpol_sh_gpu,
        );
        self.restraints.shells = saved_shells.clone();
        if self.sv.nwat > 0 && self.restraints.wpol_restr {
            let _ = self.restraints.watpol(istep, x, &mut watpol_cpu);
        }

        self.restraints.shells = saved_shells;
        self.morse = saved_morse;
        self.gpu.as_mut().unwrap().stats = saved_stats;

        Some(MetalTermForceBreakdown {
            gpu_total,
            cpu_total,
            pp_gpu,
            pp_cpu,
            pw_gpu,
            pw_cpu,
            ww_gpu,
            ww_cpu,
            qp_gpu,
            qp_cpu,
            qw_gpu,
            qw_cpu,
            qq_gpu,
            qq_cpu,
            bonds_gpu,
            bonds_cpu,
            angles_gpu,
            angles_cpu,
            torsions_gpu,
            torsions_cpu,
            impropers_gpu,
            impropers_cpu,
            lrf_gpu,
            lrf_cpu,
            restraints_radial_gpu,
            restraints_radial_cpu,
            watpol_gpu,
            watpol_cpu,
        })
    }

    /// P0 diagnostic hook: rebuilds the GPU LRF fields at `x_epoch` using the
    /// production `build_lrf_fields_fast` kernel so [`Self::metal_lrf_only_check`]
    /// can measure end-to-end GPU LRF error (field build + Taylor evaluation).
    pub fn metal_rebuild_gpu_lrf_at(&mut self, x_epoch: &[f64]) -> bool {
        let Some(gpu) = self.gpu.as_mut() else {
            return false;
        };
        let saved_stats = gpu.stats;
        let has_lrf = self.rc_lrf.is_some();
        gpu.sync(&self.sp, &self.sv)
            .unwrap_or_else(|e| panic!("{e}"));
        let ok = gpu
            .sync_lrf_topology(&self.sp, has_lrf)
            .unwrap_or_else(|e| panic!("{e}"))
            && gpu
                .sync_list_topology(
                    &self.sp,
                    &self.sv,
                    self.rcpp,
                    self.rcpw,
                    self.rcww,
                    self.rc_lrf,
                )
                .unwrap_or_else(|e| panic!("{e}"));
        if ok {
            gpu.rebuild_lists_at(x_epoch)
                .unwrap_or_else(|e| panic!("P0 GPU LRF rebuild failed: {e}"));
        }
        gpu.stats = saved_stats;
        ok
    }

    /// P0 diagnostic hook: evaluates isolated GPU LRF force at `x` (using
    /// whatever LRF fields are currently in GPU memory) against CPU `self.lrf`.
    pub fn metal_lrf_only_check(
        &mut self,
        istep: usize,
        x: &[f64],
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let _ = self.gpu.as_ref()?;
        let saved_stats = self.gpu.as_ref().unwrap().stats;
        let n = 3 * self.natom;
        let mut lrf_gpu = vec![0.0; n];
        let mut lrf_cpu = vec![0.0; n];
        let mut dummy_sh = self.restraints.shells.clone();
        let _ = self.gpu.as_mut().unwrap().check_c1_isolated(
            crate::metal::FullTerm::Lrf,
            x,
            istep,
            self.last_tfree,
            &self.restraints,
            &mut lrf_gpu,
            &mut dummy_sh,
        );
        let _ = self
            .lrf
            .as_ref()
            .map_or(0.0, |lrf| lrf.energy(&self.sp, x, &mut lrf_cpu));
        self.gpu.as_mut().unwrap().stats = saved_stats;
        Some((lrf_gpu, lrf_cpu))
    }
}

/// C1 GPU Q-pair validation report ([`System::metal_c1_q_check`]).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug, Clone)]
pub struct MetalC1QCheck {
    pub active: bool,
    pub gpu_grad: Vec<f64>,
    pub cpu_grad: Vec<f64>,
    pub reference: crate::metal::QReference,
}

/// C1 GPU SHAKE validation report ([`System::metal_c1_shake_check`]).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug, Clone)]
pub struct MetalC1ShakeCheck {
    pub gpu_x: Vec<f64>,
    pub cpu_x: Vec<f64>,
    pub gpu_comp_iters: Vec<u32>,
    pub cpu_total_iters: usize,
}

/// GPU pair-list + LRF rebuild vs CPU oracle check report
/// ([`System::metal_gpu_rebuild_check`]; Increment 8).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug, Clone)]
pub struct MetalGpuRebuildCheck {
    pub gpu: crate::metal::GpuRebuildCheck,
    pub cpu_offsets: Vec<[u32; 4]>,
    pub cpu_neigh: Vec<u32>,
    pub cpu_lrf: Option<crate::lrf::Lrf>,
    pub lrf_gpu_grad: Vec<f64>,
    pub lrf_cpu_grad: Vec<f64>,
    pub lrf_gpu_energy: f64,
    pub lrf_cpu_energy: f64,
}

/// GPU-resident integrator vs CPU f64 `integrate()` check report
/// ([`System::metal_integrate_check`]; Increment 7).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug, Clone)]
pub struct MetalIntegrateCheck {
    pub gpu_active: bool,
    pub gpu_x: Vec<f64>,
    pub gpu_v: Vec<f64>,
    pub gpu_temps: Temperatures,
    pub cpu_x: Vec<f64>,
    pub cpu_v: Vec<f64>,
    pub cpu_temps: Temperatures,
}

/// Full-GPU force and per-term validation report ([`System::metal_full_force_check`];
/// Increment 6).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug, Clone)]
pub struct MetalFullForceCheck {
    pub full_gpu_active: bool,
    pub gpu_grad: Vec<f64>,
    pub gpu_grad_only: Vec<f64>,
    pub cpu_grad: Vec<f64>,
    pub gpu_energies: Energies,
    pub cpu_energies: Energies,
    pub gpu_shells: Vec<crate::restraints::Shell>,
    pub cpu_shells: Vec<crate::restraints::Shell>,
    pub lrf_gpu: Vec<f64>,
    pub lrf_cpu: Vec<f64>,
    pub lrf_e_gpu: f64,
    pub lrf_e_cpu: f64,
    pub restraints_gpu: Vec<f64>,
    pub restraints_cpu: Vec<f64>,
    pub watpol_gpu: Vec<f64>,
    pub watpol_cpu: Vec<f64>,
    pub watpol_e_gpu: f64,
    pub watpol_e_cpu: f64,
    pub qq_gpu: Vec<f64>,
    pub qq_cpu: Vec<f64>,
}

impl System {
    /// Whether the Metal GPU Q-pair kernels are armed on this system.
    pub fn gpu_q_active(&self) -> bool {
        self.gpu.as_ref().is_some_and(MetalPairs::q_active)
    }

    /// The terms the Metal path computes (`E_pp`, `E_pw`, `E_ww` as
    /// `(el, vdw)`), with Q's serial f64 kernels on the current lists; the
    /// gradient is added to `d`. The fallback for a nonfinite GPU result,
    /// and the oracle of [`System::metal_check`].
    #[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
    fn cpu_pair_terms(&self, x: &[f64], d: &mut [f64]) -> [f64; 6] {
        let (sp, sv) = (&self.sp, &self.sv);
        let pp = sp.energy(&self.pairs, None, x, d);
        let (mut pw, mut ww) = ((0.0, 0.0), (0.0, 0.0));
        if sv.nwat > 0 {
            pw = sv.pw_energy(sp, &self.pw, None, x, d);
            ww = sv.ww_energy(sp, &self.ww, None, x, d);
        }
        [pp.0, pp.1, pw.0, pw.1, ww.0, ww.1]
    }

    /// The solute bonded terms (`bond`, `angle` [+ Urey–Bradley], `torsion`,
    /// `improper`), evaluated in f64 with the fast-mode kernels and added to
    /// `d`. The fallback for a nonfinite GPU bonded result, and the oracle of
    /// [`System::metal_bonded_check`].
    #[cfg_attr(not(all(feature = "metal", target_os = "macos")), allow(dead_code))]
    fn cpu_solute_bonded_terms(&self, x: &[f64], d: &mut [f64]) -> [f64; 4] {
        let b = &self.bonded;
        let eb = b.bond(0..b.nbonds_solute, x, d);
        let ar = 0..b.nangles_solute;
        let mut ea = b.angle_mode::<true>(ar.clone(), x, d);
        if b.ff_type == crate::bonded::FF_CHARMM {
            ea += b.urey_bradley(ar, x, d);
        }
        let et = b.torsion_mode::<true>(0..b.ntors_solute, x, d);
        let ei = b.improper_mode::<true>(0..b.nimps_solute, x, d);
        [eb, ea, et, ei]
    }

    /// The GPU-covered Q-pair terms (`qp` and `qw`) evaluated by the existing
    /// f64 CPU kernels at `x`, adding their gradient to `d`. Used for the
    /// nonfinite fallback (P7) and as the oracle of [`System::metal_check`].
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn cpu_gpu_q_terms(&self, x: &[f64], d: &mut [f64]) {
        let (Some(gpu), Some((qp, _))) = (&self.gpu, &self.q) else {
            return;
        };
        let nqat = qp.iqseq.len();
        let partners = gpu.gpu_qp_partners();
        let waters = gpu.gpu_qw_waters();
        let mut eq = vec![QEnergies::default(); self.lambdas.len()];
        if !partners.is_empty() && nqat > 0 {
            let mut pairs = Vec::with_capacity(partners.len() * nqat);
            for &j in partners {
                for iq in 0..nqat {
                    pairs.push(QPPair {
                        iq,
                        j: j as usize,
                        ljcod: 1,
                        qljcod: 1,
                        cgp: 0,
                    });
                }
            }
            qp.qp_energy(&self.sp, &pairs, None, &self.lambdas, x, d, &mut eq);
        }
        if !waters.is_empty() && self.sv.nwat > 0 {
            let ws: Vec<usize> = waters.iter().map(|&o| o as usize).collect();
            let _ = self
                .sv
                .qw_energy(&self.sp, qp, &ws, None, &self.lambdas, x, d);
        }
    }

    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    pub(super) fn cpu_gpu_q_terms(&self, _x: &[f64], _d: &mut [f64]) {}
}

/// Q's `force_rms` value: `sqrt(dot_product(d, d)/(3*natom))`.
pub fn grms(d: &[f64]) -> f64 {
    let mut dot = 0.0;
    for g in d {
        dot += g * g;
    }
    (dot / d.len() as f64).sqrt()
}

/// `[lambda_scaling]` schedule (two states).
///
/// Default (docs/neq.md, repairs): the schedule in binary64 and the work
/// summed over every step, `W = Σ_{i=0}^{n−1} dU/dλ(λ_i, x_i)·(λ_{i+1} − λ_i)`,
/// so the increments telescope to the whole path. `q_compat` restores Q
/// main's single-precision `REAL` ratio and sigmoid and its window
/// (steps 2 to n − 2), for bit-identity with unpatched Q.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Neq {
    pub sigmoidal: bool,
    pub l_sigmoid: f64,
    pub nsteps: usize,
    pub q_compat: bool,
}

impl Neq {
    /// `schedule_lambda(step, endpoint1)`: state 1 moves from its endpoint
    /// to the other end, state 2 is the complement.
    pub fn schedule(&self, step: usize, endpoint1: f64) -> [f64; 2] {
        if self.q_compat {
            let mut ratio = step as f32 / self.nsteps as f32;
            if self.sigmoidal {
                ratio = sigmoid_rescale(ratio, self.l_sigmoid);
            }
            let lam1 = endpoint1 * f64::from(1.0f32 - ratio) + (1.0 - endpoint1) * f64::from(ratio);
            return [lam1, 1.0 - lam1];
        }
        let mut ratio = step as f64 / self.nsteps as f64;
        if self.sigmoidal {
            ratio = sigmoid_rescale_f64(ratio, self.l_sigmoid);
        }
        let lam1 = endpoint1 * (1.0 - ratio) + (1.0 - endpoint1) * ratio;
        [lam1, 1.0 - lam1]
    }

    /// Whether step `istep`'s increment enters the work.
    pub fn in_window(&self, istep: usize) -> bool {
        if self.q_compat {
            istep >= 2 && (istep as i64) <= self.nsteps as i64 - 2
        } else {
            istep < self.nsteps
        }
    }
}

/// [`sigmoid_rescale`] in binary64 (rustFEP's default schedule).
pub fn sigmoid_rescale_f64(u: f64, l: f64) -> f64 {
    let s = |a: f64| 1.0 / (1.0 + (-(a * l)).exp());
    (s(2.0 * u - 1.0) - s(-1.0)) / (s(1.0) - s(-1.0))
}

/// Q main's `sigmoid_rescale` (default `REAL` result and sigmoid values,
/// `exp` in binary64), normalised so 0 → 0 and 1 → 1.
pub fn sigmoid_rescale(u: f32, l: f64) -> f32 {
    let a = 2.0f32 * u - 1.0f32;
    let s = (1.0 / (1.0 + (-(f64::from(a) * l)).exp())) as f32;
    let s0 = (1.0 / (1.0 + l.exp())) as f32;
    let s1 = (1.0 / (1.0 + (-l).exp())) as f32;
    (s - s0) / (s1 - s0)
}

/// Q main's `[MD] excluded_thermostat` (sphere boundary only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExcludedThermostat {
    /// Own Berendsen bath (default).
    Separate,
    /// Not velocity-scaled.
    None,
    /// Scaled with the free-atom factor (Q before `b746b594`).
    Legacy,
}

impl ExcludedThermostat {
    pub fn parse(s: &str) -> ExcludedThermostat {
        match s {
            "none" => ExcludedThermostat::None,
            "legacy" => ExcludedThermostat::Legacy,
            _ => ExcludedThermostat::Separate,
        }
    }
}

impl System {
    /// Repartitioning selected when building the system. The same setting
    /// controls whether enabling Metal is allowed.
    pub fn hmr_report(&self) -> Option<&crate::hmr::HmrReport> {
        self.hmr_report.as_ref()
    }

    /// [`Self::try_new`], panicking if the requested Metal path cannot be
    /// set up.
    pub fn new(top: &Topology, fep: Option<&Fep>, inp: &QdynInput) -> System {
        Self::try_new(top, fep, inp).unwrap_or_else(|e| panic!("{e}"))
    }

    /// The system of a topology, FEP file and qdyn input. With
    /// `RUSTFEP_METAL` set (sphere only) it fails if the Metal path cannot
    /// be set up (no Metal support in the build, no GPU, an old macOS).
    pub fn try_new(top: &Topology, fep: Option<&Fep>, inp: &QdynInput) -> Result<System, String> {
        nonlinear::check(top, fep, inp)?;
        let mut sys = Self::new_cpu(top, fep, inp)?;
        // The Metal path (opt-in) is the fast mode with three pair kernels
        // on the GPU; a periodic box runs the CPU kernels in every mode.
        if crate::par::metal() && sys.pbc.is_none() {
            sys.set_metal(true)?;
        }
        Ok(sys)
    }

    /// Check new settings before a persistent engine adopts them. Recheck
    /// constraint construction only if its inputs changed, without allocating
    /// a new pair list or opening a device.
    pub fn validate_update(
        top: &Topology,
        fep: Option<&Fep>,
        old: &QdynInput,
        inp: &QdynInput,
    ) -> Result<(), String> {
        nonlinear::check(top, fep, inp)?;
        if !inp.periodic && crate::par::metal() {
            if inp.hmr {
                return Err("the Metal path does not support HMR; use the CPU".into());
            }
            if inp.uses_rest2() {
                return Err("the Metal path does not support REST2; use the CPU".into());
            }
            if !inp.foreign_lambdas.is_empty()
                && fep.is_some_and(|f| !f.softcore_method.nonlinear())
            {
                return Err(
                    "the Metal path does not support linear foreign work; use the CPU".into(),
                );
            }
        }
        let (masses, _) = crate::hmr::atom_masses(top, fep, inp)?;
        InputRestraints::validate(top, inp)?;
        if old.constraint_rules != inp.constraint_rules
            || old.solute_constraint != inp.solute_constraint
            || old.solvent_constraint != inp.solvent_constraint
            || old.shake_solute != inp.shake_solute
            || old.shake_solvent != inp.shake_solvent
            || old.shake_hydrogens != inp.shake_hydrogens
            || old.hmr != inp.hmr
            || old.hmr_target_mass != inp.hmr_target_mass
            || (old.lambdas != inp.lambdas && fep.is_some_and(|f| !f.shake.is_empty()))
        {
            let periodic;
            let excl = match &top.boundary {
                Boundary::Sphere { excl, .. } => excl,
                Boundary::Periodic { .. } => {
                    periodic = vec![false; top.nat_pro];
                    &periodic
                }
            };
            Constraints::build(top, fep, inp, excl, &masses)?;
        }
        Ok(())
    }

    fn new_cpu(top: &Topology, fep: Option<&Fep>, inp: &QdynInput) -> Result<System, String> {
        // HMR checks one-based bond and FEP indices before constructing pair lists.
        let (mass, hmr_report) = crate::hmr::atom_masses(top, fep, inp)?;
        let q_atoms: Vec<usize> = fep.map_or(Vec::new(), |f| {
            f.iqseq.iter().map(|&a| a as usize - 1).collect()
        });
        let mut sp = SolutePairs::new(top, &q_atoms);
        if let Some(f) = fep {
            sp.apply_special_exclusions(f).expect("special exclusions");
        }
        // init_shake (Q main) or init_constraints (Q dev rules).
        let built = Constraints::build(top, fep, inp, &sp.excl, &mass)?;
        let (shake, constraints, detail_temps) =
            (built.shake, built.constraints, built.detail_temps);
        let removed: Vec<usize> = shake
            .removed_bonds
            .iter()
            .chain(&constraints.removed_bonds)
            .copied()
            .collect();
        let cleared: Vec<usize> = shake
            .cleared_angles
            .iter()
            .chain(&constraints.cleared_angles)
            .copied()
            .collect();
        let mut bonded = BondedTerms::with_shake(top, fep, inp.exclude_bonded, &removed, &cleared);
        bonded.qgpu_singularity = fep.is_some_and(|f| f.softcore_method.nonlinear());
        let mut q = fep.map(|f| (QPairs::new(top, f, &sp), QBonded::new(f, top.ff_type)));
        if let (Some((qp, _)), Some(f)) = (&mut q, fep)
            && f.softcore_method.nonlinear()
        {
            let nl =
                crate::softcore::Nonlinear::new(f, qp, &sp, &inp.lambdas, top.coulomb_constant);
            qp.nonlinear = Some(Box::new(nl));
        }
        // Nonlinear soft-core inputs follow Q branch 998f7498a4 throughout,
        // including its bonded singularity handling (1ba96fe8).
        let branch = fep.is_some_and(|f| f.softcore_method.nonlinear());
        if let Some((_, qb)) = &mut q {
            qb.qgpu_singularity = branch;
        }
        let nqb = q.as_ref().map_or(0, |(_, b)| b.bonds.len());
        let (born, born_crg_q_tot) = nonlinear::born(top, fep, &sp.excl, inp);
        let mut crg_q_tot = 0.0;
        if let Some(c) = born_crg_q_tot {
            crg_q_tot = c;
        } else if let Some(f) = fep {
            for row in &f.qcrg {
                for (s, &c) in row.iter().enumerate() {
                    crg_q_tot += f64::from(c) * inp.lambdas[s];
                }
            }
        }
        let settings = SphereSettings {
            rexcl_i: inp.rexcl_i.unwrap_or(0.85),
            fk_pshell: inp.fk_pshell.unwrap_or(10.0),
            rwat_in: inp.rwat_in.unwrap_or(0.0),
            fk_wsphere: inp.fk_wsphere.filter(|&v| v != -1.0),
            dwmz: inp.dwmz.filter(|&v| v != -1.0),
            awmz: inp.awmz.filter(|&v| v != -1.0),
            fkwpol: inp.fkwpol.filter(|&v| v != -1.0),
            wpol_restr: inp.wpol_restr,
            wpol_born: inp.wpol_born,
            crg_q_tot,
            wpol_frozen: inp.wpol_frozen,
        };
        let restraints = if matches!(top.boundary, Boundary::Periodic { .. }) {
            SphereRestraints::periodic(top)
        } else {
            SphereRestraints::with_masses(top, &sp, &settings, &mass)
        };
        let (rexcl_o, xpcent, pbc) = match &top.boundary {
            Boundary::Sphere {
                rexcl_o, xpcent, ..
            } => (*rexcl_o, *xpcent, None),
            Boundary::Periodic {
                boxlength,
                boxcenter,
            } => (0.0, [0.0; 3], Some(PbcBox::new(*boxlength, *boxcenter))),
        };
        let sv = Solvent::new(top);
        // prep_sim: Q dies on mixed or non-3-atomic solvent.
        assert!(
            sv.nwat == 0 || top.solvent_type != 2,
            "Topology contains mixed or non-3-atomic solvent. This feature is not implemented yet."
        );
        let excluded_thermostat = ExcludedThermostat::parse(&inp.excluded_thermostat);
        let nexats = sp.excl.iter().filter(|&&e| e).count();
        let off_diagonals = fep.map_or(Vec::new(), |f| {
            f.off_diagonals
                .iter()
                .map(|o| {
                    let atom = |q: i32| f.iqseq[q as usize - 1] as usize - 1;
                    (o.i, o.j, atom(o.k), atom(o.l), o.a, o.mu)
                })
                .collect()
        });
        let pbc_opts = if pbc.is_some() {
            let natom = top.nat_pro;
            let mut istart_mol: Vec<usize> =
                top.istart_mol.iter().map(|&m| m as usize - 1).collect();
            istart_mol.push(natom);
            let pbc_mass: Vec<f64> = shake.winv.iter().map(|&w| f64::from(1.0f32 / w)).collect();
            let mol_mass = (0..istart_mol.len() - 1)
                .map(|m| {
                    let mut t = 0.0;
                    for j in istart_mol[m]..istart_mol[m + 1] {
                        t += mass[j];
                    }
                    1.0 / t
                })
                .collect();
            PbcOptions {
                qswitch: fep.and_then(|f| f.qswitch).map_or(0, |q| q as usize - 1),
                rigid_box_center: inp.rigid_box_center,
                put_solute: inp.put_solute_back_in_box,
                put_solvent: inp.put_solvent_back_in_box,
                mass: pbc_mass,
                mol_mass,
                istart_mol,
            }
        } else {
            PbcOptions::default()
        };
        Ok(System {
            constraints,
            pbc,
            pbc_opts,
            pp_refs: Vec::new(),
            pw_refs: Vec::new(),
            qp_refs: Vec::new(),
            off_diagonals,
            excluded_thermostat,
            tscale_excl: 1.0,
            nexats,
            hot_atoms: Vec::new(),
            randm: None,
            min_bonded_only: false,
            fire_fix_shell: false,
            fire_residuals: Vec::new(),
            fire_violations: Vec::new(),
            heavy: top.heavy.clone(),
            par: ParState {
                on: crate::par::threads() > 1,
                fast: crate::par::fast(),
                ..ParState::default()
            },
            gpu: None,
            metal_bonded: true,
            metal_q: true,
            metal_full_forces: true,
            metal_gpu_resident: true,
            metal_gpu_lists: true,
            metal_gpu_fast_kernels: true,
            gpu_lists_dirty: false,
            last_gpu_rebuild_x: None,
            metal_max_batch: 0,
            metal_inject_batch_error_step: None,
            neq: inp.lambda_scaling.as_ref().map(|l| Neq {
                sigmoidal: l.sigmoidal(),
                l_sigmoid: l.l_sigmoid,
                nsteps: inp.nsteps.max(0) as usize,
                q_compat: l.q_compat,
            }),
            born,
            foreign: (!inp.foreign_lambdas.is_empty()).then(|| {
                let rest = if inp.foreign_rest.is_empty() {
                    vec![RestScale::default(); inp.foreign_lambdas.len()]
                } else {
                    let fr = &inp.foreign_rest;
                    fr.iter().map(|&s| RestScale::new(s)).collect()
                };
                Foreign {
                    mode: inp.foreign_mode,
                    targets: inp.foreign_lambdas.clone(),
                    rest,
                    iene_cycle: inp.iene_cycle.max(0) as usize,
                }
            }),
            rest_scale: RestScale::new(inp.rest_scale_value()),
            dlambda: 0.0,
            du_dlambda: 0.0,
            du_dlambda_linear: 0.0,
            dwork: 0.0,
            work_near: None,
            work: 0.0,
            last_grms: 0.0,
            npt: (inp.periodic && inp.constant_pressure).then(|| Npt {
                max_vol_displ: inp.max_vol_displ.unwrap_or(0.0),
                pressure_seed: inp.pressure_seed.unwrap_or(3781),
                pressure: inp.pressure.unwrap_or(0.0),
                ivolume_cycle: inp.ivolume_cycle.unwrap_or(10).max(1) as usize,
            }),
            natom: top.nat_pro,
            nat_solute: top.nat_solute,
            bonded,
            q,
            morse: MorseState::new(nqb),
            restraints,
            input_restraints: InputRestraints::with_masses(top, inp, &mass)?,
            lambdas: inp.lambdas.clone(),
            mass,
            hmr_report,
            rcpp: inp.rcpp,
            rcpw: inp.rcpw,
            rcww: inp.rcww,
            rcq: inp.rcq,
            rc_lrf: if inp.use_lrf { inp.rc_lrf } else { None },
            nb_cycle: inp.nb_cycle.max(1) as usize,
            dt: inp.dt,
            tau_t: inp.tau_t,
            temp0: inp.temp0,
            separate_scaling: inp.separate_scaling && detail_temps,
            detail_temps,
            rexcl_o,
            xpcent,
            last_tfree: 0.0,
            shake,
            sv,
            sp,
            pairs: Vec::new(),
            pw: Vec::new(),
            ww: Vec::new(),
            qp_list: Vec::new(),
            qw_list: Vec::new(),
            lrf: None,
            qlists_built: false,
            tscale: (1.0, 1.0),
        })
    }

    /// Start of `md_run`. Q main zeroed the excluded atoms' velocities here
    /// for `excluded_thermostat frozen`; Q dev `344d17cc` removed that
    /// option, so nothing remains to do. Kept so callers need no change.
    pub fn begin_md_run(&self, _v: &mut [f64]) {}

    /// `temperature`: Tfree and the Berendsen factors.
    /// `Ekinmax` as `md_run` sets it before the first `temperature` call:
    /// `1000.0*Ndegf*boltz*Temp0/2.0/real(natom)` (default `REAL` up to
    /// `Temp0`).
    pub fn ekinmax(&self) -> f64 {
        let a = 1000.0f32 * self.shake.ndegf as f32 * BOLTZ;
        f64::from(a) * self.temp0 / 2.0 / f64::from(self.natom as f32)
    }

    /// `temperature` (Q main): kinetic energies, Tfree and the Berendsen
    /// factors. An atom whose kinetic energy exceeds `Ekinmax` has its
    /// velocity zeroed and its energy taken back out of the sums (recorded
    /// in `hot_atoms` for the log).
    pub fn temperature(&mut self, v: &mut [f64]) -> Temperatures {
        let ekinmax = self.ekinmax();
        let mass = &self.mass;
        let ekin = |v: &[f64], i: usize| {
            0.5 * mass[i]
                * (v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2])
        };
        self.hot_atoms.clear();
        let (mut solute, mut solvent, mut total) = (0.0, 0.0, 0.0);
        let (mut excl_solute, mut excl_solvent) = (0.0, 0.0);
        for i in 0..self.nat_solute {
            let k = ekin(v, i);
            total += k;
            let free = !self.sp.excl[i];
            if free {
                solute += k;
            } else {
                excl_solute += k;
            }
            if k > ekinmax {
                v[3 * i..3 * i + 3].fill(0.0);
                self.hot_atoms.push((i, k));
                total -= k;
                if free {
                    solute -= k;
                } else {
                    excl_solute -= k;
                }
            }
        }
        let mut total_w = 0.0;
        for i in self.nat_solute..self.natom {
            let k = ekin(v, i);
            total_w += k;
            let free = !self.sp.excl[i];
            if free {
                solvent += k;
            } else {
                excl_solvent += k;
            }
            if k > ekinmax {
                v[3 * i..3 * i + 3].fill(0.0);
                self.hot_atoms.push((i, k));
                total_w -= k;
                if free {
                    solvent -= k;
                } else {
                    excl_solvent -= k;
                }
            }
        }
        let b = f64::from(BOLTZ);
        let real = |n: i64| f64::from(n as f32);
        let sh = &self.shake;
        let tfree = 2.0 * (solvent + solute) / b / real(sh.ndegfree);
        let kinetic = total + total_w;
        let temp = 2.0 * kinetic / b / real(sh.ndegf);
        let (mut tfs, mut tfw) = (solute, solvent);
        if self.detail_temps {
            tfs = 2.0 * solute / b / real(sh.ndegfree_solute);
            tfw = 2.0 * solvent / b / real(sh.ndegfree_solvent);
        }
        let (mut tsu, mut tsw) = self.tscale_raw();
        let ratio = self.dt / self.tau_t;
        if self.separate_scaling {
            if tfw != 0.0 {
                tsw = self.temp0 / tfw - 1.0;
            }
            tsw = (1.0 + ratio * tsw).sqrt();
            if tfs != 0.0 {
                tsu = self.temp0 / tfs - 1.0;
            }
            tsu = (1.0 + ratio * tsu).sqrt();
        } else {
            if tfree != 0.0 {
                tsw = self.temp0 / tfree - 1.0;
            }
            tsw = (1.0 + ratio * tsw).sqrt();
            tsu = tsw;
        }
        self.tscale = (tsu, tsw);
        self.last_tfree = tfree;
        // Q main: excluded atoms (solute and solvent) as one group with its
        // own bath over Ndegf - Ndegfree degrees of freedom.
        let mut texcl = 0.0;
        self.tscale_excl = 1.0;
        if sh.ndegf > sh.ndegfree {
            texcl = 2.0 * (excl_solute + excl_solvent) / b / real(sh.ndegf - sh.ndegfree);
            if self.excluded_thermostat == ExcludedThermostat::Separate && texcl > 0.0 {
                self.tscale_excl = (1.0 + ratio * (self.temp0 / texcl - 1.0)).sqrt();
            }
        }
        Temperatures {
            temp,
            tfree,
            tfree_solute: tfs,
            tfree_solvent: tfw,
            kinetic,
            kinetic_free: solvent + solute,
            texcl,
            tscale_solute: tsu,
            tscale_solvent: tsw,
        }
    }

    fn tscale_raw(&self) -> (f64, f64) {
        self.tscale
    }

    /// One `md_run` step from `x`, `v` (velocities entering the step);
    /// returns the energies and the temperatures after the step.
    pub fn step(
        &mut self,
        istep: usize,
        x: &mut [f64],
        v: &mut [f64],
    ) -> Result<(Energies, Temperatures), String> {
        self.step_impl(istep, x, v, true)
    }

    /// Step with no external consumer of potential energy.
    /// Does not expose partial energies; still honors every internal energy
    /// user (foreign works due on `istep`, NEQ work, volume steps).
    pub fn step_unobserved(
        &mut self,
        istep: usize,
        x: &mut [f64],
        v: &mut [f64],
    ) -> Result<Temperatures, String> {
        self.step_impl(istep, x, v, false).map(|(_, t)| t)
    }

    /// Single decision point for whether step `istep` needs potential energies:
    /// true when the caller observes `Energies` or when any internal step
    /// consumer (`neq`, `volume_step`, or `foreign_row` due on `istep`) reads
    /// them. When `false`, the Metal pair kernel skips its six energy sums and
    /// writes `NaN` into the pp/pw/ww energy fields (discarded by
    /// [`Self::step_unobserved`]).
    fn needs_energies(&self, istep: usize, observed: bool) -> bool {
        observed
            || self.neq.is_some()
            || self.volume_step(istep)
            || self
                .foreign
                .as_ref()
                .is_some_and(|fw| istep > 0 && istep.is_multiple_of(fw.iene_cycle))
    }

    fn step_impl(
        &mut self,
        istep: usize,
        x: &mut [f64],
        v: &mut [f64],
        observed: bool,
    ) -> Result<(Energies, Temperatures), String> {
        self.step_impl_inner(istep, x, v, observed, true)
    }

    pub(super) fn step_impl_inner(
        &mut self,
        istep: usize,
        x: &mut [f64],
        v: &mut [f64],
        observed: bool,
        rebuild_lists: bool,
    ) -> Result<(Energies, Temperatures), String> {
        use crate::par::profile;
        if crate::par::spin() {
            crate::par::keep_awake(20);
        }
        let t = std::time::Instant::now();
        if rebuild_lists && istep.is_multiple_of(self.nb_cycle) {
            if self.pbc.is_some() && (self.pbc_opts.put_solute || self.pbc_opts.put_solvent) {
                self.put_back_in_box(x);
            }
            self.make_pair_lists(x);
        }
        profile::add(0, t);
        let need_energies = self.needs_energies(istep, observed);
        let (mut e, d) = if !observed
            && self.par.on
            && !self.par.fast
            && self.pbc.is_none()
            && self.neq.is_none()
            && self.foreign.is_none()
        {
            self.pot_energy_at_with::<false>(istep, x, true)
        } else {
            self.pot_energy_for_energies(istep, x, true, need_energies)
        };
        // Q branch: foreign works before the coordinates advance.
        if let Some(fw) = &self.foreign
            && fw.iene_cycle > 0
            && istep.is_multiple_of(fw.iene_cycle)
            && istep > 0
        {
            let tf = std::time::Instant::now();
            e.foreign = Some(self.foreign_row(istep, x, &e)?);
            profile::add(profile::FOREIGN, tf);
        }
        // NEQ work increment (docs/neq.md: every step by default, Q main's
        // steps 2 to nsteps − 2 with q_compat).
        if let Some(neq) = self.neq
            && neq.in_window(istep)
        {
            self.work += self.dwork;
        }
        e.offd = self.offdiag(x);
        self.last_grms = grms(&d);
        let t0 = std::time::Instant::now();
        let (_, t) = self.integrate(x, v, &d)?;
        profile::add(5, t0);
        Ok((e, t))
    }

    /// `offdiag`: `Hij = A·exp(−mu·r)` with `r` the distance between the
    /// two Q atoms, for every `[off_diagonals]` entry (energy file only;
    /// it does not enter the forces).
    pub fn offdiag(&self, x: &[f64]) -> Vec<crate::energy_file::OffDiagonal> {
        self.off_diagonals
            .iter()
            .map(|&(i, j, k, l, a, mu)| {
                let d = |c: usize| x[3 * l + c] - x[3 * k + c];
                let r = (d(0) * d(0) + d(1) * d(1) + d(2) * d(2)).sqrt();
                crate::energy_file::OffDiagonal {
                    i,
                    j,
                    hij: a * (-mu * r).exp(),
                    rkl: r,
                }
            })
            .collect()
    }

    /// The update half of an `md_run` step from the gradient `d`: leap-frog
    /// with the Berendsen factors of the last `temperature` call (excluded
    /// atoms per `excluded_thermostat`), SHAKE with `v = (x − x_old)/dt`,
    /// then `temperature`. Returns SHAKE's iteration total and the
    /// temperatures.
    pub fn integrate(
        &mut self,
        x: &mut [f64],
        v: &mut [f64],
        d: &[f64],
    ) -> Result<(usize, Temperatures), String> {
        if crate::par::threads() > 1
            && let Some(r) = self.integrate_fused(x, v, d)
        {
            return r;
        }
        let (tsu, tsw) = self.tscale;
        let t_upd = std::time::Instant::now();
        let xx = x.to_vec();
        // Q main: excluded atoms use their own factor unless legacy.
        let split_excl = self.nexats > 0 && self.excluded_thermostat != ExcludedThermostat::Legacy;
        // Per-atom updates (no cross-atom sums): any split gives the same bits.
        let (winv, excl, nsol, dt, te) = (
            &self.shake.winv,
            &self.sp.excl,
            self.nat_solute,
            self.dt,
            self.tscale_excl,
        );
        let update = |i0: usize, xs: &mut [f64], vs: &mut [f64]| {
            for (a, (xa, va)) in xs.chunks_mut(3).zip(vs.chunks_mut(3)).enumerate() {
                let i = i0 + a;
                let w = f64::from(winv[i]);
                let ts = if split_excl && excl[i] {
                    te
                } else if i < nsol {
                    tsu
                } else {
                    tsw
                };
                for c in 0..3 {
                    let k = 3 * i + c;
                    va[c] = (va[c] - d[k] * w * dt) * ts;
                    xa[c] += va[c] * dt;
                }
            }
        };
        let n = 3 * self.natom;
        update(0, &mut x[..n], &mut v[..n]);
        crate::par::profile::add(8, t_upd);
        let mut iterations = 0;
        if self.constraint_count() > 0 {
            let ts = std::time::Instant::now();
            iterations = self.apply_constraints(&xx, x)?;
            crate::par::profile::add(7, ts);
            let t_vel = std::time::Instant::now();
            for k in 0..x.len() {
                v[k] = (x[k] - xx[k]) / self.dt;
            }
            crate::par::profile::add(8, t_vel);
        }
        let t_temp = std::time::Instant::now();
        let t = self.temperature(v);
        crate::par::profile::add(9, t_temp);
        Ok((iterations, t))
    }
}

/// Waters per task of the fused water pass.
const FUSED_WATERS: usize = 512;

impl System {
    /// The leap-frog update, LINCS, SETTLE and `v = (x - x_old)/dt` of
    /// [`System::integrate`] in one pass, for runs whose LINCS atoms all
    /// precede the first SETTLE water and that have no SHAKE constraints:
    /// the solute part (update, LINCS, velocities) runs beside a parallel
    /// pass over chunks of the remaining atoms (update, SETTLE of the
    /// chunk's waters, velocities). Every atom gets exactly the same
    /// operations as in the sequential path and no value depends on
    /// another atom of another task, so the bits are identical. Errors:
    /// LINCS's first, then the lowest failing water, as sequentially.
    /// `None`: not applicable (the caller runs the sequential path).
    fn integrate_fused(
        &mut self,
        x: &mut [f64],
        v: &mut [f64],
        d: &[f64],
    ) -> Option<Result<(usize, Temperatures), String>> {
        use rayon::prelude::*;
        let n = self.natom;
        if self.shake.constraints() > 0 || x.len() != 3 * n || v.len() != 3 * n {
            return None;
        }
        let (Some(lincs), Some(settle)) = (&self.constraints.lincs, &self.constraints.settle)
        else {
            return None;
        };
        let ox = &settle.oxygens;
        let first = *ox.first()?;
        if !ox.windows(2).all(|w| w[1] >= w[0] + 3)
            || *ox.last()? + 3 > n
            || lincs
                .atom_i
                .iter()
                .chain(&lincs.atom_j)
                .any(|&a| a >= first)
        {
            return None;
        }
        let t_upd = std::time::Instant::now();
        let (tsu, tsw) = self.tscale;
        let split_excl = self.nexats > 0 && self.excluded_thermostat != ExcludedThermostat::Legacy;
        let (winv, excl, nsol, dt, te) = (
            &self.shake.winv,
            &self.sp.excl,
            self.nat_solute,
            self.dt,
            self.tscale_excl,
        );
        let leap = |i0: usize, xs: &mut [f64], vs: &mut [f64]| {
            for (a, (xa, va)) in xs.chunks_mut(3).zip(vs.chunks_mut(3)).enumerate() {
                let i = i0 + a;
                let w = f64::from(winv[i]);
                let ts = if split_excl && excl[i] {
                    te
                } else if i < nsol {
                    tsu
                } else {
                    tsw
                };
                for c in 0..3 {
                    let k = 3 * i + c;
                    va[c] = (va[c] - d[k] * w * dt) * ts;
                    xa[c] += va[c] * dt;
                }
            }
        };
        let velocity = |vs: &mut [f64], xs: &[f64], xxs: &[f64]| {
            for k in 0..vs.len() {
                vs[k] = (xs[k] - xxs[k]) / dt;
            }
        };
        let mut xx = vec![0.0; 3 * n];
        xx.par_chunks_mut(3 * 4096)
            .zip(x.par_chunks(3 * 4096))
            .for_each(|(a, b)| a.copy_from_slice(b));
        // Chunk boundaries (atoms) of the tail [first, n): at oxygens.
        let mut bounds: Vec<usize> = ox.iter().step_by(FUSED_WATERS).copied().collect();
        bounds.push(n);
        let (xs, xt) = x.split_at_mut(3 * first);
        let (vs, vt) = v.split_at_mut(3 * first);
        let xx: &[f64] = &xx;
        let lincs = self.constraints.lincs.as_mut().unwrap();
        let settle = self.constraints.settle.as_ref().unwrap();
        let (rl, rw) = rayon::join(
            || {
                leap(0, xs, vs);
                let r = lincs.positions(xx, xs);
                velocity(vs, xs, &xx[..3 * first]);
                r
            },
            || {
                let mut parts = Vec::with_capacity(bounds.len());
                let (mut xr, mut vr) = (xt, vt);
                for w in bounds.windows(2) {
                    let len = 3 * (w[1] - w[0]);
                    let (xa, xb) = xr.split_at_mut(len);
                    let (va, vb) = vr.split_at_mut(len);
                    parts.push((w[0], w[1], xa, va));
                    (xr, vr) = (xb, vb);
                }
                parts
                    .into_par_iter()
                    .with_max_len(1)
                    .filter_map(|(a0, a1, xc, vc)| {
                        leap(a0, xc, vc);
                        let lo = ox.partition_point(|&o| o < a0);
                        let hi = ox.partition_point(|&o| o < a1);
                        let mut failed = None;
                        for &o in &ox[lo..hi] {
                            let w = &mut xc[3 * (o - a0)..3 * (o - a0) + 9];
                            if settle.water(xx, o, w).is_err() && failed.is_none() {
                                failed = Some(o);
                            }
                        }
                        velocity(vc, xc, &xx[3 * a0..3 * a1]);
                        failed
                    })
                    .min()
            },
        );
        crate::par::profile::add(8, t_upd);
        let error = match rl {
            Ok(e) => e,
            Err(f) => return Some(Err(lincs.failure_message(f))),
        };
        if error > crate::lincs::FATAL_ERROR {
            return Some(Err(format!(
                "LINCS maximum relative constraint error = {}",
                crate::lincs::es12_4(error)
            )));
        }
        if let Some(o) = rw {
            return Some(Err(format!("SETTLE failed for HOH oxygen atom {}", o + 1)));
        }
        let t_temp = std::time::Instant::now();
        let t = self.temperature(v);
        crate::par::profile::add(9, t_temp);
        Some(Ok((0, t)))
    }
}

impl System {
    /// All constraints (Q `dev`'s `constraint_count`; Q main: SHAKE's).
    pub fn constraint_count(&self) -> usize {
        self.shake.constraints()
            + self.constraints.lincs_constraints()
            + self.constraints.settle_constraints
    }

    /// `apply_constraints` (Q `dev`): LINCS, SETTLE, then SHAKE on `x`
    /// (reference `x_reference`). Returns SHAKE's iteration total; under Q
    /// main's rules only SHAKE runs.
    pub fn apply_constraints(
        &mut self,
        x_reference: &[f64],
        x: &mut [f64],
    ) -> Result<usize, String> {
        self.constraints.apply(x_reference, x)?;
        if self.shake.constraints() > 0 {
            return self.shake.shake(x_reference, x);
        }
        Ok(0)
    }

    /// `init_constraints`' initial LINCS projection of the starting
    /// coordinates (Q `dev` rules with LINCS; otherwise nothing).
    pub fn project_initial(&mut self, x: &mut [f64]) -> Result<(), String> {
        self.constraints.project_initial(x)
    }
}

/// Q's `randm` linear congruential generator (state persists between
/// calls, seeded on first use with `|seed| mod 1e8`).
#[derive(Debug, Clone)]
pub struct Randm {
    irand: i64,
}

impl Randm {
    pub fn new(seed: i32) -> Randm {
        Randm {
            irand: i64::from(seed).abs() % 100_000_000,
        }
    }

    /// `randm`: the value is formed in default `REAL` and promoted.
    pub fn uniform(&mut self) -> f64 {
        const M: i64 = 100_000_000;
        const M1: i64 = 10_000;
        const MULT: i64 = 31_415_821;
        let (irandh, irandl) = (self.irand / M1, self.irand % M1);
        let (multh, multl) = (MULT / M1, MULT % M1);
        let mut irand = ((irandh * multl + irandl * multh) % M1) * M1 + irandl * multl;
        irand = (irand + 1) % M;
        self.irand = irand;
        let r = ((irand / 10) as f32) * 10.0f32 / (M as f32);
        if r <= 0.0 || r > 1.0 {
            0.0
        } else {
            f64::from(r)
        }
    }

    /// `gauss`: sum of 12 uniforms.
    pub fn gauss(&mut self, mean: f64, sd: f64) -> f64 {
        let mut a = 0.0;
        for _ in 0..12 {
            a += self.uniform();
        }
        (a - 6.0) * sd + mean
    }
}

impl System {
    /// qdyn start-up with a random seed: `maxwell`, `initial_shaking` (with
    /// constraints) and `stop_cm_translation`. Returns the velocities and
    /// the iteration counts of the two `initial_shaking` SHAKE calls.
    pub fn startup(
        &mut self,
        x: &mut [f64],
        seed: i32,
        tmaxw: f64,
    ) -> Result<(Vec<f64>, [usize; 2]), String> {
        // Q's randm keeps one state for the run, seeded at its first call.
        let rng = self.randm.get_or_insert_with(|| Randm::new(seed));
        let kt = f64::from(BOLTZ) * tmaxw;
        let mut v = vec![0.0; x.len()];
        for i in 0..self.natom {
            let sd = (kt / self.mass[i]).sqrt();
            for j in 0..3 {
                v[3 * i + j] = rng.gauss(0.0, sd);
            }
        }
        // qdyn always calls initial_shaking; without constraints SHAKE is a
        // no-op but v = (x - (x - dt*v))/dt still rounds.
        let mut iters = [0, 0];
        let xx = x.to_vec();
        iters[0] = self.apply_constraints(&xx, x)?;
        let mut xx: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a - self.dt * b).collect();
        iters[1] = self.apply_constraints(x, &mut xx)?;
        for k in 0..v.len() {
            v[k] = (x[k] - xx[k]) / self.dt;
        }
        let mut total = 0.0;
        let mut vcm = [0.0; 3];
        for i in 0..self.natom {
            total += self.mass[i];
            for j in 0..3 {
                vcm[j] += self.mass[i] * v[3 * i + j];
            }
        }
        for c in &mut vcm {
            *c /= total;
        }
        for i in 0..self.natom {
            for j in 0..3 {
                v[3 * i + j] -= vcm[j];
            }
        }
        Ok((v, iters))
    }

    #[cfg(all(test, feature = "metal", target_os = "macos"))]
    pub(crate) fn invalidate_metal_resident_state(&mut self) {
        if let Some(gpu) = &mut self.gpu {
            gpu.invalidate_resident_state();
        }
    }
}
