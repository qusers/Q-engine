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
use crate::metal::MetalPairs;

/// Without the `metal` feature (or off macOS) the GPU path does not exist:
/// an uninhabited stand-in keeps the call sites free of `cfg`, and
/// `Option<MetalPairs>` is always `None`.
#[cfg(not(all(feature = "metal", target_os = "macos")))]
mod no_metal {
    use crate::neighbours::NeighbourTable;

    #[derive(Debug)]
    pub enum MetalPairs {}

    impl MetalPairs {
        pub fn set_lists(&mut self, _: &NeighbourTable, _: std::time::Instant) {
            match *self {}
        }
        pub fn submit(&mut self, _: &[f64]) {
            match *self {}
        }
        pub fn sync(
            &mut self,
            _: &crate::nonbonded::SolutePairs,
            _: &crate::solvent::Solvent,
        ) -> Result<(), String> {
            match *self {}
        }
        pub fn finish(&mut self, _: &mut [f64]) -> Option<[f64; 6]> {
            match *self {}
        }
        pub fn report(&self) -> String {
            match *self {}
        }
        pub fn device_name(&self) -> String {
            match *self {}
        }
    }
}
#[cfg(not(all(feature = "metal", target_os = "macos")))]
use no_metal::MetalPairs;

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
    /// columns `W_k`, docs/foreign-work-table.md).
    pub foreign: Option<ForeignRow>,
    /// Unscaled energy of topology torsions whose four atoms are all Q atoms
    /// (REST2, QGPU PR #144). Included in `torsion` scaled by `rest_scale.full`.
    pub rest_tor: f64,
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
    pub work: f64,
    /// RMS of the last step's gradient (`force_rms`).
    pub last_grms: f64,
    /// Q branch per-state exterior Born energies (empty when off).
    pub born: Vec<f64>,
    /// Q branch foreign-Hamiltonian targets (`[foreign_lambdas]`).
    pub foreign: Option<Foreign>,
    /// REST2 Hamiltonian scaling factor (`[MD] rest_scale`, default 1.0).
    pub rest_scale: RestScale,
    /// The opt-in Metal path (`docs/metal.md`): the solute–solute,
    /// solute–water and water–water kernels of the fast mode on the GPU.
    gpu: Option<MetalPairs>,
}

/// The Metal path against the CPU kernels on the same positions and lists
/// ([`System::metal_check`]; validation only).
#[cfg(all(feature = "metal", target_os = "macos"))]
#[derive(Debug, Clone)]
pub struct MetalCheck {
    /// Gradient and `E_pp`, `E_pw`, `E_ww` (el, vdW each) from the GPU.
    pub gpu: Vec<f64>,
    pub gpu_energies: [f64; 6],
    /// The same from Q's serial kernels (`nonbond_pp`, `nonbon2_pw`, …).
    pub cpu: Vec<f64>,
    pub cpu_energies: [f64; 6],
    /// The neighbour table evaluated in f64, with the absolute sums of
    /// the error bounds.
    pub reference: crate::metal::Reference,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl System {
    /// Evaluates the GPU pair terms at `x` with the current lists, and
    /// the same terms with Q's serial CPU kernels. `None` when the Metal
    /// path is off.
    pub fn metal_check(&mut self, x: &[f64]) -> Option<MetalCheck> {
        let gpu = self.gpu.as_mut()?;
        let mut g = vec![0.0; x.len()];
        gpu.sync(&self.sp, &self.sv)
            .unwrap_or_else(|e| panic!("{e}"));
        gpu.submit(x);
        let gpu_energies = gpu.finish(&mut g).unwrap_or([f64::NAN; 6]);
        let reference = gpu.reference(x);
        let mut d = vec![0.0; x.len()];
        let cpu_energies = self.cpu_pair_terms(x, &mut d);
        Some(MetalCheck {
            gpu: g,
            gpu_energies,
            cpu: d,
            cpu_energies,
            reference,
        })
    }
}

impl System {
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

    fn new_cpu(top: &Topology, fep: Option<&Fep>, inp: &QdynInput) -> Result<System, String> {
        let q_atoms: Vec<usize> = fep.map_or(Vec::new(), |f| {
            f.iqseq.iter().map(|&a| a as usize - 1).collect()
        });
        let mut sp = SolutePairs::new(top, &q_atoms);
        if let Some(f) = fep {
            sp.apply_special_exclusions(f).expect("special exclusions");
        }
        // init_shake (Q main) or init_constraints (Q dev rules).
        let built = Constraints::build(top, fep, inp, &sp.excl)?;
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
            SphereRestraints::new(top, &sp, &settings)
        };
        let mass: Vec<f64> = top
            .iac
            .iter()
            .map(|&t| top.atom_types[t as usize - 1].mass)
            .collect();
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
            let mass: Vec<f64> = shake.winv.iter().map(|&w| f64::from(1.0f32 / w)).collect();
            let mol_mass = (0..istart_mol.len() - 1)
                .map(|m| {
                    let mut t = 0.0;
                    for j in istart_mol[m]..istart_mol[m + 1] {
                        t += top.atom_types[top.iac[j] as usize - 1].mass;
                    }
                    1.0 / t
                })
                .collect();
            PbcOptions {
                qswitch: fep.and_then(|f| f.qswitch).map_or(0, |q| q as usize - 1),
                rigid_box_center: inp.rigid_box_center,
                put_solute: inp.put_solute_back_in_box,
                put_solvent: inp.put_solvent_back_in_box,
                mass,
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
            input_restraints: InputRestraints::new(top, inp).expect("input restraints"),
            lambdas: inp.lambdas.clone(),
            mass,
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

    /// Driver-only step with no external consumer of potential energy.
    /// Do not expose partial energies; still honor internal energy users.
    pub(crate) fn step_unobserved(
        &mut self,
        istep: usize,
        x: &mut [f64],
        v: &mut [f64],
    ) -> Result<Temperatures, String> {
        self.step_impl(istep, x, v, false).map(|(_, t)| t)
    }

    fn step_impl(
        &mut self,
        istep: usize,
        x: &mut [f64],
        v: &mut [f64],
        observed: bool,
    ) -> Result<(Energies, Temperatures), String> {
        use crate::par::profile;
        if crate::par::spin() {
            crate::par::keep_awake(20);
        }
        let t = std::time::Instant::now();
        if istep.is_multiple_of(self.nb_cycle) {
            if self.pbc.is_some() && (self.pbc_opts.put_solute || self.pbc_opts.put_solvent) {
                self.put_back_in_box(x);
            }
            self.make_pair_lists(x);
        }
        profile::add(0, t);
        let (mut e, d) = if !observed
            && self.par.on
            && !self.par.fast
            && self.pbc.is_none()
            && self.neq.is_none()
            && self.foreign.is_none()
        {
            self.pot_energy_at_with::<false>(istep, x, true)
        } else {
            self.pot_energy_for(istep, x, true)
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
            Err(f) => return Some(Err(f.message())),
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
}
