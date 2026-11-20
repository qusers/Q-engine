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
//! (default, own Berendsen bath over `Ndegf − Ndegfree`), `none`, `frozen`
//! (zero inverse mass and velocity; SHAKE skips frozen pairs) or `legacy`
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
use crate::fep::Fep;
use crate::input::QdynInput;
use crate::lrf::Lrf;
use crate::nonbonded::{Pair, SolutePairs};
use crate::pbc::PbcBox;
use crate::prestrain::{InputRestraints, RestraintEnergies};
use crate::qbonded::{MorseState, QBonded};
use crate::qnonbonded::{QEnergies, QPPair, QPairs};
use crate::restraints::{SphereRestraints, SphereSettings};
use crate::shake::{Shake, ShakeFlags};
use crate::solvent::Solvent;
use crate::topology::{Boundary, Topology};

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
    /// The end of `pot_energy`: Q-state summary and total energy.
    pub fn totals(&self, lambdas: &[f64]) -> Totals {
        let mut t = Totals {
            protein: self.restraints.protein,
            ..Totals::default()
        };
        for (s, &l) in lambdas.iter().enumerate() {
            let q = self.q_bonded.get(s).copied().unwrap_or([0.0; 4]);
            let p = self.q.get(s).copied().unwrap_or_default();
            let qw = self.qw.get(s).copied().unwrap_or((0.0, 0.0));
            let qx = (p.qq_el + p.qp_el + qw.0, p.qq_vdw + p.qp_vdw + qw.1);
            for k in 0..4 {
                t.q[k] += q[k] * l;
            }
            t.qx.0 += qx.0 * l;
            t.qx.1 += qx.1 * l;
            t.protein += self.restraints.states.get(s).copied().unwrap_or(0.0) * l;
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
    /// Topology `solvent_type` (0 SPC-type, 1 three-atom).
    pub solvent_type: i32,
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
    /// Threaded kernels (`par`): accumulation orders and buffers.
    par: ParState,
    /// Q main's non-equilibrium switching (`[lambda_scaling]`), with the
    /// last call's λ step and dU/dλ and the accumulated work.
    pub neq: Option<Neq>,
    pub dlambda: f64,
    pub du_dlambda: f64,
    pub work: f64,
    /// RMS of the last step's gradient (`force_rms`).
    pub last_grms: f64,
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
        let pp = sp.energy_shifted(&self.pairs, None, x, d);
        let three_atom = self.solvent_type == 1;
        let (mut pw, mut ww) = ((0.0, 0.0), (0.0, 0.0));
        if sp.geometric {
            pw = sv.pw_energy_geometric(sp, &self.pw, None, x, d);
            if sv.nwat > 0 {
                ww = sv.ww_energy_geometric(sp, &self.ww, three_atom, None, x, d);
            }
        } else if sv.nwat > 0 {
            pw = sv.pw_energy_shifted(sp, &self.pw, None, x, d);
            ww = sv.ww_energy_pbc(sp, &self.ww, None, x, d);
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

/// Q main's `[lambda_scaling]` schedule (two states).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Neq {
    pub sigmoidal: bool,
    pub l_sigmoid: f64,
    pub nsteps: usize,
}

impl Neq {
    /// `schedule_lambda(step, endpoint1)`: `ratio = real(step)/real(nsteps)`
    /// (default `REAL`), optionally `sigmoid_rescale`d; state 1 moves from
    /// its endpoint to the other end, state 2 is the complement.
    pub fn schedule(&self, step: usize, endpoint1: f64) -> [f64; 2] {
        let mut ratio = step as f32 / self.nsteps as f32;
        if self.sigmoidal {
            ratio = sigmoid_rescale(ratio, self.l_sigmoid);
        }
        let lam1 = endpoint1 * f64::from(1.0f32 - ratio) + (1.0 - endpoint1) * f64::from(ratio);
        [lam1, 1.0 - lam1]
    }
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

/// State of the threaded kernels: whether threads are used, the
/// accumulation order of each list (rebuilt with the lists) and buffers.
#[derive(Debug, Default)]
struct ParState {
    on: bool,
    /// The opt-in fast mode (`par::run_blocks`): block buffers and the
    /// water blocks of the current `nbwwlist`.
    fast: bool,
    fast_bufs: Vec<Vec<f64>>,
    ww_blocks: Vec<(usize, usize, usize)>,
    /// Metal path: the neighbour table of the current lists.
    gpu_table: crate::neighbours::NeighbourTable,
    pp: Option<crate::par::Rows>,
    pp_buf: std::cell::RefCell<crate::par::Buffers<[f64; 3]>>,
    /// Arithmetic-rule solute–water and water–water (sphere): rows, and the
    /// water–water pairs in Q's loop order.
    pw: Option<crate::par::Rows>,
    ww: Option<(crate::par::Rows, Vec<Pair>)>,
    /// Q–ordinary pairs (sphere).
    qp: Option<crate::par::Rows>,
    qp_buf: std::cell::RefCell<crate::par::Buffers<[f64; 3]>>,
    /// Arithmetic-rule Q–water (sphere).
    qw: Option<crate::par::Rows>,
    qw_buf: std::cell::RefCell<crate::par::Buffers<[f64; 9]>>,
    pw_buf: std::cell::RefCell<crate::par::Buffers<[f64; 3]>>,
    ww_buf: std::cell::RefCell<crate::par::Buffers<[f64; 3]>>,
}

/// Q main's `[MD] minimize` settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Minimize {
    pub max_steps: usize,
    pub tolerance: f64,
    pub step: f64,
}

/// `MC_volume` settings (Q's internal units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Npt {
    pub max_vol_displ: f64,
    pub pressure_seed: i32,
    /// `pressure` (input × 1.43836e-5, default `REAL` literal).
    pub pressure: f64,
    /// `volume_change` interval.
    pub ivolume_cycle: usize,
}

/// One `MC_volume` attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeMove {
    pub old_box: [f64; 3],
    /// The box tried (kept when accepted).
    pub new_box: [f64; 3],
    /// `E%potential` of the first and second `new_potential`.
    pub old_potential: f64,
    pub new_potential: f64,
    pub delta_v: f64,
    pub delta_w: f64,
    pub accepted: bool,
    pub box_center: [f64; 3],
}

/// Periodic-box settings used by `put_back_in_box`.
#[derive(Debug, Clone, Default)]
struct PbcOptions {
    qswitch: usize,
    rigid_box_center: bool,
    put_solute: bool,
    put_solvent: bool,
    /// Q's `mass = 1.0/winv` (default `REAL`) and `mol_mass = 1/Σ mass`.
    mass: Vec<f64>,
    mol_mass: Vec<f64>,
    /// 0-based first atom of each molecule, plus `natom`.
    istart_mol: Vec<usize>,
}

/// Q main's `[MD] excluded_thermostat` (sphere boundary only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExcludedThermostat {
    /// Own Berendsen bath (default).
    Separate,
    /// Not velocity-scaled.
    None,
    /// Fixed: zero inverse mass and zero velocity.
    Frozen,
    /// Scaled with the free-atom factor (Q before `b746b594`).
    Legacy,
}

impl ExcludedThermostat {
    pub fn parse(s: &str) -> ExcludedThermostat {
        match s {
            "none" => ExcludedThermostat::None,
            "frozen" => ExcludedThermostat::Frozen,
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
        let mut sys = Self::new_cpu(top, fep, inp);
        // The Metal path (opt-in) is the fast mode with three pair kernels
        // on the GPU; a periodic box runs the CPU kernels in every mode.
        if crate::par::metal() && sys.pbc.is_none() {
            sys.set_metal(true)?;
        }
        Ok(sys)
    }

    fn new_cpu(top: &Topology, fep: Option<&Fep>, inp: &QdynInput) -> System {
        let q_atoms: Vec<usize> = fep.map_or(Vec::new(), |f| {
            f.iqseq.iter().map(|&a| a as usize - 1).collect()
        });
        let mut sp = SolutePairs::new(top, &q_atoms);
        if let Some(f) = fep {
            sp.apply_special_exclusions(f).expect("special exclusions");
        }
        let flags = ShakeFlags {
            solvent: inp.shake_solvent,
            solute: inp.shake_solute,
            hydrogens: inp.shake_hydrogens,
        };
        let shake = Shake::new(top, fep, &inp.lambdas, flags, &sp.excl);
        let bonded = BondedTerms::with_shake(
            top,
            fep,
            inp.exclude_bonded,
            &shake.removed_bonds,
            &shake.cleared_angles,
        );
        let q = fep.map(|f| (QPairs::new(top, f, &sp), QBonded::new(f, top.ff_type)));
        let nqb = q.as_ref().map_or(0, |(_, b)| b.bonds.len());
        let mut crg_q_tot = 0.0;
        if let Some(f) = fep {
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
        let detail_temps = shake.ndegfree_solvent * shake.ndegfree_solute != 0;
        let excluded_thermostat = ExcludedThermostat::parse(&inp.excluded_thermostat);
        let mut shake = shake;
        if excluded_thermostat == ExcludedThermostat::Frozen {
            // prep_sim: frozen excluded atoms get zero inverse mass.
            for (w, &e) in shake.winv.iter_mut().zip(&sp.excl) {
                if e {
                    *w = 0.0;
                }
            }
        }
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
        System {
            pbc,
            pbc_opts,
            pp_refs: Vec::new(),
            pw_refs: Vec::new(),
            qp_refs: Vec::new(),
            off_diagonals,
            solvent_type: top.solvent_type,
            excluded_thermostat,
            tscale_excl: 1.0,
            nexats,
            hot_atoms: Vec::new(),
            randm: None,
            min_bonded_only: false,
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
            }),
            dlambda: 0.0,
            du_dlambda: 0.0,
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
        }
    }

    /// The GPU kernels for this system, or why they cannot be had.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn new_gpu(
        sp: &SolutePairs,
        sv: &Solvent,
        solvent_type: i32,
        origin: [f64; 3],
    ) -> Result<MetalPairs, String> {
        MetalPairs::new(sp, sv, solvent_type == 1, origin)
    }

    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    fn new_gpu(_: &SolutePairs, _: &Solvent, _: i32, _: [f64; 3]) -> Result<MetalPairs, String> {
        Err("RUSTFEP_METAL is set, but this build has no Metal support \
             (build with `--features metal` on macOS)"
            .into())
    }

    /// `make_pair_lists` (sphere).
    pub fn make_pair_lists(&mut self, x: &[f64]) {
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
            }
            return;
        }
        // The pair lists (with their accumulation rows) and the LRF fields
        // depend only on `x`; with threads they are built concurrently.
        let (sp, sv, natom, on) = (&self.sp, &self.sv, self.natom, self.par.on);
        let (rcpp, rcpw, rcww, rc_lrf) = (self.rcpp, self.rcpw, self.rcww, self.rc_lrf);
        // The fast mode needs no accumulation rows.
        let rows = on && !self.par.fast;
        // Also on one thread (the tiled field build is the faster one).
        let pw_shells = rc_lrf.map(|rc| crate::solvent::PwShells::new(sp, sv, x, rcpw, rc));
        let lists = || {
            let pairs = sp.list(x, rcpp);
            let pp_rows = rows.then(|| sp.rows(&pairs));
            let pw = match &pw_shells {
                Some(shells) => shells.pairs(sp, sv),
                None => sv.pw_list(sp, x, rcpw),
            };
            let ww = sv.ww_list(sp, x, rcww);
            let solvent_rows = (rows && !sp.geometric).then(|| {
                let pw_rows = Solvent::sequential_rows(natom, &pw);
                let ww_pairs = sv.ww_pairs(sp, &ww);
                (
                    pw_rows,
                    (Solvent::sequential_rows(natom, &ww_pairs), ww_pairs),
                )
            });
            (pairs, pp_rows, pw, ww, solvent_rows)
        };
        let fields = || {
            let t_lrf = std::time::Instant::now();
            let lrf = rc_lrf.map(|rc| match &pw_shells {
                Some(shells) => Lrf::build_with_pw(sp, sv, x, rcpp, rcww, rc, shells),
                None => Lrf::build(sp, sv, x, rcpp, rcpw, rcww, rc),
            });
            crate::par::profile::add(1, t_lrf);
            lrf
        };
        let ((pairs, pp_rows, pw, ww, solvent_rows), lrf) = if on {
            rayon::join(lists, fields)
        } else {
            (lists(), fields())
        };
        (self.pairs, self.par.pp, self.pw, self.ww) = (pairs, pp_rows, pw, ww);
        if self.par.fast {
            self.par.ww_blocks = self.sv.ww_blocks(&self.ww);
        }
        if let Some(gpu) = &mut self.gpu {
            // After the lists (building it inside the list task, beside the
            // LRF fields, was not faster: docs/metal.md, P1).
            let table = &mut self.par.gpu_table;
            let t = std::time::Instant::now();
            table.build(self.natom, self.nat_solute, &self.pairs, &self.pw, &self.ww);
            gpu.set_lists(table, t);
        }
        if let Some((pw_rows, ww)) = solvent_rows {
            (self.par.pw, self.par.ww) = (Some(pw_rows), Some(ww));
        }
        if self.rc_lrf.is_some() {
            self.lrf = lrf;
        }
        if let Some((qp, _)) = &self.q {
            // nbqplist/nbqwlist are built once when rcq exceeds the
            // exclusion radius.
            if !self.qlists_built || self.rcq <= self.rexcl_o {
                self.qp_list = qp.qp_list(&self.sp, x, self.rcq);
                self.par.qp = rows.then(|| qp.qp_rows(self.natom, &self.qp_list));
                self.qw_list = self
                    .sv
                    .qw_list(&self.sp, x, self.xpcent, self.rcq, qp.iqseq.len());
                self.par.qw = (rows && !self.sp.geometric)
                    .then(|| self.sv.qw_rows(self.natom, qp, &self.qw_list));
                self.qlists_built = true;
            }
        }
    }

    /// Gradient of the nonbonded part of `pot_energy` alone (Q's
    /// `pot_energy_nonbonds`, accumulated in Q's order), with the current
    /// lists.
    pub fn nonbonded_gradient(&self, x: &[f64]) -> Vec<f64> {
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
    fn nonbonded_terms(&self, x: &[f64], d: &mut [f64], e: &mut Energies) {
        let deferred = self.nonbonded_forces(x, d, e);
        self.deferred_energies(&deferred, e, || {});
    }

    /// The nonbonded part of `pot_energy` without the energy sums of the
    /// threaded kernels (see [`Self::deferred_energies`]).
    fn nonbonded_forces(&self, x: &[f64], d: &mut [f64], e: &mut Energies) -> Deferred {
        // Box: per-call group shifts (`nb*_cgp%x/y/z`) and Q-list centres.
        let (pp_sh, pw_sh, qp_sh) = match &self.pbc {
            Some(b) => {
                let qs = self.pbc_opts.qswitch;
                let qp_pairs: Vec<(usize, usize)> = self.qp_refs.iter().map(|&a| (qs, a)).collect();
                (
                    Some(b.group_shifts(x, &self.pp_refs)),
                    Some(b.group_shifts(x, &self.pw_refs)),
                    Some(b.group_shifts(x, &qp_pairs)),
                )
            }
            None => (None, None, None),
        };
        let qbox = self.pbc.as_ref().map(|b| (b, self.pbc_opts.qswitch));
        // Threaded kernels apply their gradients here and leave their energy
        // terms in their buffers; the sums are replayed at the end, together.
        let mut deferred = Deferred::default();
        if let (Some(sc), None) = (&self.par.pp, &pp_sh) {
            self.sp
                .forces_par(&self.pairs, sc, &mut self.par.pp_buf.borrow_mut(), x, d);
            deferred.pp = true;
        } else {
            (e.pp_el, e.pp_vdw) = self.sp.energy_shifted(&self.pairs, pp_sh.as_deref(), x, d);
        }
        if self.sp.geometric {
            (e.pw_el, e.pw_vdw) =
                self.sv
                    .pw_energy_geometric(&self.sp, &self.pw, pw_sh.as_deref(), x, d);
            if let Some((qp, _)) = &self.q {
                if let (Some(rows), None) = (&self.par.qp, &qp_sh) {
                    let mut buf = self.par.qp_buf.borrow_mut();
                    qp.qp_forces(&self.sp, &self.qp_list, rows, &mut buf, &self.lambdas, x, d);
                    deferred.qp = true;
                } else {
                    qp.qp_energy(
                        &self.sp,
                        &self.qp_list,
                        qp_sh.as_deref(),
                        &self.lambdas,
                        x,
                        d,
                        &mut e.q,
                    );
                }
            }
            if self.sv.nwat > 0 {
                // nonbond_ww_spc + nonbond_qw_spc, or the three-atom kernels.
                let three_atom = self.solvent_type == 1;
                (e.ww_el, e.ww_vdw) = self.sv.ww_energy_geometric(
                    &self.sp,
                    &self.ww,
                    three_atom,
                    self.pbc.as_ref(),
                    x,
                    d,
                );
                if let Some((qp, _)) = &self.q {
                    e.qw = self.sv.qw_energy_geometric(
                        &self.sp,
                        qp,
                        &self.qw_list,
                        three_atom,
                        qbox,
                        &self.lambdas,
                        x,
                        d,
                    );
                }
            }
        } else {
            if let Some((qp, _)) = &self.q {
                if let (Some(rows), None) = (&self.par.qp, &qp_sh) {
                    let mut buf = self.par.qp_buf.borrow_mut();
                    qp.qp_forces(&self.sp, &self.qp_list, rows, &mut buf, &self.lambdas, x, d);
                    deferred.qp = true;
                } else {
                    qp.qp_energy(
                        &self.sp,
                        &self.qp_list,
                        qp_sh.as_deref(),
                        &self.lambdas,
                        x,
                        d,
                        &mut e.q,
                    );
                }
            }
            if self.sv.nwat > 0 {
                (e.pw_el, e.pw_vdw) = if let (Some(rows), None) = (&self.par.pw, &pw_sh) {
                    let mut buf = self.par.pw_buf.borrow_mut();
                    Solvent::arithmetic_forces(&self.sp, &self.pw, rows, &mut buf, x, d);
                    deferred.pw = true;
                    (0.0, 0.0)
                } else {
                    self.sv
                        .pw_energy_shifted(&self.sp, &self.pw, pw_sh.as_deref(), x, d)
                };
                if let Some((qp, _)) = &self.q {
                    if let (Some(rows), None) = (&self.par.qw, &qbox) {
                        let mut buf = self.par.qw_buf.borrow_mut();
                        self.sv.qw_forces(
                            &self.sp,
                            qp,
                            &self.qw_list,
                            rows,
                            &mut buf,
                            &self.lambdas,
                            x,
                            d,
                        );
                        deferred.qw = true;
                    } else {
                        e.qw = self.sv.qw_energy(
                            &self.sp,
                            qp,
                            &self.qw_list,
                            qbox,
                            &self.lambdas,
                            x,
                            d,
                        );
                    }
                }
                (e.ww_el, e.ww_vdw) = if let (Some((rows, pairs)), None) = (&self.par.ww, &self.pbc)
                {
                    let mut buf = self.par.ww_buf.borrow_mut();
                    Solvent::arithmetic_forces(&self.sp, pairs, rows, &mut buf, x, d);
                    deferred.ww = true;
                    (0.0, 0.0)
                } else {
                    self.sv
                        .ww_energy_pbc(&self.sp, &self.ww, self.pbc.as_ref(), x, d)
                };
            }
        }
        if let Some(lrf) = &self.lrf {
            e.lrf = lrf.energy(&self.sp, x, d);
        }
        deferred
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
                sc.spawn(|_| pwr = Solvent::arith_sums(pw));
            }
            if deferred.ww {
                sc.spawn(|_| wwr = Solvent::arith_sums(ww));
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
        // Q main NEQ: the schedule's λ for this call (restored afterwards)
        // and the λ step of the work integral.
        let Some(neq) = self.neq else {
            return self.pot_energy_at(istep, x);
        };
        let old = self.lambdas.clone();
        let lam = neq.schedule(istep, old[0]);
        let next = neq.schedule(istep + 1, old[0]);
        self.lambdas = lam.to_vec();
        self.dlambda = next[0] - lam[0];
        let (e, d) = self.pot_energy_at(istep, x);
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
        self.du_dlambda = -du;
        self.lambdas = old;
        (e, d)
    }

    fn pot_energy_at(&mut self, istep: usize, x: &[f64]) -> (Energies, Vec<f64>) {
        let n = x.len();
        let mut d = vec![0.0; n];
        let ns = self.lambdas.len();
        let mut e = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            ..Energies::default()
        };
        // Q main: bonded-only minimisation skips nonbonds, restraints and Q-Q.
        let full = !self.min_bonded_only;
        if full && self.par.fast && self.pbc.is_none() {
            let t = std::time::Instant::now();
            self.fast_terms(istep, x, &mut d, &mut e);
            crate::par::profile::add(2, t);
            return (e, d);
        }
        let t = std::time::Instant::now();
        let deferred = if full {
            self.nonbonded_forces(x, &mut d, &mut e)
        } else {
            Deferred::default()
        };
        crate::par::profile::add(2, t);
        let t = std::time::Instant::now();
        // The ordinary bonded terms (Q's order, after the nonbonded
        // gradient) run while the threaded kernels' energy sums are replayed.
        let mut be = [0.0f64; 8];
        {
            let (b, dd, out) = (&self.bonded, &mut d, &mut be);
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
                out[4] = b.torsion(0..b.ntors_solute, x, dd);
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
        crate::par::profile::add(3, t);
        self.pot_energy_rest(istep, x, &mut d, &mut e);
        (e, d)
    }

    /// The opt-in fast threaded mode (sphere): the pair kernels in
    /// `par::blocks` blocks of each list, with the same piece of the ordinary
    /// bonded terms and of the LRF energy, each task with Q's serial kernels
    /// into a private gradient buffer; beside them the restraints and Q-atom terms (the end of
    /// `pot_energy`) into one more. Buffers and per-block energies are
    /// combined in a fixed order, so
    /// the result is the same on any number of threads; it differs from the
    /// serial order of Q (and of the default mode) in rounding only.
    fn fast_terms(&mut self, istep: usize, x: &[f64], d: &mut [f64], e: &mut Energies) {
        #[derive(Default)]
        struct Out {
            pp: (f64, f64),
            pw: (f64, f64),
            ww: (f64, f64),
            q: Vec<QEnergies>,
            qw: Vec<(f64, f64)>,
            bonded: [f64; 8],
            lrf: f64,
        }
        let nb = crate::par::blocks();
        let mut bufs = std::mem::take(&mut self.par.fast_bufs);
        // Metal: the GPU terms start now and are collected after the CPU
        // terms into one more buffer, the last of the reduction.
        let on_gpu = self.gpu.is_some();
        if let Some(gpu) = &mut self.gpu {
            gpu.sync(&self.sp, &self.sv)
                .unwrap_or_else(|e| panic!("{e}"));
            gpu.submit(x);
        }
        bufs.resize(nb + 1 + usize::from(on_gpu), Vec::new());
        for b in &mut bufs {
            b.resize(x.len(), 0.0);
        }
        let (sp, sv, b, lambdas) = (&self.sp, &self.sv, &self.bonded, &self.lambdas);
        let (pairs, pw, ww, wwb) = (&self.pairs, &self.pw, &self.ww, &self.par.ww_blocks);
        let (qp_list, qw_list, lrf) = (&self.qp_list, &self.qw_list, &self.lrf);
        let q = self.q.as_ref().map(|(qp, _)| qp);
        let three_atom = self.solvent_type == 1;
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
                qp.qq_energy(sp, lambdas, x, dd, &mut e.q);
                for (s, &l) in lambdas.iter().enumerate() {
                    e.q_bonded.push(qb.state(s, l, x, dd, morse));
                }
            }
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
                let (rs, rw) = (0..b.nbonds_solute, b.nbonds_solute..b.bonds.len());
                o.bonded[0] = b.bond(piece(rs), x, dd);
                o.bonded[1] = b.bond(piece(rw), x, dd);
                let (rs, rw) = (0..b.nangles_solute, b.nangles_solute..b.angles.len());
                o.bonded[2] = b.angle(piece(rs.clone()), x, dd);
                o.bonded[3] = b.angle(piece(rw.clone()), x, dd);
                if b.ff_type == FF_CHARMM {
                    o.bonded[2] += b.urey_bradley(piece(rs), x, dd);
                    o.bonded[3] += b.urey_bradley(piece(rw), x, dd);
                }
                o.bonded[4] = b.torsion(piece(0..b.ntors_solute), x, dd);
                o.bonded[5] = b.torsion(piece(b.ntors_solute..b.torsions.len()), x, dd);
                o.bonded[6] = b.improper(piece(0..b.nimps_solute), x, dd);
                o.bonded[7] = b.improper(piece(b.nimps_solute..b.impropers.len()), x, dd);
                if let Some(lrf) = lrf {
                    o.lrf = lrf.energy_range(sp, piece(0..x.len() / 3), x, dd);
                }
                if !on_gpu {
                    o.pp = sp.energy_shifted(&pairs[block(pairs.len(), k)], None, x, dd);
                }
                if let Some(qp) = q {
                    o.q = vec![QEnergies::default(); ns];
                    let list = &qp_list[block(qp_list.len(), k)];
                    qp.qp_energy(sp, list, None, lambdas, x, dd, &mut o.q);
                }
                if sv.nwat == 0 && !sp.geometric {
                    return o;
                }
                let pw = &pw[block(pw.len(), k)];
                let qw = &qw_list[block(qw_list.len(), k)];
                if sp.geometric {
                    if !on_gpu {
                        o.pw = sv.pw_energy_geometric(sp, pw, None, x, dd);
                    }
                    if sv.nwat > 0 {
                        if !on_gpu {
                            o.ww = sv.ww_geometric_range(sp, ww, three_atom, None, wwb[k], x, dd);
                        }
                        if let Some(qp) = q {
                            o.qw = sv
                                .qw_energy_geometric(sp, qp, qw, three_atom, None, lambdas, x, dd);
                        }
                    }
                } else {
                    if !on_gpu {
                        o.pw = sv.pw_energy_shifted(sp, pw, None, x, dd);
                    }
                    if let Some(qp) = q {
                        o.qw = sv.qw_energy(sp, qp, qw, None, lambdas, x, dd);
                    }
                    if !on_gpu {
                        o.ww = sv.ww_energy_range(sp, ww, None, wwb[k], x, dd);
                    }
                }
                o
            })
        };
        let outs = if crate::par::threads() > 1 {
            rayon::join(blocks, || rest(&mut bufs_rest[0], &mut er)).0
        } else {
            let outs = blocks();
            rest(&mut bufs_rest[0], &mut er);
            outs
        };
        let gpu_energies = self.gpu.as_mut().map(|gpu| gpu.finish(&mut bufs[nb + 1]));
        // A nonfinite GPU result (f32 overflow at a very close contact):
        // the same terms on the same lists in f64 with Q's serial kernels.
        let gpu_energies = gpu_energies.map(|g| {
            g.unwrap_or_else(|| {
                let buf = &mut bufs[nb + 1];
                buf.iter_mut().for_each(|v| *v = 0.0);
                self.cpu_pair_terms(x, buf)
            })
        });
        crate::par::reduce_blocks(&bufs, d);
        self.par.fast_bufs = bufs;
        let mut bonded = [0.0f64; 8];
        for o in &outs[..nb] {
            for (a, v) in bonded.iter_mut().zip(o.bonded) {
                *a += v;
            }
            e.lrf += o.lrf;
            let add = |a: &mut (f64, f64), v: (f64, f64)| {
                a.0 += v.0;
                a.1 += v.1;
            };
            e.pp_el += o.pp.0;
            e.pp_vdw += o.pp.1;
            e.pw_el += o.pw.0;
            e.pw_vdw += o.pw.1;
            e.ww_el += o.ww.0;
            e.ww_vdw += o.ww.1;
            for (a, v) in e.q.iter_mut().zip(&o.q) {
                a.qp_el += v.qp_el;
                a.qp_vdw += v.qp_vdw;
            }
            for (a, v) in e.qw.iter_mut().zip(&o.qw) {
                add(a, *v);
            }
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
        ] = bonded;
        if let Some(g) = gpu_energies {
            [e.pp_el, e.pp_vdw, e.pw_el, e.pw_vdw, e.ww_el, e.ww_vdw] = g;
        }
        (e.fix, e.shell, e.radial, e.water_pol) = (er.fix, er.shell, er.radial, er.water_pol);
        e.restraints = er.restraints;
        e.q_bonded = er.q_bonded;
        for (a, v) in e.q.iter_mut().zip(&er.q) {
            (a.qq_el, a.qq_vdw) = (v.qq_el, v.qq_vdw);
        }
    }

    /// The end of `pot_energy`: restraints and the Q-atom terms.
    fn pot_energy_rest(&mut self, istep: usize, x: &[f64], d: &mut [f64], e: &mut Energies) {
        let full = !self.min_bonded_only;
        let t = std::time::Instant::now();
        // Q: fix_shell, restrain_solvent and watpol only without PBC.
        if full {
            if self.pbc.is_none() {
                (e.fix, e.shell) = self.restraints.fix_shell(x, d);
            }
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
                qp.qq_energy(&self.sp, &self.lambdas, x, d, &mut e.q);
            }
            for (s, &l) in self.lambdas.iter().enumerate() {
                e.q_bonded.push(qb.state(s, l, x, d, &mut self.morse));
            }
        }
        crate::par::profile::add(4, t);
    }

    /// The current pair lists: solute–solute and solute–water pairs, and
    /// `nbwwlist` (per water its partners' first atoms, each list ended by
    /// `None`). Read-only, for diagnostics and validation.
    pub fn pair_lists(&self) -> (&[Pair], &[Pair], &[Option<usize>]) {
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
        for p in self.pairs.iter().chain(&self.pw) {
            count[p.i()] += 1;
            count[p.j()] += 1;
        }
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

    /// Switches the fast threaded mode (default: `par::fast`);
    /// takes effect at the next list build. Leaving the fast mode also
    /// leaves the Metal path.
    pub fn set_fast(&mut self, fast: bool) {
        self.par.fast = fast;
        if !fast {
            self.gpu = None;
        }
    }

    /// Whether the Metal GPU path is in effect (sphere only).
    pub fn metal(&self) -> bool {
        self.gpu.is_some() && self.fast()
    }

    /// Switches the Metal path (default: `par::metal`), which implies the
    /// fast mode; takes effect at the next list build. Fails in a build
    /// without Metal support or for a periodic box.
    pub fn set_metal(&mut self, on: bool) -> Result<(), String> {
        if !on {
            self.gpu = None;
            return Ok(());
        }
        if self.pbc.is_some() {
            return Err("the Metal path covers sphere runs only".into());
        }
        if self.gpu.is_none() {
            let mut gpu = Self::new_gpu(&self.sp, &self.sv, self.solvent_type, self.xpcent)?;
            // The current lists go to the GPU before it takes over, so a
            // step before the next rebuild has all its pair terms (before
            // the first rebuild the lists are empty, as the table is).
            let table = &mut self.par.gpu_table;
            let t = std::time::Instant::now();
            crate::neighbours::NeighbourTable::validate(
                self.natom,
                self.nat_solute,
                &self.pairs,
                &self.pw,
                &self.ww,
            )?;
            table.build(self.natom, self.nat_solute, &self.pairs, &self.pw, &self.ww);
            gpu.set_lists(table, t);
            self.gpu = Some(gpu);
        }
        self.par.fast = true;
        Ok(())
    }

    /// Name of the GPU and the Metal path's timings (`RUSTFEP_PROFILE`).
    pub fn metal_report(&self) -> Option<(String, String)> {
        self.gpu.as_ref().map(|g| (g.device_name(), g.report()))
    }

    /// Start of `md_run` (Q main): with `excluded_thermostat frozen` the
    /// excluded atoms' velocities are zeroed before the first temperature.
    pub fn begin_md_run(&self, v: &mut [f64]) {
        if self.excluded_thermostat == ExcludedThermostat::Frozen {
            for i in 0..self.natom {
                if self.sp.excl[i] {
                    v[3 * i..3 * i + 3].fill(0.0);
                }
            }
        }
    }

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
        let (mut e, d) = self.pot_energy(istep, x);
        // Q main NEQ work integral over steps 2 to nsteps − 2.
        if let Some(neq) = self.neq
            && istep >= 2
            && (istep as i64) <= neq.nsteps as i64 - 2
        {
            self.work += self.du_dlambda * self.dlambda;
        }
        e.offd = self.offdiag(x);
        self.last_grms = grms(&d);
        let t0 = std::time::Instant::now();
        let (_, t) = self.integrate(x, v, &d)?;
        profile::add(5, t0);
        Ok((e, t))
    }

    /// Sizes of the current lists as Q's dump counts them: `nbpp`,
    /// `nbpw`, `nbww` (with terminators), `nbww_true`, `nbqp`, `nbqw`.
    pub fn list_sizes(&self) -> [usize; 6] {
        let true_pairs = self.ww.iter().filter(|e| e.is_some()).count();
        [
            self.pairs.len(),
            self.pw.len(),
            self.ww.len(),
            9 * true_pairs,
            self.qp_list.len(),
            self.qw_list.len(),
        ]
    }

    /// `put_back_in_box`: with `rigid_box_center` off the box centre
    /// becomes the solute's geometric centre (all atoms without solute);
    /// each selected molecule whose mass centre (`Σ x·mass · mol_mass`) is
    /// outside the box along an axis is moved by one box length.
    pub fn put_back_in_box(&mut self, x: &mut [f64]) {
        if let Some(b) = self.pbc.as_mut() {
            put_back(b, &self.pbc_opts, self.nat_solute, self.natom, x);
        }
    }

    /// `put_back_in_box` on `x` without changing this system's box centre
    /// (for comparing with Q's dumped frames).
    pub fn clone_put_back(&self, x: &mut [f64]) {
        if let Some(mut b) = self.pbc {
            put_back(&mut b, &self.pbc_opts, self.nat_solute, self.natom, x);
        }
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
        let (tsu, tsw) = self.tscale;
        let t_upd = std::time::Instant::now();
        let xx = x.to_vec();
        // Q main: excluded atoms use their own factor unless legacy.
        let split_excl = self.nexats > 0 && self.excluded_thermostat != ExcludedThermostat::Legacy;
        for i in 0..self.natom {
            let w = f64::from(self.shake.winv[i]);
            let ts = if split_excl && self.sp.excl[i] {
                self.tscale_excl
            } else if i < self.nat_solute {
                tsu
            } else {
                tsw
            };
            for k in 3 * i..3 * i + 3 {
                v[k] = (v[k] - d[k] * w * self.dt) * ts;
                x[k] += v[k] * self.dt;
            }
        }
        crate::par::profile::add(8, t_upd);
        let mut iterations = 0;
        if self.shake.constraints() > 0 {
            let ts = std::time::Instant::now();
            iterations = self.shake.shake(&xx, x)?;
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
        iters[0] = self.shake.shake(&xx, x)?;
        let mut xx: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a - self.dt * b).collect();
        iters[1] = self.shake.shake(x, &mut xx)?;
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

impl System {
    /// `new_potential(old)`: the nonbonded terms, LRF (`lrf_taylor`), input
    /// restraints (`p_restrain`) and Q–Q pairs at `x` with the current
    /// lists; bonded and Q-bonded energies are taken from `old`. Returns the
    /// energies (Q's `E`/`EQ` after the call) and `E%potential`.
    pub fn new_potential(&mut self, x: &[f64], old: &Energies) -> (Energies, f64) {
        let ns = self.lambdas.len();
        let mut e = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            ..old.clone()
        };
        e.pp_el = 0.0;
        e.pp_vdw = 0.0;
        e.pw_el = 0.0;
        e.pw_vdw = 0.0;
        e.ww_el = 0.0;
        e.ww_vdw = 0.0;
        e.lrf = 0.0;
        let mut d = vec![0.0; x.len()];
        self.nonbonded_terms(x, &mut d, &mut e);
        e.restraints = self.input_restraints.energy(&self.lambdas, x, &mut d);
        if let Some((qp, _)) = &self.q {
            qp.qq_energy(&self.sp, &self.lambdas, x, &mut d, &mut e.q);
        }
        let t = e.totals(&self.lambdas);
        let oq = old.totals(&self.lambdas).q;
        let potential = old.bond
            + old.w_bond
            + old.angle
            + old.w_angle
            + old.torsion
            + old.improper
            + e.pp_el
            + e.pp_vdw
            + e.pw_el
            + e.pw_vdw
            + e.ww_el
            + e.ww_vdw
            + oq[0]
            + oq[1]
            + oq[2]
            + oq[3]
            + t.qx.0
            + t.qx.1
            + t.protein
            + e.lrf;
        (e, potential)
    }

    /// Whether `md_run` calls `MC_volume` after step `istep`.
    pub fn volume_step(&self, istep: usize) -> bool {
        self.pbc.is_some()
            && self
                .npt
                .is_some_and(|n| istep > 0 && istep.is_multiple_of(n.ivolume_cycle))
    }

    /// `MC_volume` after the update of a step whose `pot_energy` gave `e`:
    /// a Metropolis volume move at constant pressure. `e` becomes Q's `E`/
    /// `EQ` after the call (from the second `new_potential` if accepted,
    /// else from the first); `x` and the box are restored on rejection.
    // Negated comparisons mirror Q's `.not. (a .gt. b)` (NaN-safe as in Q).
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn mc_volume(&mut self, x: &mut [f64], e: &mut Energies) -> Result<VolumeMove, String> {
        let npt = self.npt.ok_or("constant pressure is off")?;
        let old_box = self.pbc.ok_or("constant pressure needs a periodic box")?;
        let old_x = x.to_vec();
        let old_lrf = self.lrf.clone();
        let (e1, pot1) = self.new_potential(x, e);
        let l = old_box.len;
        let old_v = l[0] * l[1] * l[2];
        let r = self
            .randm
            .get_or_insert_with(|| Randm::new(npt.pressure_seed))
            .uniform();
        let r = r * 2.0 - 1.0;
        let delta_v = r * npt.max_vol_displ;
        let new_v = delta_v + old_v;
        let ratio = (new_v / old_v).powf(f64::from(1.0f32 / 3.0f32));
        let len = l.map(|a| a * ratio);
        let mut b = PbcBox::new(len, old_box.center);
        let box_min = len[0].min(len[1]).min(len[2]);
        let rc_lrf = self.rc_lrf.unwrap_or(0.0);
        for (rc, what) in [
            (self.rcpp, "Solute-solute"),
            (self.rcww, "Solvent-solvent"),
            (self.rcpw, "Solute-solvent"),
            (self.rcq, "Q-atom"),
            (rc_lrf, "LRF"),
        ] {
            if !(box_min > rc * 2.0) {
                return Err(format!("{what} cut-off radii too large"));
            }
        }
        // Each molecule's mass centre moves with the box (the last molecule
        // runs to natom).
        let o = &self.pbc_opts;
        let bc = b.center;
        for m in 0..o.istart_mol.len() - 1 {
            let atoms = o.istart_mol[m]..o.istart_mol[m + 1];
            let mut cm = [0.0; 3];
            for j in atoms.clone() {
                for k in 0..3 {
                    cm[k] += x[3 * j + k] * o.mass[j];
                }
            }
            let mv: [f64; 3] = std::array::from_fn(|k| {
                let c = cm[k] * o.mol_mass[m];
                ((c - bc[k]) * len[k] / l[k] + bc[k]) - c
            });
            for j in atoms {
                for k in 0..3 {
                    x[3 * j + k] += mv[k];
                }
            }
        }
        b.center = bc;
        self.pbc = Some(b);
        // With LRF Q rebuilds the group centres and the pp, pw and ww box
        // lists with their LRF fields (not the Q lists); a rejection restores
        // only the LRF fields, so the rebuilt lists stay in use.
        if let Some(rc) = self.rc_lrf {
            (self.pairs, self.pp_refs) = self.sp.list_pbc(x, self.rcpp, Some(&b));
            self.par.pp = self.par.on.then(|| self.sp.rows(&self.pairs));
            (self.par.pw, self.par.ww) = (None, None);
            (self.pw, self.pw_refs) = self.sv.pw_list_pbc(&self.sp, x, self.rcpw, Some(&b));
            self.ww = self.sv.ww_list_pbc(&self.sp, x, self.rcww, Some(&b));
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
        }
        let (e2, pot2) = self.new_potential(x, &e1);
        let delta_e = pot2 - pot1;
        let nmol = (o_len(&self.pbc_opts) as f32) * BOLTZ;
        let delta_w =
            delta_e + npt.pressure * delta_v - f64::from(nmol) * self.temp0 * (new_v / old_v).ln();
        let accepted = if delta_w <= 0.0 {
            true
        } else {
            let r = self.randm.as_mut().expect("seeded above").uniform();
            !(r > (-delta_w / f64::from(BOLTZ) / self.temp0).exp())
        };
        if accepted {
            *e = e2;
        } else {
            x.copy_from_slice(&old_x);
            *e = e1;
            self.pbc = Some(old_box);
            self.lrf = old_lrf;
        }
        Ok(VolumeMove {
            old_box: l,
            new_box: len,
            old_potential: pot1,
            new_potential: pot2,
            delta_v,
            delta_w,
            accepted,
            box_center: bc,
        })
    }

    /// `control_box` in `prep_sim`: the box lengths become `len` while
    /// `inv_boxl` keeps the topology's inverse (Q does not update it). Q
    /// main then calls `put_back_in_box` before its masses exist and
    /// crashes, so put-back with `control_box` is refused.
    pub fn control_box(&mut self, len: [f64; 3]) -> Result<(), String> {
        let b = self
            .pbc
            .as_mut()
            .ok_or("control_box needs a periodic box")?;
        if self.pbc_opts.put_solute || self.pbc_opts.put_solvent {
            return Err(
                "control_box with put_solute/solvent_back_in_box crashes Q main's qdyn \
                        (put_back_in_box before the molecule masses are allocated)"
                    .into(),
            );
        }
        b.len = len;
        Ok(())
    }

    /// `prep_coord` with a periodic restart file: the box lengths and centre
    /// are read, while `inv_boxl` keeps the topology's inverse.
    pub fn restart_box(&mut self, len: [f64; 3], center: [f64; 3]) {
        if let Some(b) = self.pbc.as_mut() {
            b.len = len;
            b.center = center;
        }
    }
}

/// Displacement cap per coordinate and force cap of Q's minimisation.
const MIN_MAX_DISP: f64 = 0.1;
const MIN_FMAX: f64 = 1000.0;

impl System {
    /// Q main's energy minimisation at the start of `md_run` (after the
    /// first `temperature`): steepest descent in two phases of at most
    /// `max_steps` `pot_energy` calls each, first bonded terms only (Q
    /// bonded terms included), then the full force field with lists built
    /// before the loop and rebuilt when `mod(iter, NBcycle) == 1`, iter > 1.
    /// NaN gradient components are zeroed (phase 2 also caps them at ±1000
    /// kcal/mol/Å); a phase stops when `sqrt(d·d/3N)` falls below the
    /// tolerance, otherwise each non-Q solute atom moves by
    /// `−step·d·winv`, capped at ±0.1 Å per coordinate. `observe` sees each
    /// call's positions, energies and raw gradient; Q's log lines are
    /// appended to `lines`. `pot_energy` runs at step 0, as in Q.
    pub fn minimize(
        &mut self,
        x: &mut [f64],
        m: &Minimize,
        mut observe: impl FnMut(&[f64], &Energies, &[f64]),
        lines: &mut Vec<String>,
    ) {
        use crate::fortran::{es_edit, f_edit, i_edit};
        let is_q: Vec<bool> = {
            let mut q = vec![false; self.natom];
            if let Some((qp, _)) = &self.q {
                for &a in &qp.iqseq {
                    q[a] = true;
                }
            }
            q
        };
        let nat3 = x.len();
        lines.push("Two-phase steepest descent energy minimization:".into());
        lines.push("  Phase 1: Bonded terms only (fixes geometric strain)".into());
        lines.push("  Phase 2: Full force field with force capping".into());
        lines.push("Q-atoms and solvent atoms are frozen during minimization.".into());
        lines.push(String::new());
        for phase in [1, 2] {
            lines.push(if phase == 1 {
                "--- Phase 1: Bonded-only minimization ---".into()
            } else {
                "--- Phase 2: Full force field minimization ---".into()
            });
            self.min_bonded_only = phase == 1;
            let alpha = m.step;
            if phase == 2 {
                self.make_pair_lists(x);
            }
            let mut last = Energies::default();
            for iter in 1..=m.max_steps {
                if phase == 2 && iter % self.nb_cycle == 1 && iter > 1 {
                    self.make_pair_lists(x);
                }
                let (e, mut d) = self.pot_energy(0, x);
                observe(x, &e, &d);
                for g in d.iter_mut() {
                    if g.is_nan() {
                        *g = 0.0;
                    } else if phase == 2 && *g > MIN_FMAX {
                        *g = MIN_FMAX;
                    } else if phase == 2 && *g < -MIN_FMAX {
                        *g = -MIN_FMAX;
                    }
                }
                let mut dot = 0.0;
                for g in &d {
                    dot += g * g;
                }
                let grms = (dot / nat3 as f64).sqrt();
                if iter % 500 == 1 || iter == 1 {
                    let (label, value) = if phase == 1 {
                        (": E_bonded = ", f_edit(14, 4, e.bond + e.angle + e.torsion))
                    } else {
                        (
                            ": E_total = ",
                            es_edit(14, 4, e.totals(&self.lambdas).potential),
                        )
                    };
                    lines.push(format!(
                        "Min step {}{label}{value}, RMS = {}, step = {}",
                        i_edit(6, iter as i64),
                        f_edit(10, 4, grms),
                        es_edit(8, 1, alpha)
                    ));
                }
                last = e;
                if grms < m.tolerance {
                    lines.push(format!(
                        "Phase {phase} converged at step {}, RMS force = {}",
                        i_edit(6, iter as i64),
                        f_edit(10, 4, grms)
                    ));
                    break;
                }
                for i in 0..self.nat_solute {
                    if is_q[i] {
                        continue;
                    }
                    let w = f64::from(self.shake.winv[i]);
                    for k in 3 * i..3 * i + 3 {
                        let dx = (-(alpha * d[k] * w)).clamp(-MIN_MAX_DISP, MIN_MAX_DISP);
                        x[k] += dx;
                    }
                }
            }
            if phase == 1 {
                lines.push(format!(
                    "Phase 1 final bonded energy: {}",
                    f_edit(14, 4, last.bond + last.angle + last.torsion)
                ));
            } else {
                lines.push(format!(
                    "Phase 2 final total energy:  {}",
                    es_edit(14, 4, last.totals(&self.lambdas).potential)
                ));
            }
            lines.push(String::new());
        }
        self.min_bonded_only = false;
    }
}

/// Q's `nmol`.
fn o_len(o: &PbcOptions) -> usize {
    o.istart_mol.len() - 1
}

/// `put_back_in_box` (see [`System::put_back_in_box`]).
fn put_back(b: &mut PbcBox, o: &PbcOptions, nat_solute: usize, natom: usize, x: &mut [f64]) {
    let mut boxc = [0.0; 3];
    if !o.rigid_box_center {
        let slutet = if nat_solute > 0 { nat_solute } else { natom };
        for i in 0..slutet {
            for k in 0..3 {
                boxc[k] += x[3 * i + k];
            }
        }
        boxc = boxc.map(|c| c / slutet as f64);
        b.center = boxc;
    } else {
        boxc = b.center;
    }
    let lo: [f64; 3] = std::array::from_fn(|k| boxc[k] - b.len[k] / 2.0);
    let hi: [f64; 3] = std::array::from_fn(|k| boxc[k] + b.len[k] / 2.0);
    let nmol = o.istart_mol.len() - 1;
    // Waters: solvent atoms over the size of the last molecule.
    let size = o.istart_mol[nmol] - o.istart_mol[nmol - 1];
    let nw = (natom - nat_solute) / size;
    let start = if o.put_solute { 0 } else { nmol - nw };
    let stop = if o.put_solvent { nmol } else { nmol - nw };
    for m in start..stop {
        let mut cm = [0.0; 3];
        for j in o.istart_mol[m]..o.istart_mol[m + 1] {
            for k in 0..3 {
                cm[k] += x[3 * j + k] * o.mass[j];
            }
        }
        for k in 0..3 {
            cm[k] *= o.mol_mass[m];
            let delta = if cm[k] > hi[k] {
                -b.len[k]
            } else if cm[k] < lo[k] {
                b.len[k]
            } else {
                continue;
            };
            for j in o.istart_mol[m]..o.istart_mol[m + 1] {
                x[3 * j + k] += delta;
            }
        }
    }
}
