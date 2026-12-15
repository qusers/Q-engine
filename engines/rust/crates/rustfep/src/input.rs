//! qdyn input files (`md.f90::initialize`, Q main `ebb00769`).
//!
//! The reader follows `initialize` statement by statement on top of
//! [`crate::prmfile`], so an input means the same to rustFEP as to Q. Kept
//! Q behaviour includes:
//! - keys are case-sensitive, so `polarisation` is ignored and only
//!   `polarization` counts;
//! - a real-valued key that is absent becomes 0 unless Q gives a default
//!   (e.g. `[solvent]` without `radius` gives `rwat_in = 0`);
//! - an invalid on/off value is an error only where Q checks it, and
//!   elsewhere leaves the setting false;
//! - only the first line of `[lambdas]` is read;
//! - unset intervals become -999999999;
//! - at most 20 `[trajectory_atoms]` rows are kept.
//!
//! **Legacy positional inputs** (`old_initialize`) are rejected. The
//! reference calls `prm_get_int_real8` after closing the keyword file, so
//! every such input stops with "Wrong input format" (verified with the
//! reference build; see specifications/readers.md).
//!
//! **Q `dev`'s constraint keys** (specifications/lincs-settle.md): with `[MD]
//! constraint_rules dev`, or without that key when any of
//! `constrain_solvent`, `constrain_solute`, `constrain_hydrogens` or
//! `constraint_algorithm` is present, the constraint keys are read as Q `dev`
//! `74f4739c` reads them (`shake_*` become aliases of `constrain_*`, held in
//! the same fields); otherwise as Q main.
//!
//! Values that Q leaves unset are `None`. The canonical dump writes them
//! as the oracle's sentinels (see `reference/q6/rustfep-input.patch`, not in
//! this repository; reference/PROVENANCE.md).

use crate::fortran::{self, Records};
use crate::prmfile::{PrmFile, first_int, first_real8, fstr};
use std::fmt::Write as _;

/// Q's internal time unit per fs: the default-`REAL` literal `0.020462`.
pub fn time_unit() -> f64 {
    f64::from(0.020462f32)
}

#[derive(Debug, Clone, PartialEq)]
pub struct SequenceRestraint {
    pub i: i32,
    pub j: i32,
    pub fk: f64,
    pub ih: i32,
    pub to_center: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AtomRestraint {
    pub i: i32,
    pub x: [f64; 3],
    pub fk: [f64; 3],
    pub ipsi: i32,
}

/// Distance restraint; atoms are numbers, or `residue:atom` text that is
/// resolved once the topology is read.
#[derive(Debug, Clone, PartialEq)]
pub enum DistanceAtoms {
    Numbers(i32, i32),
    Text(String, String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct DistanceRestraint {
    pub atoms: DistanceAtoms,
    pub d1: f64,
    pub d2: f64,
    pub fk: f64,
    pub ipsi: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AngleRestraint {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    /// Degrees, as read.
    pub ang: f64,
    pub fk: f64,
    pub ipsi: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WallRestraint {
    pub i: i32,
    pub j: i32,
    pub d: f64,
    pub fk: f64,
    pub a_morse: f64,
    pub d_morse: f64,
    pub ih: i32,
}

/// Whose constraint semantics apply (specifications/lincs-settle.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConstraintRules {
    /// Q main `ebb00769`: SHAKE only.
    #[default]
    Main,
    /// Q `dev` `74f4739c`: LINCS, SETTLE, strict SHAKE.
    Dev,
}

/// Q `dev`'s `constraint_algorithm` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConstraintAlgorithm {
    #[default]
    Shake,
    Settle,
    Lincs,
}

/// `[MD] thermostat`: Berendsen (Q's default). Langevin (#40) is rejected until landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Thermostat {
    #[default]
    Berendsen,
}

/// `[lambda_scaling]`: `scaling_parameter` (Q compares it with
/// `'sigmoidal'` exactly; anything else is linear) and `L_sigmoid`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LambdaScaling {
    pub scaling_parameter: String,
    pub l_sigmoid: f64,
    /// rustFEP key `q_compat on`: Q's work window (steps 2 to nsteps − 2)
    /// and its single-precision schedule, for bit-identity tests against
    /// unpatched Q only (docs/neq.md, repairs). Off by default.
    pub q_compat: bool,
}

impl LambdaScaling {
    pub fn sigmoidal(&self) -> bool {
        self.scaling_parameter == "sigmoidal"
    }
}

/// Settings after `initialize`, in Q's internal units (`dt`, `tau_t` in
/// internal time units; `pressure` in Q's internal pressure unit).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct QdynInput {
    pub periodic: bool,
    pub rigid_box_center: bool,
    pub constant_pressure: bool,
    pub max_vol_displ: Option<f64>,
    pub pressure_seed: Option<i32>,
    pub pressure: Option<f64>,
    pub control_box: bool,
    pub new_boxl: Option<[f64; 3]>,
    pub put_solvent_back_in_box: bool,
    pub put_solute_back_in_box: bool,
    pub nsteps: i32,
    pub dt: f64,
    pub temp0: f64,
    pub tau_t: f64,
    pub thermostat: Thermostat,
    /// `[MD] langevin_friction` / `langevin-friction` in 1/ps (default `1000 / bath_coupling`;
    /// parsed for QGPU config compatibility, unused under Berendsen).
    pub langevin_friction: f64,
    /// `[MD] langevin_seed` / `langevin-seed` (default `random_seed`, or 1 when absent;
    /// parsed for QGPU config compatibility, unused under Berendsen).
    pub langevin_seed: i32,
    pub separate_scaling: bool,
    /// Q's `excluded_thermostat` (lower case): `separate` (default),
    /// `none` or `legacy`. Q main also accepted `frozen`; Q dev `344d17cc`
    /// removed it and rejects it, as rustFEP does (specifications/fire-minimiser.md).
    pub excluded_thermostat: String,
    pub iseed: i32,
    pub tmaxw: f64,
    /// Whether `[MD] initial_temperature` (or `initial-temperature`) was explicitly given.
    pub has_initial_temperature: bool,
    /// `shake_*` (Q main) or `constrain_*` (Q `dev`) switches.
    pub shake_solvent: bool,
    pub shake_solute: bool,
    pub shake_hydrogens: bool,
    /// rustFEP's `[MD] constraint_rules`, or detected (see the module).
    pub constraint_rules: ConstraintRules,
    /// Q `dev`'s solvers (Q main: SHAKE for both).
    pub solute_constraint: ConstraintAlgorithm,
    pub solvent_constraint: ConstraintAlgorithm,
    pub use_lrf: bool,
    pub force_rms: bool,
    /// QGPU `[MD] hmr` (default `false`): solute hydrogen mass repartitioning.
    pub hmr: bool,
    /// QGPU `[MD] hmr_target_mass` / `hmr-target-mass` (amu; default 3.024).
    pub hmr_target_mass: f64,
    pub rcpp: f64,
    pub rcww: f64,
    pub rcpw: f64,
    pub rcq: f64,
    pub rc_lrf: Option<f64>,
    pub fk_pshell: Option<f64>,
    pub rexcl_i: Option<f64>,
    pub exclude_bonded: bool,
    pub rwat_in: Option<f64>,
    pub fk_wsphere: Option<f64>,
    pub dwmz: Option<f64>,
    pub awmz: Option<f64>,
    pub wpol_restr: bool,
    pub wpol_born: bool,
    pub fkwpol: Option<f64>,
    /// Q branch `feature/softcore-charge-changing` (`998f7498a4`),
    /// `[solvent] polarization_adaptation off`: frozen polarisation offsets.
    pub wpol_frozen: bool,
    /// `[solvent] polarization_zero_offsets on`: restart offsets set to zero.
    pub wpol_zero_offsets: bool,
    /// `[solvent] perstate_born_correction`, `born_dielectric` (default 80).
    pub perstate_born: bool,
    pub born_eps: Option<f64>,
    /// `[MD] foreign_hamiltonian_mode` and `[foreign_lambdas]` (target
    /// state-2 weights) of the same branch.
    pub foreign_mode: ForeignMode,
    pub foreign_lambdas: Vec<f64>,
    /// QGPU PR #144 REST2 scaling of the Q atoms (`[MD] rest_scale` in (0, 1],
    /// `None` = 1.0 off) and `[foreign_rest]` (one scale per `[foreign_lambdas]`
    /// entry; empty = all 1.0).
    pub rest_scale: Option<f64>,
    pub foreign_rest: Vec<f64>,
    pub nb_cycle: i32,
    pub iout_cycle: i32,
    pub itemp_cycle: i32,
    pub iene_cycle: i32,
    pub itrj_cycle: i32,
    pub ivolume_cycle: Option<i32>,
    /// Q main's `[MD] minimize` (`do_minimize`); the parameters are set only
    /// when it is on (`max_minimize_steps` 1000, `minimize_tolerance` 0.1,
    /// `minimize_step_size` 0.001 by default, as default-`REAL` literals).
    pub minimize: bool,
    /// rustFEP's `[MD] minimize_reset_polarisation` (default **on**; a
    /// deliberate deviation from Q, docs/watpol-minimize.md): clear the
    /// water-polarisation running averages after the steepest descent, so
    /// its force calls do not enter the first 100-step shell average (see
    /// `SphereRestraints::reset_polarisation_history`). `off` reproduces
    /// Q's defect and exists only for the bit-identity tests against
    /// unpatched Q.
    pub min_reset_wpol: bool,
    /// rustFEP's `[MD] lincs_reproject_restart` (default **off**; a deliberate
    /// deviation from Q `dev`): re-run
    /// `initialize_lincs_positions` (`1e-12` Gauss–Seidel projection) on a
    /// continuation restart even when the restart coordinates already satisfy
    /// LINCS's step tolerance (`1e-6`). `on` reproduces Q `dev`'s restart
    /// discontinuity and exists only for bit-identity tests against unpatched Q.
    pub lincs_reproject_restart: bool,
    pub max_min_steps: Option<i32>,
    pub min_tol: Option<f64>,
    pub min_step: Option<f64>,
    /// Q dev's `[MD] minimize_method` (`FIRE`, `SD` or `STEEPEST_DESCENT`,
    /// any case; read only with `minimize on`). When absent: FIRE under Q
    /// dev's constraint rules (Q dev's default), `None` under Q main's rules,
    /// where rustFEP runs Q main's steepest descent (specifications/fire-minimiser.md,
    /// docs/minimise-constraints.md).
    pub min_method: Option<MinMethod>,
    /// Q dev's `minimize_freeze_qatoms` (default off).
    pub min_freeze_qatoms: bool,
    /// Q dev's FIRE settings, read only with `minimize_method FIRE`:
    /// `fire_dt_start` (fs, 0.1), `fire_dt_max` (fs, 1.0), `fire_nmin` (5),
    /// `fire_maxmove` (Å, 0.1), `fire_list_skin` (Å, 0.1).
    pub fire_dt_start: f64,
    pub fire_dt_max: f64,
    pub fire_nmin: i64,
    pub fire_maxmove: f64,
    pub fire_list_skin: f64,
    /// Q main's `[lambda_scaling]` (non-equilibrium switching); `None`
    /// without the section (`equilibrium_simulation`).
    pub lambda_scaling: Option<LambdaScaling>,
    pub trajectory_mask: Vec<String>,
    pub top_file: String,
    pub restart: bool,
    pub restart_file: Option<String>,
    pub xfin_file: String,
    pub trj_file: Option<String>,
    pub ene_file: Option<String>,
    /// Empty when absent, as in Q.
    pub fep_file: String,
    pub implicit_rstr_from_file: bool,
    pub exrstr_file: Option<String>,
    pub lambdas: Vec<f64>,
    pub sequence_restraints: Vec<SequenceRestraint>,
    pub atom_restraints: Vec<AtomRestraint>,
    pub distance_restraints: Vec<DistanceRestraint>,
    pub angle_restraints: Vec<AngleRestraint>,
    /// `None` for periodic systems (not read).
    pub wall_restraints: Option<Vec<WallRestraint>>,
}

/// `foreign_hamiltonian_mode`: correction-only work (default), direct
/// target-Hamiltonian re-evaluation, or both with a framewise check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ForeignMode {
    #[default]
    Correction,
    Direct,
    Validate,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InputError(pub String);

/// The minimiser of `[MD] minimize on` (Q dev's `minimize_method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinMethod {
    /// Q main's two-phase steepest descent (`md::Minimize`).
    SteepestDescent,
    /// Q dev's FIRE (`md::Fire`).
    Fire,
}

impl std::fmt::Display for InputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid qdyn input: {}", self.0)
    }
}

impl std::error::Error for InputError {}

type R<T> = Result<T, InputError>;

fn err<T>(m: impl Into<String>) -> R<T> {
    Err(InputError(m.into()))
}

const UNSET_CYCLE: i32 = -999_999_999;
/// `shell_default = 0.85`: a default-`REAL` literal stored in `real(8)`.
const SHELL_DEFAULT: f64 = 0.85f32 as f64;
const MAX_MASK_ROWS: usize = 20;
const MAX_STATES: usize = 10;

/// `prm_get_logical_by_key` with a default; an invalid value is an error
/// only when Q checks the result (`checked`), and otherwise leaves the
/// setting false (Q's initial value).
fn flag(prm: &mut PrmFile, key: &str, default: bool, checked: bool) -> R<bool> {
    match prm.logical_by_key(key) {
        Ok(Some(v)) => Ok(v),
        Ok(None) => Ok(default),
        Err(()) if checked => err(format!("{key} must be on or off")),
        Err(()) => Ok(false),
    }
}

fn int4(s: &str) -> Option<i32> {
    fortran::int_kind(s, 4).ok()
}

/// Internal list-directed read of a restraint line (`character(80)`).
fn line_values(prm: &mut PrmFile, n: usize, what: &str) -> R<Vec<String>> {
    let text = fstr(&prm.get_line().unwrap_or_default(), 80);
    Records::single(&text)
        .list_exact(n)
        .map_err(|_| InputError(format!("invalid {what} restraint data")))
}

fn real(s: &str, what: &str) -> R<f64> {
    fortran::real8(s).map_err(|_| InputError(format!("invalid {what} restraint data")))
}

fn int_of(s: &str, bytes: u32, what: &str) -> R<i32> {
    fortran::int_kind(s, bytes).map_err(|_| InputError(format!("invalid {what} restraint data")))
}

/// Parse a qdyn input file's text as `initialize` does.
pub fn parse(text: &str) -> R<QdynInput> {
    let mut prm = match PrmFile::open(text) {
        Some(p) => p,
        None => {
            return err(
                "Wrong input format (legacy positional inputs are not readable by the reference qdyn)",
            );
        }
    };
    let mut q = QdynInput::default();

    if prm.find_section("PBC") {
        q.periodic = true;
        q.rigid_box_center = flag(&mut prm, "rigid_box_center", false, true)?;
        q.constant_pressure = flag(&mut prm, "constant_pressure", false, true)?;
        if q.constant_pressure {
            q.max_vol_displ = Some(prm.real8_by_key("max_volume_displ").ok_or_else(|| {
                InputError("maximum volume displacement not specified (section PBC)".into())
            })?);
            q.pressure_seed = Some(
                prm.integer_by_key("pressure_seed")
                    .map_or(3781, |v| v as i32),
            );
            let p = prm.real8_by_key("pressure").unwrap_or(1.0);
            q.pressure = Some(p * f64::from(1.43836e-5f32));
        } else if let Some(line) = line_by_key(&mut prm, "control_box") {
            let v = Records::single(&fstr(&line, 80))
                .list_exact(3)
                .map_err(|_| InputError("invalid control_box".into()))?;
            let b = v
                .iter()
                .map(|s| fortran::real8(s))
                .collect::<Result<Vec<_>, _>>();
            let b = b.map_err(|_| InputError("invalid control_box".into()))?;
            q.control_box = true;
            q.new_boxl = Some([b[0], b[1], b[2]]);
        }
        q.put_solvent_back_in_box = prm
            .logical_by_key("put_solvent_back_in_box")
            .ok()
            .flatten()
            .unwrap_or(false);
        q.put_solute_back_in_box = prm
            .logical_by_key("put_solute_back_in_box")
            .ok()
            .flatten()
            .unwrap_or(false);
    }

    // Optional [lambda_scaling] section: non-equilibrium switching.
    if prm.find_section("lambda_scaling") {
        q.lambda_scaling = Some(LambdaScaling {
            scaling_parameter: prm
                .string_by_key("scaling_parameter", 80)
                .unwrap_or_else(|| "sigmoidal".into()),
            l_sigmoid: prm.real8_by_key("L_sigmoid").unwrap_or(8.0),
            q_compat: prm.string_by_key("q_compat", 80).is_some_and(|v| {
                matches!(v.to_ascii_lowercase().as_str(), "on" | "yes" | "true" | "1")
            }),
        });
    }

    if !prm.find_section("md") {
        return err(
            "Wrong input format (no [MD] section; legacy positional inputs are not readable by the reference qdyn)",
        );
    }
    let mut need_restart = false;
    q.nsteps =
        prm.integer_by_key("steps")
            .ok_or_else(|| InputError("steps not specified (section MD)".into()))? as i32;
    let stepsize = prm
        .real8_by_key("stepsize")
        .ok_or_else(|| InputError("stepsize not specified (section MD)".into()))?;
    q.dt = time_unit() * stepsize;
    q.temp0 = prm
        .real8_by_key("temperature")
        .ok_or_else(|| InputError("temperature not specified (section MD)".into()))?;
    let bath_coupling =
        either_real8_by_key(&mut prm, "bath_coupling", "bath-coupling")?.unwrap_or(10.0);
    q.tau_t = time_unit() * bath_coupling;
    if q.temp0 <= 0.0 {
        return err("no dynamics at zero temperature");
    }
    if q.tau_t < q.dt {
        return err("tau_t must be >= stepsize");
    }
    if let Some(t) = prm.string_by_key("thermostat", 80) {
        q.thermostat = match t.trim().to_ascii_lowercase().as_str() {
            "berendsen" => Thermostat::Berendsen,
            "langevin" => {
                return err("thermostat 'langevin' is not yet enabled on main (tracked in PR #40)");
            }
            other => {
                return err(format!(
                    "thermostat must be berendsen or langevin, not '{other}'"
                ));
            }
        };
    }
    if let Some(v) = either_string_by_key(&mut prm, "langevin_friction", "langevin-friction")? {
        let Some(f) = first_real8(&v).filter(|f| f.is_finite() && *f > 0.0) else {
            return err(format!("invalid langevin_friction: {v}"));
        };
        q.langevin_friction = f;
    } else {
        q.langevin_friction = 1000.0 / bath_coupling;
    }
    q.separate_scaling = either_flag(
        &mut prm,
        "separate_scaling",
        "separate-scaling",
        false,
        false,
    )?;
    // character(len=16), lower-cased (`locase`).
    q.excluded_thermostat = prm
        .string_by_key("excluded_thermostat", 16)
        .unwrap_or_else(|| "separate".into())
        .to_ascii_lowercase();
    if !matches!(
        q.excluded_thermostat.as_str(),
        "separate" | "none" | "legacy"
    ) {
        return err("excluded_thermostat must be separate, none or legacy");
    }
    if let Some(mode) = prm.string_by_key("foreign_hamiltonian_mode", 200) {
        q.foreign_mode = match mode.trim().to_ascii_uppercase().as_str() {
            "CORRECTION" => ForeignMode::Correction,
            "DIRECT" => ForeignMode::Direct,
            "VALIDATE" => ForeignMode::Validate,
            m => return err(format!("unknown foreign_hamiltonian_mode: {m}")),
        };
    }
    if let Some(v) = either_string_by_key(&mut prm, "rest_scale", "rest-scale")? {
        let s = first_real8(&v)
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
            .ok_or_else(|| InputError("rest_scale must be in (0, 1]".into()))?;
        q.rest_scale = Some(s);
    }
    let raw_seed =
        either_integer_by_key(&mut prm, "random_seed", "random-seed")?.map_or(1, |v| v as i32);
    q.iseed = raw_seed;
    if let Some(v) = either_string_by_key(&mut prm, "langevin_seed", "langevin-seed")? {
        let Some(s) = first_int(&v) else {
            return err(format!("invalid langevin_seed: {v}"));
        };
        q.langevin_seed = s as i32;
    } else {
        q.langevin_seed = raw_seed;
    }
    match either_real8_by_key(&mut prm, "initial_temperature", "initial-temperature")? {
        Some(t) => {
            q.tmaxw = t;
            q.has_initial_temperature = true;
        }
        None => {
            q.tmaxw = 0.0;
            q.has_initial_temperature = false;
            q.iseed = 0;
            need_restart = true;
        }
    }
    q.constraint_rules = constraint_rules(&mut prm)?;
    if q.constraint_rules == ConstraintRules::Dev {
        dev_constraints(&mut prm, &mut q)?;
        if q.excluded_thermostat == "frozen" {
            return err(
                "excluded_thermostat must be separate, none or legacy (Q dev constraint rules)",
            );
        }
    } else {
        q.shake_solvent = either_flag(&mut prm, "shake_solvent", "shake-solvent", true, true)?;
        q.shake_solute = either_flag(&mut prm, "shake_solute", "shake-solute", false, true)?;
        q.shake_hydrogens =
            either_flag(&mut prm, "shake_hydrogens", "shake-hydrogens", false, true)?;
    }
    q.use_lrf = flag(&mut prm, "lrf", false, false)?;
    q.force_rms = flag(&mut prm, "force_rms", false, false)?;
    q.hmr = hmr_flag(&mut prm)?;
    q.hmr_target_mass = hmr_target_mass(&mut prm)?;
    q.minimize = flag(&mut prm, "minimize", false, false)?;
    q.min_reset_wpol = flag(&mut prm, "minimize_reset_polarisation", true, true)?;
    q.lincs_reproject_restart = flag(&mut prm, "lincs_reproject_restart", false, true)?;
    // `fire_corrected` was an opt-in key of an unmerged rustFEP branch. FIRE
    // now always uses the corrected projection (defects D1-D3 of
    // specifications/fire-minimiser.md), so the key is rejected rather than
    // silently ignored.
    if prm.string_by_key("fire_corrected", 80).is_some() {
        return err(
            "fire_corrected was removed: minimize_method FIRE always uses exact \
             constraint projection",
        );
    }
    if q.minimize {
        q.max_min_steps = Some(
            prm.integer_by_key("max_minimize_steps")
                .map_or(1000, |v| v as i32),
        );
        // Default-REAL literals (`min_tol = 0.1`, `min_step = 0.001`).
        q.min_tol = Some(
            prm.real8_by_key("minimize_tolerance")
                .unwrap_or(f64::from(0.1f32)),
        );
        q.min_step = Some(
            prm.real8_by_key("minimize_step_size")
                .unwrap_or(f64::from(0.001f32)),
        );
        // Q dev (74f4739c2a): minimiser selection and FIRE settings.
        if let Some(s) = prm.string_by_key("minimize_method", 80) {
            q.min_method = Some(match s.trim_end().to_ascii_uppercase().as_str() {
                "FIRE" => MinMethod::Fire,
                "SD" | "STEEPEST_DESCENT" => MinMethod::SteepestDescent,
                other => return err(format!("unknown minimize_method: {other}")),
            });
        } else if q.constraint_rules == ConstraintRules::Dev {
            // Q dev's default minimiser (docs/minimise-constraints.md,
            // decision 1); under Q main's rules the default stays Q main's
            // steepest descent.
            q.min_method = Some(MinMethod::Fire);
        }
        q.min_freeze_qatoms = flag(&mut prm, "minimize_freeze_qatoms", false, false)?;
        if q.min_method == Some(MinMethod::Fire) {
            q.fire_dt_start = prm.real8_by_key("fire_dt_start").unwrap_or(0.1);
            q.fire_dt_max = prm.real8_by_key("fire_dt_max").unwrap_or(1.0);
            q.fire_nmin = prm.integer_by_key("fire_nmin").unwrap_or(5);
            q.fire_maxmove = prm.real8_by_key("fire_maxmove").unwrap_or(0.1);
            q.fire_list_skin = prm.real8_by_key("fire_list_skin").unwrap_or(0.1);
        }
    }

    let has_cut_dash = prm.find_section("cut-offs");
    let has_cut_under = prm.find_section("cut_offs");
    if has_cut_dash && has_cut_under {
        return err("specify only [cut-offs], not also [cut_offs]");
    }
    let has_cut = if has_cut_dash {
        prm.find_section("cut-offs")
    } else if has_cut_under {
        prm.find_section("cut_offs")
    } else {
        false
    };
    if !has_cut {
        (q.rcpp, q.rcww, q.rcpw, q.rcq, q.rc_lrf) = (10.0, 10.0, 10.0, 99.0, Some(99.0));
    } else {
        q.rcpp = either_real8_by_key(&mut prm, "solute_solute", "solute-solute")?.unwrap_or(10.0);
        q.rcww =
            either_real8_by_key(&mut prm, "solvent_solvent", "solvent-solvent")?.unwrap_or(10.0);
        q.rcpw = either_real8_by_key(&mut prm, "solute_solvent", "solute-solvent")?.unwrap_or(10.0);
        q.rcq = either_real8_by_key(&mut prm, "q_atom", "q-atom")?.unwrap_or(99.0);
        if q.use_lrf {
            let rc = prm.real8_by_key("lrf").unwrap_or(99.0);
            if rc < q.rcpp || rc < q.rcpw || rc < q.rcww {
                return err("LRF cut-off must not be smaller than solute or solvent cut-offs");
            }
            q.rc_lrf = Some(rc);
        }
    }

    if !q.periodic {
        if !prm.find_section("sphere") {
            q.fk_pshell = Some(10.0);
            q.rexcl_i = Some(SHELL_DEFAULT);
        } else {
            let shell = either_real8_by_key(&mut prm, "shell_radius", "shell-radius")?;
            if let Some(r) = shell
                && r < 0.0
            {
                return err("inner radius of restrained shell must be >= 0");
            }
            q.rexcl_i = Some(shell.unwrap_or(SHELL_DEFAULT));
            q.fk_pshell =
                Some(either_real8_by_key(&mut prm, "shell_force", "shell-force")?.unwrap_or(10.0));
            q.exclude_bonded =
                either_flag(&mut prm, "exclude_bonded", "exclude-bonded", false, false)?;
        }
        if prm.find_section("solvent") || prm.find_section("water") {
            q.rwat_in = Some(prm.real8_by_key("radius").unwrap_or(0.0));
            q.fk_wsphere = Some(
                either_real8_by_key(&mut prm, "radial_force", "radial-force")?.unwrap_or(-1.0),
            );
            q.wpol_restr = flag(&mut prm, "polarization", true, false)?;
            let born_default = q.wpol_restr;
            let has_cc_u = line_by_key(&mut prm, "charge_correction").is_some();
            let has_cc_h = line_by_key(&mut prm, "charge-correction").is_some();
            if has_cc_u && has_cc_h {
                return err("specify only charge_correction, not also charge-correction");
            }
            let cc_key = if has_cc_h {
                "charge-correction"
            } else {
                "charge_correction"
            };
            q.wpol_born = match prm.logical_by_key(cc_key) {
                Ok(Some(v)) => v,
                Ok(None) => born_default,
                Err(()) => false,
            };
            if q.wpol_born && !q.wpol_restr {
                return err("charge_correction on requires polarization on (section solvent)");
            }
            q.wpol_frozen = !flag(&mut prm, "polarization_adaptation", true, true)?;
            q.wpol_zero_offsets = flag(&mut prm, "polarization_zero_offsets", false, true)?;
            if q.wpol_zero_offsets && !q.wpol_frozen {
                return err("polarization_zero_offsets on requires polarization_adaptation off");
            }
            if q.wpol_zero_offsets && !q.wpol_restr {
                return err("polarization_zero_offsets on requires polarization on");
            }
            q.perstate_born = flag(&mut prm, "perstate_born_correction", false, false)?;
            let eps = prm.real8_by_key("born_dielectric").unwrap_or(80.0);
            q.born_eps = Some(eps);
            if q.perstate_born && eps <= 1.0 {
                return err("born_dielectric must be > 1 for perstate_born_correction");
            }
            let pf_us = prm.real8_by_key("polarization_force");
            let pf_dash =
                either_real8_by_key(&mut prm, "polarization-force", "polarisation-force")?;
            q.fkwpol = Some(match (pf_us, pf_dash) {
                (Some(_), Some(_)) => {
                    return err("specify only polarization_force, not also polarization-force");
                }
                (Some(v), None) | (None, Some(v)) => v,
                (None, None) => -1.0,
            });
            q.dwmz = Some(prm.real8_by_key("morse_depth").unwrap_or(-1.0));
            q.awmz = Some(prm.real8_by_key("morse_width").unwrap_or(-1.0));
        } else {
            (q.fk_wsphere, q.dwmz, q.awmz, q.fkwpol) =
                (Some(-1.0), Some(-1.0), Some(-1.0), Some(-1.0));
            (q.wpol_restr, q.wpol_born) = (true, true);
        }
    }

    if !prm.find_section("intervals") {
        (
            q.nb_cycle,
            q.iout_cycle,
            q.itemp_cycle,
            q.iene_cycle,
            q.itrj_cycle,
        ) = (10, 10, 10, 0, 0);
        q.ivolume_cycle = Some(10);
    } else {
        q.nb_cycle =
            either_integer_by_key(&mut prm, "non_bond", "non-bond")?.map_or(10, |v| v as i32);
        q.iout_cycle = prm.integer_by_key("output").map_or(10, |v| v as i32);
        q.itemp_cycle = prm.integer_by_key("temperature").map_or(10, |v| v as i32);
        q.iene_cycle = prm.integer_by_key("energy").map_or(0, |v| v as i32);
        q.itrj_cycle = prm.integer_by_key("trajectory").map_or(0, |v| v as i32);
        if q.constant_pressure {
            q.ivolume_cycle = Some(prm.integer_by_key("volume_change").map_or(10, |v| v as i32));
        }
    }
    for cycle in [
        &mut q.iout_cycle,
        &mut q.itemp_cycle,
        &mut q.itrj_cycle,
        &mut q.iene_cycle,
    ] {
        if *cycle <= 0 {
            *cycle = UNSET_CYCLE;
        }
    }

    let mask_rows = either_section_count(&mut prm, "trajectory_atoms", "trajectory-atoms")?;
    if q.itrj_cycle > 0 {
        if mask_rows == 0 {
            q.trajectory_mask.push("all".into());
        } else {
            for _ in 0..mask_rows {
                let row = fstr(&prm.get_line().unwrap_or_default(), 80);
                if q.trajectory_mask.len() < MAX_MASK_ROWS {
                    q.trajectory_mask.push(row);
                }
            }
        }
    }

    if !prm.find_section("files") {
        return err("files section not found");
    }
    q.top_file = prm
        .string_by_key("topology", 200)
        .ok_or_else(|| InputError("topology not specified (section files)".into()))?;
    q.restart_file = prm.string_by_key("restart", 200);
    q.restart = q.restart_file.is_some();
    if !q.restart && need_restart {
        return err("restart file required when initial temperature is not given");
    }
    if !q.restart && q.iseed == 0 {
        return err("need a random number seed to generate initial velocities");
    }
    q.xfin_file = prm
        .string_by_key("final", 200)
        .ok_or_else(|| InputError("final coordinate file not specified (section files)".into()))?;
    q.trj_file = prm.string_by_key("trajectory", 200);
    match (&q.trj_file, q.itrj_cycle > 0) {
        (None, true) => return err("trajectory file name required to write trajectory"),
        (Some(_), false) => return err("trajectory file given but no output interval"),
        _ => {}
    }
    q.ene_file = prm.string_by_key("energy", 200);
    match (&q.ene_file, q.iene_cycle > 0) {
        (None, true) => return err("energy file name required to write energies"),
        (Some(_), false) => return err("energy file given but no energy interval"),
        _ => {}
    }
    q.fep_file = prm.string_by_key("fep", 200).unwrap_or_default();
    q.exrstr_file = prm.string_by_key("restraint", 200);
    q.implicit_rstr_from_file = q.exrstr_file.is_some();

    if prm.find_section("lambdas") {
        // `prm_get_field`: the fields of the section's first line only.
        if let Some(line) = prm.get_line() {
            for field in line.split([' ', '\t']).filter(|f| !f.is_empty()) {
                if q.lambdas.len() == MAX_STATES {
                    return err("too many lambda values");
                }
                q.lambdas.push(
                    first_real8(&fstr(field, 80))
                        .ok_or_else(|| InputError("invalid lambda value".into()))?,
                );
            }
        }
    }
    if q.lambdas.is_empty() && !q.fep_file.is_empty() {
        q.lambdas.push(1.0);
    }
    if !q.lambdas.is_empty() && q.fep_file.is_empty() {
        return err("FEP file required to use lambdas");
    }
    let n_foreign = either_section_count(&mut prm, "foreign_lambdas", "foreign-lambdas")?;
    if n_foreign > 0 {
        for _ in 0..n_foreign {
            let line = fstr(&prm.get_line().unwrap_or_default(), 200);
            let tokens: Vec<&str> = line.split([' ', '\t']).filter(|f| !f.is_empty()).collect();
            if tokens.is_empty() {
                let idx = q.foreign_lambdas.len() + 1;
                return err(format!("invalid [foreign_lambdas] entry {idx}"));
            }
            for tok in tokens {
                let idx = q.foreign_lambdas.len() + 1;
                let v = fortran::real8(tok)
                    .ok()
                    .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    .ok_or_else(|| InputError(format!("invalid [foreign_lambdas] entry {idx}")))?;
                q.foreign_lambdas.push(v);
            }
        }
    }
    let n_foreign_rest = either_section_count(&mut prm, "foreign_rest", "foreign-rest")?;
    if n_foreign_rest > 0 {
        for _ in 0..n_foreign_rest {
            let line = fstr(&prm.get_line().unwrap_or_default(), 200);
            let tokens: Vec<&str> = line.split([' ', '\t']).filter(|f| !f.is_empty()).collect();
            if tokens.is_empty() {
                let idx = q.foreign_rest.len() + 1;
                return err(format!("invalid [foreign_rest] entry {idx}"));
            }
            for tok in tokens {
                let idx = q.foreign_rest.len() + 1;
                let v = fortran::real8(tok)
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
                    .ok_or_else(|| InputError(format!("invalid [foreign_rest] entry {idx}")))?;
                q.foreign_rest.push(v);
            }
        }
        if q.foreign_rest.len() != q.foreign_lambdas.len() {
            return err("foreign_rest must have one value per [foreign_lambdas] entry");
        }
    }
    for (i, &lam) in q.foreign_lambdas.iter().enumerate() {
        let rest = q.foreign_rest.get(i).copied().unwrap_or(1.0);
        if (0..i).any(|j| {
            (q.foreign_lambdas[j] - lam).abs() < 1.0e-12
                && (q.foreign_rest.get(j).copied().unwrap_or(1.0) - rest).abs() < 1.0e-12
        }) {
            return err(format!("duplicate [foreign_lambdas] entry {}", i + 1));
        }
    }

    for _ in 0..either_section_count(&mut prm, "sequence_restraints", "sequence-restraints")? {
        // `read(text, *, end=, err=) rstseq(i)` with to_center preset to 0:
        // i, j, fk and ih must be readable (Q would otherwise keep undefined
        // values); a missing or unreadable to_center stays 0.
        let text = fstr(&prm.get_line().unwrap_or_default(), 80);
        let v = Records::single(&text).list_upto(5).unwrap_or_default();
        let get = |k: usize| v.get(k).map(String::as_str).unwrap_or("");
        let (Some(i), Some(j), Ok(fk), Ok(ih)) = (
            int4(get(0)),
            int4(get(1)),
            fortran::real8(get(2)),
            fortran::int_kind(get(3), 2),
        ) else {
            return err(format!("incomplete sequence restraint {text:?}"));
        };
        let to_center = v.get(4).and_then(|s| int4(s)).unwrap_or(0);
        q.sequence_restraints.push(SequenceRestraint {
            i,
            j,
            fk,
            ih,
            to_center,
        });
    }
    for _ in 0..either_section_count(&mut prm, "atom_restraints", "atom-restraints")? {
        let v = line_values(&mut prm, 8, "atom")?;
        q.atom_restraints.push(AtomRestraint {
            i: int_of(&v[0], 4, "atom")?,
            x: [
                real(&v[1], "atom")?,
                real(&v[2], "atom")?,
                real(&v[3], "atom")?,
            ],
            fk: [
                real(&v[4], "atom")?,
                real(&v[5], "atom")?,
                real(&v[6], "atom")?,
            ],
            ipsi: int_of(&v[7], 2, "atom")?,
        });
    }
    for _ in 0..either_section_count(&mut prm, "distance_restraints", "distance-restraints")? {
        let text = fstr(&prm.get_line().unwrap_or_default(), 80);
        let v = Records::single(&text)
            .list_exact(6)
            .map_err(|_| InputError("invalid distance restraint data".into()))?;
        let atoms = if text.contains(':') {
            DistanceAtoms::Text(fstr(&v[0], 20), fstr(&v[1], 20))
        } else {
            DistanceAtoms::Numbers(int_of(&v[0], 4, "distance")?, int_of(&v[1], 4, "distance")?)
        };
        q.distance_restraints.push(DistanceRestraint {
            atoms,
            d1: real(&v[2], "distance")?,
            d2: real(&v[3], "distance")?,
            fk: real(&v[4], "distance")?,
            ipsi: int_of(&v[5], 2, "distance")?,
        });
    }
    for _ in 0..either_section_count(&mut prm, "angle_restraints", "angle-restraints")? {
        let v = line_values(&mut prm, 6, "angle")?;
        q.angle_restraints.push(AngleRestraint {
            i: int_of(&v[0], 4, "angle")?,
            j: int_of(&v[1], 4, "angle")?,
            k: int_of(&v[2], 4, "angle")?,
            ang: real(&v[3], "angle")?,
            fk: real(&v[4], "angle")?,
            ipsi: int_of(&v[5], 2, "angle")?,
        });
    }
    if !q.periodic {
        let mut walls = Vec::new();
        for _ in 0..either_section_count(&mut prm, "wall_restraints", "wall-restraints")? {
            let v = line_values(&mut prm, 7, "wall")?;
            walls.push(WallRestraint {
                i: int_of(&v[0], 4, "wall")?,
                j: int_of(&v[1], 4, "wall")?,
                d: real(&v[2], "wall")?,
                fk: real(&v[3], "wall")?,
                a_morse: real(&v[4], "wall")?,
                d_morse: real(&v[5], "wall")?,
                ih: int_of(&v[6], 2, "wall")?,
            });
        }
        q.wall_restraints = Some(walls);
    }
    Ok(q)
}

/// Keys that only Q `dev` knows (their presence selects `dev` rules).
const DEV_KEYS: [&str; 8] = [
    "constrain_solvent",
    "constrain-solvent",
    "constrain_solute",
    "constrain-solute",
    "constrain_hydrogens",
    "constrain-hydrogens",
    "constraint_algorithm",
    "constraint-algorithm",
];

/// rustFEP's `[MD] constraint_rules main|dev`, or `dev` when a key of
/// [`DEV_KEYS`] is present.
fn constraint_rules(prm: &mut PrmFile) -> R<ConstraintRules> {
    let dev_key = DEV_KEYS.iter().find(|k| line_by_key(prm, k).is_some());
    match either_line_by_key(prm, "constraint_rules", "constraint-rules")? {
        None => Ok(if dev_key.is_some() {
            ConstraintRules::Dev
        } else {
            ConstraintRules::Main
        }),
        Some(v) => match v
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str()
        {
            "dev" => Ok(ConstraintRules::Dev),
            "main" => match dev_key {
                Some(k) => err(format!("{k} is a Q dev key; it needs constraint_rules dev")),
                None => Ok(ConstraintRules::Main),
            },
            _ => err("constraint_rules must be main or dev"),
        },
    }
}

/// Q `dev`'s constraint keys (`initialize`): `constrain_*` with the legacy
/// `shake_*` spellings as aliases, and `constraint_algorithm` (both
/// underscore and QGPU hyphen spellings).
fn dev_constraints(prm: &mut PrmFile, q: &mut QdynInput) -> R<()> {
    let mut legacy = false;
    let mut switch = |prm: &mut PrmFile, part: &str, default: bool| -> R<bool> {
        let new_u = format!("constrain_{part}");
        let new_h = format!("constrain-{part}");
        let old_u = format!("shake_{part}");
        let old_h = format!("shake-{part}");
        let has_new_u = line_by_key(prm, &new_u).is_some();
        let has_new_h = line_by_key(prm, &new_h).is_some();
        let has_old_u = line_by_key(prm, &old_u).is_some();
        let has_old_h = line_by_key(prm, &old_h).is_some();
        if has_new_u && has_new_h {
            return err(format!("specify only {new_u}, not also {new_h}"));
        }
        if has_old_u && has_old_h {
            return err(format!("specify only {old_u}, not also {old_h}"));
        }
        let has_new = has_new_u || has_new_h;
        let has_old = has_old_u || has_old_h;
        if has_new && has_old {
            return err(format!("specify only {new_u}, not also {old_u}"));
        }
        let key = if has_new_u {
            new_u
        } else if has_new_h {
            new_h
        } else if has_old_u {
            legacy = true;
            old_u
        } else if has_old_h {
            legacy = true;
            old_h
        } else {
            return Ok(default);
        };
        match prm.logical_by_key(&key) {
            Ok(Some(v)) => Ok(v),
            _ => err(format!("{key} must be on or off")),
        }
    };
    q.shake_solvent = switch(prm, "solvent", true)?;
    q.shake_solute = switch(prm, "solute", false)?;
    q.shake_hydrogens = switch(prm, "hydrogens", false)?;
    let name = |w: &str| crate::prmfile::upcase(&w.chars().take(16).collect::<String>());
    let (solute, solvent) =
        match either_line_by_key(prm, "constraint_algorithm", "constraint-algorithm")? {
            Some(line) => {
                // read(instring, *) into two character(16), then upcase.
                let words = Records::single(&fstr(&line, 80))
                    .list_exact(2)
                    .map_err(|_| {
                        InputError(
                            "constraint_algorithm requires solute and solvent methods".into(),
                        )
                    })?;
                (name(&words[0]), name(&words[1]))
            }
            None if legacy => ("SHAKE".to_string(), "SHAKE".to_string()),
            None => ("LINCS".to_string(), "SETTLE".to_string()),
        };
    q.solute_constraint = match solute.trim_end() {
        "SHAKE" => ConstraintAlgorithm::Shake,
        "LINCS" => ConstraintAlgorithm::Lincs,
        s => return err(format!("unsupported solute constraint algorithm: {s}")),
    };
    q.solvent_constraint = match solvent.trim_end() {
        "SHAKE" => ConstraintAlgorithm::Shake,
        "SETTLE" => ConstraintAlgorithm::Settle,
        "LINCS" => ConstraintAlgorithm::Lincs,
        s => return err(format!("unsupported solvent constraint algorithm: {s}")),
    };
    Ok(())
}

/// Read an optional key accepting both Q-style underscore and QGPU-style hyphen spellings.
fn either_string_by_key(prm: &mut PrmFile, underscore: &str, hyphen: &str) -> R<Option<String>> {
    let a = prm.string_by_key(underscore, 80);
    let b = prm.string_by_key(hyphen, 80);
    match (a, b) {
        (Some(_), Some(_)) => err(format!("specify only {underscore}, not also {hyphen}")),
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

fn either_real8_by_key(prm: &mut PrmFile, underscore: &str, hyphen: &str) -> R<Option<f64>> {
    let a = prm.real8_by_key(underscore);
    let b = prm.real8_by_key(hyphen);
    match (a, b) {
        (Some(_), Some(_)) => err(format!("specify only {underscore}, not also {hyphen}")),
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

fn either_integer_by_key(prm: &mut PrmFile, underscore: &str, hyphen: &str) -> R<Option<i64>> {
    let a = prm.integer_by_key(underscore);
    let b = prm.integer_by_key(hyphen);
    match (a, b) {
        (Some(_), Some(_)) => err(format!("specify only {underscore}, not also {hyphen}")),
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

fn either_flag(
    prm: &mut PrmFile,
    underscore: &str,
    hyphen: &str,
    default: bool,
    checked: bool,
) -> R<bool> {
    let has_u = line_by_key(prm, underscore).is_some();
    let has_h = line_by_key(prm, hyphen).is_some();
    if has_u && has_h {
        return err(format!("specify only {underscore}, not also {hyphen}"));
    }
    if has_h {
        flag(prm, hyphen, default, checked)
    } else {
        flag(prm, underscore, default, checked)
    }
}

fn either_line_by_key(prm: &mut PrmFile, underscore: &str, hyphen: &str) -> R<Option<String>> {
    let a = line_by_key(prm, underscore);
    let b = line_by_key(prm, hyphen);
    match (a, b) {
        (Some(_), Some(_)) => err(format!("specify only {underscore}, not also {hyphen}")),
        (Some(v), None) | (None, Some(v)) => Ok(Some(v)),
        (None, None) => Ok(None),
    }
}

fn either_section_count(prm: &mut PrmFile, underscore: &str, hyphen: &str) -> R<usize> {
    let has_u = prm.find_section(underscore);
    let has_h = prm.find_section(hyphen);
    if has_u && has_h {
        return err(format!("specify only [{underscore}], not also [{hyphen}]"));
    }
    if has_u {
        Ok(prm.count(underscore))
    } else if has_h {
        Ok(prm.count(hyphen))
    } else {
        Ok(0)
    }
}

/// `[MD] hmr`: accepts Q (`on`/`off`/`1`/`0`) and QGPU (`true`/`false`/`yes`/`no`)
/// values (case-insensitive); defaults to `false`.
fn hmr_flag(prm: &mut PrmFile) -> R<bool> {
    let Some(v) = line_by_key(prm, "hmr") else {
        return Ok(false);
    };
    let word = v
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    match word.as_str() {
        "on" | "1" | "true" | "yes" => Ok(true),
        "off" | "0" | "false" | "no" => Ok(false),
        _ => err("hmr must be on or off"),
    }
}

/// `[MD] hmr_target_mass` or `hmr-target-mass` (default 3.024 amu).
fn hmr_target_mass(prm: &mut PrmFile) -> R<f64> {
    let has_under = line_by_key(prm, "hmr_target_mass").is_some();
    let has_dash = line_by_key(prm, "hmr-target-mass").is_some();
    if has_under && has_dash {
        return err("specify only hmr_target_mass, not also hmr-target-mass");
    }
    let key = if has_under {
        "hmr_target_mass"
    } else if has_dash {
        "hmr-target-mass"
    } else {
        return Ok(crate::hmr::DEFAULT_TARGET_MASS);
    };
    let v = prm
        .real8_by_key(key)
        .ok_or_else(|| InputError(format!("invalid {key}")))?;
    if !v.is_finite() || v <= 0.0 {
        return err(format!("{key} must be finite and > 0"));
    }
    Ok(v)
}

/// `prm_get_line_by_key` (case-sensitive key; value up to `!`, `#`, `*`).
fn line_by_key(prm: &mut PrmFile, key: &str) -> Option<String> {
    prm.rewind_section();
    while let Some(line) = prm.get_line() {
        let (k, v) = crate::prmfile::splitone(&line, 200)?;
        if fstr(&k, 80) == key {
            return Some(fstr(&v, 200));
        }
    }
    None
}

const SENTINEL_F64: u64 = 0x7FF0_DEAD_0000_BEEF;
const SENTINEL_INT: i64 = -1_234_567_891;
const SENTINEL_STR: &str = "<unset>";

impl QdynInput {
    /// REST2 scale of the Q atoms (`1.0` when unset).
    pub fn rest_scale_value(&self) -> f64 {
        self.rest_scale.unwrap_or(1.0)
    }

    /// Whether the source or any foreign target uses nonunit REST2 scaling.
    pub fn uses_rest2(&self) -> bool {
        self.rest_scale_value() != 1.0 || self.foreign_rest.iter().any(|&v| v != 1.0)
    }

    /// Canonical dump, identical in form to `rustfep-input.patch`.
    pub fn canonical_dump(&self) -> String {
        let mut o = String::new();
        let w = &mut o;
        let tf = |v: bool| if v { 'T' } else { 'F' };
        let h = |v: Option<f64>| format!("{:016X}", v.map_or(SENTINEL_F64, f64::to_bits));
        let n = |v: Option<i32>| v.map_or(SENTINEL_INT, i64::from);
        let s = |v: &Option<String>| v.clone().unwrap_or_else(|| SENTINEL_STR.into());
        let _ = writeln!(w, "status ok");
        let _ = writeln!(w, "box {}", tf(self.periodic));
        let _ = writeln!(w, "rigid_box_center {}", tf(self.rigid_box_center));
        let _ = writeln!(w, "constant_pressure {}", tf(self.constant_pressure));
        let _ = writeln!(w, "max_vol_displ {}", h(self.max_vol_displ));
        let _ = writeln!(w, "pressure_seed {}", n(self.pressure_seed));
        let _ = writeln!(w, "pressure {}", h(self.pressure));
        let _ = writeln!(w, "control_box {}", tf(self.control_box));
        for k in 0..3 {
            let _ = writeln!(w, "new_boxl {}", h(self.new_boxl.map(|b| b[k])));
        }
        let _ = writeln!(
            w,
            "put_solvent_back_in_box {}",
            tf(self.put_solvent_back_in_box)
        );
        let _ = writeln!(
            w,
            "put_solute_back_in_box {}",
            tf(self.put_solute_back_in_box)
        );
        let _ = writeln!(w, "nsteps {}", self.nsteps);
        let _ = writeln!(w, "dt {}", h(Some(self.dt)));
        let _ = writeln!(w, "Temp0 {}", h(Some(self.temp0)));
        let _ = writeln!(w, "tau_T {}", h(Some(self.tau_t)));
        let _ = writeln!(w, "separate_scaling {}", tf(self.separate_scaling));
        let _ = writeln!(w, "iseed {}", self.iseed);
        let _ = writeln!(w, "Tmaxw {}", h(Some(self.tmaxw)));
        let _ = writeln!(w, "excluded_thermostat |{}|", self.excluded_thermostat);
        let _ = writeln!(w, "shake_solvent {}", tf(self.shake_solvent));
        let _ = writeln!(w, "shake_solute {}", tf(self.shake_solute));
        let _ = writeln!(w, "shake_hydrogens {}", tf(self.shake_hydrogens));
        let _ = writeln!(w, "use_LRF {}", tf(self.use_lrf));
        let _ = writeln!(w, "force_rms {}", tf(self.force_rms));
        let _ = writeln!(w, "rcpp {}", h(Some(self.rcpp)));
        let _ = writeln!(w, "rcww {}", h(Some(self.rcww)));
        let _ = writeln!(w, "rcpw {}", h(Some(self.rcpw)));
        let _ = writeln!(w, "rcq {}", h(Some(self.rcq)));
        let _ = writeln!(w, "rcLRF {}", h(self.rc_lrf));
        let _ = writeln!(w, "fk_pshell {}", h(self.fk_pshell));
        let _ = writeln!(w, "rexcl_i {}", h(self.rexcl_i));
        let _ = writeln!(w, "exclude_bonded {}", tf(self.exclude_bonded));
        let _ = writeln!(w, "rwat_in {}", h(self.rwat_in));
        let _ = writeln!(w, "fk_wsphere {}", h(self.fk_wsphere));
        let _ = writeln!(w, "Dwmz {}", h(self.dwmz));
        let _ = writeln!(w, "awmz {}", h(self.awmz));
        let _ = writeln!(w, "wpol_restr {}", tf(self.wpol_restr));
        let _ = writeln!(w, "wpol_born {}", tf(self.wpol_born));
        let _ = writeln!(w, "fkwpol {}", h(self.fkwpol));
        let _ = writeln!(w, "NBcycle {}", self.nb_cycle);
        let _ = writeln!(w, "iout_cycle {}", self.iout_cycle);
        let _ = writeln!(w, "itemp_cycle {}", self.itemp_cycle);
        let _ = writeln!(w, "iene_cycle {}", self.iene_cycle);
        let _ = writeln!(w, "itrj_cycle {}", self.itrj_cycle);
        let _ = writeln!(w, "ivolume_cycle {}", n(self.ivolume_cycle));
        let _ = writeln!(w, "do_minimize {}", tf(self.minimize));
        let _ = writeln!(w, "max_min_steps {}", n(self.max_min_steps));
        let _ = writeln!(w, "min_tol {}", h(self.min_tol));
        let _ = writeln!(w, "min_step {}", h(self.min_step));
        let ls = self.lambda_scaling.as_ref();
        let _ = writeln!(w, "equilibrium_simulation {}", tf(ls.is_none()));
        let _ = writeln!(
            w,
            "scaling_parameter |{}|",
            ls.map_or(SENTINEL_STR, |l| l.scaling_parameter.as_str())
        );
        let _ = writeln!(w, "L_sigmoid {}", h(ls.map(|l| l.l_sigmoid)));
        for k in 0..MAX_MASK_ROWS {
            let row = self
                .trajectory_mask
                .get(k)
                .map_or(SENTINEL_STR, String::as_str);
            let _ = writeln!(w, "mask_row |{row}|");
        }
        let _ = writeln!(w, "top_file |{}|", self.top_file);
        let _ = writeln!(w, "restart {}", tf(self.restart));
        let _ = writeln!(w, "restart_file |{}|", s(&self.restart_file));
        let _ = writeln!(w, "xfin_file |{}|", self.xfin_file);
        let _ = writeln!(w, "trj_file |{}|", s(&self.trj_file));
        let _ = writeln!(w, "ene_file |{}|", s(&self.ene_file));
        let _ = writeln!(w, "fep_file |{}|", self.fep_file);
        let _ = writeln!(
            w,
            "implicit_rstr_from_file {}",
            i32::from(self.implicit_rstr_from_file)
        );
        let _ = writeln!(w, "exrstr_file |{}|", s(&self.exrstr_file));
        let _ = writeln!(w, "nstates {}", self.lambdas.len());
        for &l in &self.lambdas {
            let _ = writeln!(w, "lambda {}", h(Some(l)));
        }
        let _ = writeln!(w, "nrstr_seq {}", self.sequence_restraints.len());
        for r in &self.sequence_restraints {
            let _ = writeln!(
                w,
                "rstseq {} {} {} {} {}",
                r.i,
                r.j,
                h(Some(r.fk)),
                r.ih,
                r.to_center
            );
        }
        let _ = writeln!(w, "nrstr_pos {}", self.atom_restraints.len());
        for r in &self.atom_restraints {
            let _ = writeln!(
                w,
                "rstpos {} {} {} {} {} {} {} {}",
                r.i,
                r.ipsi,
                h(Some(r.x[0])),
                h(Some(r.x[1])),
                h(Some(r.x[2])),
                h(Some(r.fk[0])),
                h(Some(r.fk[1])),
                h(Some(r.fk[2]))
            );
        }
        let _ = writeln!(w, "nrstr_dist {}", self.distance_restraints.len());
        for r in &self.distance_restraints {
            let tail = format!("{} {} {}", h(Some(r.d1)), h(Some(r.d2)), h(Some(r.fk)));
            match &r.atoms {
                DistanceAtoms::Numbers(i, j) => {
                    let _ = writeln!(w, "rstdis {i} {j} {} {tail}", r.ipsi);
                }
                DistanceAtoms::Text(i, j) => {
                    let _ = writeln!(w, "rstdis_text |{i}| |{j}| {} {tail}", r.ipsi);
                }
            }
        }
        let _ = writeln!(w, "nrstr_angl {}", self.angle_restraints.len());
        for r in &self.angle_restraints {
            let _ = writeln!(
                w,
                "rstang {} {} {} {} {} {}",
                r.i,
                r.j,
                r.k,
                r.ipsi,
                h(Some(r.ang)),
                h(Some(r.fk))
            );
        }
        match &self.wall_restraints {
            None => {
                let _ = writeln!(w, "nrstr_wall {SENTINEL_INT}");
            }
            Some(walls) => {
                let _ = writeln!(w, "nrstr_wall {}", walls.len());
                for r in walls {
                    let _ = writeln!(
                        w,
                        "rstwal {} {} {} {} {} {} {}",
                        r.i,
                        r.j,
                        h(Some(r.d)),
                        h(Some(r.fk)),
                        h(Some(r.a_morse)),
                        h(Some(r.d_morse)),
                        r.ih
                    );
                }
            }
        }
        o
    }
}
