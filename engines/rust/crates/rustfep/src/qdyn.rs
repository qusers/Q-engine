//! The qdyn driver (`qdyn.f90` main program and `md_run`'s output),
//! Q main `ebb00769`: one MD run from a Q input file.
//!
//! Order as in qdyn: read the input, topology (with `implicit_rstr_from_file`
//! coordinates replacing `xtop` before the shell and restraints are set up),
//! FEP file and restart file (`x`, `v`, and the polarisation `theta_corr`
//! when the file has it for the same number of shells). With a positive
//! seed, `maxwell`, `initial_shaking` and `stop_cm_translation` follow.
//! Each step writes, as `md_run` does after the update: the trajectory
//! frame (`mod(istep, trajectory) == 0`, `istep > 0`), the energy frame
//! (`mod(istep, energy) == 0`, `istep > 0`) and a backup restart
//! (`mod(istep, 1000) == 0`). After the loop: a final trajectory frame when
//! `mod(nsteps, trajectory) == 0`, then `make_pair_lists`, `pot_energy` at
//! step `nsteps` (which may update `theta_corr`) and the final restart.
//! File names are relative to the working directory, as in Q.
//!
//! The log goes to `log` in QGPU's format (`qgpu_log`), with Q's values.
//!
//! Energy frames carry the EVB off-diagonal elements (`offdiag`).
//!
//! Periodic boxes: restart files carry the box (read and written); as in
//! Q, a restart box or `control_box` changes the box lengths but not
//! `inv_boxl`, which stays the topology's until a volume move. With
//! `constant_pressure`, `MC_volume` runs after the update of every step
//! with `mod(istep, volume_change) == 0`, `istep > 0`, before the outputs;
//! Q keeps `new_potential` energies except for `total` and the Q bonded
//! terms from `pot_energy`. REST2 and foreign-work runs instead report the
//! entire `pot_energy` frame to keep the energy and work coordinates equal.
//! `control_box` with put-back is refused (Q main's qdyn crashes on it).
//!
//! With `force_rms`, Q's `SUM` line (energies and RMS force) follows each
//! energy block.
//!
//! With `[MD] minimize`, Q main's steepest descent runs after the first
//! temperature and before the dynamics, and its log lines are printed.
//! With `minimize_method FIRE` it is Q dev's FIRE instead
//! (specifications/fire-minimiser.md); without `minimize_method` rustFEP keeps Q
//! main's steepest descent (Q dev's default is FIRE) and says so in the log.
//! Under Q dev's constraint rules FIRE is the default, and steepest descent
//! is Q dev's; it is refused when constraints involve atoms it moves
//! (docs/minimise-constraints.md).
//!
//! Not covered: Q's own text log (`write_out`), including its volume-move
//! report.
//!
//! [`run_input`] is [`load`] (topology, FEP file) followed by
//! [`run_loaded`] (the run from a [`Start`]); the Python engine
//! (`crates/rustfep-py`, docs/python-api.md) keeps the loaded system and
//! the [`State`] a run leaves, and runs [`run_loaded`] again from it.

use crate::energy_file::{QStateEnergies, put_ene, q_state_energies};
use crate::fep;
use crate::fortran;
use crate::input::{self, QdynInput};
use crate::md::System;
use crate::qgpu_log::{self, Block};
use crate::restart::{self, Restart};
use crate::topology::{self, Topology};
use crate::trajectory::{Header, MaskAtoms, Trajectory, commit_mask};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// What a run produced (for the caller's report).
#[derive(Debug, Clone, Default)]
pub struct Summary {
    pub steps: usize,
    pub energy_frames: usize,
    pub trajectory_frames: usize,
    pub trajectory_atoms: usize,
    pub final_tfree: f64,
    /// `MC_volume` attempts, in order.
    pub volume_moves: Vec<crate::md::VolumeMove>,
    /// Energy-table frames at the `.en` steps (specifications/energy-table.md), when
    /// [`Options::energy_table`] is set.
    pub energy_table: Vec<crate::energy_table::Frame>,
    /// Per FIRE phase: the largest constraint violation after any step,
    /// per solver (LINCS, SETTLE, SHAKE; see `System::fire_violations`).
    pub fire_violations: Vec<[f64; 3]>,
    /// NEQ runs (`[lambda_scaling]`): the accumulated work, kcal/mol (Q's
    /// `work_accumulated` at the end of the run, as in the log's last
    /// NEQ line).
    pub neq_work: Option<f64>,
}

/// Optional outputs beyond Q's.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Collect [`Summary::energy_table`].
    pub energy_table: bool,
    /// Write the energy table while the run goes.
    pub table: Option<TableOutput>,
}

/// Where a run streams its energy-table rows (specifications/foreign-work-table.md).
#[derive(Debug, Clone)]
pub struct TableOutput {
    pub path: PathBuf,
    /// The run label ([`default_run_label`] for the CLI's default).
    pub run: String,
    pub if_exists: crate::energy_table::IfExists,
}

/// The default run label: the stem of the input's energy file (the name
/// qfep reads, `md_0500_0500` for `md_0500_0500.en`), else the stem of the
/// input file `input`.
pub fn default_run_label(inp: &QdynInput, input: &Path) -> String {
    let stem = |p: &Path| p.file_stem().map(|s| s.to_string_lossy().into_owned());
    inp.ene_file
        .as_deref()
        .filter(|n| !n.is_empty())
        .and_then(|n| stem(Path::new(n)))
        .or_else(|| stem(input))
        .unwrap_or_else(|| input.display().to_string())
}

/// The table's foreign-target count for `inp` (0 unless the run writes
/// foreign works).
pub fn table_targets(inp: &QdynInput) -> usize {
    if writes_table_only(inp) {
        inp.foreign_lambdas.len()
    } else {
        0
    }
}

fn err(context: &str, e: impl std::fmt::Display) -> String {
    format!("{context}: {e}")
}

fn read(path: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| err(&format!("cannot read {}", path.display()), e))
}

fn create(path: &Path) -> Result<BufWriter<File>, String> {
    File::create(path)
        .map(BufWriter::new)
        .map_err(|e| err(&format!("cannot create {}", path.display()), e))
}

/// Runs the qdyn input `text`; file names resolve against `dir`, and the
/// run log is written to `log`.
pub fn run(text: &str, dir: &Path, log: &mut impl Write) -> Result<Summary, String> {
    run_with(text, dir, log, Options::default())
}

/// [`run`] with optional outputs.
pub fn run_with(
    text: &str,
    dir: &Path,
    log: &mut impl Write,
    opts: Options,
) -> Result<Summary, String> {
    let inp = input::parse(text).map_err(|e| err("invalid input", e))?;
    run_input_with(&inp, dir, log, opts)
}

fn polarisation_state(sys: &System) -> bool {
    sys.restraints.wpol_restr && sys.sv.nwat > 0
}

fn theta(sys: &System) -> Option<Vec<f32>> {
    polarisation_state(sys).then(|| sys.restraints.shells.iter().map(|s| s.theta_corr).collect())
}

fn write_restart(path: &Path, sys: &System, x: &[f64], v: &[f64]) -> Result<(), String> {
    let t = theta(sys);
    let pbc = sys.pbc.map(|b| (b.len, b.center));
    std::fs::write(path, restart::write(x, v, t.as_deref(), pbc))
        .map_err(|e| err(&format!("cannot write {}", path.display()), e))
}

/// Q's `write_out` SUM line with `force_rms` (`(A,T17,3F10.2,10X,F10.2)`):
/// total, potential and kinetic energy and the RMS force.
fn sum_line(
    log: &mut impl Write,
    e: &crate::md::Energies,
    sys: &System,
    t: &crate::md::Temperatures,
    grms: f64,
) -> std::io::Result<()> {
    use crate::fortran::f_edit;
    let potential = e.totals(&sys.lambdas).potential;
    writeln!(
        log,
        "{:<16}{}{}{}{:10}{}",
        "SUM",
        f_edit(10, 2, potential + t.kinetic),
        f_edit(10, 2, potential),
        f_edit(10, 2, t.kinetic),
        "",
        f_edit(10, 2, grms)
    )
}

/// Net-charge change (e) below which an edge counts as charge-conserving
/// for NEQ (docs/neq.md, repairs).
const NEQ_CHARGE_ROUNDING: f64 = 0.01;

/// An MD-step error with the step (and, for NEQ, the switched λ of state 1).
fn at_step(istep: usize, sys: &System, e: String) -> String {
    match sys.neq {
        Some(n) => format!(
            "step {istep} (NEQ lambda {}): {e}",
            n.schedule(istep, sys.lambdas[0])[0]
        ),
        None => format!("step {istep}: {e}"),
    }
}

/// Q main's NEQ line in `write_out` (at output steps and after the run).
fn work_line(log: &mut impl Write, istep: usize, sys: &System) -> std::io::Result<()> {
    use crate::fortran::e_edit;
    if sys.neq.is_none() {
        return Ok(());
    }
    writeln!(
        log,
        "At step {istep}, work accumulated was {} and dU and dlambda were {}{}",
        e_edit(24, 16, sys.work),
        e_edit(24, 16, sys.du_dlambda),
        e_edit(24, 16, sys.dlambda)
    )
}

pub fn run_input(inp: &QdynInput, dir: &Path, log: &mut impl Write) -> Result<Summary, String> {
    run_input_with(inp, dir, log, Options::default())
}

/// [`run_input`] with optional outputs.
pub fn run_input_with(
    inp: &QdynInput,
    dir: &Path,
    log: &mut impl Write,
    opts: Options,
) -> Result<Summary, String> {
    let path = |name: &str| -> PathBuf { dir.join(name) };
    let loaded = load(inp, dir)?;
    let start = if inp.restart {
        let name = inp.restart_file.as_deref().unwrap_or_default();
        Start::RestartFile {
            path: path(name),
            name: name.to_string(),
        }
    } else {
        Start::Topology
    };
    let outputs = Outputs {
        energy: (inp.iene_cycle > 0).then(|| path(inp.ene_file.as_deref().unwrap_or_default())),
        trajectory: (inp.itrj_cycle > 0).then(|| path(inp.trj_file.as_deref().unwrap_or_default())),
        restart: Some(path(&inp.xfin_file)),
    };
    let mut table = Vec::new();
    // A REST2 run cannot fall back to a scale-blind .en file.
    let collect = opts.energy_table || (opts.table.is_none() && inp.uses_rest2());
    let (nstates, ntargets) = (inp.lambdas.len(), table_targets(inp));
    let neq = inp.lambda_scaling.is_some();
    if let Some(t) = &opts.table {
        // Refuse an existing label or another header before the run.
        crate::energy_table::Writer::check(&t.path, &t.run, nstates, ntargets, neq, t.if_exists)?;
    }
    // Opened at the first frame; each row is written and flushed at its
    // energy step, so a failed run keeps the rows written so far.
    let mut writer: Option<crate::energy_table::Writer> = None;
    let mut table_error: Option<String> = None;
    let on_frame = |f: Frame<'_>| {
        let frame = table_frame(inp, &f);
        if let (Some(t), None) = (&opts.table, &table_error) {
            let w = match writer.take() {
                Some(w) => Ok(w),
                None => crate::energy_table::Writer::open(
                    &t.path,
                    &t.run,
                    nstates,
                    ntargets,
                    neq,
                    t.if_exists,
                ),
            };
            match w.and_then(|mut w| w.write(std::slice::from_ref(&frame)).map(|()| w)) {
                Ok(w) => writer = Some(w),
                Err(e) => table_error = Some(e),
            }
        }
        if collect {
            table.push(frame);
        }
    };
    let mut summary = run_loaded(inp, &loaded, start, &outputs, on_frame, log)?.summary;
    if let Some(e) = table_error {
        return Err(e);
    }
    summary.energy_table = table;
    Ok(summary)
}

/// Q's `.en` has no slots for foreign work or REST2 scales. Only the
/// energy table can identify these Hamiltonians (docs/qgpu-rest-output.md).
pub fn writes_table_only(inp: &QdynInput) -> bool {
    inp.iene_cycle > 0 && (inp.uses_rest2() || !inp.foreign_lambdas.is_empty())
}

/// The energy-table record of an energy frame (specifications/energy-table.md),
/// with foreign works, REST2 scales or the switching state of NEQ runs.
pub fn table_frame(inp: &QdynInput, f: &Frame<'_>) -> crate::energy_table::Frame {
    let time_ps = f.istep as f64 * (inp.dt / input::time_unit()) / 1000.0;
    let mut frame = crate::energy_table::Frame::new(
        f.istep,
        time_ps,
        &f.system.lambdas,
        f.energies,
        f.q,
        f.temperatures,
    );
    // NEQ: `on_frame` runs right after the step, so `du_dlambda` is the
    // one of the step's own `pot_energy` call (`mc_volume` does not touch
    // it) and `work` includes this step's increment, as the log's NEQ line
    // at this step; `lambdas` is the input λ again (restored after the
    // call), which the schedule takes as its start.
    let sys = f.system;
    frame.neq = sys.neq.map(|n| crate::energy_table::NeqFrame {
        lambda: n.schedule(f.istep, sys.lambdas[0])[0],
        du_dlambda: sys.du_dlambda,
        work: sys.work,
    });
    if let (Some(fw), Some(row)) = (&f.system.foreign, &f.energies.foreign) {
        let method = f
            .system
            .q
            .as_ref()
            .and_then(|(qp, _)| qp.nonlinear.as_ref())
            .map(|nl| nl.method);
        let (method, parameters) = match method {
            Some(fep::SoftcoreMethod::Gapsys {
                alpha_lj,
                alpha_q,
                sigma_q,
            }) => ("gapsys", vec![alpha_lj, alpha_q, sigma_q]),
            Some(fep::SoftcoreMethod::Beutler { alpha_lj, alpha_c }) => {
                ("beutler", vec![alpha_lj, alpha_c])
            }
            _ => ("none", Vec::new()),
        };
        if frame.rest.is_some() || fw.rest.iter().any(|r| r.is_scaled()) {
            frame.rest = Some(crate::energy_table::RestScales {
                source: f.energies.rest_scale.full,
                targets: fw.rest.iter().map(|r| r.full).collect(),
            });
        }
        frame.foreign = Some(crate::energy_table::ForeignWork {
            method: method.into(),
            parameters,
            targets: fw.targets.clone(),
            work: row.work.clone(),
        });
    }
    frame
}

/// The files a run reads once: the topology (with `implicit_rstr_from_file`
/// coordinates in `xtop`) and the FEP file. The Python engine keeps them in
/// memory across runs.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub top: Topology,
    pub fep: Option<fep::Fep>,
}

/// Reads the topology and FEP file of `inp` (names relative to `dir`), as
/// qdyn does before it builds the system.
pub fn load(inp: &QdynInput, dir: &Path) -> Result<Loaded, String> {
    let path = |name: &str| -> PathBuf { dir.join(name) };
    let mut top: Topology = topology::read(&path(&inp.top_file))
        .map_err(|e| err(&format!("topology {}", inp.top_file), e))?;
    if inp.implicit_rstr_from_file {
        let name = inp.exrstr_file.as_deref().unwrap_or_default();
        let data = read(&path(name))?;
        let recs = restart::records(&data).map_err(|e| err(name, e.0))?;
        let first = recs.first().ok_or_else(|| format!("{name}: empty file"))?;
        let n = 3 * top.nat_pro;
        let vals: Vec<f64> = first
            .get(4..4 + 8 * n)
            .ok_or_else(|| format!("{name}: too few coordinates"))?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        top.xtop[..n].copy_from_slice(&vals);
    }
    let fep = if inp.fep_file.is_empty() {
        None
    } else {
        let text = std::fs::read_to_string(path(&inp.fep_file))
            .map_err(|e| err(&format!("cannot read {}", inp.fep_file), e))?;
        Some(fep::load(&text, &top).map_err(|e| err(&format!("FEP file {}", inp.fep_file), e))?)
    };
    Ok(Loaded { top, fep })
}

/// The dynamic state a restart file carries: what one run hands the next.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    pub x: Vec<f64>,
    pub v: Vec<f64>,
    /// `(boxlength, boxcenter)` of a periodic system.
    pub periodic_box: Option<([f64; 3], [f64; 3])>,
    /// The water-polarisation averages (`theta_corr`), when the run uses
    /// them (`polarisation` on and water present).
    pub theta_corr: Option<Vec<f32>>,
    /// Whether this state is a restart/continuation state (`true`: loaded from
    /// a restart file, produced by a finished run, or supplied explicitly as a
    /// dynamic state) rather than built by [`initial_state`] from
    /// [`Start::Topology`] (`false`). Non-restart states still run the start-up
    /// LINCS projection even with `iseed <= 0`, preserving the `initial_state`
    /// equivalence contract.
    pub is_restart: bool,
}

impl State {
    /// The bytes of the restart file holding this state (`write_xfin`).
    pub fn restart_bytes(&self) -> Vec<u8> {
        restart::write(
            &self.x,
            &self.v,
            self.theta_corr.as_deref(),
            self.periodic_box,
        )
    }
}

/// Where a run starts from.
#[derive(Debug, Clone)]
pub enum Start {
    /// The topology coordinates and zero velocities (`restart` absent).
    Topology,
    /// A restart file, read after the system is built (as qdyn does).
    RestartFile { path: PathBuf, name: String },
    /// A state in memory; used as a restart file with the same content
    /// would be (`theta_corr` only when it has one value per shell), except
    /// that a state built by [`initial_state`] from [`Start::Topology`]
    /// (`is_restart == false`) is treated as a topology start for start-up
    /// LINCS projection.
    State(State),
}

/// Output files of a run (`None`: not written).
#[derive(Debug, Clone, Default)]
pub struct Outputs {
    pub energy: Option<PathBuf>,
    pub trajectory: Option<PathBuf>,
    /// The final (and every-1000-step backup) restart file.
    pub restart: Option<PathBuf>,
}

/// One energy frame (the steps of the energy file), as passed to the
/// `on_frame` observer of [`run_loaded`].
pub struct Frame<'a> {
    pub istep: usize,
    pub energies: &'a crate::md::Energies,
    /// The energy file's per-state records (`EQ`).
    pub q: &'a [QStateEnergies],
    pub temperatures: &'a crate::md::Temperatures,
    pub system: &'a System,
}

/// What [`run_loaded`] leaves: the summary, the final state (what the
/// restart file holds) and the final energies (Q's post-run `pot_energy`).
pub struct Finished {
    pub summary: Summary,
    pub state: State,
    pub energies: crate::md::Energies,
    pub q: Vec<QStateEnergies>,
    pub temperatures: crate::md::Temperatures,
    pub system: System,
    #[cfg(test)]
    pub(crate) skipped_lincs_reproject: bool,
}

/// One qdyn run on a loaded system from `start`: writes `outputs`, calls
/// `on_frame` at every energy-file step (`energy > 0`, also without an
/// energy file) and writes the run log to `log`.
pub fn run_loaded(
    inp: &QdynInput,
    loaded: &Loaded,
    start: Start,
    outputs: &Outputs,
    on_frame: impl FnMut(Frame<'_>),
    log: &mut impl Write,
) -> Result<Finished, String> {
    run_loaded_configured(inp, loaded, start, outputs, on_frame, log, |_| Ok(()))
}

/// [`run_loaded`] with a hook run on the freshly constructed [`System`] before
/// startup and logging (used by validation tests to configure Metal batch sizes).
#[doc(hidden)]
pub fn run_loaded_configured(
    inp: &QdynInput,
    loaded: &Loaded,
    start: Start,
    outputs: &Outputs,
    mut on_frame: impl FnMut(Frame<'_>),
    log: &mut impl Write,
    configure: impl FnOnce(&mut System) -> Result<(), String>,
) -> Result<Finished, String> {
    let logerr = |e: std::io::Error| err("log", e);
    let top = &loaded.top;
    let mut sys = System::try_new(top, loaded.fep.as_ref(), inp)?;
    configure(&mut sys)?;
    let is_restart = match &start {
        Start::Topology => false,
        Start::RestartFile { .. } => true,
        Start::State(s) => s.is_restart,
    };
    let (mut x, mut v) = apply_start(&mut sys, inp, loaded, start)?;
    // prep_sim
    let mut rescaled_box = false;
    if let (true, true, Some(len)) = (inp.periodic, inp.control_box, inp.new_boxl) {
        sys.control_box(len)?;
        rescaled_box = true;
    }
    // init_constraints (Q dev rules): initial LINCS projection.
    // Skip on a continuation restart whose coordinates already satisfy LINCS's
    // step tolerance (1e-6), so re-projecting to 1e-12 before step 0 does not
    // kick constrained coordinates relative to the restart velocities
    // (docs/metal-restart-continuity.md). `control_box` rescales coordinates,
    // `iseed > 0` generates fresh velocities after re-projection, and
    // `minimize` relaxes coordinates before dynamics, so those still project.
    let skip_lincs_reproject = is_restart
        && !rescaled_box
        && inp.iseed <= 0
        && !inp.minimize
        && !inp.lincs_reproject_restart
        && sys.constraints.lincs_satisfied(&x);
    if !skip_lincs_reproject {
        sys.project_initial(&mut x)?;
    }
    let dev_rules = inp.constraint_rules == crate::input::ConstraintRules::Dev;
    if dev_rules && inp.minimize && inp.min_method == Some(crate::input::MinMethod::SteepestDescent)
    {
        // Q dev's steepest descent applies no constraint solver: refuse
        // rather than leave constraints unheld (docs/minimise-constraints.md,
        // decision 3).
        let (lincs, shake) = sys.sd_unheld_constraints();
        if lincs + shake > 0 {
            return Err(format!(
                "steepest descent does not hold constraints on moving solute atoms \
                 ({lincs} LINCS, {shake} SHAKE); use minimize_method FIRE"
            ));
        }
    }
    qgpu_log::startup(log, &sys).map_err(logerr)?;
    if sys.fast() {
        // Not part of QGPU's log: the opt-in mode must be visible in the record.
        writeln!(
            log,
            "Fast mode: block-ordered sums, identical on any number of threads; \
             {} selects sums in serial Q's order (bit-identical to Q)",
            if sys.metal() {
                "RUSTFEP_FAST=0 with RUSTFEP_METAL=0"
            } else {
                "RUSTFEP_FAST=0"
            }
        )
        .map_err(logerr)?;
    }
    if let Some((device, _)) = sys.metal_report() {
        writeln!(
            log,
            "Metal mode: solute-solute, solute-water and water-water pair forces on the GPU \
             ({device}) in mixed precision (f32 pair terms, compensated sums; docs/metal.md); \
             without RUSTFEP_METAL the CPU kernels run"
        )
        .map_err(logerr)?;
    } else if crate::par::metal() {
        // Requested but not in effect: say so rather than fall back silently.
        writeln!(
            log,
            "Metal mode not used: RUSTFEP_METAL is set, but a periodic box runs the CPU kernels"
        )
        .map_err(logerr)?;
    }
    if inp.iseed > 0 {
        v = sys.startup(&mut x, inp.iseed, inp.tmaxw)?.0;
    }

    let mut trj = if let (true, Some(file)) = (inp.itrj_cycle > 0, &outputs.trajectory) {
        let atoms = MaskAtoms::new(top, &sys.restraints.excl, &sys.restraints.shell);
        let mask = commit_mask(&atoms, &inp.trajectory_mask);
        let header = Header {
            nsteps: inp.nsteps,
            interval: inp.itrj_cycle,
            ndegfree: sys.shake.ndegfree as i32,
            topology: &inp.top_file,
            rows: &inp.trajectory_mask,
        };
        let name = inp.trj_file.as_deref().unwrap_or_default();
        let out = create(file)?;
        Some(Trajectory::create(out, &header, mask).map_err(|e| err(name, e))?)
    } else {
        None
    };
    // REST2 or foreign work: the energy table (built by `on_frame`) is
    // the only energy output; no `.en` and no Q branch `.fhe` sidecar.
    let table_only = writes_table_only(inp);
    let mut ene = match (inp.iene_cycle > 0 && !table_only, &outputs.energy) {
        (true, Some(file)) => Some(create(file)?),
        _ => None,
    };
    if table_only && outputs.energy.is_some() {
        let method = if loaded
            .fep
            .as_ref()
            .is_some_and(|f| f.softcore_method.nonlinear())
        {
            "Nonlinear soft-core"
        } else {
            "Linear FEP"
        };
        let data = if inp.foreign_lambdas.is_empty() {
            "REST2 energies"
        } else if inp.uses_rest2() {
            "REST2 energies and foreign works"
        } else {
            "energies and foreign works"
        };
        writeln!(
            log,
            "{method}: {data} go to the energy table; \
             no energy file {} is written",
            inp.ene_file.as_deref().unwrap_or_default()
        )
        .map_err(logerr)?;
    }
    let xfin = outputs.restart.as_deref();
    let mut summary = Summary {
        trajectory_atoms: trj.as_ref().map_or(0, |t| t.included()),
        ..Summary::default()
    };

    let nsteps = inp.nsteps.max(0) as usize;
    // md_run: NEQ checks (Q dies) before the minimisation.
    if inp.lambda_scaling.is_some() {
        if sys.lambdas.len() != 2 {
            return Err("lambda_scaling (NEQ) requires exactly 2 FEP states".into());
        }
        if inp.minimize {
            return Err("lambda_scaling (NEQ) does not support energy minimization".into());
        }
        // docs/neq.md, repairs: quantities built once at the input λ would
        // be wrong during a switch. Refused (with no workflow using them)
        // rather than silently held at the starting λ.
        if let Some(f) = loaded.fep.as_ref() {
            if f.shake
                .iter()
                .any(|(_, _, d)| d.windows(2).any(|w| w[0] != w[1]))
            {
                return Err(
                    "lambda_scaling (NEQ) with a constrained bond whose length differs \
                     between the states ([shake_constraints]) is not supported: the \
                     constraint length is fixed at the input lambda"
                        .into(),
                );
            }
            let q = |s: usize| f.qcrg.iter().map(|r| f64::from(r[s])).sum::<f64>();
            // Rounded library charges change the net charge by a few 1e-3 e on
            // charge-conserving edges (T14: up to 0.005 e); the correction is
            // then held at the input λ, as Q and equilibrium FEP treat it
            // (qfep sees only the per-state Q energies). Real charge changes
            // are refused (docs/neq.md, repairs).
            if inp.wpol_born && (q(0) - q(1)).abs() > NEQ_CHARGE_ROUNDING {
                return Err(
                    "lambda_scaling (NEQ) with the water-polarisation charge correction \
                            and a net charge change is not supported: the correction is fixed \
                            at the input lambda"
                        .into(),
                );
            }
        }
    }
    sys.begin_md_run(&mut v);
    let mut t = sys.temperature(&mut v);
    qgpu_log::temperature(log, &sys, &v, &t).map_err(logerr)?;
    if inp.minimize && inp.min_method == Some(crate::input::MinMethod::Fire) {
        // Q dev: FIRE before the dynamics (velocities and water-polarisation
        // state restored by fire_minimize); Q dev's log lines.
        let f = crate::md::Fire::from_input(inp);
        let mut lines = vec!["Minimizer            = FIRE".to_string()];
        if f.freeze_qatoms {
            lines.push("Q-atoms (ligands) held fixed during minimization.".into());
        }
        let r = sys.fire_minimize(&mut x, &mut v, &f, &mut lines);
        summary.fire_violations = sys.fire_violations.clone();
        // FIRE restores the water-polarisation shell state itself, so
        // `minimize_reset_polarisation` has nothing to do here.
        for line in lines {
            writeln!(log, "{line}").map_err(logerr)?;
        }
        r?;
    } else if inp.minimize {
        // Q main: steepest descent before the dynamics; Q's own log lines.
        if inp.min_method.is_none() {
            writeln!(
                log,
                "Minimizer            = steepest descent (Q main; minimize_method not given, Q dev would run FIRE)"
            )
            .map_err(logerr)?;
        } else if dev_rules {
            writeln!(log, "Minimizer            = steepest descent (Q dev)").map_err(logerr)?;
        }
        let m = crate::md::Minimize {
            max_steps: inp.max_min_steps.unwrap_or(1000).max(0) as usize,
            tolerance: inp.min_tol.unwrap_or(f64::from(0.1f32)),
            step: inp.min_step.unwrap_or(f64::from(0.001f32)),
            q_dev: dev_rules,
        };
        let mut lines = Vec::new();
        sys.minimize(&mut x, &m, |_, _, _| {}, &mut lines);
        if inp.min_reset_wpol {
            sys.restraints.reset_polarisation_history();
            lines.push("Water polarisation averages reset after the minimization.".into());
        } else {
            lines.push(
                "Water polarisation averages NOT reset (minimize_reset_polarisation off: \
                 Q's defect, for comparisons with unpatched Q only)."
                    .into(),
            );
        }
        for line in lines {
            writeln!(log, "{line}").map_err(logerr)?;
        }
    }
    let start = std::time::Instant::now();
    let mut istep = 0usize;
    // Steps integrated inside GPU-resident batches (reported in the log).
    let mut gpu_resident_steps = 0usize;
    while istep < nsteps {
        if sys.can_gpu_batch() && !sys.volume_step(istep) {
            let gpu_rebuild = sys.can_gpu_rebuild();
            if gpu_rebuild {
                sys.ensure_q_lists_for_gpu(&x);
            } else if istep.is_multiple_of(sys.nb_cycle) || sys.gpu_lists_dirty {
                let t_nb = std::time::Instant::now();
                sys.make_pair_lists(&x);
                crate::par::profile::add(0, t_nb);
            }
            let has_trj = trj.is_some();
            let has_xfin = xfin.is_some();
            let build_specs = |start: usize,
                               sys_ref: &System|
             -> Vec<crate::md::GpuBatchStepSpec> {
                let mut cap = nsteps.min(start + crate::md::MAX_GPU_BATCH_STEPS);
                if !gpu_rebuild {
                    let next_rebuild = ((start / sys_ref.nb_cycle) + 1) * sys_ref.nb_cycle;
                    cap = cap.min(next_rebuild);
                }
                if sys_ref.metal_max_batch > 0 {
                    cap = cap.min(start + sys_ref.metal_max_batch);
                }
                let direct_foreign = sys_ref
                    .foreign
                    .as_ref()
                    .is_some_and(|f| f.mode != crate::input::ForeignMode::Correction);
                let is_neq = sys_ref.neq.is_some();
                let mut specs = Vec::with_capacity(cap - start);
                let mut snaps_used = 0usize;
                let mut s = start;
                while s < cap {
                    if s > start
                        && (sys_ref.volume_step(s) || (direct_foreign && s.is_multiple_of(100)))
                    {
                        break;
                    }
                    let log_block = qgpu_log::wants_block(s, inp.iout_cycle);
                    let sample =
                        inp.iene_cycle > 0 && s > 0 && s.is_multiple_of(inp.iene_cycle as usize);
                    let foreign = sys_ref
                        .foreign
                        .as_ref()
                        .is_some_and(|fw| s > 0 && s.is_multiple_of(fw.iene_cycle));
                    let observed = log_block || sample || foreign;
                    let is_trj = has_trj
                        && inp.itrj_cycle > 0
                        && s > 0
                        && s.is_multiple_of(inp.itrj_cycle as usize);
                    let is_backup = has_xfin && s.is_multiple_of(1000);
                    let step_snaps = usize::from(observed || is_neq) + usize::from(is_trj);
                    if s > start && snaps_used + step_snaps > crate::md::MAX_GPU_BATCH_SNAPS {
                        break;
                    }
                    specs.push(crate::md::GpuBatchStepSpec {
                        observed,
                        foreign,
                        want_trj: is_trj,
                        want_grms: log_block && inp.force_rms,
                        rebuild_lists: gpu_rebuild && s.is_multiple_of(sys_ref.nb_cycle),
                    });
                    snaps_used += step_snaps;
                    s += 1;
                    if is_backup {
                        break;
                    }
                }
                if let Some(last) = specs.last_mut() {
                    last.want_trj = false;
                }
                specs
            };

            let specs = build_specs(istep, &sys);
            if let Some(mut pending) = sys
                .begin_gpu_batch(istep, specs, &x, &v)
                .map_err(|e| at_step(istep, &sys, e))?
            {
                let can_pipeline = gpu_rebuild && (sys.q.is_none() || sys.rcq > sys.rexcl_o);
                loop {
                    let completed = sys
                        .complete_gpu_batch(pending, &mut x, &mut v)
                        .map_err(|e| at_step(istep, &sys, e))?;
                    let (batch_start, outs, next_pending) = match completed {
                        crate::md::CompletedGpuBatch::Replayed(outs) => (istep, outs, None),
                        crate::md::CompletedGpuBatch::Raw {
                            start_step,
                            specs,
                            outcome,
                            pre_last_tfree,
                        } => {
                            let next_step = start_step + specs.len();
                            // Overlap Batch k+1 on the Metal GPU with Batch k's CPU
                            // observed-snapshot evaluation and output writing. `x`, `v`,
                            // and `restraints.shells` are untouched until Batch k+1
                            // completes on the next iteration.
                            let mut next_pending = if can_pipeline
                                && next_step < nsteps
                                && !sys.volume_step(next_step)
                                && sys.can_gpu_batch()
                            {
                                let next_specs = build_specs(next_step, &sys);
                                sys.begin_gpu_batch(next_step, next_specs, &x, &v)
                                    .map_err(|e| at_step(next_step, &sys, e))?
                            } else {
                                None
                            };
                            let outs = match sys.eval_gpu_batch_snapshots(
                                start_step,
                                &specs,
                                outcome,
                                pre_last_tfree,
                            ) {
                                Ok(o) => o,
                                Err(e) => {
                                    if let Some(p) = next_pending {
                                        sys.discard_pending_gpu_batch(p);
                                    }
                                    return Err(at_step(start_step, &sys, e));
                                }
                            };
                            if let Some(p) = next_pending.as_mut() {
                                sys.sync_pending_post_eval(p);
                            }
                            (start_step, outs, next_pending)
                        }
                    };
                    let batch_len = outs.len();
                    let emit_res: Result<(), String> = (|| {
                        for (offset, out) in outs.into_iter().enumerate() {
                            let s = batch_start + offset;
                            let log_block = qgpu_log::wants_block(s, inp.iout_cycle);
                            let sample = inp.iene_cycle > 0
                                && s > 0
                                && s.is_multiple_of(inp.iene_cycle as usize);
                            t = out.temperatures;
                            sys.hot_atoms = out.hot_atoms;
                            if let Some(ns) = out.neq_state {
                                sys.work = ns.work;
                                sys.dwork = ns.dwork;
                                sys.du_dlambda = ns.du_dlambda;
                                sys.du_dlambda_linear = ns.du_dlambda_linear;
                                sys.dlambda = ns.dlambda;
                            }
                            qgpu_log::temperature(log, &sys, &v, &t).map_err(logerr)?;
                            let frame = if let Some(e) = out.energies {
                                let eq = q_state_energies(&e, &sys.lambdas);
                                if log_block {
                                    let block = if s == 0 {
                                        Block::Initial
                                    } else {
                                        Block::Step(s)
                                    };
                                    qgpu_log::energies(log, block, &e, &eq, &sys.lambdas, &sys, &t)
                                        .map_err(logerr)?;
                                    work_line(log, s, &sys).map_err(logerr)?;
                                    if inp.force_rms {
                                        sum_line(log, &e, &sys, &t, out.grms).map_err(logerr)?;
                                    }
                                }
                                Some((e, eq))
                            } else {
                                None
                            };
                            if let Some(trj) = &mut trj
                                && s.is_multiple_of(inp.itrj_cycle as usize)
                                && s > 0
                            {
                                let coords = out.trj_x.as_deref().unwrap_or(&x);
                                trj.write(coords).map_err(|e| err("trajectory", e))?;
                                summary.trajectory_frames += 1;
                            }
                            if sample {
                                let (e, eq) = frame.as_ref().expect("energy sampling requested");
                                if let Some(out_ene) = &mut ene {
                                    put_ene(out_ene, eq, &e.offd)
                                        .map_err(|e| err("energy file", e))?;
                                }
                                summary.energy_frames += 1;
                                on_frame(Frame {
                                    istep: s,
                                    energies: e,
                                    q: eq,
                                    temperatures: &t,
                                    system: &sys,
                                });
                            }
                            if let Some(m) = frame
                                .as_ref()
                                .and_then(|(e, _)| e.foreign.as_ref()?.max_difference)
                                && inp.iene_cycle > 0
                            {
                                writeln!(
                                    log,
                                    "Foreign correction/direct max abs work difference: {}",
                                    fortran::es_edit(12, 4, m)
                                )
                                .map_err(logerr)?;
                            }
                            if let Some(xfin) = xfin
                                && s.is_multiple_of(1000)
                            {
                                write_restart(xfin, &sys, &x, &v)?;
                            }
                        }
                        Ok(())
                    })();
                    if let Err(e) = emit_res {
                        if let Some(p) = next_pending {
                            sys.discard_pending_gpu_batch(p);
                        }
                        return Err(e);
                    }
                    istep = batch_start + batch_len;
                    gpu_resident_steps += batch_len;
                    if let Some(p) = next_pending {
                        pending = p;
                    } else {
                        break;
                    }
                }
                continue;
            }
            if gpu_rebuild && !istep.is_multiple_of(sys.nb_cycle) && sys.gpu_lists_dirty {
                let t_nb = std::time::Instant::now();
                sys.make_pair_lists(&x);
                crate::par::profile::add(0, t_nb);
            }
        }
        let log_block = qgpu_log::wants_block(istep, inp.iout_cycle);
        let sample =
            inp.iene_cycle > 0 && istep > 0 && istep.is_multiple_of(inp.iene_cycle as usize);
        let volume = sys.volume_step(istep);
        let mut observed = None;
        t = if log_block || sample || volume {
            let (e, t) = sys
                .step(istep, &mut x, &mut v)
                .map_err(|e| at_step(istep, &sys, e))?;
            observed = Some(e);
            t
        } else {
            sys.step_unobserved(istep, &mut x, &mut v)
                .map_err(|e| at_step(istep, &sys, e))?
        };
        qgpu_log::temperature(log, &sys, &v, &t).map_err(logerr)?;
        let frame = if let Some(mut e) = observed {
            let mut eq = q_state_energies(&e, &sys.lambdas);
            if volume && (sys.rest_scale().is_scaled() || sys.foreign.is_some()) {
                // Use the same pre-integration force call for every column,
                // including the foreign work. MC still updates x and the box.
                summary
                    .volume_moves
                    .push(sys.mc_volume(&mut x, &mut e.clone())?);
            } else if volume {
                let stale = eq;
                summary.volume_moves.push(sys.mc_volume(&mut x, &mut e)?);
                eq = q_state_energies(&e, &sys.lambdas);
                for (now, then) in eq.iter_mut().zip(&stale) {
                    now.total = then.total;
                    now.q = then.q;
                }
            }
            if log_block {
                let block = if istep == 0 {
                    Block::Initial
                } else {
                    Block::Step(istep)
                };
                qgpu_log::energies(log, block, &e, &eq, &sys.lambdas, &sys, &t).map_err(logerr)?;
                work_line(log, istep, &sys).map_err(logerr)?;
                if inp.force_rms {
                    sum_line(log, &e, &sys, &t, sys.last_grms).map_err(logerr)?;
                }
            }
            Some((e, eq))
        } else {
            None
        };
        if let Some(trj) = &mut trj
            && istep.is_multiple_of(inp.itrj_cycle as usize)
            && istep > 0
        {
            trj.write(&x).map_err(|e| err("trajectory", e))?;
            summary.trajectory_frames += 1;
        }
        if sample {
            let (e, eq) = frame.as_ref().expect("energy sampling requested");
            if let Some(out) = &mut ene {
                put_ene(out, eq, &e.offd).map_err(|e| err("energy file", e))?;
            }
            summary.energy_frames += 1;
            on_frame(Frame {
                istep,
                energies: e,
                q: eq,
                temperatures: &t,
                system: &sys,
            });
        }
        if let Some(m) = frame
            .as_ref()
            .and_then(|(e, _)| e.foreign.as_ref()?.max_difference)
            && inp.iene_cycle > 0
        {
            writeln!(
                log,
                "Foreign correction/direct max abs work difference: {}",
                fortran::es_edit(12, 4, m)
            )
            .map_err(logerr)?;
        }
        if let Some(xfin) = xfin
            && istep.is_multiple_of(1000)
        {
            write_restart(xfin, &sys, &x, &v)?;
        }
        istep += 1;
    }
    if let Some(trj) = &mut trj
        && nsteps.is_multiple_of(inp.itrj_cycle as usize)
    {
        trj.write(&x).map_err(|e| err("trajectory", e))?;
        summary.trajectory_frames += 1;
    }
    if let Some(trj) = trj {
        trj.into_inner().flush().map_err(|e| err("trajectory", e))?;
    }
    if let Some(mut out) = ene {
        out.flush().map_err(|e| err("energy file", e))?;
    }
    if crate::par::profile::enabled() {
        eprint!("{}", crate::par::profile::report(nsteps));
        if let Some((_, report)) = sys.metal_report() {
            eprint!("{report}");
        }
    }
    if let Some((_, report)) = sys.metal_report() {
        // Which steps ran where, so that a campaign can show that no window
        // fell back to the CPU kernels. Rollbacks are batches replayed on
        // the CPU after a detected problem. Nothing here may depend on the
        // batch size or on timing: the log is compared across batch sizes.
        let rollbacks = report
            .lines()
            .find(|l| l.contains("GPU resident batches:"))
            .and_then(|l| l.rsplit(", ").next())
            .and_then(|s| s.split_whitespace().next())
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        writeln!(
            log,
            "Metal GPU-resident steps: {gpu_resident_steps} of {nsteps}; rollbacks: {rollbacks}"
        )
        .map_err(logerr)?;
    }
    qgpu_log::md_loop(log, start.elapsed().as_secs_f64() * 1000.0, nsteps).map_err(logerr)?;
    sys.make_pair_lists(&x);
    let (mut e, d) = sys.pot_energy(nsteps, &x);
    if sys.foreign.is_some() {
        e.foreign = Some(sys.foreign_row(nsteps, &x, &e)?);
    }
    let eq = q_state_energies(&e, &sys.lambdas);
    qgpu_log::energies(log, Block::Final, &e, &eq, &sys.lambdas, &sys, &t).map_err(logerr)?;
    work_line(log, nsteps, &sys).map_err(logerr)?;
    if inp.force_rms {
        sum_line(log, &e, &sys, &t, crate::md::grms(&d)).map_err(logerr)?;
    }
    if let Some(xfin) = xfin {
        write_restart(xfin, &sys, &x, &v)?;
    }
    summary.steps = nsteps;
    summary.final_tfree = t.tfree;
    summary.neq_work = sys.neq.map(|_| sys.work);
    let state = State {
        periodic_box: sys.pbc.map(|b| (b.len, b.center)),
        theta_corr: theta(&sys),
        x,
        v,
        is_restart: true,
    };
    Ok(Finished {
        summary,
        state,
        energies: e,
        q: eq,
        temperatures: t,
        system: sys,
        #[cfg(test)]
        skipped_lincs_reproject: skip_lincs_reproject,
    })
}

/// `prep_coord`: the coordinates and velocities of `start`, with the box
/// and polarisation averages it carries applied to `sys`.
fn apply_start(
    sys: &mut System,
    inp: &QdynInput,
    loaded: &Loaded,
    start: Start,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let natom = loaded.top.nat_pro;
    match start {
        Start::Topology => Ok((loaded.top.xtop.clone(), vec![0.0; 3 * natom])),
        Start::RestartFile { path, name } => {
            let r =
                Restart::read(&read(&path)?, natom, inp.periodic).map_err(|e| err(&name, e.0))?;
            from_restart(sys, inp, r, &name)
        }
        Start::State(s) => {
            if s.x.len() != 3 * natom || s.v.len() != 3 * natom {
                return Err(format!("state: {natom} atoms expected"));
            }
            if let Some((len, center)) = s.periodic_box {
                sys.restart_box(len, center);
            }
            if polarisation_state(sys)
                && !inp.wpol_zero_offsets
                && let Some(t) = &s.theta_corr
                && t.len() == sys.restraints.shells.len()
            {
                for (shell, &t) in sys.restraints.shells.iter_mut().zip(t) {
                    shell.theta_corr = t;
                }
            }
            Ok((s.x, s.v))
        }
    }
}

/// The state a run from `start` begins with (before velocities from a
/// seed), and the number of water shells. A run from
/// `Start::State(initial_state(start))` equals one from `start`: the state
/// holds what `start` applies to the system.
pub fn initial_state(
    inp: &QdynInput,
    loaded: &Loaded,
    start: Start,
) -> Result<(State, usize), String> {
    let is_restart = match &start {
        Start::Topology => false,
        Start::RestartFile { .. } => true,
        Start::State(s) => s.is_restart,
    };
    let mut sys = System::try_new(&loaded.top, loaded.fep.as_ref(), inp)?;
    let (x, v) = apply_start(&mut sys, inp, loaded, start)?;
    let state = State {
        periodic_box: sys.pbc.map(|b| (b.len, b.center)),
        theta_corr: theta(&sys),
        x,
        v,
        is_restart,
    };
    Ok((state, sys.restraints.shells.len()))
}

/// The system a run from `state` starts with (after `prep_sim`'s
/// `control_box`), for single-point energies of the state.
pub fn system_at(inp: &QdynInput, loaded: &Loaded, state: &State) -> Result<System, String> {
    let mut sys = System::try_new(&loaded.top, loaded.fep.as_ref(), inp)?;
    apply_start(&mut sys, inp, loaded, Start::State(state.clone()))?;
    if let (true, true, Some(len)) = (inp.periodic, inp.control_box, inp.new_boxl) {
        sys.control_box(len)?;
    }
    Ok(sys)
}

/// `prep_coord` with a restart file: the box, the polarisation averages
/// (`wat_shells`), the coordinates and velocities.
fn from_restart(
    sys: &mut System,
    inp: &QdynInput,
    r: Restart,
    name: &str,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    // prep_coord: a periodic restart file carries the box.
    if let Some((len, center)) = r.periodic_box {
        sys.restart_box(len, center);
    }
    // Q branch: polarization_zero_offsets overrides the restart offsets.
    if polarisation_state(sys) && !inp.wpol_zero_offsets {
        let n = sys.restraints.shells.len();
        if let Some(t) = r.theta_corr(n).map_err(|e| err(name, e.0))? {
            for (s, t) in sys.restraints.shells.iter_mut().zip(t) {
                s.theta_corr = t;
            }
        }
    }
    Ok((r.x, r.v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::fixture;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    const BASE_THROMBIN_INPUT: &str = "\
[MD]
steps                     5001
stepsize                  1.0
temperature               298.0
bath_coupling             10.0
shake_solvent             on
shake_hydrogens           off
shake_solute              off
lrf                       on
separate_scaling          on

[cut-offs]
solute_solvent            10.0
solute_solute             10.0
solvent_solvent           10.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              20

[solvent]
radial_force              60.0
polarisation              on
polarisation_force        20.0
charge_correction         off

[intervals]
output                    1
non_bond                  25
energy                    0
trajectory                0

[files]
topology                  system.top
restart                   restart.re
final                     final.re
fep                       system.fep

[lambdas]
0.500 0.500

[sequence_restraints]
4806   4909   10.0 0  0

[distance_restraints]
4806 4858 0.0 0.1 1.5 0
4807 4859 0.0 0.1 1.5 0
4808 4860 0.0 0.1 1.5 0
4809 4861 0.0 0.1 1.5 0
4810 4862 0.0 0.1 1.5 0
4811 4863 0.0 0.1 1.5 0
4812 4864 0.0 0.1 1.5 0
4813 4865 0.0 0.1 1.5 0
4814 4866 0.0 0.1 1.5 0
4815 4867 0.0 0.1 1.5 0
4816 4868 0.0 0.1 1.5 0
4817 4869 0.0 0.1 1.5 0
4818 4870 0.0 0.1 1.5 0
4819 4871 0.0 0.1 1.5 0
4820 4872 0.0 0.1 1.5 0
4821 4873 0.0 0.1 1.5 0
4822 4874 0.0 0.1 1.5 0
4823 4875 0.0 0.1 1.5 0
4824 4876 0.0 0.1 1.5 0
4825 4877 0.0 0.1 1.5 0
4826 4878 0.0 0.1 1.5 0
4827 4879 0.0 0.1 1.5 0
4828 4880 0.0 0.1 1.5 0
4829 4881 0.0 0.1 1.5 0
4830 4882 0.0 0.1 1.5 0
4831 4883 0.0 0.1 1.5 0
";

    fn nonlinear_fep_text(method: &str) -> String {
        let text = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap();
        let flag = "softcore_use_max_potential on";
        assert_eq!(text.matches(flag).count(), 1);
        let text = text.replace(
            flag,
            &format!("softcore_method {method}\nsoftcore_use_max_potential off"),
        );
        let (head, rest) = text.split_once("[softcore]\n").unwrap();
        let (body, tail) = rest.split_once("[change_atoms]").unwrap();
        let mut lines = Vec::new();
        for line in body.lines() {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() == 3 {
                let on0 = usize::from(p[2].parse::<f64>().unwrap() != 0.0);
                let on1 = usize::from(p[1].parse::<f64>().unwrap() != 0.0);
                lines.push(format!("{:<12} {on0} {on1}", p[0]));
            } else {
                lines.push(line.to_string());
            }
        }
        format!(
            "{head}[softcore]\n{}\n[change_atoms]{tail}",
            lines.join("\n")
        )
    }

    fn system_input_text(kind: &str, steps: usize) -> String {
        let mut text = BASE_THROMBIN_INPUT.to_string();
        let mut sub = |old: &str, new: &str| {
            assert_eq!(text.matches(old).count(), 1, "missing {old:?}");
            text = text.replace(old, new);
        };
        sub(
            "steps                     5001",
            &format!("steps                     {steps}"),
        );
        sub(
            "output                    1\n",
            "output                    25\n",
        );
        sub(
            "energy                    0",
            "energy                    10",
        );
        sub(
            "trajectory                0",
            "trajectory                100",
        );
        sub(
            "final                     final.re",
            "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd",
        );
        if kind != "linear" {
            sub(
                "stepsize                  1.0",
                "stepsize                  2.0",
            );
            sub(
                "shake_solvent             on",
                "constrain_solvent         on",
            );
            sub(
                "shake_hydrogens           off",
                "constrain_hydrogens       on",
            );
            sub(
                "shake_solute              off",
                "constraint_algorithm      LINCS SETTLE\nconstrain_solute          off",
            );
            sub(
                "[lambdas]\n0.500 0.500\n",
                "[lambdas]\n0.500 0.500\n\n[foreign_lambdas]\n0.408\n0.500\n0.592\n",
            );
        }
        text
    }

    fn max_re_diff(a: &[u8], b: &[u8], natom: usize) -> (f64, f64) {
        let ra = Restart::read(a, natom, false).unwrap();
        let rb = Restart::read(b, natom, false).unwrap();
        let dx =
            ra.x.iter()
                .zip(&rb.x)
                .map(|(u, w)| (u - w).abs())
                .fold(0.0f64, f64::max);
        let dv =
            ra.v.iter()
                .zip(&rb.v)
                .map(|(u, w)| (u - w).abs())
                .fold(0.0f64, f64::max);
        (dx, dv)
    }

    /// RC.2 / RC.5 (docs/metal-restart-continuity.md): on G (`gapsys`), B (`beutler`),
    /// and L (`linear`), for both CPU exact mode (`fast = false`) and CPU fast mode
    /// (`fast = true`), `final.re` of `25 + restart + k` is byte-identical to one
    /// uninterrupted run of `25 + k` steps at `k = 1` and `k = 25`.
    #[test]
    fn cpu_restart_continuity_rc2() {
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let natom = top.nat_pro;
        let start_path = fixture("solvated/thrombin_relaxed.re");
        let mut failures = Vec::new();

        for kind in ["gapsys", "beutler", "linear"] {
            let fep_src = match kind {
                "gapsys" => nonlinear_fep_text("GAPSYS"),
                "beutler" => nonlinear_fep_text("BEUTLER"),
                "linear" => std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
                _ => unreachable!(),
            };
            let loaded = Loaded {
                fep: Some(fep::load(&fep_src, &top).unwrap()),
                top: top.clone(),
            };
            let is_nonlinear = kind != "linear";

            for (mode, fast) in [("exact", false), ("fast", true)] {
                let run_segment = |tag: &str, steps: usize, restart: PathBuf| -> Vec<u8> {
                    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
                    let dir = std::env::temp_dir().join(format!(
                        "rustfep_rc2_{kind}_{mode}_{tag}_{}_{id}",
                        std::process::id()
                    ));
                    std::fs::create_dir_all(&dir).unwrap();
                    let inp = input::parse(&system_input_text(kind, steps)).unwrap();
                    let out = Outputs {
                        energy: (!is_nonlinear).then(|| dir.join("run.en")),
                        trajectory: Some(dir.join("run.dcd")),
                        restart: Some(dir.join("final.re")),
                    };
                    let mut log_buf = Vec::new();
                    run_loaded_configured(
                        &inp,
                        &loaded,
                        Start::RestartFile {
                            path: restart,
                            name: "restart.re".into(),
                        },
                        &out,
                        |_| {},
                        &mut log_buf,
                        |sys| {
                            sys.set_metal(false)?;
                            sys.set_fast(fast);
                            Ok(())
                        },
                    )
                    .unwrap();
                    std::fs::read(dir.join("final.re")).unwrap()
                };

                let first25 = run_segment("first25", 25, start_path.clone());
                let first25_id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
                let first25_dir = std::env::temp_dir().join(format!(
                    "rustfep_rc2_re_{kind}_{mode}_{}_{first25_id}",
                    std::process::id()
                ));
                std::fs::create_dir_all(&first25_dir).unwrap();
                let first25_path = first25_dir.join("first25.re");
                std::fs::write(&first25_path, &first25).unwrap();

                for k in [1usize, 25] {
                    let whole =
                        run_segment(&format!("whole{}", 25 + k), 25 + k, start_path.clone());
                    let split = run_segment(&format!("second{k}"), k, first25_path.clone());
                    let same = whole == split;
                    let (dx, dv) = max_re_diff(&whole, &split, natom);
                    println!(
                        "RC.2 CPU {kind:7} {mode:5} 25+{k:<2}: byte-identical={same}, max|dx|={dx:.3e}, max|dv|={dv:.3e}"
                    );
                    if !same {
                        failures.push(format!(
                            "{kind} {mode} 25+{k}: final.re differs (max|dx|={dx:.3e}, max|dv|={dv:.3e})"
                        ));
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "RC.2 CPU restart continuity failed:\n{}",
            failures.join("\n")
        );
    }

    #[test]
    fn lincs_reproject_restart_flag_defaults_off_and_validates() {
        let def = input::parse(&system_input_text("gapsys", 10)).unwrap();
        assert!(!def.lincs_reproject_restart);

        let on_txt = system_input_text("gapsys", 10).replacen(
            "[MD]\n",
            "[MD]\nlincs_reproject_restart   on\n",
            1,
        );
        assert!(input::parse(&on_txt).unwrap().lincs_reproject_restart);

        let off_txt = system_input_text("gapsys", 10).replacen(
            "[MD]\n",
            "[MD]\nlincs_reproject_restart   off\n",
            1,
        );
        assert!(!input::parse(&off_txt).unwrap().lincs_reproject_restart);

        let bad_txt = system_input_text("gapsys", 10).replacen(
            "[MD]\n",
            "[MD]\nlincs_reproject_restart   maybe\n",
            1,
        );
        let err = input::parse(&bad_txt).unwrap_err().to_string();
        assert!(
            err.contains("lincs_reproject_restart must be on or off"),
            "{err}"
        );
    }

    /// Small 24-atom spherical system (12-atom benzene solute + 4 SPC `HOH`
    /// waters inside a 12 Å sphere, arithmetic vdW combination rule) built in
    /// memory for IV.4 (`docs/restart-continuity-on-integration.md`). Under
    /// `constraint_rules dev` with `LINCS SETTLE`, the 12 benzene bonds form a
    /// single coupled 12-constraint LINCS Neumann component and the 4 waters
    /// use SETTLE.
    fn iv4_benzene_water_topology() -> Topology {
        use crate::topology::{
            Angle, AngleType, AtomType, Bond, BondType, Boundary, ChargeGroup, Dihedral,
            ImproperType, MAX_NBR_RANGE, Residue, TorsionType,
        };

        let nat_solute = 12usize;
        let nwat = 4usize;
        let nat_pro = nat_solute + 3 * nwat;
        let mut xtop = Vec::with_capacity(3 * nat_pro);

        // Benzene ring: carbons 1..=6 at R_cc = 1.40 A with slight +-0.02 A
        // out-of-plane pucker; hydrogens 7..=12 at R_cc + R_ch = 2.49 A.
        let r_cc = 1.40f64;
        let r_ch = 1.09f64;
        for m in 0..6 {
            let theta = (m as f64) * std::f64::consts::PI / 3.0;
            let z = if m % 2 == 0 { 0.02 } else { -0.02 };
            xtop.extend_from_slice(&[r_cc * theta.cos(), r_cc * theta.sin(), z]);
        }
        for m in 0..6 {
            let theta = (m as f64) * std::f64::consts::PI / 3.0;
            let z = if m % 2 == 0 { 0.02 } else { -0.02 };
            let r = r_cc + r_ch;
            xtop.extend_from_slice(&[r * theta.cos(), r * theta.sin(), z]);
        }

        // Four SPC waters (d_OH = 1.0 A, d_HH = 2 * sqrt(2/3) A) well inside r = 12 A.
        let d_hh = 2.0 * (2.0f64 / 3.0).sqrt();
        let half_hh = 0.5 * d_hh;
        let oh_y = (1.0 - half_hh * half_hh).sqrt();
        let water_origins = [
            [5.2, 0.5, 0.3],
            [-5.1, -0.4, 0.2],
            [0.3, 5.3, -0.4],
            [-0.4, -5.2, -0.3],
        ];
        for o in water_origins {
            xtop.extend_from_slice(&o);
            xtop.extend_from_slice(&[o[0] + half_hh, o[1] + oh_y, o[2]]);
            xtop.extend_from_slice(&[o[0] - half_hh, o[1] + oh_y, o[2]]);
        }
        assert_eq!(xtop.len(), 3 * nat_pro);

        let mut iac = vec![1i32; 6];
        iac.extend(std::iter::repeat_n(2, 6));
        for _ in 0..nwat {
            iac.extend_from_slice(&[3, 4, 4]);
        }

        let mut bonds = Vec::new();
        for m in 0..6i32 {
            bonds.push(Bond {
                i: m + 1,
                j: ((m + 1) % 6) + 1,
                cod: 1,
            });
        }
        for m in 0..6i32 {
            bonds.push(Bond {
                i: m + 1,
                j: m + 7,
                cod: 2,
            });
        }
        let nbonds_solute = bonds.len() as i32;
        for w in 0..nwat as i32 {
            let o = nat_solute as i32 + 3 * w + 1;
            bonds.push(Bond {
                i: o,
                j: o + 1,
                cod: 3,
            });
            bonds.push(Bond {
                i: o,
                j: o + 2,
                cod: 3,
            });
            bonds.push(Bond {
                i: o + 1,
                j: o + 2,
                cod: 4,
            });
        }

        let bond_types = vec![
            BondType {
                fk: 938.0,
                bnd0: 1.40,
                sybyl: "ar".into(),
            },
            BondType {
                fk: 734.0,
                bnd0: 1.09,
                sybyl: "1".into(),
            },
            BondType {
                fk: 1000.0,
                bnd0: 1.0,
                sybyl: "1".into(),
            },
            BondType {
                fk: 1000.0,
                bnd0: d_hh,
                sybyl: "1".into(),
            },
        ];

        let mut angles = Vec::new();
        for m in 0..6i32 {
            let prev = ((m + 5) % 6) + 1;
            let curr = m + 1;
            let next = ((m + 1) % 6) + 1;
            let h = m + 7;
            angles.push(Angle {
                i: prev,
                j: curr,
                k: next,
                cod: 1,
            });
            angles.push(Angle {
                i: prev,
                j: curr,
                k: h,
                cod: 2,
            });
            angles.push(Angle {
                i: next,
                j: curr,
                k: h,
                cod: 2,
            });
        }
        let nangles_solute = angles.len() as i32;
        let hoh_deg = (-1.0f64 / 3.0).acos().to_degrees();
        for w in 0..nwat as i32 {
            let o = nat_solute as i32 + 3 * w + 1;
            angles.push(Angle {
                i: o + 1,
                j: o,
                k: o + 2,
                cod: 3,
            });
        }
        let angle_types = vec![
            AngleType {
                fk: 126.0,
                ang0: 120.0,
                ureyfk: 0.0,
                ureyr0: 0.0,
            },
            AngleType {
                fk: 70.0,
                ang0: 120.0,
                ureyfk: 0.0,
                ureyr0: 0.0,
            },
            AngleType {
                fk: 100.0,
                ang0: hoh_deg,
                ureyfk: 0.0,
                ureyr0: 0.0,
            },
        ];

        let mut torsions = Vec::new();
        let mut impropers = Vec::new();
        for m in 0..6i32 {
            let a = m + 1;
            let b = ((m + 1) % 6) + 1;
            let c = ((m + 2) % 6) + 1;
            let d = ((m + 3) % 6) + 1;
            torsions.push(Dihedral {
                i: a,
                j: b,
                k: c,
                l: d,
                cod: 1,
            });
            let prev = ((m + 5) % 6) + 1;
            impropers.push(Dihedral {
                i: prev,
                j: a,
                k: b,
                l: m + 7,
                cod: 1,
            });
        }
        let torsion_types = vec![TorsionType {
            fk: 14.5,
            rmult: 2.0,
            deltor: 180.0,
            paths: 1.0,
        }];
        let improper_types = vec![ImproperType {
            fk: 10.5,
            imp0: 0.0,
        }];

        // Shortest-path bond distances in benzene for 1-2/1-3 exclusions and 1-4 neighbours.
        let mut dist = [[99usize; 12]; 12];
        for (i, row) in dist.iter_mut().enumerate() {
            row[i] = 0;
        }
        for b in &bonds[..nbonds_solute as usize] {
            let (u, v) = (b.i as usize - 1, b.j as usize - 1);
            dist[u][v] = 1;
            dist[v][u] = 1;
        }
        for k in 0..12 {
            for i in 0..12 {
                for j in 0..12 {
                    dist[i][j] = dist[i][j].min(dist[i][k] + dist[k][j]);
                }
            }
        }
        let mut listex = vec![[false; MAX_NBR_RANGE]; nat_solute];
        let mut list14 = vec![[false; MAX_NBR_RANGE]; nat_solute];
        let (mut nexnbrs, mut n14nbrs) = (0i32, 0i32);
        for (i, (ex_row, l14_row)) in listex.iter_mut().zip(&mut list14).enumerate() {
            for (j, &d) in dist[i].iter().enumerate().skip(i + 1) {
                if d <= 2 {
                    ex_row[j - i - 1] = true;
                    nexnbrs += 1;
                } else if d == 3 {
                    l14_row[j - i - 1] = true;
                    n14nbrs += 1;
                }
            }
        }

        let mut crg = vec![-0.115f32; 6];
        crg.extend(std::iter::repeat_n(0.115f32, 6));
        for _ in 0..nwat {
            crg.extend_from_slice(&[-0.82, 0.41, 0.41]);
        }

        let mut charge_groups = vec![ChargeGroup {
            iswitch: 1,
            first: 1,
            last: 12,
        }];
        for w in 0..nwat as i32 {
            let o = nat_solute as i32 + 3 * w + 1;
            charge_groups.push(ChargeGroup {
                iswitch: o,
                first: o,
                last: o + 2,
            });
        }
        let cgpatom: Vec<i32> = (1..=nat_pro as i32).collect();

        let atom_types = vec![
            AtomType {
                mass: 12.011,
                avdw: [1.90, 1.90, 1.90],
                bvdw: [0.10, 0.10, 0.05],
                name: "CA".into(),
                sybyl: "C.ar".into(),
            },
            AtomType {
                mass: 1.008,
                avdw: [1.25, 1.25, 1.25],
                bvdw: [0.03, 0.03, 0.015],
                name: "HA".into(),
                sybyl: "H".into(),
            },
            AtomType {
                mass: 15.9994,
                avdw: [1.7683, 1.7683, 1.7683],
                bvdw: [0.1520, 0.1520, 0.1520],
                name: "OW".into(),
                sybyl: "O.3".into(),
            },
            AtomType {
                mass: 1.008,
                avdw: [0.0, 0.0, 0.0],
                bvdw: [0.0, 0.0, 0.0],
                name: "HW".into(),
                sybyl: "H".into(),
            },
        ];
        let heavy: Vec<bool> = iac
            .iter()
            .map(|&c| atom_types[c as usize - 1].mass >= 4.0)
            .collect();

        let mut residues = vec![Residue {
            start: 1,
            name: "BNZ".into(),
        }];
        let mut istart_mol = vec![1i32];
        for w in 0..nwat as i32 {
            let o = nat_solute as i32 + 3 * w + 1;
            residues.push(Residue {
                start: o,
                name: "HOH".into(),
            });
            istart_mol.push(o);
        }

        Topology {
            version: 5.01,
            title: "benzene + 4 HOH sphere (IV.4)".into(),
            date: "2026-12-12".into(),
            pdb_file: String::new(),
            lib_files: String::new(),
            forcefield: "AMBER/arithmetic".into(),
            prm_file: String::new(),
            ff_type: 1,
            nat_pro,
            nat_solute,
            xtop,
            iac,
            bonds,
            nbonds_solute,
            bond_types,
            angles,
            nangles_solute,
            angle_types,
            torsions,
            ntors_solute: 6,
            torsion_types,
            impropers,
            nimps_solute: 6,
            imp_type: 1,
            improper_types,
            crg,
            charge_groups,
            ncgp_solute: 1,
            iuse_switch_atom: 1,
            cgpatom,
            ivdw_rule: 2,
            el14_scale: 0.83333333,
            coulomb_constant: 332.0,
            atom_types,
            lj2: Vec::new(),
            heavy,
            n14nbrs,
            list14,
            list14long: Vec::new(),
            nexnbrs,
            listex,
            listexlong: Vec::new(),
            residues,
            nres_solute: 1,
            istart_mol,
            solvent_type: 0,
            boundary: Boundary::Sphere {
                rexcl_o: 12.0,
                rexcl_i: None,
                rwat: 12.0,
                xpcent: [0.0; 3],
                xwcent: [0.0; 3],
                nexats: 0,
                nexwat: 0,
                excl: vec![false; nat_pro],
            },
        }
    }

    fn iv4_fep_text(d_state1: f64, d_state2: f64) -> String {
        format!(
            "[FEP]
states 2

[atoms]
1 1
2 4
3 7
4 10

[atom_types]
CA1 1.90 0.10 0.0 0.0 1.90 0.05 12.011
CA2 1.85 0.14 0.0 0.0 1.85 0.07 12.011
HA1 1.25 0.03 0.0 0.0 1.25 0.015 1.008
HA2 1.15 0.02 0.0 0.0 1.15 0.010 1.008

[change_atoms]
1 CA1 CA2
2 CA1 CA2
3 HA1 HA2
4 HA1 HA2

[change_charges]
1 -0.115 -0.245
2 -0.115  0.015
3  0.115  0.180
4  0.115  0.050

[shake_constraints]
1 2 {d_state1:.10} {d_state2:.10}
"
        )
    }

    fn iv4_input_text(
        steps: usize,
        lam: [f64; 2],
        is_restart: bool,
        reproject_restart: bool,
    ) -> String {
        let seed_lines = if is_restart {
            "restart                   restart.re\n"
        } else {
            ""
        };
        let md_seed = if is_restart {
            ""
        } else {
            "random_seed               112\ninitial_temperature       300.0\n"
        };
        let reproject_line = if reproject_restart {
            "lincs_reproject_restart   on\n"
        } else {
            ""
        };
        format!(
            "[MD]
steps                     {steps}
stepsize                  1.0
temperature               300.0
bath_coupling             10.0
{md_seed}constraint_rules          dev
constrain_solute          on
constrain_solvent         on
constraint_algorithm      LINCS SETTLE
{reproject_line}lrf                       on
separate_scaling          on

[cut-offs]
solute_solvent            10.0
solute_solute             10.0
solvent_solvent           10.0
q_atom                    99.0
lrf                       99.0

[sphere]
shell_force               10.0
shell_radius              10.0

[solvent]
radial_force              60.0
polarization              on
polarization_force        20.0
charge_correction         off

[intervals]
output                    5
non_bond                  10
energy                    5
trajectory                5

[files]
topology                  system.top
fep                       system.fep
{seed_lines}final                     final.re
energy                    run.en
trajectory                run.dcd

[lambdas]
{:.6} {:.6}
",
            lam[0], lam[1]
        )
    }

    fn f64_max_lincs_rel_error(lincs: &crate::lincs::Lincs, x: &[f64]) -> (f64, usize, f64) {
        let dist = |i: usize, j: usize| -> f64 {
            let dx = x[3 * i] - x[3 * j];
            let dy = x[3 * i + 1] - x[3 * j + 1];
            let dz = x[3 * i + 2] - x[3 * j + 2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };
        let mut max_err = 0.0f64;
        let mut worst = 0usize;
        let mut q_err = 0.0f64;
        for k in 0..lincs.len() {
            let r = dist(lincs.atom_i[k], lincs.atom_j[k]);
            let rel = (r / lincs.target[k] - 1.0).abs();
            assert!(
                rel.is_finite(),
                "non-finite LINCS distance at constraint {k}"
            );
            if k == 0 {
                q_err = rel;
            }
            if rel > max_err {
                max_err = rel;
                worst = k;
            }
        }
        (max_err, worst, q_err)
    }

    fn strip_md_loop_timing(log: &[u8]) -> String {
        String::from_utf8_lossy(log)
            .lines()
            .filter(|l| !l.starts_with("MD loop: "))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Criterion IV.4 (`docs/restart-continuity-on-integration.md`): two-window
    /// FEP chain with a lambda-dependent Q `[shake_constraints]` bond under
    /// LINCS (`constraint_rules dev`, `LINCS SETTLE`), covering:
    /// - (a) target shift > 1e-6 relative: `lincs_satisfied` false, projection
    ///   runs, window 1 byte-identical to `lincs_reproject_restart on` (base);
    /// - (b) target shift < 1e-6 relative (initially within tolerance):
    ///   projection skipped, after step 1 all LINCS constraints hold to <= 1e-6
    ///   against the new targets in f64;
    /// - (c) same targets, new lambda (plain chained window): projection
    ///   skipped, step-0 difference <= 2.2e-7 A.
    #[test]
    fn lincs_restart_changed_lambda_and_targets_iv4() {
        let top = iv4_benzene_water_topology();
        let natom = top.nat_pro;
        let lam0 = [0.75, 0.25];
        let lam1 = [0.25, 0.75];
        let n_steps = 25usize;

        let cases = [
            ("a_gt_tol", 1.38, 1.46),
            ("b_lt_tol", 1.399_999_3, 1.400_000_7),
            ("c_same_target", 1.40, 1.40),
        ];

        for (mode, fast) in [("exact", false), ("fast", true)] {
            for &(case_name, d1, d2) in &cases {
                let loaded = Loaded {
                    fep: Some(fep::load(&iv4_fep_text(d1, d2), &top).unwrap()),
                    top: top.clone(),
                };
                let t0 = lam0[0] * d1 + lam0[1] * d2;
                let t1 = lam1[0] * d1 + lam1[1] * d2;
                let rel_target_shift = ((t1 - t0) / t1).abs();

                struct Iv4Run {
                    fin: Finished,
                    re_path: PathBuf,
                    re: Vec<u8>,
                    en: Option<Vec<u8>>,
                    dcd: Option<Vec<u8>>,
                    frames: Vec<crate::energy_table::Frame>,
                    log: Vec<u8>,
                }

                let run_one = |tag: &str,
                               steps: usize,
                               lam: [f64; 2],
                               restart: Option<PathBuf>,
                               reproject_on: bool|
                 -> Iv4Run {
                    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
                    let dir = std::env::temp_dir().join(format!(
                        "rustfep_iv4_{mode}_{case_name}_{tag}_{}_{id}",
                        std::process::id()
                    ));
                    std::fs::create_dir_all(&dir).unwrap();
                    let inp =
                        input::parse(&iv4_input_text(steps, lam, restart.is_some(), reproject_on))
                            .unwrap();
                    let out = Outputs {
                        energy: (steps > 0).then(|| dir.join("run.en")),
                        trajectory: (steps > 0).then(|| dir.join("run.dcd")),
                        restart: Some(dir.join("final.re")),
                    };
                    let start = match restart {
                        None => Start::Topology,
                        Some(path) => Start::RestartFile {
                            path,
                            name: "restart.re".into(),
                        },
                    };
                    let mut frames = Vec::new();
                    let mut log = Vec::new();
                    let fin = run_loaded_configured(
                        &inp,
                        &loaded,
                        start,
                        &out,
                        |f| frames.push(table_frame(&inp, &f)),
                        &mut log,
                        |sys| {
                            sys.set_metal(false)?;
                            sys.set_fast(fast);
                            Ok(())
                        },
                    )
                    .unwrap();
                    let re_path = dir.join("final.re");
                    let re = std::fs::read(&re_path).unwrap();
                    let en = out.energy.as_ref().map(|p| std::fs::read(p).unwrap());
                    let dcd = out.trajectory.as_ref().map(|p| std::fs::read(p).unwrap());
                    Iv4Run {
                        fin,
                        re_path,
                        re,
                        en,
                        dcd,
                        frames,
                        log,
                    }
                };

                // Window 0: N = 25 steps at lambda0 from topology + Maxwell velocities.
                let w0 = run_one("w0", n_steps, lam0, None, false);
                assert!(!w0.fin.skipped_lincs_reproject);
                assert_eq!(w0.fin.system.constraints.lincs_solute, 12);
                assert_eq!(w0.fin.system.constraints.settle_constraints, 12);
                assert_eq!(w0.fin.system.shake.constraints(), 0);
                let w0_lincs = w0.fin.system.constraints.lincs.as_ref().unwrap();
                assert_eq!(w0_lincs.components(), (0, 0, 12));
                assert!((w0_lincs.target[0] - t0).abs() <= 1e-15);

                let w0_re = Restart::read(&w0.re, natom, false).unwrap();
                let (w0_end_err, _, w0_end_q_err) = f64_max_lincs_rel_error(w0_lincs, &w0_re.x);
                assert!(
                    w0_end_err > 1.0e-12 && w0_end_err <= 1.0e-6,
                    "{mode} {case_name}: expected post-step LINCS residual in (1e-12, 1e-6], got {w0_end_err:.3e}"
                );

                // Inspect Window 1 startup state before `run_loaded_configured` touches `x`.
                let inp_w1_probe =
                    input::parse(&iv4_input_text(n_steps, lam1, true, false)).unwrap();
                let sys_w1_probe =
                    System::try_new(&loaded.top, loaded.fep.as_ref(), &inp_w1_probe).unwrap();
                let w1_lincs_probe = sys_w1_probe.constraints.lincs.as_ref().unwrap();
                assert!((w1_lincs_probe.target[0] - t1).abs() <= 1e-15);
                let satisfied_at_w1_start = sys_w1_probe.constraints.lincs_satisfied(&w0_re.x);
                let (pre_err, pre_worst, pre_q_err) =
                    f64_max_lincs_rel_error(w1_lincs_probe, &w0_re.x);

                // Run Window 1 at steps = 0 (step-0 check), steps = 1 (after first step), and steps = 25.
                let w1_0_off = run_one("w1_s0_off", 0, lam1, Some(w0.re_path.clone()), false);
                let w1_0_on = run_one("w1_s0_on", 0, lam1, Some(w0.re_path.clone()), true);

                let w1_1_off = run_one("w1_s1_off", 1, lam1, Some(w0.re_path.clone()), false);
                let w1_1_on = run_one("w1_s1_on", 1, lam1, Some(w0.re_path.clone()), true);

                let w1_n_off = run_one("w1_sn_off", n_steps, lam1, Some(w0.re_path.clone()), false);
                let w1_n_on = run_one("w1_sn_on", n_steps, lam1, Some(w0.re_path.clone()), true);

                // `lincs_reproject_restart on` (base path) never skips `project_initial`.
                assert!(!w1_0_on.fin.skipped_lincs_reproject);
                assert!(!w1_1_on.fin.skipped_lincs_reproject);
                assert!(!w1_n_on.fin.skipped_lincs_reproject);

                // In-memory `Start::State` continuation takes the same branch and writes the same `final.re`.
                {
                    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
                    let dir = std::env::temp_dir().join(format!(
                        "rustfep_iv4_{mode}_{case_name}_state_{}_{id}",
                        std::process::id()
                    ));
                    std::fs::create_dir_all(&dir).unwrap();
                    let inp_s = input::parse(&iv4_input_text(n_steps, lam1, true, false)).unwrap();
                    let out_s = Outputs {
                        energy: Some(dir.join("run.en")),
                        trajectory: Some(dir.join("run.dcd")),
                        restart: Some(dir.join("final.re")),
                    };
                    let mut log_s = Vec::new();
                    let fin_s = run_loaded_configured(
                        &inp_s,
                        &loaded,
                        Start::State(w0.fin.state.clone()),
                        &out_s,
                        |_| {},
                        &mut log_s,
                        |sys| {
                            sys.set_metal(false)?;
                            sys.set_fast(fast);
                            Ok(())
                        },
                    )
                    .unwrap();
                    assert_eq!(
                        fin_s.skipped_lincs_reproject,
                        w1_n_off.fin.skipped_lincs_reproject
                    );
                    assert_eq!(std::fs::read(dir.join("final.re")).unwrap(), w1_n_off.re);
                }

                let (dx0, dv0) = max_re_diff(&w1_0_off.re, &w1_0_on.re, natom);
                let (dx1, dv1) = max_re_diff(&w1_1_off.re, &w1_1_on.re, natom);
                let (dxn, dvn) = max_re_diff(&w1_n_off.re, &w1_n_on.re, natom);

                let dupot0 = (w1_0_off.fin.energies.totals(&lam1).potential
                    - w1_0_on.fin.energies.totals(&lam1).potential)
                    .abs();
                let dupot1 = (w1_1_off.fin.energies.totals(&lam1).potential
                    - w1_1_on.fin.energies.totals(&lam1).potential)
                    .abs();
                let dupotn = (w1_n_off.fin.energies.totals(&lam1).potential
                    - w1_n_on.fin.energies.totals(&lam1).potential)
                    .abs();
                let deq1 = (w1_1_off.fin.q[0].total - w1_1_on.fin.q[0].total)
                    .abs()
                    .max((w1_1_off.fin.q[1].total - w1_1_on.fin.q[1].total).abs());
                let deqn = (w1_n_off.fin.q[0].total - w1_n_on.fin.q[0].total)
                    .abs()
                    .max((w1_n_off.fin.q[1].total - w1_n_on.fin.q[1].total).abs());

                let lincs_1_off = w1_1_off.fin.system.constraints.lincs.as_ref().unwrap();
                let (step1_err_state, step1_worst, step1_q_err) =
                    f64_max_lincs_rel_error(lincs_1_off, &w1_1_off.fin.state.x);
                let r1_off = Restart::read(&w1_1_off.re, natom, false).unwrap();
                let (step1_err_re, _, _) = f64_max_lincs_rel_error(lincs_1_off, &r1_off.x);
                assert_eq!(step1_err_state.to_bits(), step1_err_re.to_bits());

                let lincs_n_off = w1_n_off.fin.system.constraints.lincs.as_ref().unwrap();
                let (stepn_err, _, stepn_q_err) =
                    f64_max_lincs_rel_error(lincs_n_off, &w1_n_off.fin.state.x);

                println!(
                    "IV.4 [{mode:5}] {case_name:13}: t0={t0:.9} -> t1={t1:.9} (d_rel={rel_target_shift:.3e}) | \
                     w0_end_err={w0_end_err:.3e} (q={w0_end_q_err:.3e}) | \
                     w1_pre_err={pre_err:.3e} (worst={pre_worst}, q={pre_q_err:.3e}), lincs_satisfied={satisfied_at_w1_start}, \
                     skipped={} | step0: max|dx|={dx0:.3e} A, max|dv|={dv0:.3e}, |dUpot|={dupot0:.3e} | \
                     step1: f64_err={step1_err_state:.3e} (worst={step1_worst}, q={step1_q_err:.3e}), \
                     max|dx|={dx1:.3e} A, max|dv|={dv1:.3e}, |dUpot|={dupot1:.3e}, max|dEQ|={deq1:.3e} | \
                     step{n_steps}: f64_err={stepn_err:.3e} (q={stepn_q_err:.3e}), \
                     max|dx|={dxn:.3e} A, max|dv|={dvn:.3e}, |dUpot|={dupotn:.3e}, max|dEQ|={deqn:.3e}",
                    w1_n_off.fin.skipped_lincs_reproject
                );

                match case_name {
                    "a_gt_tol" => {
                        assert!(rel_target_shift > 1.0e-6);
                        assert!(!satisfied_at_w1_start);
                        assert!(pre_err > 1.0e-6);
                        assert!(!w1_0_off.fin.skipped_lincs_reproject);
                        assert!(!w1_1_off.fin.skipped_lincs_reproject);
                        assert!(!w1_n_off.fin.skipped_lincs_reproject);
                        assert_eq!(
                            w1_0_off.re, w1_0_on.re,
                            "{mode} case (a): step-0 final.re differs"
                        );
                        assert_eq!(
                            w1_1_off.re, w1_1_on.re,
                            "{mode} case (a): step-1 final.re differs"
                        );
                        assert_eq!(
                            w1_n_off.re, w1_n_on.re,
                            "{mode} case (a): step-25 final.re differs"
                        );
                        assert_eq!(w1_n_off.en, w1_n_on.en, "{mode} case (a): run.en differs");
                        assert_eq!(
                            w1_n_off.dcd, w1_n_on.dcd,
                            "{mode} case (a): run.dcd differs"
                        );
                        assert_eq!(
                            w1_n_off.frames, w1_n_on.frames,
                            "{mode} case (a): energy_table frames differ"
                        );
                        assert_eq!(
                            strip_md_loop_timing(&w1_n_off.log),
                            strip_md_loop_timing(&w1_n_on.log),
                            "{mode} case (a): run log differs"
                        );
                        assert!(step1_err_state <= 1.0e-6);
                        assert!(stepn_err <= 1.0e-6);
                    }
                    "b_lt_tol" => {
                        assert!(rel_target_shift > 0.0 && rel_target_shift < 1.0e-6);
                        assert!(satisfied_at_w1_start);
                        assert!(pre_err <= 1.0e-6);
                        assert!(w1_0_off.fin.skipped_lincs_reproject);
                        assert!(w1_1_off.fin.skipped_lincs_reproject);
                        assert!(w1_n_off.fin.skipped_lincs_reproject);
                        assert_eq!(w1_0_off.fin.state.x, w0_re.x);
                        assert_eq!(w1_0_off.fin.state.v, w0_re.v);
                        assert!(
                            step1_err_state <= 1.0e-6,
                            "{mode} case (b): post-step-1 LINCS error {step1_err_state:.3e} > 1e-6"
                        );
                        assert!(
                            stepn_err <= 1.0e-6,
                            "{mode} case (b): post-step-{n_steps} LINCS error {stepn_err:.3e} > 1e-6"
                        );
                    }
                    "c_same_target" => {
                        assert_eq!(rel_target_shift, 0.0);
                        assert!(
                            (w0.fin.energies.totals(&lam0).potential
                                - w1_0_off.fin.energies.totals(&lam1).potential)
                                .abs()
                                > 1.0e-3,
                            "{mode} case (c): lambda change must alter Hamiltonian potential"
                        );
                        assert!(satisfied_at_w1_start);
                        assert!(pre_err <= 1.0e-6);
                        assert!(w1_0_off.fin.skipped_lincs_reproject);
                        assert!(w1_1_off.fin.skipped_lincs_reproject);
                        assert!(w1_n_off.fin.skipped_lincs_reproject);
                        assert_eq!(w1_0_off.fin.state.x, w0_re.x);
                        assert_eq!(w1_0_off.fin.state.v, w0_re.v);
                        assert_eq!(dv0, 0.0);
                        assert!(
                            dx0 > 0.0 && dx0 <= 2.2e-7,
                            "{mode} case (c): expected step-0 max|dx| in (0, 2.2e-7] A, got {dx0:.3e}"
                        );
                        assert!(step1_err_state <= 1.0e-6);
                        assert!(stepn_err <= 1.0e-6);
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn measure_metal_restart_ds_loss_at_step_25() {
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let natom = top.nat_pro;
        let start_path = fixture("solvated/thrombin_relaxed.re");
        for kind in ["gapsys", "beutler", "linear"] {
            let fep_src = match kind {
                "gapsys" => nonlinear_fep_text("GAPSYS"),
                "beutler" => nonlinear_fep_text("BEUTLER"),
                "linear" => std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
                _ => unreachable!(),
            };
            let loaded = Loaded {
                fep: Some(fep::load(&fep_src, &top).unwrap()),
                top: top.clone(),
            };
            let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rustfep_ds_loss_{kind}_{}_{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let inp = input::parse(&system_input_text(kind, 25)).unwrap();
            let out = Outputs {
                energy: (kind == "linear").then(|| dir.join("run.en")),
                trajectory: Some(dir.join("run.dcd")),
                restart: Some(dir.join("final.re")),
            };
            let mut log_buf = Vec::new();
            let _ = run_loaded_configured(
                &inp,
                &loaded,
                Start::RestartFile {
                    path: start_path.clone(),
                    name: "restart.re".into(),
                },
                &out,
                |_| {},
                &mut log_buf,
                |sys| {
                    sys.set_metal(true)?;
                    Ok(())
                },
            )
            .unwrap();
            let re_bytes = std::fs::read(dir.join("final.re")).unwrap();
            let r = Restart::read(&re_bytes, natom, false).unwrap();

            // Replay the identical 25-step GPU-resident batch directly without
            // `run_loaded`'s post-loop `pot_energy` (which calls `upload_positions`
            // for the FINAL ENERGIES summary block and overwrites `gpu.atoms`).
            let mut sys = System::try_new(&loaded.top, loaded.fep.as_ref(), &inp).unwrap();
            sys.set_metal(true).unwrap();
            let (mut x, mut v) = apply_start(
                &mut sys,
                &inp,
                &loaded,
                Start::RestartFile {
                    path: start_path.clone(),
                    name: "restart.re".into(),
                },
            )
            .unwrap();
            if !sys.constraints.lincs_satisfied(&x) {
                sys.project_initial(&mut x).unwrap();
            }
            sys.begin_md_run(&mut v);
            let _ = sys.temperature(&mut v);
            sys.ensure_q_lists_for_gpu(&x);
            let gpu_rebuild = sys.can_gpu_rebuild();
            let mut specs: Vec<crate::md::GpuBatchStepSpec> = (0..25usize)
                .map(|s| {
                    let log_block = qgpu_log::wants_block(s, inp.iout_cycle);
                    let sample =
                        inp.iene_cycle > 0 && s > 0 && s.is_multiple_of(inp.iene_cycle as usize);
                    let foreign = sys
                        .foreign
                        .as_ref()
                        .is_some_and(|fw| s > 0 && s.is_multiple_of(fw.iene_cycle));
                    crate::md::GpuBatchStepSpec {
                        observed: log_block || sample || foreign,
                        foreign,
                        want_trj: inp.itrj_cycle > 0
                            && s > 0
                            && s.is_multiple_of(inp.itrj_cycle as usize),
                        want_grms: log_block && inp.force_rms,
                        rebuild_lists: gpu_rebuild && s.is_multiple_of(sys.nb_cycle),
                    }
                })
                .collect();
            if let Some(last) = specs.last_mut() {
                last.want_trj = false;
            }
            let pending = sys.begin_gpu_batch(0, specs, &x, &v).unwrap().unwrap();
            let _ = sys.complete_gpu_batch(pending, &mut x, &mut v).unwrap();
            assert_eq!(x, r.x, "{kind}: batch final x must match final.re bits");
            assert_eq!(v, r.v, "{kind}: batch final v must match final.re bits");

            let report = sys
                .inspect_metal_restart_ds_loss(&r.v)
                .expect("Metal active");
            println!("=== Metal step-25 Ds -> .re round-trip loss ({kind}) ===\n{report}");
        }
    }

    /// Issue #65 (item 1): `Start::State(initial_state(Start::Topology))` must
    /// equal a direct `Start::Topology` run even with `iseed <= 0` (negative
    /// seed or library/Python API), running the start-up LINCS projection when
    /// topology coordinates already lie within the 1e-6 LINCS step tolerance.
    /// Genuine continuation states (`is_restart == true`, from a restart file
    /// or a completed run) still skip redundant re-projection.
    #[test]
    fn initial_state_topology_provenance_projects_lincs() {
        use crate::topology::{
            AtomType, Bond, BondType, Boundary, ChargeGroup, MAX_NBR_RANGE, NLJTYP, Residue,
        };

        let target = 1.09_f64;
        // Relative bond error 5e-7: satisfies LINCS step tolerance (1e-6), so a
        // continuation skips re-projection, while a topology start must project
        // tightly (< 1e-12).
        let perturbed = target * (1.0 + 5.0e-7);
        let top = Topology {
            version: 5.06,
            title: "ch_dimer".into(),
            date: String::new(),
            pdb_file: String::new(),
            lib_files: String::new(),
            forcefield: String::new(),
            prm_file: String::new(),
            ff_type: 2,
            nat_pro: 2,
            nat_solute: 2,
            xtop: vec![0.0, 0.0, 0.0, perturbed, 0.0, 0.0],
            iac: vec![1, 2],
            bonds: vec![Bond { i: 1, j: 2, cod: 1 }],
            nbonds_solute: 1,
            bond_types: vec![BondType {
                fk: 340.0,
                bnd0: target,
                sybyl: String::new(),
            }],
            angles: Vec::new(),
            nangles_solute: 0,
            angle_types: Vec::new(),
            torsions: Vec::new(),
            ntors_solute: 0,
            torsion_types: Vec::new(),
            impropers: Vec::new(),
            nimps_solute: 0,
            imp_type: 1,
            improper_types: Vec::new(),
            crg: vec![0.0, 0.0],
            charge_groups: vec![ChargeGroup {
                iswitch: 1,
                first: 1,
                last: 2,
            }],
            ncgp_solute: 1,
            iuse_switch_atom: 1,
            cgpatom: vec![1, 2],
            ivdw_rule: 2,
            el14_scale: 0.8333,
            coulomb_constant: 332.0,
            atom_types: vec![
                AtomType {
                    mass: 12.01,
                    avdw: [0.0; NLJTYP],
                    bvdw: [0.0; NLJTYP],
                    name: "C".into(),
                    sybyl: String::new(),
                },
                AtomType {
                    mass: 1.008,
                    avdw: [0.0; NLJTYP],
                    bvdw: [0.0; NLJTYP],
                    name: "H".into(),
                    sybyl: String::new(),
                },
            ],
            lj2: Vec::new(),
            heavy: vec![true, false],
            n14nbrs: 0,
            list14: vec![[false; MAX_NBR_RANGE]; 2],
            list14long: Vec::new(),
            nexnbrs: 1,
            listex: vec![
                {
                    let mut row = [false; MAX_NBR_RANGE];
                    row[0] = true;
                    row
                },
                [false; MAX_NBR_RANGE],
            ],
            listexlong: Vec::new(),
            residues: vec![Residue {
                start: 1,
                name: "CH".into(),
            }],
            nres_solute: 1,
            istart_mol: vec![1],
            solvent_type: 0,
            boundary: Boundary::Sphere {
                rexcl_o: 20.0,
                rexcl_i: None,
                rwat: 20.0,
                xpcent: [0.0; 3],
                xwcent: [0.0; 3],
                nexats: 0,
                nexwat: 0,
                excl: vec![false, false],
            },
        };
        let loaded = Loaded { top, fep: None };

        let bond_rel_err = |x: &[f64]| -> f64 {
            let d = ((x[3] - x[0]).powi(2) + (x[4] - x[1]).powi(2) + (x[5] - x[2]).powi(2)).sqrt();
            (d - target).abs() / target
        };

        for seed in [0, -1] {
            let text = format!(
                "\
[MD]
steps                     0
stepsize                  1.0
temperature               298.0
bath_coupling             10.0
random_seed               {seed}
constrain_hydrogens       on
constrain_solvent         off
lrf                       off

[cut-offs]
solute_solvent            10.0
solute_solute             10.0
solvent_solvent           10.0

[sphere]
shell_force               0.0
shell_radius              20.0

[solvent]
radial_force              0.0
polarization              off

[intervals]
output                    1
non_bond                  25
energy                    0
trajectory                0

[files]
topology                  system.top
final                     final.re
"
            );
            // Parse with a positive seed first if the CLI parser rejects `random_seed 0`
            // without a restart, then set `iseed` directly (the library/Python path).
            let mut inp = input::parse(&text.replace(
                &format!("random_seed               {seed}"),
                "random_seed               1\ninitial_temperature       298.0",
            ))
            .unwrap();
            inp.iseed = seed;

            let (st_topo, _) = initial_state(&inp, &loaded, Start::Topology).unwrap();
            assert!(
                !st_topo.is_restart,
                "topology initial_state must not be a restart"
            );
            let (st_topo_nested, _) =
                initial_state(&inp, &loaded, Start::State(st_topo.clone())).unwrap();
            assert!(
                !st_topo_nested.is_restart,
                "topology provenance must survive initial_state(Start::State)"
            );

            let mut log_direct = Vec::new();
            let fin_direct = run_loaded_configured(
                &inp,
                &loaded,
                Start::Topology,
                &Outputs::default(),
                |_| {},
                &mut log_direct,
                |sys| {
                    sys.set_metal(false)?;
                    Ok(())
                },
            )
            .unwrap();

            let mut log_via_state = Vec::new();
            let fin_via_state = run_loaded_configured(
                &inp,
                &loaded,
                Start::State(st_topo.clone()),
                &Outputs::default(),
                |_| {},
                &mut log_via_state,
                |sys| {
                    sys.set_metal(false)?;
                    Ok(())
                },
            )
            .unwrap();

            assert_eq!(fin_direct.system.constraints.lincs_solute, 1);
            assert!(!fin_direct.skipped_lincs_reproject);
            assert!(
                !fin_via_state.skipped_lincs_reproject,
                "seed={seed}: Start::State(initial_state(Start::Topology)) must project LINCS"
            );
            assert!(bond_rel_err(&fin_direct.state.x) < 1.0e-12);
            assert_eq!(fin_via_state.state, fin_direct.state);
            assert!(fin_via_state.state.is_restart);
            let strip_timing = |bytes: &[u8]| -> Vec<String> {
                String::from_utf8(bytes.to_vec())
                    .unwrap()
                    .lines()
                    .filter(|l| !l.starts_with("MD loop:"))
                    .map(str::to_owned)
                    .collect()
            };
            assert_eq!(strip_timing(&log_via_state), strip_timing(&log_direct));

            // A continuation state (either `is_restart: true` in memory or loaded via
            // `Start::RestartFile`) with the same 5e-7 residual still skips re-projection.
            let st_cont = State {
                is_restart: true,
                ..st_topo.clone()
            };
            let mut log_cont = Vec::new();
            let fin_cont = run_loaded_configured(
                &inp,
                &loaded,
                Start::State(st_cont),
                &Outputs::default(),
                |_| {},
                &mut log_cont,
                |sys| {
                    sys.set_metal(false)?;
                    Ok(())
                },
            )
            .unwrap();
            assert!(
                fin_cont.skipped_lincs_reproject,
                "seed={seed}: continuation Start::State must skip redundant LINCS re-projection"
            );
            assert_eq!(fin_cont.state.x, st_topo.x);

            let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let re_path = std::env::temp_dir().join(format!(
                "rustfep_issue65_prov_{}_{id}.re",
                std::process::id()
            ));
            std::fs::write(&re_path, st_topo.restart_bytes()).unwrap();
            let (st_re, _) = initial_state(
                &inp,
                &loaded,
                Start::RestartFile {
                    path: re_path.clone(),
                    name: "start.re".into(),
                },
            )
            .unwrap();
            assert!(st_re.is_restart);
            let mut log_re_direct = Vec::new();
            let fin_re_direct = run_loaded_configured(
                &inp,
                &loaded,
                Start::RestartFile {
                    path: re_path.clone(),
                    name: "start.re".into(),
                },
                &Outputs::default(),
                |_| {},
                &mut log_re_direct,
                |sys| {
                    sys.set_metal(false)?;
                    Ok(())
                },
            )
            .unwrap();
            let mut log_re_state = Vec::new();
            let fin_re_state = run_loaded_configured(
                &inp,
                &loaded,
                Start::State(st_re),
                &Outputs::default(),
                |_| {},
                &mut log_re_state,
                |sys| {
                    sys.set_metal(false)?;
                    Ok(())
                },
            )
            .unwrap();
            let _ = std::fs::remove_file(&re_path);
            assert!(fin_re_direct.skipped_lincs_reproject);
            assert!(fin_re_state.skipped_lincs_reproject);
            assert_eq!(fin_re_state.state, fin_re_direct.state);
            assert_eq!(fin_re_state.state.x, st_topo.x);
        }
    }
}
