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
//! (docs/fire-minimiser.md); without `minimize_method` rustFEP keeps Q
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
    /// Energy-table frames at the `.en` steps (docs/energy-table.md), when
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

/// Where a run streams its energy-table rows (docs/foreign-work-table.md).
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

/// The energy-table record of an energy frame (docs/energy-table.md),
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
    /// would be (`theta_corr` only when it has one value per shell).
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
    let (mut x, mut v) = apply_start(&mut sys, inp, loaded, start)?;
    // prep_sim
    if let (true, true, Some(len)) = (inp.periodic, inp.control_box, inp.new_boxl) {
        sys.control_box(len)?;
    }
    // init_constraints (Q dev rules): initial LINCS projection.
    sys.project_initial(&mut x)?;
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
    };
    Ok(Finished {
        summary,
        state,
        energies: e,
        q: eq,
        temperatures: t,
        system: sys,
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
    let mut sys = System::try_new(&loaded.top, loaded.fep.as_ref(), inp)?;
    let (x, v) = apply_start(&mut sys, inp, loaded, start)?;
    let state = State {
        periodic_box: sys.pbc.map(|b| (b.len, b.center)),
        theta_corr: theta(&sys),
        x,
        v,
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
