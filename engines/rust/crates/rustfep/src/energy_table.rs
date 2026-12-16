//! An appendable CSV table of energy frames (specifications/energy-table.md).
//!
//! One row per energy frame (the `.en` steps), identified by a run label,
//! the step and the λ vector, with the system terms of QGPU's run log, Q's
//! temperatures and every per-state Q-atom term unweighted as in the `.en`
//! file. Runs with `[foreign_lambdas]` add the foreign targets and works
//! (specifications/foreign-work-table.md). REST2 runs identify the source and target
//! scales and use separate work names (docs/qgpu-rest-output.md). Runs
//! with `[lambda_scaling]` (NEQ switching) add the switched λ, dU/dλ and
//! the accumulated work (specifications/energy-table.md). Many runs append to one
//! file; reals use Rust's shortest round-trip form, so each value reads
//! back exactly.

use crate::energy_file::QStateEnergies;
use crate::md::{Energies, Temperatures};
use std::io::Write;
use std::path::Path;

/// System columns after the temperatures (QGPU run-log names).
pub const SYSTEM_TERMS: [&str; 27] = [
    "p_Ubond",
    "p_Uangle",
    "p_Utor",
    "p_Uimp",
    "w_Ubond",
    "w_Uangle",
    "w_Utor",
    "w_Uimp",
    "qp_Ubond",
    "qp_Uangle",
    "qp_Utor",
    "qp_Uimp",
    "pp_Ucoul",
    "pp_Uvdw",
    "pw_Ucoul",
    "pw_Uvdw",
    "ww_Ucoul",
    "ww_Uvdw",
    "qx_Ucoul",
    "qx_Uvdw",
    "LRF",
    "Uradx",
    "Upolx",
    "Ushell",
    "Ufix",
    "Upres",
    "Urestr",
];

/// Per-state columns (suffixed `_k`, k = 1..N), unweighted as in `.en`.
pub const Q_TERMS: [&str; 14] = [
    "SUM", "Ubond", "Uangle", "Utor", "Uimp", "Ucoul", "Uvdw", "Urestr", "qq_Ucoul", "qq_Uvdw",
    "qp_Ucoul", "qp_Uvdw", "qw_Ucoul", "qw_Uvdw",
];

/// Total, potential and kinetic energy, then Q's temperatures.
pub const ENERGY_AND_TEMPERATURE: [&str; 7] = [
    "Utot",
    "Upot",
    "Ukin",
    "Temp",
    "Tfree",
    "Tfree_solute",
    "Tfree_solvent",
];

/// The foreign-Hamiltonian works of a frame: the soft-core
/// method and its parameters, the target state-2 weights
/// (`[foreign_lambdas]`) and `W_k = H(target_k) - H(source)` (kcal/mol).
#[derive(Debug, Clone, PartialEq)]
pub struct ForeignWork {
    /// `gapsys`, `beutler` or `none` (linear FEP).
    pub method: String,
    /// Gapsys: α_LJ, α_Q, σ_Q; Beutler: α_LJ, α_C.
    pub parameters: Vec<f64>,
    pub targets: Vec<f64>,
    pub work: Vec<f64>,
}

/// Soft-core parameter columns (`softcore_param_1..3`).
pub const SOFTCORE_PARAMETERS: usize = 3;

/// The NEQ columns, last in the row (runs with `[lambda_scaling]` only).
pub const NEQ_COLUMNS: [&str; 3] = ["neq_lambda", "neq_dUdl", "neq_work"];

/// The non-equilibrium switching state of a frame (Q main's
/// `[lambda_scaling]`), from the step's own `pot_energy` call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeqFrame {
    /// The switched λ of state 1 at this step (state 2 is `1 - lambda`).
    pub lambda: f64,
    /// dU/dλ at this step (Q's `dU_dlambda`, kcal/mol).
    pub du_dlambda: f64,
    /// The work accumulated after this step (Q's `work_accumulated`,
    /// kcal/mol), as the log's NEQ line at this step prints it.
    pub work: f64,
}

/// Effective REST2 factors, in the same order as the foreign targets.
#[derive(Debug, Clone, PartialEq)]
pub struct RestScales {
    pub source: f64,
    pub targets: Vec<f64>,
}

/// One energy frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub step: usize,
    pub time_ps: f64,
    pub lambdas: Vec<f64>,
    /// `Utot, Upot, Ukin, Temp, Tfree, Tfree_solute, Tfree_solvent`.
    pub energy_and_temperature: [f64; 7],
    /// In the order of [`SYSTEM_TERMS`].
    pub system: [f64; 27],
    /// Per state, in the order of [`Q_TERMS`].
    pub q: Vec<[f64; 14]>,
    /// Foreign works (runs with `[foreign_lambdas]` only).
    pub foreign: Option<ForeignWork>,
    /// Omitted when both the source and all targets have scale one.
    pub rest: Option<RestScales>,
    /// NEQ switching (runs with `[lambda_scaling]` only).
    pub neq: Option<NeqFrame>,
}

impl Frame {
    /// The frame of a force evaluation `e` with per-state energies `eq` (as
    /// written to the `.en` file) and temperatures `t`.
    pub fn new(
        step: usize,
        time_ps: f64,
        lambdas: &[f64],
        e: &Energies,
        eq: &[QStateEnergies],
        t: &Temperatures,
    ) -> Frame {
        let tot = e.totals(lambdas);
        let upot = tot.potential;
        let system = [
            e.bond,
            e.angle,
            e.torsion,
            e.improper,
            e.w_bond,
            e.w_angle,
            e.w_torsion,
            e.w_improper,
            tot.q[0],
            tot.q[1],
            tot.q[2],
            tot.q[3],
            e.pp_el,
            e.pp_vdw,
            e.pw_el,
            e.pw_vdw,
            e.ww_el,
            e.ww_vdw,
            tot.qx.0,
            tot.qx.1,
            e.lrf,
            e.radial,
            e.water_pol,
            e.shell,
            e.fix,
            tot.protein,
            tot.restraint,
        ];
        let q = eq
            .iter()
            .map(|s| {
                [
                    s.total,
                    s.q[0],
                    s.q[1],
                    s.q[2],
                    s.q[3],
                    s.qx.0,
                    s.qx.1,
                    s.restraint,
                    s.qq.0,
                    s.qq.1,
                    s.qp.0,
                    s.qp.1,
                    s.qw.0,
                    s.qw.1,
                ]
            })
            .collect();
        Frame {
            step,
            time_ps,
            lambdas: lambdas.to_vec(),
            energy_and_temperature: [
                upot + t.kinetic,
                upot,
                t.kinetic,
                t.temp,
                t.tfree,
                t.tfree_solute,
                t.tfree_solvent,
            ],
            system,
            q,
            foreign: None,
            rest: e.rest_scale.is_scaled().then(|| RestScales {
                source: e.rest_scale.full,
                targets: Vec::new(),
            }),
            neq: None,
        }
    }

    /// The number of foreign targets (0 without foreign works).
    pub fn ntargets(&self) -> usize {
        self.foreign.as_ref().map_or(0, |f| f.targets.len())
    }
}

/// The header line for `nstates` states and `ntargets` foreign targets
/// (with its newline), without NEQ columns.
pub fn header(nstates: usize, ntargets: usize) -> String {
    header_with(nstates, ntargets, false)
}

/// [`header`], with the [`NEQ_COLUMNS`] at the end when `neq`.
pub fn header_with(nstates: usize, ntargets: usize, neq: bool) -> String {
    header_with_rest(nstates, ntargets, neq, false)
}

/// A REST2 table identifies each Hamiltonian by both λ and scale. Use
/// distinct work column names so older λ-only BAR readers fail closed.
pub fn header_with_rest(nstates: usize, ntargets: usize, neq: bool, rest: bool) -> String {
    let mut cols: Vec<String> = ["run", "part", "step", "time_ps"]
        .map(String::from)
        .to_vec();
    cols.extend((1..=nstates).map(|k| format!("lambda_{k}")));
    cols.extend(ENERGY_AND_TEMPERATURE.map(String::from));
    cols.extend(SYSTEM_TERMS.map(String::from));
    for k in 1..=nstates {
        cols.extend(Q_TERMS.iter().map(|n| format!("{n}_{k}")));
    }
    if ntargets > 0 {
        cols.push("softcore_method".into());
        cols.extend((1..=SOFTCORE_PARAMETERS).map(|k| format!("softcore_param_{k}")));
    }
    cols.extend((1..=ntargets).map(|k| format!("foreign_lambda_{k}")));
    if rest {
        cols.push("rest_scale".into());
        cols.extend((1..=ntargets).map(|k| format!("foreign_rest_{k}")));
    }
    let work = if rest { "rest_W" } else { "W" };
    cols.extend((1..=ntargets).map(|k| format!("{work}_{k}")));
    if neq {
        cols.extend(NEQ_COLUMNS.map(String::from));
    }
    cols.join(",") + "\n"
}

/// A CSV field: quoted when it holds a comma or a quote.
fn field(s: &str) -> String {
    if s.contains([',', '"']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Splits CSV text into records (RFC 4180 quoting, as [`rows`] writes it).
pub fn records(text: &str) -> Result<Vec<Vec<String>>, String> {
    let mut out = Vec::new();
    let mut record = Vec::new();
    let mut f = String::new();
    let mut quoted = false;
    let mut chars = text.chars().peekable();
    let mut any = false;
    while let Some(c) = chars.next() {
        any = true;
        if quoted {
            match c {
                '"' if chars.peek() == Some(&'"') => {
                    chars.next();
                    f.push('"');
                }
                '"' => quoted = false,
                _ => f.push(c),
            }
            continue;
        }
        match c {
            '"' => quoted = true,
            ',' => record.push(std::mem::take(&mut f)),
            '\r' => {}
            '\n' => {
                record.push(std::mem::take(&mut f));
                out.push(std::mem::take(&mut record));
                any = false;
            }
            _ => f.push(c),
        }
    }
    if quoted {
        return Err("unterminated quoted field".into());
    }
    if any {
        record.push(f);
        out.push(record);
    }
    Ok(out)
}

/// The rows of `frames` (each with its newline), labelled `run`, part
/// `part`.
pub fn rows(run: &str, part: usize, frames: &[Frame]) -> String {
    let width = frames.first().map_or(0, Frame::ntargets);
    let rest = frames.iter().any(|f| f.rest.is_some());
    rows_in(run, part, frames, width, rest)
}

/// Leave surplus target, scale and work cells empty on narrower runs.
fn rows_in(run: &str, part: usize, frames: &[Frame], width: usize, rest: bool) -> String {
    let run = field(run);
    let mut out = String::new();
    let num = |out: &mut String, v: f64| {
        out.push(',');
        out.push_str(&format!("{v:?}"));
    };
    for f in frames {
        out.push_str(&format!("{run},{part},{}", f.step));
        num(&mut out, f.time_ps);
        for &v in f
            .lambdas
            .iter()
            .chain(&f.energy_and_temperature)
            .chain(&f.system)
            .chain(f.q.iter().flatten())
        {
            num(&mut out, v);
        }
        let pad = ",".repeat(width.saturating_sub(f.ntargets()));
        if let Some(fw) = &f.foreign {
            out.push(',');
            out.push_str(&field(&fw.method));
            for k in 0..SOFTCORE_PARAMETERS {
                match fw.parameters.get(k) {
                    Some(&v) => num(&mut out, v),
                    None => out.push(','),
                }
            }
            for &v in &fw.targets {
                num(&mut out, v);
            }
            out.push_str(&pad);
        }
        if rest {
            if let Some(scales) = &f.rest {
                num(&mut out, scales.source);
                for &v in &scales.targets {
                    num(&mut out, v);
                }
            } else {
                for _ in 0..=f.ntargets() {
                    num(&mut out, 1.0);
                }
            }
            out.push_str(&pad);
        }
        if let Some(fw) = &f.foreign {
            for &v in &fw.work {
                num(&mut out, v);
            }
            out.push_str(&pad);
        }
        if let Some(n) = &f.neq {
            for v in [n.lambda, n.du_dlambda, n.work] {
                num(&mut out, v);
            }
        }
        out.push('\n');
    }
    out
}

/// What to do when the table already holds rows of the run's label.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IfExists {
    /// Refuse, leaving the file untouched.
    #[default]
    Error,
    /// Append as the next part (more sampling of the same run).
    Continue,
    /// Remove the label's rows first.
    Replace,
}

impl IfExists {
    /// `error`, `continue` or `replace`.
    pub fn parse(s: &str) -> Result<IfExists, String> {
        match s {
            "error" => Ok(IfExists::Error),
            "continue" => Ok(IfExists::Continue),
            "replace" => Ok(IfExists::Replace),
            _ => Err(format!(
                "if_exists must be error, continue or replace, not {s:?}"
            )),
        }
    }
}

/// The table can grow to hold more targets or to describe REST2 scales.
#[derive(Debug, Clone, Copy)]
struct Layout {
    nstates: usize,
    width: usize,
    neq: bool,
    rest: bool,
}

impl Layout {
    fn header(self) -> String {
        header_with_rest(self.nstates, self.width, self.neq, self.rest)
    }
}

/// An energy table opened for one run: header and label checked, rows
/// written and flushed one call at a time (specifications/foreign-work-table.md).
#[derive(Debug)]
pub struct Writer {
    file: std::fs::File,
    path: std::path::PathBuf,
    run: String,
    part: usize,
    ntargets: usize,
    layout: Layout,
}

fn io_err(path: &Path, e: impl std::fmt::Display) -> String {
    format!("energy table {}: {e}", path.display())
}

impl Writer {
    /// Opens the table at `path` for run `run` with `nstates` states,
    /// `ntargets` foreign targets and NEQ columns if `neq`: writes the
    /// header to a new or empty file, refuses incompatible headers (NEQ
    /// and non-NEQ, or runs with and without foreign work), and handles
    /// rows that already carry the label as
    /// `if_exists` says. On an error the file is unchanged.
    pub fn open(
        path: &Path,
        run: &str,
        nstates: usize,
        ntargets: usize,
        neq: bool,
        if_exists: IfExists,
    ) -> Result<Writer, String> {
        Self::open_or_check(path, run, nstates, ntargets, neq, if_exists, false)
            .map(|w| w.expect("opened"))
    }

    /// The checks of [`Writer::open`] without touching the file (a run
    /// calls it before it starts and opens the table at its first frame).
    pub fn check(
        path: &Path,
        run: &str,
        nstates: usize,
        ntargets: usize,
        neq: bool,
        if_exists: IfExists,
    ) -> Result<(), String> {
        Self::open_or_check(path, run, nstates, ntargets, neq, if_exists, true).map(|_| ())
    }

    fn open_or_check(
        path: &Path,
        run: &str,
        nstates: usize,
        ntargets: usize,
        neq: bool,
        if_exists: IfExists,
        check_only: bool,
    ) -> Result<Option<Writer>, String> {
        if run.contains(['\n', '\r']) {
            return Err(format!(
                "energy table: run label {run:?} contains a line break"
            ));
        }
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(io_err(path, e)),
        };
        // The table's foreign target columns: those of its header, widened
        // to this run's if it has more (specifications/foreign-work-table.md,
        // amendment 1).
        let first = text.split_inclusive('\n').next().unwrap_or("");
        let names = || first.trim_end_matches(['\n', '\r']).split(',');
        let old = Layout {
            nstates,
            width: names().filter(|c| c.starts_with("foreign_lambda_")).count(),
            neq: names().any(|c| c == NEQ_COLUMNS[2]),
            rest: names().any(|c| c == "rest_scale"),
        };
        let layout = Layout {
            width: old.width.max(ntargets),
            neq,
            ..old
        };
        let head = old.header();
        let mut part = 1;
        let mut rewrite = None;
        if text.is_empty() {
            rewrite = Some(layout.header());
        } else {
            if first != head || (old.width == 0) != (ntargets == 0) || old.neq != neq {
                return Err(io_err(
                    path,
                    "its header differs (other columns, number of states, or foreign \
                     work or NEQ switching in one run and not the other)",
                ));
            }
            if !text.ends_with('\n') {
                return Err(io_err(
                    path,
                    "the last row is incomplete (an interrupted write); repair or replace the file",
                ));
            }
            // Rows are single lines (labels hold no line breaks).
            let mut kept = String::with_capacity(text.len());
            let (mut rows_of_run, mut last_part) = (0usize, 0usize);
            for line in text.split_inclusive('\n') {
                let rec = records(line).map_err(|e| io_err(path, e))?;
                let fields = rec.first().map_or(&[][..], |r| &r[..]);
                if line == head || fields.first().map(String::as_str) != Some(run) {
                    kept.push_str(line);
                    continue;
                }
                rows_of_run += 1;
                let p: usize = fields
                    .get(1)
                    .and_then(|v| v.parse().ok())
                    .ok_or_else(|| io_err(path, format!("bad part in a row of {run}")))?;
                last_part = last_part.max(p);
            }
            if rows_of_run > 0 {
                match if_exists {
                    IfExists::Error => {
                        return Err(io_err(
                            path,
                            format!(
                                "run {run} is already in the table ({rows_of_run} rows, \
                                 parts 1-{last_part}); --continue-run adds more sampling as \
                                 part {}, --replace-run replaces it",
                                last_part + 1
                            ),
                        ));
                    }
                    IfExists::Continue => part = last_part + 1,
                    IfExists::Replace => rewrite = Some(kept),
                }
            }
        }
        if check_only {
            return Ok(None);
        }
        if layout.width > old.width && !text.is_empty() {
            let base = rewrite.take().unwrap_or(text);
            rewrite = Some(widen(&base, old, layout).map_err(|e| io_err(path, e))?);
        }
        let file = append_file(path, rewrite)?;
        Ok(Some(Writer {
            file,
            path: path.to_path_buf(),
            run: run.to_string(),
            part,
            ntargets,
            layout,
        }))
    }

    /// The part number this run's rows carry.
    pub fn part(&self) -> usize {
        self.part
    }

    /// Appends and flushes the rows of `frames`.
    pub fn write(&mut self, frames: &[Frame]) -> Result<(), String> {
        if frames
            .iter()
            .any(|f| f.lambdas.len() != self.layout.nstates || f.q.len() != self.layout.nstates)
        {
            return Err(io_err(&self.path, "a frame with another number of states"));
        }
        if frames.iter().any(|f| {
            f.ntargets() != self.ntargets
                || f.foreign
                    .as_ref()
                    .is_some_and(|w| w.work.len() != self.ntargets)
        }) {
            return Err(io_err(&self.path, "a frame with other foreign targets"));
        }
        if frames.iter().any(|f| f.neq.is_some() != self.layout.neq) {
            return Err(io_err(
                &self.path,
                if self.layout.neq {
                    "a frame without NEQ switching in a run with it"
                } else {
                    "a frame with NEQ switching in a run without it"
                },
            ));
        }
        // The public streaming writer learns the scales at the first
        // scaled frame. Promote once, including rows of any previous runs.
        if validate_rest(&self.path, frames)? && !self.layout.rest {
            let text = std::fs::read_to_string(&self.path).map_err(|e| io_err(&self.path, e))?;
            let layout = Layout {
                rest: true,
                ..self.layout
            };
            let promoted = widen(&text, self.layout, layout).map_err(|e| io_err(&self.path, e))?;
            self.file = append_file(&self.path, Some(promoted))?;
            self.layout = layout;
        }
        let layout = self.layout;
        let text = rows_in(&self.run, self.part, frames, layout.width, layout.rest);
        self.file
            .write_all(text.as_bytes())
            .and_then(|()| self.file.flush())
            .map_err(|e| io_err(&self.path, e))
    }
}

/// Return whether the run needs REST2 columns. Check the metadata before
/// appending, and before replacing previous samples under an existing label.
fn validate_rest(path: &Path, frames: &[Frame]) -> Result<bool, String> {
    let mut rest = false;
    for frame in frames {
        if let Some(scales) = &frame.rest {
            if scales.targets.len() != frame.ntargets()
                || !std::iter::once(&scales.source)
                    .chain(&scales.targets)
                    .all(|&s| s > 0.0 && s <= 1.0)
            {
                return Err(io_err(path, "invalid source or target REST2 scales"));
            }
            rest = true;
        }
    }
    Ok(rest)
}

fn append_file(path: &Path, rewrite: Option<String>) -> Result<std::fs::File, String> {
    if let Some(content) = rewrite {
        // Write beside the table, then rename over it: the table is
        // never left half-written.
        let mut tmp = path.as_os_str().to_owned();
        tmp.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp);
        std::fs::write(&tmp, content)
            .and_then(|()| std::fs::rename(&tmp, path))
            .map_err(|e| io_err(path, e))?;
    }
    std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(|e| io_err(path, e))
}

/// Widen each target group in lockstep. Rows written without REST2 have
/// unit scales for their populated targets, not for unused columns.
fn widen(text: &str, old: Layout, new: Layout) -> Result<String, String> {
    let mut out = new.header();
    let ncols = old.header().split(',').count();
    let tail = if old.neq { NEQ_COLUMNS.len() } else { 0 };
    let nscales = if old.rest { 1 + old.width } else { 0 };
    let pad = || std::iter::repeat_n(String::new(), new.width - old.width);
    for (i, rec) in records(text)?.into_iter().enumerate().skip(1) {
        if rec.len() != ncols {
            return Err(format!(
                "line {}: {} fields, header has {ncols}",
                i + 1,
                rec.len()
            ));
        }
        let (front, rest) = rec.split_at(ncols - old.width - nscales - tail);
        let (scales, rest) = rest.split_at(nscales);
        let (works, neq_cells) = rest.split_at(old.width);
        let mut fields: Vec<String> = front.iter().map(|f| field(f)).collect();
        fields.extend(pad());
        if new.rest {
            if old.rest {
                fields.extend(scales.iter().map(|f| field(f)));
            } else {
                fields.push("1.0".into());
                for lambda in &front[front.len() - old.width..] {
                    fields.push(if lambda.is_empty() { "" } else { "1.0" }.into());
                }
            }
            fields.extend(pad());
        }
        fields.extend(works.iter().map(|f| field(f)));
        fields.extend(pad());
        fields.extend(neq_cells.iter().map(|f| field(f)));
        out.push_str(&fields.join(","));
        out.push('\n');
    }
    Ok(out)
}

/// Appends `frames` labelled `run` to the table at `path` ([`Writer`]:
/// header written to a new file, a file with another header refused, an
/// existing label handled as `if_exists` says). Does nothing for an empty
/// `frames`.
pub fn append(path: &Path, run: &str, frames: &[Frame], if_exists: IfExists) -> Result<(), String> {
    let Some(first) = frames.first() else {
        return Ok(());
    };
    validate_rest(path, frames)?;
    Writer::open(
        path,
        run,
        first.lambdas.len(),
        first.ntargets(),
        first.neq.is_some(),
        if_exists,
    )?
    .write(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_counts_columns() {
        let h = header(2, 0);
        assert_eq!(h.trim_end().split(',').count(), 4 + 2 + 7 + 27 + 2 * 14);
        assert!(h.starts_with("run,part,step,time_ps,lambda_1,lambda_2,Utot,"));
        assert!(h.trim_end().ends_with("qw_Uvdw_2"));
        let h = header(2, 3);
        assert_eq!(
            h.trim_end().split(',').count(),
            4 + 2 + 7 + 27 + 2 * 14 + 4 + 2 * 3
        );
        assert!(h.trim_end().ends_with(
            "qw_Uvdw_2,softcore_method,softcore_param_1,softcore_param_2,softcore_param_3,\
                 foreign_lambda_1,foreign_lambda_2,foreign_lambda_3,W_1,W_2,W_3"
        ));
    }

    fn frame(step: usize, targets: &[f64]) -> Frame {
        // The source is the second target (QligFEP: the window itself),
        // or the first for an end point with two.
        let src = if targets.len() == 3 {
            targets[1]
        } else {
            targets.first().copied().unwrap_or(0.5)
        };
        Frame {
            step,
            time_ps: step as f64 * 0.002,
            lambdas: vec![1.0 - src, src],
            energy_and_temperature: [step as f64; 7],
            system: [0.25; 27],
            q: vec![[1.5; 14]; 2],
            rest: None,
            foreign: (!targets.is_empty()).then(|| ForeignWork {
                method: "gapsys".into(),
                parameters: vec![0.85, 0.3, 1.0],
                targets: targets.to_vec(),
                work: targets
                    .iter()
                    .map(|t| (t - src) * (10.0 + step as f64))
                    .collect(),
            }),
            neq: None,
        }
    }

    /// A two-state NEQ frame (no foreign works).
    fn neq_frame(step: usize) -> Frame {
        let lambda = 1.0 - step as f64 / 100.0;
        Frame {
            neq: Some(NeqFrame {
                lambda,
                du_dlambda: -56.33678572953225 + step as f64,
                work: 0.1 * step as f64 + 1e-3,
            }),
            ..frame(step, &[])
        }
    }

    /// NEQ columns: last in the header and the rows, only for NEQ runs;
    /// values read back exactly; NEQ and non-NEQ runs do not mix.
    #[test]
    fn neq_columns() {
        assert_eq!(header_with(2, 0, false), header(2, 0));
        let h = header_with(2, 0, true);
        assert_eq!(
            h,
            header(2, 0).trim_end().to_string() + ",neq_lambda,neq_dUdl,neq_work\n"
        );
        // Rows: the plain row plus the three values in `{:?}` form.
        let f = neq_frame(10);
        let nf = f.neq.unwrap();
        let plain = Frame {
            neq: None,
            ..f.clone()
        };
        let row = rows("r", 1, std::slice::from_ref(&f));
        let want = rows("r", 1, std::slice::from_ref(&plain))
            .trim_end()
            .to_string()
            + &format!(",{:?},{:?},{:?}\n", nf.lambda, nf.du_dlambda, nf.work);
        assert_eq!(row, want);
        let rec = records(&row).unwrap().remove(0);
        let n = rec.len();
        assert_eq!(n, h.trim_end().split(',').count());
        let back: Vec<f64> = rec[n - 3..].iter().map(|v| v.parse().unwrap()).collect();
        assert_eq!(back, [nf.lambda, nf.du_dlambda, nf.work]);
        // A NEQ table: header once, rows appended; a non-NEQ run is
        // refused and leaves the file unchanged.
        let path = scratch("neq");
        let frames = [neq_frame(5), neq_frame(10)];
        append(&path, "fwd", &frames, IfExists::Error).unwrap();
        append(&path, "rev", &frames[..1], IfExists::Error).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let want = h.clone() + &rows("fwd", 1, &frames) + &rows("rev", 1, &frames[..1]);
        assert_eq!(text, want);
        let linear = [frame(5, &[])];
        let err = append(&path, "lin", &linear, IfExists::Error).unwrap_err();
        assert!(err.contains("header differs"), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
        // --continue-run and --replace-run keep the NEQ header.
        append(&path, "fwd", &frames[..1], IfExists::Continue).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.ends_with(&rows("fwd", 2, &frames[..1])));
        append(&path, "rev", &frames, IfExists::Replace).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with(&h));
        assert!(text.ends_with(&rows("rev", 1, &frames)));
        // A linear table refuses a NEQ run, unchanged.
        let path = scratch("linear_then_neq");
        append(&path, "lin", &linear, IfExists::Error).unwrap();
        let before = std::fs::read_to_string(&path).unwrap();
        assert_eq!(before, header(2, 0) + &rows("lin", 1, &linear));
        let err = append(&path, "fwd", &frames, IfExists::Error).unwrap_err();
        assert!(err.contains("header differs"), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
        // One writer refuses frames of the other kind.
        let path = scratch("neq_writer");
        let mut w = Writer::open(&path, "fwd", 2, 0, true, IfExists::Error).unwrap();
        let err = w.write(&linear).unwrap_err();
        assert!(err.contains("without NEQ"), "{err}");
        w.write(&frames).unwrap();
        let path = scratch("plain_writer");
        let mut w = Writer::open(&path, "lin", 2, 0, false, IfExists::Error).unwrap();
        let err = w.write(&frames).unwrap_err();
        assert!(err.contains("with NEQ"), "{err}");
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "rustfep_table_{name}_{}_{:?}",
            std::process::id(),
            std::time::SystemTime::now()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d.join("t.csv")
    }

    /// Amendment 1 (E2): more targets widen the table, fewer are padded;
    /// the BAR reader sees each run's own targets (E3).
    #[test]
    fn tables_hold_runs_with_different_target_counts() {
        let path = scratch("widths");
        let two = [frame(10, &[0.0, 0.001]), frame(20, &[0.0, 0.001])];
        let three = [
            frame(10, &[0.0, 0.001, 0.002]),
            frame(20, &[0.0, 0.001, 0.002]),
        ];
        append(&path, "end", &two, IfExists::Error).unwrap();
        let before = std::fs::read_to_string(&path).unwrap();
        assert!(before.starts_with(&header(2, 2)));
        append(&path, "inner", &three, IfExists::Error).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with(&header(2, 3)));
        // The first run's rows: same values, an empty cell after its
        // targets and after its works.
        let old_rows: Vec<&str> = before.lines().skip(1).collect();
        let new_rows: Vec<&str> = text.lines().skip(1).take(2).collect();
        for (o, n) in old_rows.iter().zip(&new_rows) {
            let (of, nf) = (records(o).unwrap().remove(0), records(n).unwrap().remove(0));
            assert_eq!(nf.len(), of.len() + 2);
            let k = of.len() - 4; // first foreign_lambda cell
            assert_eq!(&nf[..k + 2], &of[..k + 2]);
            assert_eq!(nf[k + 2], "");
            assert_eq!(&nf[k + 3..k + 5], &of[k + 2..k + 4]);
            assert_eq!(nf[k + 5], "");
        }
        assert_eq!(
            text.lines().skip(3).collect::<Vec<_>>().join("\n") + "\n",
            rows("inner", 1, &three)
        );
        // Fewer targets after more: padded, header unchanged.
        append(&path, "end2", &two, IfExists::Error).unwrap();
        let text2 = std::fs::read_to_string(&path).unwrap();
        assert!(text2.starts_with(&text));
        assert_eq!(&text2[text.len()..], rows_in("end2", 1, &two, 3, false));
        // --continue-run and --replace-run on the widened table.
        append(&path, "end", &two, IfExists::Continue).unwrap();
        let text3 = std::fs::read_to_string(&path).unwrap();
        assert!(text3.ends_with(&rows_in("end", 2, &two, 3, false)));
        append(&path, "end", &two, IfExists::Replace).unwrap();
        let text4 = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            text4.matches("\nend,").count(),
            2,
            "replaced: one part left"
        );
        // A linear run is refused on a foreign-work table.
        let linear = [frame(10, &[])];
        let err = append(&path, "lin", &linear, IfExists::Error).unwrap_err();
        assert!(err.contains("header differs"), "{err}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text4);
        // The reader: each run keeps its own targets.
        let runs = crate::foreign_bar::read_table(&text4, "t").unwrap();
        let names: Vec<&str> = runs.iter().map(|r| r.run.as_str()).collect();
        assert_eq!(names, ["inner", "end2", "end"]);
        assert_eq!(runs[0].targets, [0.0, 0.001, 0.002]);
        assert_eq!(runs[1].targets, [0.0, 0.001]);
        let w = |step: f64, t: f64| (t - 0.0) * (10.0 + step);
        assert_eq!(
            runs[2].works,
            vec![
                vec![w(10.0, 0.0), w(10.0, 0.001)],
                vec![w(20.0, 0.0), w(20.0, 0.001)]
            ]
        );
        // A half-empty pair is refused.
        // The same runs, each in a table of its own, read the same (so
        // BAR on them is the same).
        let mut alone = Vec::new();
        for (name, frames) in [("inner", &three[..]), ("end2", &two[..]), ("end", &two[..])] {
            let p = scratch(name);
            append(&p, name, frames, IfExists::Error).unwrap();
            let t = std::fs::read_to_string(&p).unwrap();
            alone.extend(crate::foreign_bar::read_table(&t, "t").unwrap());
        }
        assert_eq!(runs, alone);
        let last = text4.lines().next_back().unwrap();
        let mut f = records(last).unwrap().remove(0);
        let n = f.len();
        f[n - 3] = String::new(); // W_1 of a row whose foreign_lambda_1 is set
        let bad = text4.replace(last, &f.join(","));
        let err = crate::foreign_bar::read_table(&bad, "t").unwrap_err();
        assert!(err.contains("both be empty"), "{err}");
    }

    #[test]
    fn rest_scales_follow_their_targets_when_a_table_grows() {
        let path = scratch("rest");
        let two = frame(5, &[0.0, 0.5]);
        let three = frame(5, &[0.0, 0.5, 1.0]);
        let write = |name, f: &Frame, mode| {
            append(&path, name, std::slice::from_ref(f), mode).unwrap();
        };
        write("unit,end", &two, IfExists::Error);
        write("unit,mid", &three, IfExists::Error);
        let plain = std::fs::read_to_string(&path).unwrap();
        assert!(plain.starts_with(&header(2, 3)));
        assert!(crate::foreign_bar::read_table(&plain, "plain").is_ok());

        // Even a unit source can have a nonunit target, and zero self
        // work is not enough to distinguish this from a unit-scale table.
        let mut scaled = two.clone();
        scaled.rest = Some(RestScales {
            source: 1.0,
            targets: vec![1.0, 0.75],
        });
        write("scaled", &scaled, IfExists::Error);
        let mut wider = frame(5, &[0.0, 0.25, 0.5, 1.0]);
        wider.rest = Some(RestScales {
            source: 0.8,
            targets: vec![0.8, 0.7, 0.6, 1.0],
        });
        write("wider", &wider, IfExists::Error);
        write("unit,end", &two, IfExists::Continue);
        write("scaled", &scaled, IfExists::Replace);
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.starts_with(&header_with_rest(2, 4, false, true)));
        let rows = records(&text).unwrap();
        let n = rows[0].len();
        assert_eq!(rows.len(), 6);
        assert!(rows.iter().all(|r| r.len() == n));
        assert_eq!(
            &rows[0][n - 9..],
            [
                "rest_scale",
                "foreign_rest_1",
                "foreign_rest_2",
                "foreign_rest_3",
                "foreign_rest_4",
                "rest_W_1",
                "rest_W_2",
                "rest_W_3",
                "rest_W_4"
            ]
        );
        assert!(!rows[0].iter().any(|c| c.starts_with("W_")));
        assert_eq!(rows[1][0], "unit,end");
        assert_eq!(
            &rows[1][n - 13..],
            [
                "0.0", "0.5", "", "", "1.0", "1.0", "1.0", "", "", "0.0", "7.5", "", ""
            ]
        );
        assert_eq!(&rows[2][n - 9..n - 4], ["1.0", "1.0", "1.0", "1.0", ""]);
        assert_eq!(&rows[3][n - 9..n - 4], ["0.8", "0.8", "0.7", "0.6", "1.0"]);
        assert_eq!(rows[4][1], "2");
        assert_eq!(rows[4][2..], rows[1][2..]);
        assert_eq!(
            &rows[5][n - 9..],
            ["1.0", "1.0", "0.75", "", "", "0.0", "7.5", "", ""]
        );
        for t in [&text, &text.replace("rest_W_", "W_")] {
            assert!(
                crate::foreign_bar::read_table(t, "scaled")
                    .unwrap_err()
                    .contains("REST2")
            );
        }
        scaled.rest.as_mut().unwrap().targets.pop();
        assert!(append(&path, "scaled", &[scaled.clone()], IfExists::Replace).is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), text);

        // Invalid REST2 metadata must not create a new file or widen an existing one
        // under IfExists::Error or IfExists::Continue.
        let fresh = scratch("never_created");
        assert!(append(&fresh, "bad", &[scaled.clone()], IfExists::Error).is_err());
        assert!(!fresh.exists());
        let narrow_path = scratch("narrow_unchanged");
        append(&narrow_path, "base", &[two], IfExists::Replace).unwrap();
        let before = std::fs::read_to_string(&narrow_path).unwrap();
        assert!(append(&narrow_path, "bad", &[scaled], IfExists::Error).is_err());
        assert_eq!(std::fs::read_to_string(&narrow_path).unwrap(), before);
    }

    #[test]
    fn labels_are_quoted_when_needed() {
        assert_eq!(field("md_0500_0500.inp"), "md_0500_0500.inp");
        assert_eq!(field("a,b"), "\"a,b\"");
        assert_eq!(
            records("x,\"a,\"\"b\"\"\",2\n").unwrap(),
            vec![vec!["x", "a,\"b\"", "2"]]
        );
        assert_eq!(field("say \"x\""), "\"say \"\"x\"\"\"");
    }
}
