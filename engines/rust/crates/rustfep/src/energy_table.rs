//! An appendable CSV table of energy frames (docs/energy-table.md).
//!
//! One row per energy frame (the `.en` steps), identified by a run label,
//! the step and the λ vector, with the system terms of QGPU's run log, Q's
//! temperatures and every per-state Q-atom term unweighted as in the `.en`
//! file. Runs of the nonlinear soft-core methods with `[foreign_lambdas]`
//! add the foreign targets and works (docs/foreign-work-table.md). Many
//! runs append to one file; reals use Rust's shortest round-trip form, so
//! each value reads back exactly.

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

/// The foreign-Hamiltonian works of a frame: the nonlinear soft-core
/// method and its parameters, the target state-2 weights
/// (`[foreign_lambdas]`) and `W_k = H(target_k) - H(source)` (kcal/mol).
#[derive(Debug, Clone, PartialEq)]
pub struct ForeignWork {
    /// `gapsys` or `beutler` (the Q branch's `# method` line).
    pub method: String,
    /// Gapsys: α_LJ, α_Q, σ_Q; Beutler: α_LJ, α_C.
    pub parameters: Vec<f64>,
    pub targets: Vec<f64>,
    pub work: Vec<f64>,
}

/// Soft-core parameter columns (`softcore_param_1..3`).
pub const SOFTCORE_PARAMETERS: usize = 3;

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
        }
    }

    /// The number of foreign targets (0 without foreign works).
    pub fn ntargets(&self) -> usize {
        self.foreign.as_ref().map_or(0, |f| f.targets.len())
    }
}

/// The header line for `nstates` states and `ntargets` foreign targets
/// (with its newline).
pub fn header(nstates: usize, ntargets: usize) -> String {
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
    cols.extend((1..=ntargets).map(|k| format!("W_{k}")));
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
        if let Some(fw) = &f.foreign {
            out.push(',');
            out.push_str(&field(&fw.method));
            for k in 0..SOFTCORE_PARAMETERS {
                match fw.parameters.get(k) {
                    Some(&v) => num(&mut out, v),
                    None => out.push(','),
                }
            }
            for &v in fw.targets.iter().chain(&fw.work) {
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

/// An energy table opened for one run: header and label checked, rows
/// written and flushed one call at a time (docs/foreign-work-table.md).
#[derive(Debug)]
pub struct Writer {
    file: std::fs::File,
    path: std::path::PathBuf,
    run: String,
    part: usize,
    nstates: usize,
    ntargets: usize,
}

fn io_err(path: &Path, e: impl std::fmt::Display) -> String {
    format!("energy table {}: {e}", path.display())
}

impl Writer {
    /// Opens the table at `path` for run `run` with `nstates` states and
    /// `ntargets` foreign targets: writes the header to a new or empty
    /// file, refuses a file whose header differs, and handles rows that
    /// already carry the label as `if_exists` says. On an error the file is
    /// unchanged.
    pub fn open(
        path: &Path,
        run: &str,
        nstates: usize,
        ntargets: usize,
        if_exists: IfExists,
    ) -> Result<Writer, String> {
        Self::open_or_check(path, run, nstates, ntargets, if_exists, false)
            .map(|w| w.expect("opened"))
    }

    /// The checks of [`Writer::open`] without touching the file (a run
    /// calls it before it starts and opens the table at its first frame).
    pub fn check(
        path: &Path,
        run: &str,
        nstates: usize,
        ntargets: usize,
        if_exists: IfExists,
    ) -> Result<(), String> {
        Self::open_or_check(path, run, nstates, ntargets, if_exists, true).map(|_| ())
    }

    fn open_or_check(
        path: &Path,
        run: &str,
        nstates: usize,
        ntargets: usize,
        if_exists: IfExists,
        check_only: bool,
    ) -> Result<Option<Writer>, String> {
        if run.contains(['\n', '\r']) {
            return Err(format!(
                "energy table: run label {run:?} contains a line break"
            ));
        }
        let head = header(nstates, ntargets);
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(io_err(path, e)),
        };
        let mut part = 1;
        let mut rewrite = None;
        if text.is_empty() {
            rewrite = Some(head.clone());
        } else {
            if !text.starts_with(&head) {
                return Err(io_err(
                    path,
                    "its header differs (other columns, number of states or foreign targets)",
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
        let file = std::fs::OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(|e| io_err(path, e))?;
        Ok(Some(Writer {
            file,
            path: path.to_path_buf(),
            run: run.to_string(),
            part,
            nstates,
            ntargets,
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
            .any(|f| f.lambdas.len() != self.nstates || f.q.len() != self.nstates)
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
        self.file
            .write_all(rows(&self.run, self.part, frames).as_bytes())
            .and_then(|()| self.file.flush())
            .map_err(|e| io_err(&self.path, e))
    }
}

/// Appends `frames` labelled `run` to the table at `path` ([`Writer`]:
/// header written to a new file, a file with another header refused, an
/// existing label handled as `if_exists` says). Does nothing for an empty
/// `frames`.
pub fn append(path: &Path, run: &str, frames: &[Frame], if_exists: IfExists) -> Result<(), String> {
    let Some(first) = frames.first() else {
        return Ok(());
    };
    Writer::open(path, run, first.lambdas.len(), first.ntargets(), if_exists)?.write(frames)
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
