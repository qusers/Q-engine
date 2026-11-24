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
    let width = frames.first().map_or(0, Frame::ntargets);
    rows_in(run, part, frames, width)
}

/// [`rows`] for a table with `width` foreign target columns: a frame with
/// fewer targets leaves the surplus `foreign_lambda_k` and `W_k` empty.
fn rows_in(run: &str, part: usize, frames: &[Frame], width: usize) -> String {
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
            let pad = width.saturating_sub(fw.targets.len());
            for &v in &fw.targets {
                num(&mut out, v);
            }
            out.push_str(&",".repeat(pad));
            for &v in &fw.work {
                num(&mut out, v);
            }
            out.push_str(&",".repeat(pad));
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
    /// The table's foreign target columns (at least `ntargets`).
    width: usize,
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
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(io_err(path, e)),
        };
        // The table's foreign target columns: those of its header, widened
        // to this run's if it has more (docs/foreign-work-table.md,
        // amendment 1).
        let first = text.split_inclusive('\n').next().unwrap_or("");
        let have = first
            .trim_end_matches(['\n', '\r'])
            .split(',')
            .filter(|c| c.starts_with("W_"))
            .count();
        let head = header(nstates, have);
        let mut part = 1;
        let mut rewrite = None;
        let width;
        if text.is_empty() {
            width = ntargets;
            rewrite = Some(header(nstates, ntargets));
        } else {
            if first != head || (have == 0) != (ntargets == 0) {
                return Err(io_err(
                    path,
                    "its header differs (other columns, number of states, or foreign \
                     work in one run and not the other)",
                ));
            }
            width = have.max(ntargets);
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
        if width > have && !text.is_empty() {
            let base = rewrite.take().unwrap_or(text);
            rewrite = Some(widen(&base, nstates, have, width).map_err(|e| io_err(path, e))?);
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
            width,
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
            .write_all(rows_in(&self.run, self.part, frames, self.width).as_bytes())
            .and_then(|()| self.file.flush())
            .map_err(|e| io_err(&self.path, e))
    }
}

/// `text` (a table with `have` foreign target columns) with `width`
/// columns: the wider header, and each row with empty cells after its
/// `foreign_lambda_k` and after its `W_k` cells.
fn widen(text: &str, nstates: usize, have: usize, width: usize) -> Result<String, String> {
    let mut out = header(nstates, width);
    let ncols = header(nstates, have).split(',').count();
    let pad = width - have;
    for (i, rec) in records(text)?.into_iter().enumerate().skip(1) {
        if rec.len() != ncols {
            return Err(format!(
                "line {}: {} fields, header has {ncols}",
                i + 1,
                rec.len()
            ));
        }
        let (front, works) = rec.split_at(ncols - have);
        let mut fields: Vec<String> = front.iter().map(|f| field(f)).collect();
        fields.extend(std::iter::repeat_n(String::new(), pad));
        fields.extend(works.iter().map(|f| field(f)));
        fields.extend(std::iter::repeat_n(String::new(), pad));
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
            foreign: (!targets.is_empty()).then(|| ForeignWork {
                method: "gapsys".into(),
                parameters: vec![0.85, 0.3, 1.0],
                targets: targets.to_vec(),
                work: targets
                    .iter()
                    .map(|t| (t - src) * (10.0 + step as f64))
                    .collect(),
            }),
        }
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
        assert_eq!(&text2[text.len()..], rows_in("end2", 1, &two, 3));
        // --continue-run and --replace-run on the widened table.
        append(&path, "end", &two, IfExists::Continue).unwrap();
        let text3 = std::fs::read_to_string(&path).unwrap();
        assert!(text3.ends_with(&rows_in("end", 2, &two, 3)));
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
        let last = text4.lines().last().unwrap();
        let mut f = records(last).unwrap().remove(0);
        let n = f.len();
        f[n - 3] = String::new(); // W_1 of a row whose foreign_lambda_1 is set
        let bad = text4.replace(last, &f.join(","));
        let err = crate::foreign_bar::read_table(&bad, "t").unwrap_err();
        assert!(err.contains("both be empty"), "{err}");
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
