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
use std::io::{Read, Seek, SeekFrom, Write};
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

/// The foreign-Hamiltonian works of a frame: the target state-2 weights
/// (`[foreign_lambdas]`) and `W_k = H(target_k) - H(source)` (kcal/mol).
#[derive(Debug, Clone, PartialEq)]
pub struct ForeignWork {
    pub targets: Vec<f64>,
    pub work: Vec<f64>,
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
    let mut cols: Vec<String> = ["run", "step", "time_ps"].map(String::from).to_vec();
    cols.extend((1..=nstates).map(|k| format!("lambda_{k}")));
    cols.extend(ENERGY_AND_TEMPERATURE.map(String::from));
    cols.extend(SYSTEM_TERMS.map(String::from));
    for k in 1..=nstates {
        cols.extend(Q_TERMS.iter().map(|n| format!("{n}_{k}")));
    }
    cols.extend((1..=ntargets).map(|k| format!("foreign_lambda_{k}")));
    cols.extend((1..=ntargets).map(|k| format!("W_{k}")));
    cols.join(",") + "\n"
}

/// A CSV field: quoted when it holds a comma, quote or line break.
fn field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// The rows of `frames` (each with its newline), labelled `run`.
pub fn rows(run: &str, frames: &[Frame]) -> String {
    let run = field(run);
    let mut out = String::new();
    for f in frames {
        let mut vals: Vec<f64> = vec![f.time_ps];
        vals.extend(&f.lambdas);
        vals.extend(f.energy_and_temperature);
        vals.extend(f.system);
        for s in &f.q {
            vals.extend(s);
        }
        if let Some(fw) = &f.foreign {
            vals.extend(&fw.targets);
            vals.extend(&fw.work);
        }
        out.push_str(&run);
        out.push(',');
        out.push_str(&f.step.to_string());
        for v in vals {
            out.push(',');
            out.push_str(&format!("{v:?}"));
        }
        out.push('\n');
    }
    out
}

/// Appends `frames` labelled `run` to the table at `path`, writing the
/// header if the file is new or empty. A file whose header differs (for
/// example another number of states) is left untouched and an error is
/// returned. Does nothing for an empty `frames`.
pub fn append(path: &Path, run: &str, frames: &[Frame]) -> Result<(), String> {
    let Some(first) = frames.first() else {
        return Ok(());
    };
    let nstates = first.lambdas.len();
    let ntargets = first.ntargets();
    if frames
        .iter()
        .any(|f| f.lambdas.len() != nstates || f.q.len() != nstates)
    {
        return Err("energy table: frames with different numbers of states".into());
    }
    if frames.iter().any(|f| {
        f.ntargets() != ntargets || f.foreign.as_ref().is_some_and(|w| w.work.len() != ntargets)
    }) {
        return Err("energy table: frames with different foreign targets".into());
    }
    let head = header(nstates, ntargets);
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)
        .map_err(|e| format!("energy table {}: {e}", path.display()))?;
    let mut existing = Vec::new();
    file.seek(SeekFrom::Start(0))
        .and_then(|_| file.take(head.len() as u64).read_to_end(&mut existing))
        .map_err(|e| format!("energy table {}: {e}", path.display()))?;
    let mut text = String::new();
    if existing.is_empty() {
        text.push_str(&head);
    } else if existing != head.as_bytes() {
        return Err(format!(
            "energy table {}: its header differs (other columns, number of states or \
             foreign targets)",
            path.display()
        ));
    }
    text.push_str(&rows(run, frames));
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .map_err(|e| format!("energy table {}: {e}", path.display()))?;
    file.write_all(text.as_bytes())
        .and_then(|()| file.flush())
        .map_err(|e| format!("energy table {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_counts_columns() {
        let h = header(2, 0);
        assert_eq!(h.trim_end().split(',').count(), 3 + 2 + 7 + 27 + 2 * 14);
        assert!(h.starts_with("run,step,time_ps,lambda_1,lambda_2,Utot,"));
        assert!(h.trim_end().ends_with("qw_Uvdw_2"));
        let h = header(2, 3);
        assert_eq!(
            h.trim_end().split(',').count(),
            3 + 2 + 7 + 27 + 2 * 14 + 2 * 3
        );
        assert!(
            h.trim_end().ends_with(
                "qw_Uvdw_2,foreign_lambda_1,foreign_lambda_2,foreign_lambda_3,W_1,W_2,W_3"
            )
        );
    }

    #[test]
    fn labels_are_quoted_when_needed() {
        assert_eq!(field("md_0500_0500.inp"), "md_0500_0500.inp");
        assert_eq!(field("a,b"), "\"a,b\"");
        assert_eq!(field("say \"x\""), "\"say \"\"x\"\"\"");
    }
}
