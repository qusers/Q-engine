//! `rustfep._native`: the in-process engine behind the `rustfep` Python
//! package (docs/python-api.md).
//!
//! Thin by design: the engine keeps the loaded system and the state a
//! restart file carries, and every `run` is one `rustfep::qdyn::run_loaded`
//! call, the code `rustfep qdyn` runs. Arrays cross the boundary as
//! little-endian binary64 bytes (exact bits); the Python layer makes numpy
//! arrays of them.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rustfep::energy_file::{QStateEnergies, put_ene, q_state_energies, read_frames};
use rustfep::input::{self, QdynInput};
use rustfep::md::{Energies, Temperatures};
use rustfep::qdyn::{self, Frame, Loaded, Outputs, Start, State};
use std::path::{Path, PathBuf};

/// The system terms of a frame, in the energy table's column order.
const SYSTEM_TERMS: [&str; 21] = [
    "solute_el",
    "solute_vdw",
    "solute_bond",
    "solute_angle",
    "solute_torsion",
    "solute_improper",
    "solvent_el",
    "solvent_vdw",
    "solvent_bond",
    "solvent_angle",
    "solvent_torsion",
    "solvent_improper",
    "solute_solvent_el",
    "solute_solvent_vdw",
    "lrf",
    "restraint_total",
    "restraint_fix",
    "restraint_shell",
    "restraint_protein",
    "restraint_radial",
    "restraint_water_pol",
];

/// The per-state Q terms (the energy file's `EQ` without `lambda`, `total`
/// and the sums `qx`), in the energy table's column order.
const Q_TERMS: [&str; 11] = [
    "Qbond",
    "Qangle",
    "Qtorsion",
    "Qimproper",
    "QQ_el",
    "QQ_vdw",
    "QP_el",
    "QP_vdw",
    "QW_el",
    "QW_vdw",
    "Qrestraint",
];

fn system_terms(e: &Energies, lambdas: &[f64]) -> [f64; 21] {
    let t = e.totals(lambdas);
    [
        e.pp_el,
        e.pp_vdw,
        e.bond,
        e.angle,
        e.torsion,
        e.improper,
        e.ww_el,
        e.ww_vdw,
        e.w_bond,
        e.w_angle,
        e.w_torsion,
        e.w_improper,
        e.pw_el,
        e.pw_vdw,
        e.lrf,
        t.restraint,
        e.fix,
        e.shell,
        t.protein,
        e.radial,
        e.water_pol,
    ]
}

fn q_terms(s: &QStateEnergies) -> [f64; 11] {
    [
        s.q[0],
        s.q[1],
        s.q[2],
        s.q[3],
        s.qq.0,
        s.qq.1,
        s.qp.0,
        s.qp.1,
        s.qw.0,
        s.qw.1,
        s.restraint,
    ]
}

fn le_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn from_le(b: &[u8], what: &str) -> PyResult<Vec<f64>> {
    if !b.len().is_multiple_of(8) {
        return Err(PyValueError::new_err(format!(
            "{what}: not a whole number of float64 values"
        )));
    }
    Ok(b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect())
}

/// One frame's values: everything a `RunResult` row and an energy-table
/// row hold.
#[derive(Default)]
struct Rows {
    steps: Vec<f64>,
    lambdas: Vec<f64>,
    q_energy: Vec<f64>,
    q_terms: Vec<f64>,
    system_terms: Vec<f64>,
    /// upot, ukin, utot, temperature, tfree, tfree_solute, tfree_solvent.
    totals: [Vec<f64>; 7],
    /// The energy-file bytes of these frames.
    en: Vec<u8>,
}

impl Rows {
    fn push(
        &mut self,
        istep: usize,
        e: &Energies,
        eq: &[QStateEnergies],
        t: &Temperatures,
        lambdas: &[f64],
        en: bool,
    ) {
        self.steps.push(istep as f64);
        self.lambdas.extend_from_slice(lambdas);
        for s in eq {
            self.q_energy.push(s.total);
            self.q_terms.extend_from_slice(&q_terms(s));
        }
        self.system_terms
            .extend_from_slice(&system_terms(e, lambdas));
        let upot = e.totals(lambdas).potential;
        for (col, v) in self.totals.iter_mut().zip([
            upot,
            t.kinetic,
            upot + t.kinetic,
            t.temp,
            t.tfree,
            t.tfree_solute,
            t.tfree_solvent,
        ]) {
            col.push(v);
        }
        if en {
            put_ene(&mut self.en, eq, &e.offd).expect("writing to memory");
        }
    }

    fn into_dict<'py>(self, py: Python<'py>, d: &Bound<'py, PyDict>, prefix: &str) -> PyResult<()> {
        let b = |v: &[f64]| PyBytes::new(py, &le_bytes(v));
        d.set_item(format!("{prefix}steps"), b(&self.steps))?;
        d.set_item(format!("{prefix}lambdas"), b(&self.lambdas))?;
        d.set_item(format!("{prefix}q_energy"), b(&self.q_energy))?;
        d.set_item(format!("{prefix}q_terms"), b(&self.q_terms))?;
        d.set_item(format!("{prefix}system_terms"), b(&self.system_terms))?;
        for (name, col) in [
            "upot",
            "ukin",
            "utot",
            "temperature",
            "tfree",
            "tfree_solute",
            "tfree_solvent",
        ]
        .iter()
        .zip(&self.totals)
        {
            d.set_item(format!("{prefix}{name}"), b(col))?;
        }
        if prefix.is_empty() {
            d.set_item("energy_file_bytes", PyBytes::new(py, &self.en))?;
        }
        Ok(())
    }
}

fn runtime(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn invalid(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// The persistent engine: the loaded system, the current qdyn input and
/// the current state.
#[pyclass(module = "rustfep._native")]
struct NativeEngine {
    inp: QdynInput,
    dir: PathBuf,
    loaded: Loaded,
    state: State,
    nstates: usize,
    nshells: usize,
}

fn parse(text: &str) -> PyResult<QdynInput> {
    input::parse(text).map_err(invalid)
}

#[pymethods]
impl NativeEngine {
    /// Loads the system of the qdyn input `text`; file names resolve
    /// against `dir`. Reads the topology, FEP file and (if named) the
    /// restart file once.
    #[new]
    fn new(py: Python<'_>, text: &str, dir: &str) -> PyResult<Self> {
        let inp = parse(text)?;
        let dir = PathBuf::from(dir);
        py.detach(|| -> Result<Self, String> {
            let loaded = qdyn::load(&inp, &dir)?;
            let start = if inp.restart {
                let name = inp.restart_file.clone().unwrap_or_default();
                Start::RestartFile {
                    path: dir.join(&name),
                    name,
                }
            } else {
                Start::Topology
            };
            let (state, nshells) = qdyn::initial_state(&inp, &loaded, start)?;
            Ok(NativeEngine {
                nstates: inp.lambdas.len(),
                inp,
                dir,
                loaded,
                state,
                nshells,
            })
        })
        .map_err(invalid)
    }

    /// Replaces the qdyn input (same topology, FEP file and box type).
    fn set_input(&mut self, text: &str) -> PyResult<()> {
        let inp = parse(text)?;
        let same = |a: &QdynInput, b: &QdynInput| {
            a.top_file == b.top_file
                && a.fep_file == b.fep_file
                && a.exrstr_file == b.exrstr_file
                && a.periodic == b.periodic
                && a.lambdas.len() == b.lambdas.len()
        };
        if !same(&inp, &self.inp) {
            return Err(invalid(
                "the topology, FEP file, restraint file, periodic box and number of \
                 states are fixed for an engine; create a new Engine to change them",
            ));
        }
        self.inp = inp;
        Ok(())
    }

    #[getter]
    fn n_atoms(&self) -> usize {
        self.loaded.top.nat_pro
    }

    #[getter]
    fn n_states(&self) -> usize {
        self.nstates
    }

    #[getter]
    fn n_shells(&self) -> usize {
        self.nshells
    }

    #[getter]
    fn periodic(&self) -> bool {
        self.inp.periodic
    }

    /// `(x, v, box_or_None, theta_or_None)`: x and v as float64 bytes.
    fn get_state<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let s = &self.state;
        d.set_item("x", PyBytes::new(py, &le_bytes(&s.x)))?;
        d.set_item("v", PyBytes::new(py, &le_bytes(&s.v)))?;
        d.set_item("box", s.periodic_box.map(|(l, c)| (l.to_vec(), c.to_vec())))?;
        d.set_item(
            "theta_corr",
            s.theta_corr
                .as_ref()
                .map(|t| t.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()),
        )?;
        Ok(d)
    }

    /// Sets the state; every argument is checked before anything changes.
    #[pyo3(signature = (x, v, periodic_box, theta_corr))]
    fn set_state(
        &mut self,
        x: &[u8],
        v: &[u8],
        periodic_box: Option<(Vec<f64>, Vec<f64>)>,
        theta_corr: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let n = 3 * self.loaded.top.nat_pro;
        let (x, v) = (from_le(x, "positions")?, from_le(v, "velocities")?);
        if x.len() != n || v.len() != n {
            return Err(invalid(format!(
                "positions and velocities need {} atoms",
                n / 3
            )));
        }
        let periodic_box = match (self.inp.periodic, periodic_box) {
            (true, Some((l, c))) => {
                let l: [f64; 3] = l.try_into().map_err(|_| invalid("box needs 3 lengths"))?;
                let c: [f64; 3] = c
                    .try_into()
                    .map_err(|_| invalid("box needs 3 centre coordinates"))?;
                Some((l, c))
            }
            (true, None) => return Err(invalid("a periodic system needs a box")),
            (false, Some(_)) => return Err(invalid("a sphere system has no box")),
            (false, None) => None,
        };
        let theta_corr = match (self.state.theta_corr.is_some(), theta_corr) {
            (true, Some(t)) if t.len() == self.nshells => {
                // theta_corr is Q's default REAL: the f64 values must be f32s.
                let t32: Vec<f32> = t.iter().map(|&v| v as f32).collect();
                if t32.iter().zip(&t).any(|(&a, &b)| f64::from(a) != b) {
                    return Err(invalid("theta_corr values must be float32 values"));
                }
                Some(t32)
            }
            (true, Some(_)) => {
                return Err(invalid(format!(
                    "theta_corr needs {} values (one per shell)",
                    self.nshells
                )));
            }
            (true, None) => return Err(invalid("this system needs theta_corr")),
            (false, Some(_)) => return Err(invalid("this system has no theta_corr")),
            (false, None) => None,
        };
        self.state = State {
            x,
            v,
            periodic_box,
            theta_corr,
        };
        Ok(())
    }

    /// The restart-file bytes of the current state.
    fn restart_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.state.restart_bytes())
    }

    /// Replaces the state with a restart file's (as qdyn reads it).
    fn load_restart(&mut self, data: &[u8]) -> PyResult<()> {
        let r = rustfep::restart::Restart::read(data, self.loaded.top.nat_pro, self.inp.periodic)
            .map_err(|e| invalid(e.0))?;
        let (state, _) = qdyn::initial_state(
            &self.inp,
            &self.loaded,
            Start::State(State {
                x: r.x.clone(),
                v: r.v.clone(),
                periodic_box: r.periodic_box,
                theta_corr: if self.state.theta_corr.is_some() {
                    r.theta_corr(self.nshells).map_err(|e| invalid(e.0))?
                } else {
                    None
                },
            }),
        )
        .map_err(invalid)?;
        self.state = state;
        Ok(())
    }

    /// One qdyn run from the current state. Files are written only where
    /// the flags allow and the input names them. Returns the frames, the
    /// final values and the run log; on an error the state is unchanged.
    fn run<'py>(
        &mut self,
        py: Python<'py>,
        write_energy: bool,
        write_trajectory: bool,
        write_restart: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inp = &self.inp;
        let dir = &self.dir;
        let file = |on: bool, name: Option<&str>| on.then(|| dir.join(name.unwrap_or_default()));
        let outputs = Outputs {
            energy: file(write_energy && inp.iene_cycle > 0, inp.ene_file.as_deref()),
            trajectory: file(
                write_trajectory && inp.itrj_cycle > 0,
                inp.trj_file.as_deref(),
            ),
            restart: file(write_restart, Some(&inp.xfin_file)),
        };
        let (loaded, state) = (&self.loaded, self.state.clone());
        let mut rows = Rows::default();
        let mut log = Vec::new();
        let fin = py
            .detach(|| {
                qdyn::run_loaded(
                    inp,
                    loaded,
                    Start::State(state),
                    &outputs,
                    |f: Frame<'_>| {
                        rows.push(
                            f.istep,
                            f.energies,
                            f.q,
                            f.temperatures,
                            &f.system.lambdas,
                            true,
                        );
                    },
                    &mut log,
                )
            })
            .map_err(runtime)?;
        let mut last = Rows::default();
        last.push(
            fin.summary.steps,
            &fin.energies,
            &fin.q,
            &fin.temperatures,
            &fin.system.lambdas,
            false,
        );
        self.state = fin.state;
        let d = PyDict::new(py);
        rows.into_dict(py, &d, "")?;
        last.into_dict(py, &d, "final_")?;
        d.set_item("log", String::from_utf8_lossy(&log).into_owned())?;
        d.set_item("n_steps", fin.summary.steps)?;
        d.set_item("volume_moves", fin.summary.volume_moves.len())?;
        Ok(d)
    }

    /// Energies and gradient of the current coordinates: Q's `pot_energy`
    /// after `make_pair_lists`, on a system built as the next run's would
    /// be (step `istep`).
    #[pyo3(signature = (istep = 0))]
    fn compute<'py>(&self, py: Python<'py>, istep: usize) -> PyResult<Bound<'py, PyDict>> {
        let (e, eq, grad, lambdas) = py
            .detach(|| -> Result<_, String> {
                let mut sys = qdyn::system_at(&self.inp, &self.loaded, &self.state)?;
                sys.make_pair_lists(&self.state.x);
                let (e, d) = sys.pot_energy(istep, &self.state.x);
                let eq = q_state_energies(&e, &sys.lambdas);
                Ok((e, eq, d, sys.lambdas.clone()))
            })
            .map_err(runtime)?;
        let d = PyDict::new(py);
        let t = Temperatures::default();
        let mut rows = Rows::default();
        rows.push(istep, &e, &eq, &t, &lambdas, false);
        rows.into_dict(py, &d, "")?;
        d.set_item("gradient", PyBytes::new(py, &le_bytes(&grad)))?;
        Ok(d)
    }
}

/// `rustfep qfep`'s standard output for `input`: energy files come from
/// `files` (name → bytes) first, then from `dir`. Returns `(output, error)`;
/// `error` is `None` on success (qfep's partial output is kept otherwise).
#[pyfunction]
#[pyo3(signature = (input, files, dir))]
fn qfep(
    py: Python<'_>,
    input: &str,
    files: std::collections::HashMap<String, Vec<u8>>,
    dir: &str,
) -> (String, Option<String>) {
    let dir = Path::new(dir);
    py.detach(|| {
        let open = |name: &str| match files.get(name) {
            Some(b) => Ok(b.clone()),
            None => std::fs::read(dir.join(name)),
        };
        let mut out = rustfep::qfep::banner();
        match rustfep::qfep::run(input, open) {
            Ok(report) => {
                out.push_str(&report);
                (out, None)
            }
            Err(e) => {
                out.push_str(&e.output);
                (out, Some(e.message))
            }
        }
    })
}

/// The frames of an energy file: `(states (n_frames·n_states·15 values),
/// offdiag (n_frames·n_offd·4 values))` as float64 bytes.
#[pyfunction]
fn read_energy_file<'py>(
    py: Python<'py>,
    data: &[u8],
    n_states: usize,
    n_offdiag: usize,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, usize)> {
    let frames = read_frames(data, n_states, n_offdiag).map_err(invalid)?;
    let (mut s, mut o) = (Vec::new(), Vec::new());
    for f in &frames {
        for q in &f.states {
            s.extend_from_slice(&q.values());
        }
        for d in &f.offd {
            o.extend_from_slice(&[f64::from(d.i), f64::from(d.j), d.hij, d.rkl]);
        }
    }
    Ok((
        PyBytes::new(py, &le_bytes(&s)),
        PyBytes::new(py, &le_bytes(&o)),
        frames.len(),
    ))
}

/// The reals of float64 `data` in Rust's shortest round-trip form
/// (`Display`: no exponent; `float(text)` gives the value back).
#[pyfunction]
fn format_reals(data: &[u8]) -> PyResult<Vec<String>> {
    Ok(from_le(data, "reals")?
        .iter()
        .map(|v| format!("{v}"))
        .collect())
}

/// Sets the thread count before the first run (process-wide).
#[pyfunction]
fn set_threads(n: usize) -> PyResult<()> {
    if n == 0 {
        return Err(invalid("threads must be at least 1"));
    }
    if let Ok(env) = std::env::var("RUSTFEP_THREADS")
        && let Ok(m) = env.parse::<usize>()
        && m > 0
        && m != n
    {
        return Err(invalid(format!(
            "RUSTFEP_THREADS={m} is set; it takes precedence over set_threads({n})"
        )));
    }
    match rustfep::par::threads_if_started() {
        Some(m) if m != n => Err(runtime(format!(
            "the thread pool already runs {m} threads; call set_threads before the first run"
        ))),
        Some(_) => Ok(()),
        None => {
            rustfep::par::set_default_threads(n);
            rustfep::par::threads();
            Ok(())
        }
    }
}

/// The thread count (builds the pool if it does not exist yet).
#[pyfunction]
fn threads() -> usize {
    rustfep::par::threads()
}

/// Selects the fast (block-ordered sums) or exact (serial Q order) mode
/// before the first run (process-wide).
#[pyfunction]
fn set_fast(fast: bool) -> PyResult<()> {
    if let Ok(env) = std::env::var("RUSTFEP_FAST")
        && !env.is_empty()
        && (env != "0") != fast
    {
        return Err(invalid(format!(
            "RUSTFEP_FAST={env} is set; it takes precedence over set_fast({fast})"
        )));
    }
    match rustfep::par::fast_if_started() {
        Some(m) if m != fast => Err(runtime(
            "the mode is fixed by the first run; call set_fast before it",
        )),
        Some(_) => Ok(()),
        None => {
            rustfep::par::set_default_fast(fast);
            Ok(())
        }
    }
}

/// Whether the fast mode is in effect (fixes it if not yet fixed).
#[pyfunction]
fn fast() -> bool {
    rustfep::par::fast()
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The command's default: the fast mode (`RUSTFEP_FAST=0` or
    // `set_fast(False)` for the exact one), so that Python and
    // `rustfep qdyn` give the same bits.
    rustfep::par::set_default_fast(true);
    m.add_class::<NativeEngine>()?;
    m.add_function(wrap_pyfunction!(qfep, m)?)?;
    m.add_function(wrap_pyfunction!(read_energy_file, m)?)?;
    m.add_function(wrap_pyfunction!(format_reals, m)?)?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(threads, m)?)?;
    m.add_function(wrap_pyfunction!(set_fast, m)?)?;
    m.add_function(wrap_pyfunction!(fast, m)?)?;
    m.add("Q_REVISION", rustfep::Q_REVISION)?;
    m.add("METAL_AVAILABLE", rustfep::METAL_AVAILABLE)?;
    m.add("SYSTEM_TERMS", SYSTEM_TERMS.to_vec())?;
    m.add("Q_TERMS", Q_TERMS.to_vec())?;
    m.add("QFEP_BANNER", rustfep::qfep::banner())?;
    Ok(())
}
