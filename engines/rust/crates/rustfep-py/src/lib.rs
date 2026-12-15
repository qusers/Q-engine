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
use rustfep::energy_file::{put_ene, q_state_energies, read_frames};
use rustfep::energy_table::{self, Frame as Table};
use rustfep::input::{self, QdynInput};
use rustfep::md::Temperatures;
use rustfep::qdyn::{self, Frame, Loaded, Outputs, Start, State};
use std::path::{Path, PathBuf};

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

/// Energy-table frames (`rustfep::energy_table::Frame`, the records
/// `rustfep qdyn --energy-table` writes) held for Python: the arrays of a
/// `RunResult` come from them, and `append` writes them with the library's
/// writer.
#[pyclass(module = "rustfep._native", frozen)]
struct Frames {
    frames: Vec<Table>,
    nstates: usize,
}

impl Frames {
    fn new(frames: Vec<Table>, nstates: usize) -> Frames {
        Frames { frames, nstates }
    }
}

#[pymethods]
impl Frames {
    fn __len__(&self) -> usize {
        self.frames.len()
    }

    /// `{steps, time_ps, lambdas, energy_and_temperature, system, q,
    /// foreign_lambdas, foreign_work, neq}` as float64 bytes, frame-major
    /// (`q`: frame, state, term; the foreign arrays are empty without
    /// foreign targets; `neq`: frame, (λ, dU/dλ, work), empty without
    /// `[lambda_scaling]`), and `n_states`, `n_targets`, `has_neq`.
    fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut cols: [Vec<f64>; 9] = Default::default();
        for f in &self.frames {
            cols[0].push(f.step as f64);
            cols[1].push(f.time_ps);
            cols[2].extend(&f.lambdas);
            cols[3].extend(f.energy_and_temperature);
            cols[4].extend(f.system);
            for s in &f.q {
                cols[5].extend(s);
            }
            if let Some(fw) = &f.foreign {
                cols[6].extend(&fw.targets);
                cols[7].extend(&fw.work);
            }
            if let Some(n) = &f.neq {
                cols[8].extend([n.lambda, n.du_dlambda, n.work]);
            }
        }
        let d = PyDict::new(py);
        for (name, col) in [
            "steps",
            "time_ps",
            "lambdas",
            "energy_and_temperature",
            "system",
            "q",
            "foreign_lambdas",
            "foreign_work",
            "neq",
        ]
        .iter()
        .zip(&cols)
        {
            d.set_item(*name, PyBytes::new(py, &le_bytes(col)))?;
        }
        d.set_item("n_states", self.nstates)?;
        let fw = self.frames.first().and_then(|f| f.foreign.as_ref());
        // The scale list and target order are fixed for the run, including
        // the final frame when there are no intermediate energy samples.
        let rest = self.frames.first().and_then(|f| f.rest.as_ref());
        d.set_item("rest_scale", rest.map_or(1.0, |r| r.source))?;
        let scales = rest.map_or_else(
            || vec![1.0; fw.map_or(0, |w| w.targets.len())],
            |r| r.targets.clone(),
        );
        d.set_item("foreign_rest", PyBytes::new(py, &le_bytes(&scales)))?;
        d.set_item("softcore_method", fw.map(|f| f.method.clone()))?;
        d.set_item("softcore_parameters", fw.map(|f| f.parameters.clone()))?;
        d.set_item(
            "n_targets",
            self.frames.first().map_or(0, energy_table::Frame::ntargets),
        )?;
        let has_neq = self.frames.first().is_some_and(|f| f.neq.is_some());
        d.set_item("has_neq", has_neq)?;
        Ok(d)
    }

    /// Appends the frames labelled `run` to the table at `path`
    /// (`rustfep::energy_table::append`: header once, refusal of another
    /// header, `{:?}` reals).
    #[pyo3(signature = (path, run, if_exists = "error"))]
    fn append(&self, path: &str, run: &str, if_exists: &str) -> PyResult<()> {
        let mode = energy_table::IfExists::parse(if_exists).map_err(invalid)?;
        energy_table::append(Path::new(path), run, &self.frames, mode).map_err(invalid)
    }

    /// The table rows (with newlines), as `append` writes them.
    #[pyo3(signature = (run, part = 1))]
    fn rows(&self, run: &str, part: usize) -> String {
        energy_table::rows(run, part, &self.frames)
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
        rustfep::md::System::validate_update(
            &self.loaded.top,
            self.loaded.fep.as_ref(),
            &self.inp,
            &inp,
        )
        .map_err(invalid)?;
        self.inp = inp;
        Ok(())
    }

    /// Clones this engine in memory without re-reading topology or FEP files.
    fn clone_engine(&self) -> Self {
        NativeEngine {
            inp: self.inp.clone(),
            dir: self.dir.clone(),
            loaded: self.loaded.clone(),
            state: self.state.clone(),
            nstates: self.nstates,
            nshells: self.nshells,
        }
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
    fn has_rest(&self) -> bool {
        self.inp.uses_rest2()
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
            is_restart: true,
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
                is_restart: true,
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
        let (mut frames, mut en, mut log) = (Vec::new(), Vec::new(), Vec::new());
        let qdyn::Finished {
            summary,
            state,
            energies,
            q,
            temperatures,
            system,
        } = py
            .detach(|| {
                qdyn::run_loaded(
                    inp,
                    loaded,
                    Start::State(state),
                    &outputs,
                    |f: Frame<'_>| {
                        // The CLI's `--energy-table` record and `.en` record.
                        frames.push(qdyn::table_frame(inp, &f));
                        put_ene(&mut en, f.q, &f.energies.offd).expect("writing to memory");
                    },
                    &mut log,
                )
            })
            .map_err(runtime)?;
        let n = summary.steps;
        // The final values (qdyn's FINAL block, which carries the final
        // foreign work when `[foreign_lambdas]` is configured), not a table row.
        let last = qdyn::table_frame(
            inp,
            &Frame {
                istep: n,
                energies: &energies,
                q: &q,
                temperatures: &temperatures,
                system: &system,
            },
        );
        self.state = state;
        let d = PyDict::new(py);
        d.set_item("frames", Frames::new(frames, self.nstates))?;
        d.set_item("final", Frames::new(vec![last], self.nstates))?;
        d.set_item("energy_file_bytes", PyBytes::new(py, &en))?;
        d.set_item("log", String::from_utf8_lossy(&log).into_owned())?;
        d.set_item("n_steps", summary.steps)?;
        d.set_item("volume_moves", summary.volume_moves.len())?;
        d.set_item("neq_work", summary.neq_work)?;
        Ok(d)
    }

    /// Energies and gradient of the current coordinates: Q's `pot_energy`
    /// after `make_pair_lists`, on a system built as the next run's would
    /// be (step `istep`).
    #[pyo3(signature = (istep = 0))]
    fn compute<'py>(&self, py: Python<'py>, istep: usize) -> PyResult<Bound<'py, PyDict>> {
        let (frame, grad) = py
            .detach(|| -> Result<_, String> {
                let mut sys = qdyn::system_at(&self.inp, &self.loaded, &self.state)?;
                sys.make_pair_lists(&self.state.x);
                let (mut e, d) = sys.pot_energy(istep, &self.state.x);
                if sys.foreign().is_some() {
                    e.foreign = Some(sys.foreign_row(istep, &self.state.x, &e)?);
                }
                let eq = q_state_energies(&e, &sys.lambdas);
                let t = Temperatures::default();
                let mut frame = qdyn::table_frame(
                    &self.inp,
                    &Frame {
                        istep,
                        energies: &e,
                        q: &eq,
                        temperatures: &t,
                        system: &sys,
                    },
                );
                frame.time_ps = 0.0;
                Ok((frame, d))
            })
            .map_err(runtime)?;
        let d = PyDict::new(py);
        d.set_item("frame", Frames::new(vec![frame], self.nstates))?;
        d.set_item("gradient", PyBytes::new(py, &le_bytes(&grad)))?;
        Ok(d)
    }

    /// Read-only inspection of the system the next run would build: masses
    /// (raw and active), HMR report, atom/residue metadata, Q-atom metadata,
    /// solute bonds, and active LINCS/SETTLE/SHAKE constraints.
    fn inspect_system<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let sys = py
            .detach(|| qdyn::system_at(&self.inp, &self.loaded, &self.state))
            .map_err(runtime)?;
        let top = &self.loaded.top;
        let raw = rustfep::hmr::raw_masses(top);
        let d = PyDict::new(py);
        d.set_item("n_atoms", top.nat_pro)?;
        d.set_item("n_solute", top.nat_solute)?;
        d.set_item("raw_masses", PyBytes::new(py, &le_bytes(&raw)))?;
        d.set_item("masses", PyBytes::new(py, &le_bytes(&sys.mass)))?;
        d.set_item("heavy", top.heavy.clone())?;
        d.set_item("excluded", sys.sp.excl.clone())?;
        d.set_item("shell", sys.restraints.shell.clone())?;
        d.set_item("atom_type_codes", top.iac.clone())?;
        let atom_types: Vec<(String, String, f64)> = top
            .atom_types
            .iter()
            .map(|t| {
                let name = t.name.trim().to_string();
                let sybyl = t.sybyl.trim().to_string();
                (name, sybyl, t.mass)
            })
            .collect();
        d.set_item("atom_types", atom_types)?;
        let residues: Vec<(i32, String)> = top
            .residues
            .iter()
            .map(|r| (r.start, r.name.trim().to_string()))
            .collect();
        d.set_item("residues", residues)?;
        let nsol = top.nat_solute as i32;
        let solute_bonds: Vec<(i32, i32, i32)> = top
            .bonds
            .iter()
            .filter(|b| b.i <= nsol && b.j <= nsol)
            .map(|b| (b.i, b.j, b.cod))
            .collect();
        d.set_item("solute_bonds", solute_bonds)?;

        if let Some(f) = &self.loaded.fep {
            d.set_item("q_atoms", f.iqseq.clone())?;
            d.set_item("q_softcore", f.alpha_max.clone())?;
            let q_state_types: Vec<Vec<String>> = f
                .qiac
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|&code| {
                            usize::try_from(code - 1)
                                .ok()
                                .and_then(|idx| f.atom_types.get(idx))
                                .map_or_else(String::new, |t| t.name.trim().to_string())
                        })
                        .collect()
                })
                .collect();
            d.set_item("q_state_types", q_state_types)?;
            let fep_bonds: Vec<(i32, i32, Vec<i32>)> = f
                .bonds
                .iter()
                .filter(|b| b.atoms.len() == 2)
                .map(|b| (b.atoms[0], b.atoms[1], b.cod.clone()))
                .collect();
            d.set_item("fep_bonds", fep_bonds)?;
        } else {
            d.set_item("q_atoms", Vec::<i32>::new())?;
            d.set_item("q_softcore", Option::<Vec<Vec<f64>>>::None)?;
            d.set_item("q_state_types", Vec::<Vec<String>>::new())?;
            d.set_item("fep_bonds", Vec::<(i32, i32, Vec<i32>)>::new())?;
        }

        let hmr_report = if let Some(hmr) = sys.hmr_report() {
            let h = PyDict::new(py);
            h.set_item("target_mass", hmr.target_mass)?;
            h.set_item("repartitioned_hydrogens", hmr.repartitioned_hydrogens)?;
            let kept: Vec<(usize, f64, f64)> = hmr
                .kept_heavier
                .iter()
                .map(|k| (k.atom, k.mass, k.naive_mass))
                .collect();
            h.set_item("kept_heavier", kept)?;
            Some(h)
        } else {
            None
        };
        d.set_item("hmr_report", hmr_report)?;

        let mut lincs_constraints = Vec::new();
        if let Some(l) = &sys.constraints.lincs {
            for ((&i, &j), &t) in l.atom_i.iter().zip(&l.atom_j).zip(&l.target) {
                lincs_constraints.push((i + 1, j + 1, t));
            }
        }
        d.set_item("lincs_constraints", lincs_constraints)?;
        let shake_constraints: Vec<(usize, usize, f64)> = sys
            .shake
            .molecules
            .iter()
            .flatten()
            .map(|c| (c.i + 1, c.j + 1, c.dist2.sqrt()))
            .collect();
        d.set_item("shake_constraints", shake_constraints)?;
        d.set_item("settle_constraints", sys.constraints.settle_constraints)?;
        Ok(d)
    }
}

/// `rustfep qfep`'s standard output for `input`: energy files come from
/// `files` (name → bytes) first, then from `dir`. With `energies_csv` (the
/// command's default) it is Q dev's qfep, which also produces
/// `energies.csv` (returned; the caller writes it); without, Q main's
/// (`--no-energies-csv`). Returns `(output, energies_csv, error)`; `error`
/// is `None` on success (qfep's partial output is kept otherwise).
#[pyfunction]
#[pyo3(signature = (input, files, dir, energies_csv))]
fn qfep(
    py: Python<'_>,
    input: &str,
    files: std::collections::HashMap<String, Vec<u8>>,
    dir: &str,
    energies_csv: bool,
) -> (String, Option<String>, Option<String>) {
    let dir = Path::new(dir);
    py.detach(|| {
        let open = |name: &str| match files.get(name) {
            Some(b) => Ok(b.clone()),
            None => std::fs::read(dir.join(name)),
        };
        let mut out = rustfep::qfep::banner();
        let (report, csv) = if energies_csv {
            let run = rustfep::qfep::run_dev(input, open);
            (run.report, run.energies_csv)
        } else {
            (rustfep::qfep::run(input, open), None)
        };
        match report {
            Ok(report) => {
                out.push_str(&report);
                (out, csv, None)
            }
            Err(e) => {
                out.push_str(&e.output);
                (out, csv, Some(e.message))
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

/// The energy table's header line for `n_states` states and `n_targets`
/// foreign targets, with NEQ or REST2 columns when requested (with newline).
#[pyfunction]
#[pyo3(signature = (n_states, n_targets = 0, neq = false, rest = false))]
fn table_header(n_states: usize, n_targets: usize, neq: bool, rest: bool) -> String {
    energy_table::header_with_rest(n_states, n_targets, neq, rest)
}

/// `rustfep::foreign_bar` on energy tables `(name, text)`: the result as
/// JSON text (`rustfep bar`'s PREFIX.json).
#[pyfunction]
fn foreign_bar(
    py: Python<'_>,
    tables: Vec<(String, String)>,
    temperature: f64,
    skip: usize,
    stride: usize,
) -> PyResult<String> {
    py.detach(|| {
        let mut runs = Vec::new();
        for (name, text) in &tables {
            runs.extend(rustfep::foreign_bar::read_table(text, name)?);
        }
        rustfep::foreign_bar::analyze(&runs, temperature, skip, stride).map(|a| a.to_json())
    })
    .map_err(invalid)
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

/// Parses a qdyn input text and returns its resolved settings as a Python
/// dict (matching `rustfep.Config` field names and rustFEP's own defaults).
#[pyfunction]
fn parse_inp<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let q = parse(text)?;
    let alg = |a: input::ConstraintAlgorithm| match a {
        input::ConstraintAlgorithm::Shake => "shake",
        input::ConstraintAlgorithm::Settle => "settle",
        input::ConstraintAlgorithm::Lincs => "lincs",
    };
    let thermo = match q.thermostat {
        input::Thermostat::Berendsen => "berendsen",
    };
    let cycle = |v: i32| v.max(0);
    let tu = input::time_unit();
    let d = PyDict::new(py);
    d.set_item("topology", q.top_file.as_str())?;
    d.set_item("fep", q.fep_file.as_str())?;
    d.set_item("restart", q.restart_file.as_deref().unwrap_or(""))?;
    d.set_item("seed", q.iseed)?;
    let init_temp = q.has_initial_temperature.then_some(q.tmaxw);
    d.set_item("initial_temperature", init_temp)?;
    d.set_item("shell_radius", q.rexcl_i.unwrap_or(f64::from(0.85f32)))?;
    d.set_item("exclude_bonded", q.exclude_bonded)?;
    d.set_item("solute_solute", q.rcpp)?;
    d.set_item("solvent_solvent", q.rcww)?;
    d.set_item("solute_solvent", q.rcpw)?;
    d.set_item("q_atom", q.rcq)?;
    d.set_item("lrf", q.use_lrf)?;
    d.set_item("lrf_cutoff", q.rc_lrf.unwrap_or(99.0))?;
    d.set_item("radial_force", q.fk_wsphere.unwrap_or(-1.0))?;
    d.set_item("polarisation", q.wpol_restr)?;
    d.set_item("polarisation_force", q.fkwpol.unwrap_or(-1.0))?;
    d.set_item("charge_correction", q.wpol_born)?;
    d.set_item("non_bond", q.nb_cycle)?;
    d.set_item("hmr", q.hmr)?;
    d.set_item("hmr_target_mass", q.hmr_target_mass)?;
    d.set_item("solute_constraint_algorithm", alg(q.solute_constraint))?;
    d.set_item("solvent_constraint_algorithm", alg(q.solvent_constraint))?;
    d.set_item("steps", q.nsteps)?;
    d.set_item("stepsize", q.dt / tu)?;
    d.set_item("temperature", q.temp0)?;
    d.set_item("thermostat", thermo)?;
    d.set_item("bath_coupling", q.tau_t / tu)?;
    d.set_item("langevin_friction", q.langevin_friction)?;
    d.set_item("langevin_seed", q.langevin_seed)?;
    d.set_item("constrain_solvent", q.shake_solvent)?;
    d.set_item("constrain_solute", q.shake_solute)?;
    d.set_item("constrain_hydrogens", q.shake_hydrogens)?;
    d.set_item("separate_scaling", q.separate_scaling)?;
    d.set_item("shell_force", q.fk_pshell.unwrap_or(10.0))?;
    d.set_item("output", cycle(q.iout_cycle))?;
    d.set_item("energy", cycle(q.iene_cycle))?;
    d.set_item("trajectory", cycle(q.itrj_cycle))?;
    d.set_item("energy_file", q.ene_file.as_deref().unwrap_or(""))?;
    d.set_item("trajectory_file", q.trj_file.as_deref().unwrap_or(""))?;
    d.set_item("final_file", q.xfin_file.as_str())?;
    d.set_item("trajectory_atoms", q.trajectory_mask.join("\n"))?;
    d.set_item("rest_scale", q.rest_scale_value())?;
    d.set_item("lambdas", q.lambdas)?;
    d.set_item("foreign_lambdas", q.foreign_lambdas)?;
    d.set_item("foreign_rest", q.foreign_rest)?;
    let seq: Vec<_> = q
        .sequence_restraints
        .iter()
        .map(|r| (r.i, r.j, r.fk, r.ih != 0, r.to_center))
        .collect();
    let dist: Vec<_> = q
        .distance_restraints
        .iter()
        .filter_map(|r| match &r.atoms {
            input::DistanceAtoms::Numbers(i, j) => Some((*i, *j, r.d1, r.d2, r.fk, r.ipsi)),
            input::DistanceAtoms::Text(_, _) => None,
        })
        .collect();
    let ang: Vec<_> = q
        .angle_restraints
        .iter()
        .map(|r| (r.i, r.j, r.k, r.ipsi, r.ang, r.fk))
        .collect();
    let wall: Vec<_> = q
        .wall_restraints
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|r| (r.i, r.j, r.d, r.fk, r.a_morse, r.d_morse, r.ih != 0))
        .collect();
    let pos: Vec<_> = q
        .atom_restraints
        .iter()
        .map(|r| {
            (
                r.i,
                r.ipsi,
                (r.x[0], r.x[1], r.x[2]),
                (r.fk[0], r.fk[1], r.fk[2]),
            )
        })
        .collect();
    d.set_item("seq_restraints", seq)?;
    d.set_item("dist_restraints", dist)?;
    d.set_item("ang_restraints", ang)?;
    d.set_item("wall_restraints", wall)?;
    d.set_item("pos_restraints", pos)?;
    Ok(d)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // The command's default: the fast mode (`RUSTFEP_FAST=0` or
    // `set_fast(False)` for the exact one), so that Python and
    // `rustfep qdyn` give the same bits.
    rustfep::par::set_default_fast(true);
    m.add_class::<NativeEngine>()?;
    m.add_function(wrap_pyfunction!(parse_inp, m)?)?;
    m.add_function(wrap_pyfunction!(qfep, m)?)?;
    m.add_function(wrap_pyfunction!(read_energy_file, m)?)?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(threads, m)?)?;
    m.add_function(wrap_pyfunction!(set_fast, m)?)?;
    m.add_function(wrap_pyfunction!(fast, m)?)?;
    m.add("Q_REVISION", rustfep::Q_REVISION)?;
    m.add("METAL_AVAILABLE", rustfep::METAL_AVAILABLE)?;
    m.add_class::<Frames>()?;
    m.add_function(wrap_pyfunction!(table_header, m)?)?;
    m.add_function(wrap_pyfunction!(foreign_bar, m)?)?;
    m.add(
        "FOREIGN_BAR_DEFAULT_SKIP",
        rustfep::foreign_bar::DEFAULT_SKIP,
    )?;
    m.add("SYSTEM_TERMS", energy_table::SYSTEM_TERMS.to_vec())?;
    m.add("Q_TERMS", energy_table::Q_TERMS.to_vec())?;
    m.add(
        "ENERGY_AND_TEMPERATURE",
        energy_table::ENERGY_AND_TEMPERATURE.to_vec(),
    )?;
    m.add("QFEP_BANNER", rustfep::qfep::banner())?;
    Ok(())
}
