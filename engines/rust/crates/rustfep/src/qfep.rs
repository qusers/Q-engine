//! qfep (`qfep.f90`, Q main `ebb00769`): free energies from Q energy files.
//!
//! Reads qfep's interactive input (standard input in batch use) and writes
//! its report: Part 0 averages, Zwanzig forward/reverse (Part 1), the
//! energy-gap binned reaction free energies (Parts 2 and 3), thermodynamic
//! integration (Part 4), overlap sampling (Part 5) and BAR (Part 6). The
//! text from the first prompt on is byte-identical to Q's for the window
//! fixtures (`tests/qfep_oracle.rs`); the banner names rustFEP instead of
//! the Fortran compiler.
//!
//! Q's arithmetic is kept where it changes printed digits: point counts are
//! converted to default `REAL` (`real(n)`), the Part 0 averaging factor is
//! `1./(npts-nskip)` in default `REAL`, BAR's sample ratio is a default
//! `REAL` quotient, its cut-off is the `REAL` literal 0.001, sums run in
//! Q's order, Part 3's minimum runs over all 600 bins (empty bins count as
//! 0), and Part 4 prints `dgti` one window behind, as Q does.
//!
//! Deviations (Q's behaviour there is undefined or interactive):
//! - predefined off-diagonal elements (`noffd > 0`) are rejected: Q never
//!   reads them (it indexes `Hij(0,0)`);
//! - a file that cannot be opened stops the run instead of prompting for
//!   another name;
//! - with one file, Parts 4–6 print zeros where Q prints unset memory;
//! - a BAR iteration that does not converge in 10,000 steps per window
//!   keeps its last value and writes a `# WARNING` line, as Q `dev` does
//!   (Q `main` loops without a cap);
//! - gap bins beyond Q's 600 are rejected (Q writes past its arrays).

// Index loops mirror qfep's Fortran loops over parallel arrays.
#![allow(clippy::needless_range_loop)]

use crate::energy_file::QStateEnergies;
use crate::fortran::{ReadError, Records, e_edit, f_edit, f0_edit, i_edit, int_kind, real4, real8};
use std::fmt::Write as _;

const MXSTATES: usize = 4;
const MXBIN: usize = 600;
const RULE: &str =
    "--------------------------------------------------------------------------------";

/// Why qfep stopped. The report written so far is kept in `output`.
#[derive(Debug)]
pub struct QfepError {
    pub message: String,
    pub output: String,
}

/// qfep's startup banner (`startup`), naming rustFEP as the build.
pub fn banner() -> String {
    let mut s = String::new();
    s += &format!("{RULE}\nWelcome to qfep version: 6.0.1\n \n");
    s += &format!(
        "This version was compiled using: rustFEP {} (Q reference {})\n \n",
        env!("CARGO_PKG_VERSION"),
        &crate::Q_REVISION[..8]
    );
    s += "And using the following compiler options: \nrustc (release build)\n\n \n";
    s += "For command line options type qfep --help  or qcalc -h at the terminal.\n \n";
    s += "If you are using the interactive mode and want to quit type \"quit\" or Ctrl-C.\n";
    s += &format!("{RULE}\n");
    s
}

/// Format 17 `(a,t23,i2,1x,i6,1x,...)`: the file name, then tab back to
/// column 23. gfortran's `1x` after the tab leaves the name's character in
/// place only when the skipped column is the name's last one (found by
/// probing gfortran; one fixture name has 32 characters); otherwise it
/// writes a blank.
fn part0_line(name: &str, state: &str, pts: &str, rest: &str) -> String {
    let len = name.len();
    let mut b: Vec<u8> = name.bytes().collect();
    let put = |b: &mut Vec<u8>, at: usize, s: &[u8]| {
        if b.len() < at + s.len() {
            b.resize(at + s.len(), b' ');
        }
        b[at..at + s.len()].copy_from_slice(s);
    };
    let skip = |b: &mut Vec<u8>, at: usize| {
        if at + 1 != len {
            put(b, at, b" ");
        }
    };
    put(&mut b, 22, state.as_bytes());
    skip(&mut b, 24);
    put(&mut b, 25, pts.as_bytes());
    skip(&mut b, 31);
    put(&mut b, 32, rest.as_bytes());
    String::from_utf8_lossy(&b).into_owned()
}

fn pad80(s: &str) -> String {
    format!("{s:<80}")
}

fn real(n: i64) -> f64 {
    f64::from(n as f32)
}

/// One energy file: lambdas and per-point state energies, ground state,
/// gap and EVB coefficients (`fep_data_type`).
struct Window {
    lambda: [f64; MXSTATES],
    v: Vec<[f64; MXSTATES]>,
    r: Vec<f64>,
    vg: Vec<f64>,
    gap: Vec<f64>,
    c1: Vec<f64>,
    c2: Vec<f64>,
}

/// Sequential records of an energy file (`get_ene`).
struct EnergyReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl EnergyReader<'_> {
    fn record(&mut self) -> Option<&[u8]> {
        let d = self.data;
        let head = d.get(self.pos..self.pos + 4)?;
        let n = usize::try_from(i32::from_le_bytes(head.try_into().ok()?)).ok()?;
        let body = d.get(self.pos + 4..self.pos + 4 + n)?;
        self.pos += 8 + n;
        Some(body)
    }

    /// `get_ene`: `Ok(Some)` for a frame, `Ok(None)` at end of file in the
    /// state records (`get_ene = i`) or offd record (-1).
    #[allow(clippy::type_complexity)]
    fn get_ene(
        &mut self,
        nstates: usize,
        noffd: usize,
    ) -> Result<Result<(Vec<QStateEnergies>, Vec<(i32, i32, f64, f64)>), i32>, String> {
        let f64_at = |b: &[u8], k: usize| f64::from_le_bytes(b[k..k + 8].try_into().unwrap());
        let mut states = Vec::with_capacity(nstates);
        for i in 0..nstates {
            let Some(b) = self.record() else {
                return Ok(Err(i as i32 + 1));
            };
            if b.len() < 4 + 15 * 8 {
                return Err("energy file record too short for the number of states".into());
            }
            let mut v = [0.0; 15];
            for (k, x) in v.iter_mut().enumerate() {
                *x = f64_at(b, 4 + 8 * k);
            }
            states.push(QStateEnergies::from_values(&v));
        }
        let Some(b) = self.record() else {
            return Ok(Err(-1));
        };
        if b.len() < 24 * noffd {
            return Err("energy file record too short for the off-diagonal elements".into());
        }
        let offd = (0..noffd)
            .map(|k| {
                let o = 24 * k;
                (
                    i32::from_le_bytes(b[o..o + 4].try_into().unwrap()),
                    i32::from_le_bytes(b[o + 4..o + 8].try_into().unwrap()),
                    f64_at(b, o + 8),
                    f64_at(b, o + 16),
                )
            })
            .collect();
        Ok(Ok((states, offd)))
    }
}

/// Q's `q_energies` sums (`add_ene`, `scale_ene`) on the 14 energy fields.
fn fields(e: &QStateEnergies) -> [f64; 14] {
    let v = e.values();
    let mut out = [0.0; 14];
    out.copy_from_slice(&v[1..]);
    out
}

/// Fortran `SIGN(a, b)`.
fn sign(a: f64, b: f64) -> f64 {
    a.abs().copysign(b)
}

/// `tred2` (Householder reduction), `a` row-major `n × n`.
fn tred2(a: &mut [Vec<f64>], n: usize, d: &mut [f64], e: &mut [f64]) {
    if n > 1 {
        for i in (1..n).rev() {
            let l = i - 1;
            let mut h = 0.0;
            let mut scale = 0.0;
            if l > 0 {
                for k in 0..=l {
                    scale += a[i][k].abs();
                }
                if scale == 0.0 {
                    e[i] = a[i][l];
                } else {
                    for k in 0..=l {
                        a[i][k] /= scale;
                        h += a[i][k] * a[i][k];
                    }
                    let mut f = a[i][l];
                    let mut g = -sign(h.sqrt(), f);
                    e[i] = scale * g;
                    h -= f * g;
                    a[i][l] = f - g;
                    f = 0.0;
                    for j in 0..=l {
                        a[j][i] = a[i][j] / h;
                        g = 0.0;
                        for k in 0..=j {
                            g += a[j][k] * a[i][k];
                        }
                        for k in j + 1..=l {
                            g += a[k][j] * a[i][k];
                        }
                        e[j] = g / h;
                        f += e[j] * a[i][j];
                    }
                    let hh = f / (h + h);
                    for j in 0..=l {
                        let f = a[i][j];
                        let g = e[j] - hh * f;
                        e[j] = g;
                        for k in 0..=j {
                            a[j][k] = a[j][k] - f * e[k] - g * a[i][k];
                        }
                    }
                }
            } else {
                e[i] = a[i][l];
            }
            d[i] = h;
        }
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0;
                for k in 0..i {
                    g += a[i][k] * a[k][j];
                }
                for k in 0..i {
                    a[k][j] -= g * a[k][i];
                }
            }
        }
        d[i] = a[i][i];
        a[i][i] = 1.0;
        for j in 0..i {
            a[i][j] = 0.0;
            a[j][i] = 0.0;
        }
    }
}

/// `tqli` (QL with implicit shifts) on `tred2`'s output.
fn tqli(d: &mut [f64], e: &mut [f64], n: usize, z: &mut [Vec<f64>]) -> Result<(), String> {
    if n <= 1 {
        return Ok(());
    }
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = n - 1;
            for mm in l..n - 1 {
                let dd = d[mm].abs() + d[mm + 1].abs();
                if e[mm].abs() + dd == dd {
                    m = mm;
                    break;
                }
            }
            if m == l {
                break;
            }
            if iter == 30 {
                return Err("too many iterations".into());
            }
            iter += 1;
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = (g * g + 1.0).sqrt();
            g = d[m] - d[l] + e[l] / (g + sign(r, g));
            let (mut s, mut c, mut p) = (1.0, 1.0, 0.0);
            for i in (l..m).rev() {
                let mut f = s * e[i];
                let b = c * e[i];
                if f.abs() >= g.abs() {
                    c = g / f;
                    r = (c * c + 1.0).sqrt();
                    e[i + 1] = f * r;
                    s = 1.0 / r;
                    c *= s;
                } else {
                    s = f / g;
                    r = (s * s + 1.0).sqrt();
                    e[i + 1] = g * r;
                    c = 1.0 / r;
                    s *= c;
                }
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                for row in z.iter_mut().take(n) {
                    f = row[i + 1];
                    row[i + 1] = s * row[i] + c * f;
                    row[i] = c * row[i] - s * f;
                }
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    Ok(())
}

struct Run {
    out: String,
    /// Q `dev`'s `energies.csv`: `None` in Q `main` mode; in `dev` mode
    /// `Some` once qfep has opened it (before part 0), as Q does.
    csv: Option<String>,
    dev: bool,
}

impl Run {
    fn fail<T>(self, message: impl Into<String>) -> Result<T, QfepError> {
        Err(QfepError {
            message: message.into(),
            output: self.out,
        })
    }
}

/// Q `dev`'s cap on the BAR self-consistency iterations per window.
const BAR_MAXITER: usize = 10_000;

/// File name of Q `dev`'s energy table.
pub const ENERGIES_CSV: &str = "energies.csv";

/// Header of Q `dev`'s `energies.csv` (qfep, commit `c1ae0c6f`).
pub const ENERGIES_CSV_HEADER: &str =
    "source_file,file_index,frame,state,lambda,SUM,Ubond,Uangle,Utor,Uimp,Ucoul,Uvdw,Urestr\n";

/// One `energies.csv` row as Q `dev`'s `write_energy_csv_state` writes it.
fn csv_row(
    out: &mut String,
    filnam: &str,
    file: usize,
    frame: usize,
    state: usize,
    e: &QStateEnergies,
) {
    let _ = write!(out, "\"{filnam}\",{file},{frame},{state}");
    for x in [
        e.lambda,
        e.total,
        e.q[0],
        e.q[1],
        e.q[2],
        e.q[3],
        e.qx.0,
        e.qx.1,
        e.restraint,
    ] {
        out.push(',');
        out.push_str(&f0_edit(6, x));
    }
    out.push('\n');
}

/// The result of a Q `dev` mode run ([`run_dev`]).
pub struct DevRun {
    /// The report (without the banner), or the error with the partial report.
    pub report: Result<String, QfepError>,
    /// The `energies.csv` contents, `None` if qfep failed before opening it.
    pub energies_csv: Option<String>,
}

fn read_err(e: ReadError) -> String {
    format!("invalid qfep input: {e}")
}

/// Runs qfep on `input` (its standard input). `open` returns the bytes of
/// an energy file by the name given in the input. Returns the report
/// without the banner.
pub fn run(
    input: &str,
    open: impl Fn(&str) -> std::io::Result<Vec<u8>>,
) -> Result<String, QfepError> {
    let mut q = Run {
        out: String::new(),
        csv: None,
        dev: false,
    };
    match run_inner(&mut q, input, open) {
        Ok(()) => Ok(q.out),
        Err(message) => q.fail(message),
    }
}

/// Runs qfep as Q `dev` (`74f4739c2a`) does: as [`run`], but every energy
/// record read in part 0 also goes to `energies.csv`, which is complete
/// before any free-energy estimator runs, and the report notes it. The CSV
/// is returned even when a later step fails, as Q leaves it on disk.
pub fn run_dev(input: &str, open: impl Fn(&str) -> std::io::Result<Vec<u8>>) -> DevRun {
    let mut q = Run {
        out: String::new(),
        csv: None,
        dev: true,
    };
    let result = run_inner(&mut q, input, open);
    let energies_csv = q.csv.take();
    DevRun {
        report: match result {
            Ok(()) => Ok(q.out),
            Err(message) => q.fail(message),
        },
        energies_csv,
    }
}

#[allow(clippy::too_many_lines)]
fn run_inner(
    q: &mut Run,
    input: &str,
    open: impl Fn(&str) -> std::io::Result<Vec<u8>>,
) -> Result<(), String> {
    let mut rec = Records::new(input);
    let int = |s: &str| int_kind(s, 4).map_err(read_err);
    let float = |s: &str| real8(s).map_err(read_err);
    macro_rules! w {
        ($($arg:tt)*) => { let _ = write!(q.out, $($arg)*); };
    }

    w!("--> Number of energy files: ");
    let nfiles = int(&rec.list_exact(1).map_err(read_err)?[0])?;
    w!(
        "# Number of files                                  ={}\n",
        i_edit(6, nfiles.into())
    );
    w!("--> No. of states, no. of predefined off-diag elements: ");
    let v = rec.list_exact(2).map_err(read_err)?;
    let (nstates, noffd) = (int(&v[0])?, int(&v[1])?);
    w!(
        "# Number of states     ={}\n# Number of off-diagonal elements                                              ={}\n",
        i_edit(6, nstates.into()),
        i_edit(6, noffd.into())
    );
    if !(1..=MXSTATES as i32).contains(&nstates) {
        return Err(format!("number of states must be 1 to {MXSTATES}"));
    }
    if nfiles < 1 {
        return Err("number of energy files must be positive".into());
    }
    let (nfiles, nstates) = (nfiles as usize, nstates as usize);

    w!("--> Give kT & num. of pts to skip & calculation mode: ");
    let iline: String = rec.line().map_err(read_err)?.chars().take(100).collect();
    let mut dummyno = 0;
    for i in 1..=4 {
        let ok = Records::single(&iline)
            .list(i)
            .ok()
            .filter(|v| v.len() == i)
            .is_some_and(|v| v.iter().all(|s| real4(s).is_ok()));
        if !ok {
            dummyno = i - 1;
            break;
        }
    }
    let (rt, nskip, gas) = match dummyno {
        2 | 3 => {
            let v = Records::single(&iline)
                .list_exact(dummyno)
                .map_err(read_err)?;
            let gas = if dummyno == 3 { int(&v[2])? } else { 0 };
            (float(&v[0])?, int(&v[1])?, gas)
        }
        _ => {
            w!(" num. correct arguments for KT, data points to skip or calculation mode\n");
            return Err("invalid kT line".into());
        }
    };
    w!(
        "# kT                     ={}\n# Number of data points to skip                                                ={}\n# Only QQ interactions will be considered                                      ={}\n",
        f_edit(6, 3, rt),
        i_edit(6, nskip.into()),
        i_edit(6, gas.into())
    );
    let nskip_u = nskip.max(0) as usize;

    w!("--> Give number of gap-bins: ");
    let nbins = int(&rec.list_exact(1).map_err(read_err)?[0])?;
    w!(
        "# Number of gap-bins                              ={}\n",
        i_edit(6, nbins.into())
    );
    w!("--> Give minimum # pts/bin: ");
    let nmin = int(&rec.list_exact(1).map_err(read_err)?[0])?;
    w!(
        "# Minimum number of points per bin                 ={}\n",
        i_edit(6, nmin.into())
    );
    if nbins < 1 || nbins as usize >= MXBIN {
        return Err(format!("number of gap-bins must be 1 to {}", MXBIN - 1));
    }
    let nbins = nbins as usize;

    let mut alfa = [0.0; MXSTATES];
    for (istate, a) in alfa.iter_mut().enumerate().take(nstates).skip(1) {
        w!(
            "{}",
            pad80(&format!(
                "--> Give alpha for state {}",
                i_edit(2, istate as i64 + 1)
            ))
        );
        *a = float(&rec.list_exact(1).map_err(read_err)?[0])?;
        w!(
            "# Alpha for state {}              ={}\n",
            i_edit(2, istate as i64 + 1),
            f_edit(6, 2, *a)
        );
    }

    let mut amat = [[0.0f64; MXSTATES]; MXSTATES];
    let mut mu = amat;
    let mut eta = amat;
    let mut rxy0 = amat;
    let mut nnoffd = 0usize;
    if noffd != 0 {
        return Err("predefined off-diagonal elements (noffd > 0) are not supported".into());
    }
    w!("--> Number of off-diagonal elements: ");
    let n = int(&rec.list_exact(1).map_err(read_err)?[0])?;
    w!(
        "# Number of off-diagonal elements         ={}\n",
        i_edit(6, n.into())
    );
    if n > 0 {
        w!("#   i   j   A(i,j)  mu(i,j) eta(i,j) rxy0(i,j)\n");
        nnoffd = n as usize;
    }
    for _ in 0..nnoffd {
        w!("--> i, j, A_ij, mu_ij, eta_ij, r_xy0: ");
        let v = rec.list_exact(6).map_err(read_err)?;
        let (i, j) = (int(&v[0])?, int(&v[1])?);
        if !(1..=MXSTATES as i32).contains(&i) || !(1..=MXSTATES as i32).contains(&j) {
            return Err("off-diagonal state index out of range".into());
        }
        let (i, j) = (i as usize - 1, j as usize - 1);
        amat[i][j] = float(&v[2])?;
        mu[i][j] = float(&v[3])?;
        eta[i][j] = float(&v[4])?;
        rxy0[i][j] = float(&v[5])?;
        w!(
            "#{}{}{}{}{}{}\n",
            i_edit(4, i as i64 + 1),
            i_edit(4, j as i64 + 1),
            f_edit(9, 2, amat[i][j]),
            f_edit(9, 2, mu[i][j]),
            f_edit(9, 2, eta[i][j]),
            f_edit(9, 2, rxy0[i][j])
        );
    }

    w!("--> linear combination of states defining reaction coord: ");
    let v = rec.list_exact(nstates).map_err(read_err)?;
    let mut coeff = [0.0; MXSTATES];
    for i in 0..nstates {
        coeff[i] = float(&v[i])?;
    }
    w!("# Linear combination coefficients=");
    for (k, c) in coeff.iter().take(nstates).enumerate() {
        if k > 0 && k % 8 == 0 {
            w!("\n");
        }
        w!("{}", f_edit(8, 2, *c));
    }
    w!("\n");

    // Energy files. Q `dev` opens energies.csv here, before part 0.
    if q.dev {
        q.csv = Some(ENERGIES_CSV_HEADER.to_string());
    }
    let mut gapmin = 999.0f64;
    let mut gapmax = -999.0f64;
    let mut hij = vec![vec![0.0; nstates]; nstates];
    let mut fep: Vec<Window> = Vec::with_capacity(nfiles);
    w!("\n\n# Part 0: Average energies for all states in all files\n");
    w!(
        "# file             state   pts   lambda    EQtot   EQbond  EQang   EQtor   EQimp    EQel   EQvdW  Eel_qq  EvdW_qq Eel_qp  EvdW_qp Eel_qw EvdW_qw Eqrstr\n"
    );
    for ifile in 0..nfiles {
        w!(
            "{}",
            pad80(&format!(
                "--> Name of file number{}:",
                i_edit(4, ifile as i64 + 1)
            ))
        );
        let v = rec.list_exact(1).map_err(read_err)?;
        let filnam: String = v[0].chars().take(80).collect();
        let filnam = filnam.trim_end().to_string();
        // Q branch feature/softcore-charge-changing (d632d38e): a linear
        // reconstruction is invalid when nonlinear foreign work exists.
        if open(&format!("{filnam}.fhe")).is_ok() {
            return Err("Nonlinear foreign work found: use qligfep_fhe_analyze.".into());
        }
        w!(" \n");
        let data = match open(&filnam) {
            Ok(d) => d,
            Err(e) => {
                w!(
                    "{}",
                    format!(">>>>> Failed to open {filnam} (unit 10 error code    2)\n")
                );
                return Err(format!("failed to open energy file {filnam}: {e}"));
            }
        };
        let mut reader = EnergyReader {
            data: &data,
            pos: 0,
        };
        let first = match reader.get_ene(nstates, nnoffd)? {
            Ok((states, _)) => states,
            Err(idum) => {
                w!("ERROR: Unexpected end-of-file in first record of {filnam}\n");
                if idum > 0 {
                    w!("while reading energies of state {idum}\n");
                    w!("Maybe there are only {} states?\n", idum - 1);
                    return Err("failed to read energies".into());
                }
                w!("while reading off-diagonal elements.\n");
                w!("Maybe there are less than {nnoffd} off-diagonal elements?\n");
                return Err("failed to read off-diagonals".into());
            }
        };
        let mut lambda = [0.0; MXSTATES];
        for (l, s) in lambda.iter_mut().zip(&first) {
            *l = s.lambda;
        }
        let mut reader = EnergyReader {
            data: &data,
            pos: 0,
        };
        let mut w = Window {
            lambda,
            v: Vec::new(),
            r: Vec::new(),
            vg: Vec::new(),
            gap: Vec::new(),
            c1: Vec::new(),
            c2: Vec::new(),
        };
        let mut av = [[0.0f64; 14]; MXSTATES];
        let mut ipt = 0usize;
        while let Ok((mut eq, offd)) = reader.get_ene(nstates, nnoffd)? {
            ipt += 1;
            if let Some(csv) = q.csv.as_mut() {
                for (istate, e) in eq.iter().enumerate().take(nstates) {
                    csv_row(csv, &filnam, ifile + 1, ipt, istate + 1, e);
                }
            }
            if gas > 0 {
                for e in &mut eq {
                    e.total = e.q[0] + e.q[1] + e.q[2] + e.q[3] + e.qq.0 + e.qq.1 + e.restraint;
                }
            }
            if ipt > nskip_u {
                for (a, e) in av.iter_mut().zip(&eq) {
                    for (x, y) in a.iter_mut().zip(fields(e)) {
                        *x += y;
                    }
                }
            }
            let mut v = [0.0; MXSTATES];
            for i in 0..nstates {
                eq[i].total += alfa[i];
                v[i] = eq[i].total;
            }
            let rkl = offd.first().map_or(0.0, |o| o.3);
            if nnoffd != 0 {
                w.r.push(rkl);
            }
            for i in 0..nstates {
                for j in 0..nstates {
                    hij[i][j] = if i == j {
                        eq[i].total
                    } else {
                        let (a, b) = if amat[i][j] == 0.0 { (j, i) } else { (i, j) };
                        let x = rkl - rxy0[a][b];
                        amat[a][b] * (-mu[a][b] * x).exp() * (-eta[a][b] * (x * x)).exp()
                    };
                }
            }
            let (mut c1, mut c2) = (0.0, 0.0);
            let vg = if nstates == 2 {
                let (e1, e2) = (eq[0].total, eq[1].total);
                let h = hij[0][1];
                let vg = 0.5 * (e1 + e2) - 0.5 * ((e1 - e2) * (e1 - e2) + 4.0 * (h * h)).sqrt();
                if nnoffd > 0 {
                    let t = (vg - e1) / h;
                    c1 = 1.0 / (1.0 + t * t);
                    c2 = 1.0 - c1;
                }
                vg
            } else {
                let mut d = vec![0.0; nstates];
                let mut e = vec![0.0; nstates];
                tred2(&mut hij, nstates, &mut d, &mut e);
                tqli(&mut d, &mut e, nstates, &mut hij)?;
                d.iter().copied().fold(f64::INFINITY, f64::min)
            };
            let mut gap = 0.0;
            for i in 0..nstates {
                gap += v[i] * coeff[i];
            }
            if ipt > nskip_u {
                if gap < gapmin {
                    gapmin = gap;
                }
                if gap > gapmax {
                    gapmax = gap;
                }
            }
            w.v.push(v);
            w.vg.push(vg);
            w.gap.push(gap);
            w.c1.push(c1);
            w.c2.push(c2);
        }
        let npts = ipt;
        if ipt <= nskip_u {
            w!(
                ">>>>> ERROR: number of data sets in {filnam} is less than number of points to skip!\n"
            );
            return Err("too few data points in file".into());
        }
        let k = f64::from(1.0f32 / ((npts - nskip_u) as f32));
        for (istate, a) in av.iter().enumerate().take(nstates) {
            let mut rest = String::new();
            for x in a {
                rest += &f_edit(8, 2, x * k);
            }
            let line = part0_line(
                &filnam,
                &i_edit(2, istate as i64 + 1),
                &i_edit(6, (npts - nskip_u) as i64),
                &(f_edit(8, 6, w.lambda[istate]) + &rest),
            );
            w!("{line}\n");
        }
        fep.push(w);
    }
    if q.dev {
        w!("# Consolidated energy CSV written before free-energy calculations: energies.csv\n");
    }

    let n = |w: &Window| w.v.len() - nskip_u;
    let mut dgf = vec![0.0; nfiles + 2];
    let mut dgr = vec![0.0; nfiles + 2];
    let mut dgfsum = vec![0.0; nfiles + 2];
    let mut dgrsum = vec![0.0; nfiles + 2];
    let mut dgti = vec![0.0; nfiles + 2];
    let mut dgtisum = vec![0.0; nfiles + 2];
    let mut dglu = vec![0.0; nfiles + 2];
    let mut dglusum = vec![0.0; nfiles + 2];
    let mut dgbar = vec![0.0; nfiles + 2];
    let mut dgbarsum = vec![0.0; nfiles + 2];
    let mut dg = vec![0.0; nfiles + 2];
    // Fortran indices 1..=nfiles map to the same vector positions.
    let energy = |lam: &[f64; MXSTATES], v: &[f64; MXSTATES]| {
        let mut e = 0.0;
        for i in 0..nstates {
            e += lam[i] * v[i];
        }
        e
    };
    if nfiles > 1 {
        // Zwanzig forward and reverse.
        for f in 1..nfiles {
            let (a, b) = (&fep[f - 1], &fep[f]);
            let mut sum = 0.0;
            for v in &a.v[nskip_u..] {
                let dv = energy(&b.lambda, v) - energy(&a.lambda, v);
                sum += (-dv / rt).exp();
            }
            sum /= real(n(a) as i64);
            dgf[f] = -rt * sum.ln();
            dgfsum[f + 1] = dgfsum[f] + dgf[f];
        }
        for f in (2..=nfiles).rev() {
            let (a, b) = (&fep[f - 1], &fep[f - 2]);
            let mut sum = 0.0;
            for v in &a.v[nskip_u..] {
                let dv = energy(&b.lambda, v) - energy(&a.lambda, v);
                sum += (-dv / rt).exp();
            }
            sum /= real(n(a) as i64);
            dgr[f] = -rt * sum.ln();
            dgrsum[f - 1] = dgrsum[f] + dgr[f];
        }
        // Thermodynamic integration (states 1 and 2).
        for f in 1..=nfiles {
            let a = &fep[f - 1];
            let mut sum = 0.0;
            for v in &a.v[nskip_u..] {
                sum += v[1] - v[0];
            }
            dgti[f] = sum / real(n(a) as i64);
        }
        for f in 2..=nfiles {
            let dlam = fep[f - 2].lambda[0] - fep[f - 1].lambda[0];
            dgtisum[f] = dgtisum[f - 1] + 0.5 * (dgti[f - 1] + dgti[f]) * dlam;
        }
        // Overlap sampling (Lu, Kofke and Woolf).
        for f in 1..nfiles {
            let (a, b) = (&fep[f - 1], &fep[f]);
            let mut sum = 0.0;
            for v in &a.v[nskip_u..] {
                let dv = (energy(&b.lambda, v) - energy(&a.lambda, v)) / 2.0;
                sum += (-dv / rt).exp();
            }
            let sumf = sum / real(n(a) as i64);
            sum = 0.0;
            for v in &b.v[nskip_u..] {
                let dv = (energy(&b.lambda, v) - energy(&a.lambda, v)) / 2.0;
                sum += (dv / rt).exp();
            }
            let sumb = sum / real(n(b) as i64);
            dglu[f] = -rt * (sumf / sumb).ln();
            dglusum[f + 1] = dglusum[f] + dglu[f];
        }
        // Bennett acceptance ratio, from the overlap-sampling estimate.
        let felcutoff = f64::from(0.001f32);
        for f in 1..nfiles {
            let (a, b) = (&fep[f - 1], &fep[f]);
            let mut konst = dglu[f];
            let mut fel = 1.0;
            // Q `dev` stops after BAR_MAXITER iterations with a warning
            // (Q `main` would loop forever); applied in both modes.
            let mut bar_iter = 0;
            while fel > felcutoff && bar_iter < BAR_MAXITER {
                let nfnr = f64::from(n(a) as f32 / n(b) as f32);
                let nrnf = f64::from(n(b) as f32 / n(a) as f32);
                let mut sum = 0.0;
                for v in &a.v[nskip_u..] {
                    let dv = energy(&b.lambda, v) - energy(&a.lambda, v);
                    sum += 1.0 / (1.0 + nfnr * ((dv - konst) / rt).exp());
                }
                let sumf = sum / real(n(a) as i64);
                sum = 0.0;
                for v in &b.v[nskip_u..] {
                    let dv = energy(&b.lambda, v) - energy(&a.lambda, v);
                    sum += 1.0 / (1.0 + nrnf * ((-dv + konst) / rt).exp());
                }
                let sumb = sum / real(n(b) as i64);
                dgbar[f] = -rt * ((sumf / sumb) * (-konst / rt).exp() * nfnr).ln();
                fel = (konst - dgbar[f]).abs();
                konst = dgbar[f];
                bar_iter += 1;
            }
            if bar_iter >= BAR_MAXITER {
                w!(
                    "# WARNING: BAR did not converge at window {} after {} iterations; last |delta|={}\n",
                    i_edit(5, f as i64),
                    i_edit(7, BAR_MAXITER as i64),
                    e_edit(10, 3, fel)
                );
            }
            dgbarsum[f + 1] = dgbarsum[f] + dgbar[f];
        }

        w!("\n\n# Part 1: Free energy perturbation summary:\n");
        w!("# lambda(1)      dGf sum(dGf)      dGr sum(dGr)     <dG>\n");
        dg[1] = 0.0;
        for f in 2..=nfiles {
            dg[f] = dg[f - 1] + 0.5 * (dgf[f - 1] - dgr[f]);
        }
        for f in 1..=nfiles {
            w!(
                "   {}{}{}{}{}{}\n",
                f_edit(8, 6, fep[f - 1].lambda[0]),
                f_edit(9, 3, dgf[f - 1]),
                f_edit(9, 3, dgfsum[f]),
                f_edit(9, 3, dgr[f + 1]),
                f_edit(9, 3, dgrsum[f]),
                f_edit(9, 3, dg[f])
            );
        }
        w!("\n# Min energy-gap is: {}\n", f_edit(9, 2, gapmin));
        w!("# Max energy-gap is: {}\n", f_edit(9, 2, gapmax));

        // Part 2: reaction free energy per gap bin.
        w!("\n\n# Part 2: Reaction free energy summary:\n");
        w!("# Lambda(1)  bin Energy gap      dGa     dGb     dGg    # pts    c1**2    c2**2\n");
        let gaprange = gapmax - gapmin;
        let xint = gaprange / real(nbins as i64);
        let mut binsum = vec![[0.0f64; 4]; MXBIN + 1];
        let mut ptsum = vec![0i64; MXBIN + 1];
        let mut sumv2 = vec![[0.0f64; MXSTATES]; MXBIN + 1];
        let mut sumg2 = vec![0.0f64; MXBIN + 1];
        let bin_of = |gap: f64| -> Result<usize, String> {
            let ibin = (((gap - gapmin) / xint) as i32).wrapping_add(1);
            if ibin < 1 || ibin as usize > MXBIN {
                return Err(format!("energy-gap bin {ibin} outside Q's {MXBIN} bins"));
            }
            Ok(ibin as usize)
        };
        for f in 1..=nfiles {
            let w = &fep[f - 1];
            let mut avdvv = vec![[0.0f64; MXSTATES]; MXBIN + 1];
            let mut avdvg = vec![0.0f64; MXBIN + 1];
            let mut sumv = vec![[0.0f64; MXSTATES]; MXBIN + 1];
            let mut sumg = vec![0.0f64; MXBIN + 1];
            let mut avc1 = vec![0.0f64; MXBIN + 1];
            let mut avc2 = vec![0.0f64; MXBIN + 1];
            let mut avr = vec![0.0f64; MXBIN + 1];
            let mut nbinpts = vec![0i64; MXBIN + 1];
            for ipt in nskip_u..w.v.len() {
                let ibin = bin_of(w.gap[ipt])?;
                let veff = energy(&w.lambda, &w.v[ipt]);
                let mut dvv = [0.0; MXSTATES];
                for i in 0..nstates {
                    dvv[i] = w.v[ipt][i] - veff;
                }
                let dvg = w.vg[ipt] - veff;
                for i in 0..MXSTATES {
                    avdvv[ibin][i] += dvv[i];
                }
                avdvg[ibin] += dvg;
                avc1[ibin] += w.c1[ipt];
                avc2[ibin] += w.c2[ipt];
                if nnoffd > 0 {
                    avr[ibin] += w.r[ipt];
                }
                nbinpts[ibin] += 1;
            }
            for ibin in 1..=nbins {
                let nb = nbinpts[ibin];
                if nb != 0 {
                    avc1[ibin] /= real(nb);
                    avc2[ibin] /= real(nb);
                    avr[ibin] /= real(nb);
                    for i in 0..MXSTATES {
                        avdvv[ibin][i] /= nb as f64;
                    }
                    avdvg[ibin] /= nb as f64;
                }
            }
            for ipt in nskip_u..w.v.len() {
                let ibin = bin_of(w.gap[ipt])?;
                let veff = energy(&w.lambda, &w.v[ipt]);
                let mut dvv = [0.0; MXSTATES];
                for i in 0..nstates {
                    dvv[i] = w.v[ipt][i] - veff - avdvv[ibin][i];
                }
                let dvg = w.vg[ipt] - veff - avdvg[ibin];
                for i in 0..MXSTATES {
                    sumv[ibin][i] += (-dvv[i] / rt).exp();
                }
                sumg[ibin] += (-dvg / rt).exp();
            }
            for ibin in 1..=nbins {
                let nb = nbinpts[ibin];
                if nb >= i64::from(nmin) {
                    binsum[ibin][1] += avc1[ibin] * nb as f64;
                    binsum[ibin][2] += avc2[ibin] * nb as f64;
                    binsum[ibin][3] += avr[ibin] * nb as f64;
                    for i in 0..MXSTATES {
                        sumv[ibin][i] /= real(nb);
                    }
                    sumg[ibin] /= real(nb);
                    ptsum[ibin] += nb;
                    for i in 0..nstates {
                        sumv2[ibin][i] = -rt * sumv[ibin][i].ln() + avdvv[ibin][i];
                    }
                    sumg2[ibin] = -rt * sumg[ibin].ln() + avdvg[ibin];
                    let dgv1 = dg[f] + sumv2[ibin][0];
                    let dgv2 = dg[f] + sumv2[ibin][1];
                    let dgg = dg[f] + sumg2[ibin];
                    binsum[ibin][0] += dgg * nb as f64;
                    w!(
                        "   {}{}  {}{}{}{}  {}{}{}\n",
                        f_edit(8, 6, w.lambda[0]),
                        i_edit(5, ibin as i64),
                        f_edit(9, 2, gapmin + real(ibin as i64) * xint - xint / 2.0),
                        f_edit(9, 2, dgv1),
                        f_edit(9, 2, dgv2),
                        f_edit(9, 2, dgg),
                        i_edit(5, nb),
                        f_edit(9, 3, avc1[ibin]),
                        f_edit(9, 3, avc2[ibin])
                    );
                }
            }
        }
        w!("\n\n# Part 3: Bin-averaged summary:\n");
        w!("# bin  energy gap  <dGg> <dGg norm> pts  <c1**2> <c2**2> <r_xy>\n");
        for ibin in 1..=nbins {
            if ptsum[ibin] >= i64::from(nmin) {
                for k in 0..4 {
                    binsum[ibin][k] /= real(ptsum[ibin]);
                }
            }
        }
        let min = binsum[1..=MXBIN]
            .iter()
            .map(|b| b[0])
            .fold(f64::INFINITY, |m, x| if x < m { x } else { m });
        for ibin in 1..=nbins {
            if ptsum[ibin] >= i64::from(nmin) {
                w!(
                    "{} {}{}{}  {}{}{}{}\n",
                    i_edit(4, ibin as i64),
                    f_edit(9, 2, gapmin + real(ibin as i64) * xint - xint / 2.0),
                    f_edit(9, 2, binsum[ibin][0]),
                    f_edit(9, 2, binsum[ibin][0] - min),
                    i_edit(5, ptsum[ibin]),
                    f_edit(8, 3, binsum[ibin][1]),
                    f_edit(8, 3, binsum[ibin][2]),
                    f_edit(8, 3, binsum[ibin][3])
                );
            }
        }
    }

    let table = |q: &mut Run, title: &str, head: &str, a: &[f64], s: &[f64]| {
        let _ = write!(q.out, "\n\n{title}\n{head}\n");
        for f in 1..=nfiles {
            let _ = writeln!(
                q.out,
                "   {}{}{}",
                f_edit(8, 6, fep[f - 1].lambda[0]),
                f_edit(9, 3, a[f - 1]),
                f_edit(9, 3, s[f])
            );
        }
    };
    table(
        q,
        "# Part 4: Termodynamic integration:",
        "# lambda(1)      dGti    sum(dGti) ",
        &dgti,
        &dgtisum,
    );
    table(
        q,
        "# Part 5: Overlap sampling Lu et al:",
        "# lambda(1)      dG    sum(dG) ",
        &dglu,
        &dglusum,
    );
    table(
        q,
        "# Part 6: BAR Bennet:",
        "# lambda(1)      dG    sum(dG) ",
        &dgbar,
        &dgbarsum,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows from gfortran for `(a,t23,i2,1x,i6,1x,f8.6,f8.2)`.
    #[test]
    fn tab_then_skip_follows_gfortran() {
        let alpha = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJ";
        let line = |n: usize| part0_line(&alpha[..n], " 1", "   699", "0.500000    1.25");
        assert_eq!(line(14), "abcdefghijklmn         1    699 0.500000    1.25");
        assert_eq!(line(24), "abcdefghijklmnopqrstuv 1    699 0.500000    1.25");
        assert_eq!(line(25), "abcdefghijklmnopqrstuv 1y   699 0.500000    1.25");
        assert_eq!(line(26), "abcdefghijklmnopqrstuv 1    699 0.500000    1.25");
        assert_eq!(line(32), "abcdefghijklmnopqrstuv 1    69950.500000    1.25");
        assert_eq!(line(45), "abcdefghijklmnopqrstuv 1    699 0.500000    1.25");
    }

    #[test]
    fn tridiagonal_eigenvalues() {
        // Symmetric 3x3 with eigenvalues 1, 2 and 4.
        let mut a = vec![
            vec![2.0, 1.0, 0.0],
            vec![1.0, 2.0, 1.0],
            vec![0.0, 1.0, 2.0],
        ];
        let (mut d, mut e) = (vec![0.0; 3], vec![0.0; 3]);
        tred2(&mut a, 3, &mut d, &mut e);
        tqli(&mut d, &mut e, 3, &mut a).unwrap();
        d.sort_by(f64::total_cmp);
        let want = [2.0 - 2f64.sqrt(), 2.0, 2.0 + 2f64.sqrt()];
        for (x, y) in d.iter().zip(want) {
            assert!((x - y).abs() < 1e-12, "{d:?}");
        }
    }
}
