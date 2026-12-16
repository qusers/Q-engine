//! rustFEP command-line entry point.
//!
//! `rustfep qdyn input.inp` runs one MD run from a Q input file (see
//! `rustfep::qdyn`); `rustfep qfep < input > output` runs Q's qfep analysis
//! (see `rustfep::qfep`): the same interactive input, energy files and
//! report. `rustfep bar` runs foreign-work BAR on energy tables without
//! REST2 scaling (see `rustfep::foreign_bar`).

use std::io::{Read, Write};
use std::process::ExitCode;

fn usage() {
    println!(
        "rustfep {} (Q reference {})

usage:
  rustfep qdyn inputfile.inp [--energy-table FILE] [--run LABEL] [--continue-run | --replace-run]
  rustfep qfep [--no-energies-csv] < inputfile.inp > outputfile.out
  rustfep bar TABLE... [-T KELVIN] [--skip N] [--stride N] [-o PREFIX]

qdyn: --energy-table writes every energy frame to one CSV as the run goes. Runs with
[foreign_lambdas] or nonunit REST2 scales write no .en file and use the table (default
energy_table.csv). Rows are labelled with the energy file's stem (--run overrides); a label
already in the table is refused unless --continue-run (more sampling, the next part) or
--replace-run.
qfep writes energies.csv (Q dev) unless --no-energies-csv (Q main output).
bar: BAR on foreign works without REST2 (default -T 298 --skip 100 --stride 1
-o foreign_bar; writes PREFIX.json and PREFIX.csv).",
        env!("CARGO_PKG_VERSION"),
        rustfep::Q_REVISION
    );
}

/// `rustfep qfep`: Q `dev`'s qfep by default (also writes `energies.csv`
/// in the working directory before the free-energy estimators, and says so
/// in the report); `--no-energies-csv` gives Q `main`'s output unchanged.
fn qfep(args: &[String]) -> ExitCode {
    let csv = match args {
        [] => true,
        [flag] if flag == "--no-energies-csv" => false,
        _ => {
            usage();
            return ExitCode::FAILURE;
        }
    };
    let mut input = String::new();
    if let Err(e) = std::io::stdin().read_to_string(&mut input) {
        eprintln!("qfep: cannot read standard input: {e}");
        return ExitCode::FAILURE;
    }
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(rustfep::qfep::banner().as_bytes());
    let open = |name: &str| std::fs::read(name);
    let report = if csv {
        let run = rustfep::qfep::run_dev(&input, open);
        if let Some(text) = run.energies_csv
            && let Err(e) = std::fs::write(rustfep::qfep::ENERGIES_CSV, text)
        {
            let _ = out.flush();
            eprintln!("qfep terminated abnormally: Failed to write energies.csv: {e}");
            return ExitCode::FAILURE;
        }
        run.report
    } else {
        rustfep::qfep::run(&input, open)
    };
    match report {
        Ok(report) => {
            let _ = out.write_all(report.as_bytes());
            ExitCode::SUCCESS
        }
        Err(e) => {
            let _ = out.write_all(e.output.as_bytes());
            let _ = out.flush();
            eprintln!("qfep terminated abnormally: {}", e.message);
            ExitCode::FAILURE
        }
    }
}

/// The energy table of foreign-work and REST2 runs without `--energy-table`.
const DEFAULT_TABLE: &str = "energy_table.csv";

/// `rustfep qdyn input.inp [--energy-table FILE] [--run LABEL]`.
fn qdyn(args: &[String]) -> ExitCode {
    let Some((path, rest)) = args.split_first() else {
        usage();
        return ExitCode::FAILURE;
    };
    let (mut table, mut label) = (None::<String>, None::<String>);
    let mut if_exists = rustfep::energy_table::IfExists::Error;
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--continue-run" => if_exists = rustfep::energy_table::IfExists::Continue,
            "--replace-run" => if_exists = rustfep::energy_table::IfExists::Replace,
            "--energy-table" | "--run" => {
                let Some(v) = it.next() else {
                    usage();
                    return ExitCode::FAILURE;
                };
                if flag == "--run" {
                    label = Some(v.clone());
                } else {
                    table = Some(v.clone());
                }
            }
            _ => {
                usage();
                return ExitCode::FAILURE;
            }
        }
    }
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("qdyn: cannot read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let inp = match rustfep::input::parse(&text) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("qdyn terminated abnormally: invalid input: {e}");
            return ExitCode::FAILURE;
        }
    };
    // Foreign-work and REST2 runs: the table is their energy output.
    if table.is_none() && rustfep::qdyn::writes_table_only(&inp) {
        table = Some(DEFAULT_TABLE.to_string());
    }
    if table.is_none() && (label.is_some() || if_exists != rustfep::energy_table::IfExists::Error) {
        eprintln!(
            "qdyn: --run, --continue-run and --replace-run need --energy-table \
             (or a foreign-work or REST2 run)"
        );
        return ExitCode::FAILURE;
    }
    let table = table.map(|t| rustfep::qdyn::TableOutput {
        path: t.into(),
        run: label
            .unwrap_or_else(|| rustfep::qdyn::default_run_label(&inp, std::path::Path::new(path))),
        if_exists,
    });
    // Production default: the fast mode (`RUSTFEP_FAST=0` for the exact one).
    rustfep::par::set_default_fast(true);
    // The Metal path is opt-in and must not fall back silently.
    if rustfep::par::metal() && !rustfep::METAL_AVAILABLE {
        eprintln!(
            "qdyn: RUSTFEP_METAL is set, but this build has no Metal support \
             (build with `--features metal` on macOS)"
        );
        return ExitCode::FAILURE;
    }
    let stdout = std::io::stdout();
    let mut log = std::io::BufWriter::new(stdout.lock());
    let opts = rustfep::qdyn::Options {
        energy_table: false,
        table,
    };
    let result = rustfep::qdyn::run_input_with(&inp, std::path::Path::new("."), &mut log, opts);
    let _ = log.flush();
    match result {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("qdyn terminated abnormally: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `rustfep bar TABLE... [-T K] [--skip N] [--stride N] [-o PREFIX]`: QligFEP's
/// `analyze_fhe` on energy tables (specifications/foreign-work-table.md).
fn bar(args: &[String]) -> ExitCode {
    let (mut paths, mut temperature, mut skip, mut stride) = (
        Vec::new(),
        298.0,
        rustfep::foreign_bar::DEFAULT_SKIP,
        1usize,
    );
    let mut prefix = "foreign_bar".to_string();
    let mut it = args.iter();
    let bad = |what: &str| {
        eprintln!("bar: {what}");
        ExitCode::FAILURE
    };
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned();
        match a.as_str() {
            "-T" | "--temperature" => match value().and_then(|v| v.parse().ok()) {
                Some(t) => temperature = t,
                None => return bad("-T needs a temperature"),
            },
            "--skip" => match value().and_then(|v| v.parse().ok()) {
                Some(n) => skip = n,
                None => return bad("--skip needs a non-negative integer"),
            },
            "--stride" => match value().and_then(|v| v.parse().ok()) {
                Some(n) => stride = n,
                None => return bad("--stride needs a positive integer"),
            },
            "-o" | "--output-prefix" => match value() {
                Some(p) => prefix = p,
                None => return bad("-o needs a prefix"),
            },
            _ => paths.push(a.clone()),
        }
    }
    if paths.is_empty() {
        usage();
        return ExitCode::FAILURE;
    }
    let mut runs = Vec::new();
    for p in &paths {
        let text = match std::fs::read_to_string(p) {
            Ok(t) => t,
            Err(e) => return bad(&format!("cannot read {p}: {e}")),
        };
        match rustfep::foreign_bar::read_table(&text, p) {
            Ok(r) => runs.extend(r),
            Err(e) => return bad(&e),
        }
    }
    let result = match rustfep::foreign_bar::analyze(&runs, temperature, skip, stride) {
        Ok(r) => r,
        Err(e) => return bad(&e),
    };
    for (ext, text) in [("json", result.to_json()), ("csv", result.to_csv())] {
        let name = format!("{prefix}.{ext}");
        if let Err(e) = std::fs::write(&name, text) {
            return bad(&format!("cannot write {name}: {e}"));
        }
    }
    println!("Delta G = {:.6} kcal/mol", result.total_delta_g_kcal);
    println!(
        "Poor-overlap windows: {} / {}",
        result.poor_windows(),
        result.adjacent.len()
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("qfep") => qfep(&args[1..]),
        Some("qdyn") => qdyn(&args[1..]),
        Some("bar") => bar(&args[1..]),
        _ => {
            usage();
            ExitCode::SUCCESS
        }
    }
}
