//! rustFEP command-line entry point.
//!
//! `rustfep qdyn input.inp` runs one MD run from a Q input file (see
//! `rustfep::qdyn`); `rustfep qfep < input > output` runs Q's qfep analysis
//! (see `rustfep::qfep`): the same interactive input, energy files and
//! report.

use std::io::{Read, Write};
use std::process::ExitCode;

fn usage() {
    println!(
        "rustfep {} (Q reference {})\n\nusage:\n  rustfep qdyn inputfile.inp [--energy-table FILE [--run LABEL]]\n  rustfep qfep [--no-energies-csv] < inputfile.inp > outputfile.out\n\nqfep writes energies.csv (Q dev) unless --no-energies-csv (Q main output).",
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

/// `rustfep qdyn input.inp [--energy-table FILE] [--run LABEL]`.
fn qdyn(args: &[String]) -> ExitCode {
    let Some((path, rest)) = args.split_first() else {
        usage();
        return ExitCode::FAILURE;
    };
    let (mut table, mut label) = (None, None);
    let mut it = rest.iter();
    while let Some(flag) = it.next() {
        match (flag.as_str(), it.next()) {
            ("--energy-table", Some(v)) => table = Some(v.clone()),
            ("--run", Some(v)) => label = Some(v.clone()),
            _ => {
                usage();
                return ExitCode::FAILURE;
            }
        }
    }
    if label.is_some() && table.is_none() {
        eprintln!("qdyn: --run needs --energy-table");
        return ExitCode::FAILURE;
    }
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("qdyn: cannot read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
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
        energy_table: table.is_some(),
    };
    let result = rustfep::qdyn::run_with(&text, std::path::Path::new("."), &mut log, opts);
    let _ = log.flush();
    match result {
        Ok(summary) => {
            if let Some(table) = table {
                let label = label.unwrap_or_else(|| {
                    std::path::Path::new(path)
                        .file_name()
                        .map_or_else(|| path.clone(), |n| n.to_string_lossy().into_owned())
                });
                let frames = &summary.energy_table;
                if let Err(e) = rustfep::energy_table::append(table.as_ref(), &label, frames) {
                    eprintln!("qdyn: {e}");
                    return ExitCode::FAILURE;
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("qdyn terminated abnormally: {e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("qfep") => qfep(&args[1..]),
        Some("qdyn") => qdyn(&args[1..]),
        _ => {
            usage();
            ExitCode::SUCCESS
        }
    }
}
