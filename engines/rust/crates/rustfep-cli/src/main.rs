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
        "rustfep {} (Q reference {})\n\nusage:\n  rustfep qdyn inputfile.inp\n  rustfep qfep < inputfile.inp > outputfile.out",
        env!("CARGO_PKG_VERSION"),
        rustfep::Q_REVISION
    );
}

fn qfep() -> ExitCode {
    let mut input = String::new();
    if let Err(e) = std::io::stdin().read_to_string(&mut input) {
        eprintln!("qfep: cannot read standard input: {e}");
        return ExitCode::FAILURE;
    }
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(rustfep::qfep::banner().as_bytes());
    match rustfep::qfep::run(&input, |name| std::fs::read(name)) {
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

fn qdyn(path: Option<&String>) -> ExitCode {
    let Some(path) = path else {
        usage();
        return ExitCode::FAILURE;
    };
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("qdyn: cannot read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let start = std::time::Instant::now();
    match rustfep::qdyn::run(&text, std::path::Path::new(".")) {
        Ok(s) => {
            println!(
                "rustfep qdyn: {} steps, {} energy frames, {} trajectory frames ({} atoms), final T_free {:.1} K, {:.1} s",
                s.steps,
                s.energy_frames,
                s.trajectory_frames,
                s.trajectory_atoms,
                s.final_tfree,
                start.elapsed().as_secs_f64()
            );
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
        Some("qfep") => qfep(),
        Some("qdyn") => qdyn(args.get(1)),
        _ => {
            usage();
            ExitCode::SUCCESS
        }
    }
}
