//! rustFEP command-line entry point.
//!
//! `rustfep qdyn input.inp` runs one MD run from a Q input file (see
//! `rustfep::qdyn`); `rustfep qfep < input > output` runs Q's qfep analysis
//! (see `rustfep::qfep`): the same interactive input, energy files and
//! report. `rustfep prep` builds a Q topology from a PDB and/or ligand
//! SDFs with OpenMM ForceField XML and SMIRNOFF `.offxml` force fields
//! (`docs/forcefield-import.md`).

use std::io::{Read, Write};
use std::process::ExitCode;

fn usage() {
    println!(
        "rustfep {} (Q reference {})\n\nusage:\n  rustfep qdyn inputfile.inp [--energy-table FILE [--run LABEL]]\n  rustfep qfep [--no-energies-csv] < inputfile.inp > outputfile.out\n  rustfep prep [options] -o system.top   (EXPERIMENTAL; rustfep prep --help)\n  rustfep offxml2q --ligand lig.sdf -o OUT   (EXPERIMENTAL; Q .lib/.prm from .offxml)\n\nqfep writes energies.csv (Q dev) unless --no-energies-csv (Q main output).",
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

const PREP_HELP: &str = "\
rustfep prep (EXPERIMENTAL; see docs/forcefield-import.md): build a Q
topology from modern force-field formats.

  rustfep prep [--pdb protein.pdb] [--ligand lig.sdf[:RES]]... -o system.top

inputs
  --pdb FILE            protein/complex PDB with hydrogens (waters, ions allowed).
                        Residues are recognised from their bonds (from the
                        coordinates), so atom names and HIS/CYS/terminal variants
                        need not be right; the output PDB has the force-field names.
  --ff FILE|NAME        OpenMM ForceField XML for --pdb (repeatable; default
                        amber14/protein.ff14SB.xml amber14/tip3p.xml)
  --qlib FILE|NAME      Q residue library whose residues missing from --ff are
                        added as templates, with Q's charges and the XML's types
                        (repeatable; default q/AMBER14sb.lib with the default --ff,
                        which adds e.g. neutral arginine ARN); --no-qlib disables.
                        A residue named after a Q residue uses it (e.g. SOD: Q's
                        Li-Merz Na+); otherwise the XML's templates win
  --q-ions              keep Q ion names (SOD, CHL, MAG, ZIN, CAL, POT) and Q's
                        Li-Merz parameters; by default they become Amber's NA, CL,
                        MG, ZN, CA, K with the XML's (OpenMM amber14) parameters
  --qprm FILE|NAME      Q parameter file for atom types missing from --ff (ions);
                        default q/AMBER14sb.prm with the default --qlib
  --system-xml FILE     serialized OpenMM System for --pdb instead of --ff
  --ligand FILE[:RES]   ligand SDF (explicit H, Kekule bonds, partial charges in
                        the atom.dprop.PartialCharge property); repeatable
  --offxml FILE|NAME    SMIRNOFF force field for ligands (repeatable; default
                        openff-2.2.1)
boundary (default: sphere of radius 25 A around the solute's heavy atoms)
  --sphere R            sphere radius (A)
  --center X,Y,Z        sphere centre (A)
  --pbc [A,B,C]         periodic box (edges in A; default from CRYST1)
other
  --coulomb K           Coulomb constant (default OpenMM's 332.0637133)
  --all-solute          keep waters in the solute instead of Q solvent
  --title TEXT          topology title
  -o, --out FILE        Q topology to write (required)
  --out-pdb FILE        PDB with the topology's atoms and names (default: next to -o)

Bundled force-field names: openff-2.2.1, openff-2.3.0, openff_unconstrained-*,
amber14/protein.ff14SB.xml, amber14/tip3p.xml, AMBER14sb.lib (forcefields/; also searched:
$RUSTFEP_FORCEFIELDS).
";

fn prep(args: &[String]) -> ExitCode {
    use rustfep::ff::lower::BoundaryChoice;
    use rustfep::ff::prep::{Input, Ligand};
    let mut input = Input::default();
    let (mut out, mut out_pdb) = (None, None);
    let mut no_qlib = false;
    let mut radius: Option<f64> = None;
    let mut center: Option<[f64; 3]> = None;
    // `--pbc` given (Some), with explicit edges or from CRYST1 (None).
    let mut pbc: Option<Option<[f64; 3]>> = None;
    let triple = |v: &str| -> Result<[f64; 3], String> {
        let p: Vec<f64> = v
            .split(',')
            .map(|x| x.trim().parse::<f64>())
            .collect::<Result<_, _>>()
            .map_err(|_| format!("expected X,Y,Z, got '{v}'"))?;
        <[f64; 3]>::try_from(p).map_err(|_| format!("expected three numbers, got '{v}'"))
    };
    let fail = |m: String| {
        eprintln!("prep: {m}");
        ExitCode::FAILURE
    };
    let mut it = args.iter().peekable();
    while let Some(a) = it.next() {
        let a = a.as_str();
        fn value<'a>(it: &mut impl Iterator<Item = &'a String>, a: &str) -> Result<String, String> {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))
        }
        let r: Result<(), String> = (|| {
            match a {
                "-h" | "--help" => {
                    print!("{PREP_HELP}");
                    std::process::exit(0);
                }
                "--pdb" => input.pdb = Some(value(&mut it, a)?.into()),
                "--ff" => input.openmm_ff.push(value(&mut it, a)?),
                "--system-xml" => input.system_xml = Some(value(&mut it, a)?.into()),
                "--ligand" => {
                    let v = value(&mut it, a)?;
                    let (path, res) = match v.rsplit_once(':') {
                        Some((p, r)) if !r.contains('/') && r.len() <= 4 && !r.is_empty() => {
                            (p.to_string(), Some(r.to_string()))
                        }
                        _ => (v.clone(), None),
                    };
                    input.ligands.push(Ligand {
                        sdf_path: path.into(),
                        residue: res,
                    });
                }
                "--offxml" => input.offxml.push(value(&mut it, a)?),
                "--qlib" => input.qlib.push(value(&mut it, a)?),
                "--qprm" => input.qprm.push(value(&mut it, a)?),
                "--q-ions" => input.q_ion_names = true,
                "--no-qlib" => no_qlib = true,
                "--sphere" => {
                    radius = Some(
                        value(&mut it, a)?
                            .parse()
                            .map_err(|_| "bad --sphere radius".to_string())?,
                    )
                }
                "--center" => center = Some(triple(&value(&mut it, a)?)?),
                "--pbc" => {
                    pbc = Some(match it.peek().filter(|v| !v.starts_with('-')) {
                        Some(v) => {
                            let t = triple(v)?;
                            it.next();
                            Some(t)
                        }
                        None => None,
                    });
                }
                "--coulomb" => {
                    input.lower.coulomb_constant = value(&mut it, a)?
                        .parse()
                        .map_err(|_| "bad --coulomb".to_string())?
                }
                "--all-solute" => input.lower.solvent = false,
                "--title" => input.lower.title = value(&mut it, a)?,
                "-o" | "--out" => out = Some(value(&mut it, a)?),
                "--out-pdb" => out_pdb = Some(value(&mut it, a)?),
                other => return Err(format!("unknown option {other} (see rustfep prep --help)")),
            }
            Ok(())
        })();
        if let Err(e) = r {
            return fail(e);
        }
    }
    let Some(out) = out else {
        return fail("-o FILE is required (see rustfep prep --help)".into());
    };
    if input.pdb.is_some() && input.system_xml.is_none() && input.openmm_ff.is_empty() {
        input.openmm_ff = vec![
            "amber14/protein.ff14SB.xml".into(),
            "amber14/tip3p.xml".into(),
        ];
        if input.qlib.is_empty() {
            input.qlib = vec!["AMBER14sb.lib".into()];
            if input.qprm.is_empty() {
                input.qprm = vec!["AMBER14sb.prm".into()];
            }
        }
    }
    if no_qlib {
        input.qlib.clear();
        input.qprm.clear();
    }
    if !input.ligands.is_empty() && input.offxml.is_empty() {
        input.offxml = vec!["openff-2.2.1".into()];
    }
    input.lower.boundary = match pbc {
        Some(lengths) => BoundaryChoice::Periodic {
            lengths,
            center: None,
        },
        None => BoundaryChoice::Sphere {
            center,
            radius: radius.unwrap_or(25.0),
        },
    };
    input.lower.pdb_file = input
        .pdb
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_default();
    match rustfep::ff::prep::run(&input) {
        Ok(o) => {
            let out_pdb = out_pdb.unwrap_or_else(|| {
                let p = std::path::Path::new(&out);
                p.with_extension("pdb").display().to_string()
            });
            if let Err(e) = std::fs::write(&out, o.topology.write()) {
                return fail(format!("{out}: {e}"));
            }
            if let Err(e) = std::fs::write(&out_pdb, &o.pdb) {
                return fail(format!("{out_pdb}: {e}"));
            }
            print!("{}", o.report);
            println!("wrote {out} and {out_pdb}");
            ExitCode::SUCCESS
        }
        Err(e) => fail(e),
    }
}

const OFFXML2Q_HELP: &str = "\
rustfep offxml2q (EXPERIMENTAL, internal): write a ligand parameterised with
a SMIRNOFF force field as Q force-field files for qprep.

  rustfep offxml2q --ligand lig.sdf [--offxml NAME|FILE] [--residue LIG]
                   [--prefix X] [--keep-names] -o OUT

writes OUT.lib, OUT.prm and OUT.pdb. One atom type per atom (named after the
atom, lower case, with the optional prefix; at most 8 characters), full-
precision parameters, three trefoil impropers per SMIRNOFF improper (k/3),
one [torsions] row per Fourier term. Atoms are renamed element + index
(C1, Cl11, H25) as QligFEP does unless --keep-names.
";

fn offxml2q(args: &[String]) -> ExitCode {
    use rustfep::ff::{prep, qformat, sdf, smirnoff};
    let (mut ligand, mut offxml, mut out) = (None, Vec::new(), None);
    let mut opts = qformat::QffOptions::default();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned();
        match a.as_str() {
            "-h" | "--help" => {
                print!("{OFFXML2Q_HELP}");
                return ExitCode::SUCCESS;
            }
            "--ligand" => ligand = val(),
            "--offxml" => offxml.extend(val()),
            "--residue" => opts.residue = val().unwrap_or_default(),
            "--prefix" => opts.type_prefix = val().unwrap_or_default(),
            "--keep-names" => opts.qligfep_names = false,
            "-o" | "--out" => out = val(),
            other => {
                eprintln!("offxml2q: unknown option {other}");
                return ExitCode::FAILURE;
            }
        }
    }
    let (Some(ligand), Some(out)) = (ligand, out) else {
        eprint!("{OFFXML2Q_HELP}");
        return ExitCode::FAILURE;
    };
    if offxml.is_empty() {
        offxml.push("openff-2.2.1".into());
    }
    let run = || -> Result<String, String> {
        let dirs = prep::search_dirs();
        let files = offxml
            .iter()
            .map(|f| {
                let p = prep::resolve(f, &dirs)?;
                Ok((
                    p.display().to_string(),
                    std::fs::read_to_string(&p).map_err(|e| e.to_string())?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let ff = smirnoff::SmirnoffForceField::parse(&files)?;
        let text = std::fs::read_to_string(&ligand).map_err(|e| format!("{ligand}: {e}"))?;
        let mols = sdf::read_sdf(&text)?;
        if mols.len() != 1 {
            return Err(format!("{ligand}: {} molecules; give one", mols.len()));
        }
        let (sys, _) = smirnoff::parameterize(&ff, &mols[0], &opts.residue)?;
        let q = qformat::write(&sys, &opts)?;
        for (ext, body) in [("lib", &q.lib), ("prm", &q.prm), ("pdb", &q.pdb)] {
            std::fs::write(format!("{out}.{ext}"), body)
                .map_err(|e| format!("{out}.{ext}: {e}"))?;
        }
        Ok(format!(
            "wrote {out}.lib, {out}.prm, {out}.pdb ({} atoms)",
            sys.atoms.len()
        ))
    };
    match run() {
        Ok(m) => {
            println!("{m}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("offxml2q: {e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("qfep") => qfep(&args[1..]),
        Some("qdyn") => qdyn(&args[1..]),
        Some("prep") => prep(&args[1..]),
        Some("offxml2q") => offxml2q(&args[1..]),
        _ => {
            usage();
            ExitCode::SUCCESS
        }
    }
}
