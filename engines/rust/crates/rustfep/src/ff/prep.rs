//! `rustfep prep`: build a Q topology from a protein PDB (OpenMM ForceField
//! XML), ligand SDFs (SMIRNOFF `.offxml`) or a serialized OpenMM System.
//!
//! Atom order in the topology: protein and other non-water residues of the
//! PDB, then the ligands in the order given, then the PDB's waters (Q
//! solvent must come last).

use super::lower::{self, Options as LowerOptions};
use super::openmm_xml::{BuildOptions, ForceFieldXml};
use super::pdb::{self, PdbAtom};
use super::smirnoff::SmirnoffForceField;
use super::system::System;
use super::{openmm_system, openmm_xml, sdf, smirnoff};
use crate::topology::Topology;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Directories searched for force-field names: `$RUSTFEP_FORCEFIELDS`
/// (colon-separated), `forcefields/` next to the executable or two levels
/// up, and the source tree's `forcefields/`.
pub fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(v) = std::env::var("RUSTFEP_FORCEFIELDS") {
        dirs.extend(std::env::split_paths(&v));
    }
    if let Ok(exe) = std::env::current_exe() {
        for up in exe.ancestors().skip(1).take(4) {
            dirs.push(up.join("forcefields"));
        }
    }
    dirs.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../forcefields"));
    let mut out = Vec::new();
    for d in dirs {
        for sub in ["", "openff", "openmm", "q"] {
            let p = if sub.is_empty() {
                d.clone()
            } else {
                d.join(sub)
            };
            if p.is_dir() && !out.contains(&p) {
                out.push(p);
            }
        }
    }
    out
}

/// A force-field file given as a path or a bundled name (with or without
/// the `.offxml`/`.xml` extension).
pub fn resolve(name: &str, dirs: &[PathBuf]) -> Result<PathBuf, String> {
    let p = Path::new(name);
    if p.is_file() {
        return Ok(p.to_path_buf());
    }
    for d in dirs {
        for cand in [
            name.to_string(),
            format!("{name}.offxml"),
            format!("{name}.xml"),
        ] {
            let q = d.join(&cand);
            if q.is_file() {
                return Ok(q);
            }
        }
    }
    Err(format!(
        "force field '{name}' not found (searched {})",
        dirs.iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

#[derive(Debug, Clone, Default)]
pub struct Ligand {
    pub sdf_path: PathBuf,
    /// Residue name (≤ 4 characters); default `LIG`, `LI2`, ….
    pub residue: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct Input {
    pub pdb: Option<PathBuf>,
    /// OpenMM ForceField XML files for the PDB.
    pub openmm_ff: Vec<String>,
    /// Q libraries whose residues missing from `openmm_ff` are added as
    /// templates (e.g. QligFEP's neutral arginine ARN).
    pub qlib: Vec<String>,
    /// Q parameter files whose atom types missing from `openmm_ff` (ions)
    /// are added, read before `qlib`.
    pub qprm: Vec<String>,
    /// Keep Q ion names and parameters (see `BuildOptions::q_ion_names`).
    pub q_ion_names: bool,
    /// Serialized OpenMM System for the PDB instead of `openmm_ff`.
    pub system_xml: Option<PathBuf>,
    pub ligands: Vec<Ligand>,
    pub offxml: Vec<String>,
    pub lower: LowerOptions,
}

pub struct Output {
    pub system: System,
    pub topology: Topology,
    pub pdb: String,
    pub report: String,
}

fn read(p: &Path) -> Result<String, String> {
    std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))
}

fn is_water(sys: &System, r: usize) -> bool {
    let s = sys.residues[r].start;
    let e = sys.residues.get(r + 1).map_or(sys.atoms.len(), |x| x.start);
    e - s == 3
        && sys.atoms[s].element == 8
        && sys.atoms[s + 1].element == 1
        && sys.atoms[s + 2].element == 1
}

/// Today's date as YYYYMMDD (UTC), for the topology header.
pub fn today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    // Civil date from days since 1970-01-01 (H. Hinnant's algorithm).
    let z = (secs / 86_400) as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}{m:02}{d:02}")
}

pub fn run(input: &Input) -> Result<Output, String> {
    let dirs = search_dirs();
    let mut report = String::new();
    let mut solute = System::default();
    let mut waters = System::default();
    if let Some(pdb_path) = &input.pdb {
        let p = pdb::parse(&read(pdb_path)?)?;
        let sys = if let Some(xml) = &input.system_xml {
            let _ = writeln!(
                report,
                "OpenMM System {} with {}",
                xml.display(),
                pdb_path.display()
            );
            openmm_system::read(&read(xml)?, &p)?
        } else {
            let files: Vec<String> = input
                .openmm_ff
                .iter()
                .map(|f| resolve(f, &dirs).map(|p| p.display().to_string()))
                .collect::<Result<_, _>>()?;
            let mut ff = ForceFieldXml::load(&files, &dirs)?;
            let mut extra: Vec<String> = Vec::new();
            for prm in &input.qprm {
                let path = resolve(prm, &dirs)?;
                ff.add_q_atom_types(&read(&path)?, &path.display().to_string())?;
            }
            for lib in &input.qlib {
                let path = resolve(lib, &dirs)?;
                let (added, _) = ff.add_q_library(&read(&path)?, &path.display().to_string())?;
                extra.extend(added);
            }
            let opts = BuildOptions {
                q_ion_names: input.q_ion_names,
                ..BuildOptions::default()
            };
            let (sys, rep) = openmm_xml::build(&ff, &p, &opts)?;
            if rep.renamed_ions > 0 {
                let _ = writeln!(
                    report,
                    "  {} ions renamed from Q to Amber names (SOD->NA, CHL->CL, ...) with the XML's parameters; --q-ions keeps Q's",
                    rep.renamed_ions
                );
            }
            let _ = writeln!(
                report,
                "{}: {} residues recognised with {}",
                pdb_path.display(),
                rep.templates.len(),
                files.join(", ")
            );
            let mut counts = std::collections::BTreeMap::new();
            for t in &rep.templates {
                *counts.entry(t.as_str()).or_insert(0) += 1;
            }
            let summary: Vec<String> = counts.iter().map(|(k, v)| format!("{k}×{v}")).collect();
            let _ = writeln!(report, "  templates: {}", summary.join(" "));
            let from_q: Vec<&str> = counts
                .keys()
                .copied()
                .filter(|k| extra.iter().any(|e| e == k))
                .collect();
            if !from_q.is_empty() {
                let _ = writeln!(report, "  from the Q library: {}", from_q.join(" "));
            }
            let _ = writeln!(
                report,
                "  renamed to force-field names: {} atoms, {} residues",
                rep.renamed_atoms, rep.renamed_residues
            );
            if rep.built_hydrogens > 0 {
                let _ = writeln!(
                    report,
                    "  built {} missing hydrogens in {} residues: {}",
                    rep.built_hydrogens,
                    rep.residues_with_built_h.len(),
                    rep.residues_with_built_h.join(" ")
                );
            }
            if !rep.open_connections.is_empty() {
                let _ = writeln!(
                    report,
                    "  open connections (chain breaks left unbonded, as in Q): {}",
                    rep.open_connections.join(" ")
                );
            }
            sys
        };
        let order: Vec<usize> = (0..sys.residues.len())
            .filter(|&r| !is_water(&sys, r))
            .collect();
        let worder: Vec<usize> = (0..sys.residues.len())
            .filter(|&r| is_water(&sys, r))
            .collect();
        if !worder.is_empty() {
            let mut w = sys.reorder_residues(&worder);
            w.molecules = w.molecule_starts()?;
            waters = w;
            let _ = writeln!(
                report,
                "  {} waters moved to the end (Q solvent)",
                worder.len()
            );
        }
        let mut s = sys.reorder_residues(&order);
        s.molecules = s.molecule_starts()?;
        solute.append(s)?;
    }
    if !input.ligands.is_empty() {
        let files: Vec<(String, String)> = input
            .offxml
            .iter()
            .map(|f| {
                let p = resolve(f, &dirs)?;
                Ok((p.display().to_string(), read(&p)?))
            })
            .collect::<Result<_, String>>()?;
        let ff = SmirnoffForceField::parse(&files)?;
        let _ = writeln!(
            report,
            "ligands with {}",
            files
                .iter()
                .map(|f| f.0.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
        for (k, lig) in input.ligands.iter().enumerate() {
            let mols = sdf::read_sdf(&read(&lig.sdf_path)?)?;
            if mols.len() != 1 {
                return Err(format!(
                    "{}: {} molecules; give one ligand per SDF",
                    lig.sdf_path.display(),
                    mols.len()
                ));
            }
            let name = lig.residue.clone().unwrap_or_else(|| {
                if k == 0 {
                    "LIG".into()
                } else {
                    format!("LI{}", k + 1)
                }
            });
            let (mut sys, _) = smirnoff::parameterize(&ff, &mols[0], &name)
                .map_err(|e| format!("{}: {e}", lig.sdf_path.display()))?;
            sys.residues[0].chain = "L".into();
            sys.residues[0].number = k as i32 + 1;
            let q: f64 = sys.atoms.iter().map(|a| a.charge).sum();
            let _ = writeln!(
                report,
                "  {} → residue {name}: {} atoms, net charge {q:+.4}, {} bonds, {} angles, {} torsions, {} impropers",
                lig.sdf_path.display(),
                sys.atoms.len(),
                sys.bonds.len(),
                sys.angles.len(),
                sys.propers.len(),
                sys.impropers.len() / 3
            );
            solute.append(sys)?;
        }
    }
    if !waters.atoms.is_empty() {
        solute.append(waters)?;
    }
    if solute.atoms.is_empty() {
        return Err("nothing to prepare: give a PDB and/or ligands".into());
    }
    // Close contacts between non-bonded atoms usually mean a damaged input.
    {
        let lists = solute.pair_lists();
        let near: std::collections::HashSet<(usize, usize)> = lists
            .excluded
            .iter()
            .chain(&lists.pairs14)
            .copied()
            .collect();
        let x = &solute.coords;
        let mut close = Vec::new();
        let cell = 1.0;
        let mut grid: std::collections::HashMap<[i64; 3], Vec<usize>> =
            std::collections::HashMap::new();
        for (a, p) in x.iter().enumerate() {
            grid.entry([0, 1, 2].map(|c| (p[c] / cell).floor() as i64))
                .or_default()
                .push(a);
        }
        for (a, p) in x.iter().enumerate() {
            let k = [0, 1, 2].map(|c| (p[c] / cell).floor() as i64);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        for &b in grid
                            .get(&[k[0] + dx, k[1] + dy, k[2] + dz])
                            .map_or(&[][..], |v| &v[..])
                        {
                            let d2: f64 = (0..3).map(|c| (x[b][c] - p[c]).powi(2)).sum();
                            if b > a && d2 < 0.8 * 0.8 && !near.contains(&(a, b)) {
                                close.push((a, b, d2.sqrt()));
                            }
                        }
                    }
                }
            }
        }
        if !close.is_empty() {
            let label = |a: usize| {
                let r = &solute.residues[solute.atoms[a].residue];
                format!("{}{}:{}", r.name, r.number, solute.atoms[a].name)
            };
            let shown: Vec<String> = close
                .iter()
                .take(5)
                .map(|&(a, b, d)| format!("{}-{} {d:.2} A", label(a), label(b)))
                .collect();
            let _ = writeln!(
                report,
                "warning: {} non-bonded atom pairs closer than 0.8 A (minimise before dynamics): {}",
                close.len(),
                shown.join(", ")
            );
        }
    }
    let mut lower_opts = input.lower.clone();
    if lower_opts.date.is_empty() {
        lower_opts.date = today();
    }
    let topology = lower::to_topology(&solute, &lower_opts)?;
    let q: f64 = solute.atoms.iter().map(|a| a.charge).sum();
    let _ = writeln!(
        report,
        "topology: {} atoms ({} solute), {} atom types, {} bonds, {} angles, {} torsions, {} impropers, net charge {q:+.4}",
        topology.nat_pro,
        topology.nat_solute,
        topology.atom_types.len(),
        topology.bonds.len(),
        topology.angles.len(),
        topology.torsions.len(),
        topology.impropers.len()
    );
    if !solute.constraints.is_empty() {
        let _ = writeln!(
            report,
            "note: the force field defines {} constraints; Q applies its own SHAKE settings (qdyn input)",
            solute.constraints.len()
        );
    }
    let pdb_atoms: Vec<PdbAtom> = solute
        .atoms
        .iter()
        .zip(&solute.coords)
        .map(|(a, x)| {
            let r = &solute.residues[a.residue];
            PdbAtom {
                serial: 0,
                name: a.name.clone(),
                res_name: r.name.clone(),
                chain: r.chain.clone(),
                res_seq: r.number,
                insertion: ' ',
                x: *x,
                element: pdb::element_symbol(a.element).to_ascii_uppercase(),
                hetatm: r.chain == "L" || r.name == "HOH",
            }
        })
        .collect();
    let mut ter = Vec::new();
    for w in solute.molecules.windows(2) {
        // TER between solute molecules only, not after every water.
        if solute.atoms[w[0]].element != 8 || w[1] - w[0] != 3 {
            ter.push(w[1] - 1);
        }
    }
    let cryst = solute
        .box_lengths
        .map(|b| [b[0], b[1], b[2], 90.0, 90.0, 90.0]);
    let pdb_text = pdb::write(&pdb_atoms, &ter, cryst);
    Ok(Output {
        system: solute,
        topology,
        pdb: pdb_text,
        report,
    })
}
