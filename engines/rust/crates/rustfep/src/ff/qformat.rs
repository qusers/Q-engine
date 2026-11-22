//! EXPERIMENTAL, internal: write a SMIRNOFF-parameterised molecule as Q
//! force-field files (`.lib`, `.prm`, `.pdb`) for Q's qprep, as QligFEP's
//! `openff2Q.py` and qtools' `q_ffld2q.py` do, but exact:
//!
//! - one atom type per atom (qtools' convention; Q type names ≤ 8
//!   characters), so every interaction gets its own parameter row;
//! - parameters at full precision (Q reads them list-directed);
//! - bonds and angles `½k(x − x0)²` take `k` directly (Q's convention);
//! - each proper Fourier term is its own `[torsions]` row with positive
//!   periodicity, `k/idivf` and paths 1;
//! - SMIRNOFF impropers are a trefoil: the `.lib` lists the three
//!   evaluated orderings (centre first) and the `.prm` one row with `k/3`
//!   (qprep's improper lookup ignores type order); Q's periodic improper is
//!   `k(1 + cos(2φ − φ0))`, so only periodicity 2 is accepted;
//! - LJ: `R* = 2^(1/6)σ/2`, ε, and the 1-4 slot `ε·lj14_scale`.
//!
//! qprep itself rounds charges to four decimals when it writes a topology.
//! qprep (Q `ebb00769`, `topo_set_max`) allocates `max_imps = nat_pro`
//! impropers; a molecule prepared alone with more impropers than atoms
//! (three per sp2 centre) overruns that array — corrupted impropers or a
//! crash. With protein and water in the system the limit is not reached.

use super::system::System;
use std::collections::HashMap;
use std::fmt::Write as _;

#[derive(Debug, Clone)]
pub struct QffOptions {
    /// Residue name (Q library key and PDB residue name).
    pub residue: String,
    /// Prefix for atom-type names (QligFEP uses "X" for a second ligand).
    pub type_prefix: String,
    /// Rename atoms element + global index (C1, Cl11, H25), as QligFEP.
    pub qligfep_names: bool,
}

impl Default for QffOptions {
    fn default() -> Self {
        QffOptions {
            residue: "LIG".into(),
            type_prefix: String::new(),
            qligfep_names: true,
        }
    }
}

pub struct QForceField {
    pub lib: String,
    pub prm: String,
    pub pdb: String,
    /// Atom names used (index = atom).
    pub names: Vec<String>,
}

fn f(v: f64) -> String {
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') {
        s
    } else {
        format!("{s}.0")
    }
}

/// Export a one-residue system (from `smirnoff::parameterize`).
pub fn write(sys: &System, opts: &QffOptions) -> Result<QForceField, String> {
    let n = sys.atoms.len();
    if sys.residues.len() != 1 {
        return Err("Q export expects one molecule (one residue)".into());
    }
    let names: Vec<String> = if opts.qligfep_names {
        sys.atoms
            .iter()
            .enumerate()
            .map(|(k, a)| format!("{}{}", super::pdb::element_symbol(a.element), k + 1))
            .collect()
    } else {
        sys.atoms.iter().map(|a| a.name.clone()).collect()
    };
    let mut seen = HashMap::new();
    for (k, nm) in names.iter().enumerate() {
        if nm.len() > 4 {
            return Err(format!("atom name {nm} is longer than 4 characters (PDB)"));
        }
        if let Some(j) = seen.insert(nm.clone(), k) {
            return Err(format!(
                "atom name {nm} used by atoms {} and {}",
                j + 1,
                k + 1
            ));
        }
    }
    let types: Vec<String> = names
        .iter()
        .map(|nm| format!("{}{}", opts.type_prefix, nm.to_ascii_lowercase()))
        .collect();
    if let Some(t) = types.iter().find(|t| t.len() > 8) {
        return Err(format!("atom type {t} is longer than Q's 8 characters"));
    }
    let res = &opts.residue;
    let mut lib = String::new();
    let q: f64 = sys.atoms.iter().map(|a| a.charge).sum();
    let _ = writeln!(
        lib,
        "{{{res}}}    ! rustFEP offxml2q; atoms {n}; net charge {q:.6}; sources {}",
        sys.sources.join(", ")
    );
    let _ = writeln!(lib, "    [atoms]");
    for (k, a) in sys.atoms.iter().enumerate() {
        let _ = writeln!(
            lib,
            "    {:4} {:<5} {:<9} {}",
            k + 1,
            names[k],
            types[k],
            f(a.charge)
        );
    }
    let _ = writeln!(lib, "    [bonds]");
    for b in &sys.bonds {
        let _ = writeln!(lib, "    {:<5} {}", names[b.i], names[b.j]);
    }
    let _ = writeln!(lib, "    [impropers]");
    for t in &sys.impropers {
        let [a, b, cc, d] = t.atoms;
        let _ = writeln!(
            lib,
            "    {:<5} {:<5} {:<5} {}",
            names[a], names[b], names[cc], names[d]
        );
    }
    // No [charge_groups]: qprep then makes the residue one group switched
    // by its first atom, as for QligFEP's ligands.
    if sys.atoms[0].element == 1 {
        return Err(
            "the first atom is a hydrogen; qprep's default charge group needs a heavy first atom"
                .into(),
        );
    }

    let mut prm = String::new();
    let _ = writeln!(
        prm,
        "! rustFEP offxml2q (EXPERIMENTAL): {} from {}",
        res,
        sys.sources.join(", ")
    );
    let _ = writeln!(prm, "[options]");
    let _ = writeln!(prm, "name                           rustFEP-offxml2q");
    let _ = writeln!(prm, "type                           AMBER");
    let _ = writeln!(prm, "vdw_rule                       arithmetic");
    let _ = writeln!(
        prm,
        "scale_14                       {}",
        f(sys.coulomb14_scale)
    );
    let _ = writeln!(prm, "switch_atoms                   off");
    let _ = writeln!(prm, "improper_potential             periodic");
    let _ = writeln!(prm, "improper_definition            explicit");
    let _ = writeln!(prm, "\n[atom_types]");
    let rstar = 2f64.powf(1.0 / 6.0) / 2.0;
    for (k, a) in sys.atoms.iter().enumerate() {
        let r = if a.epsilon == 0.0 {
            0.0
        } else {
            rstar * a.sigma
        };
        let _ = writeln!(
            prm,
            "{:<9} {} 0.0 {} {} {} {}",
            types[k],
            f(r),
            f(a.epsilon),
            f(r),
            f(a.epsilon * sys.lj14_scale),
            f(a.mass)
        );
    }
    let _ = writeln!(prm, "\n[bonds]");
    for b in &sys.bonds {
        let _ = writeln!(
            prm,
            "{:<9} {:<9} {} {}",
            types[b.i],
            types[b.j],
            f(b.k),
            f(b.r0)
        );
    }
    let _ = writeln!(prm, "\n[angles]");
    for a in &sys.angles {
        let _ = writeln!(
            prm,
            "{:<9} {:<9} {:<9} {} {}",
            types[a.i],
            types[a.j],
            types[a.k_atom],
            f(a.k),
            f(a.theta0)
        );
    }
    let _ = writeln!(prm, "\n[torsions]");
    for t in &sys.propers {
        let [a, b, c, d] = t.atoms;
        for term in &t.terms {
            let _ = writeln!(
                prm,
                "{:<9} {:<9} {:<9} {:<9} {} {} {} 1",
                types[a],
                types[b],
                types[c],
                types[d],
                f(term.k),
                f(f64::from(term.periodicity)),
                f(term.phase)
            );
        }
    }
    let _ = writeln!(prm, "\n[impropers]");
    let mut done = std::collections::HashSet::new();
    for t in &sys.impropers {
        let mut set = t.atoms;
        set.sort_unstable();
        if !done.insert(set) {
            continue;
        }
        if t.terms.len() != 1 || t.terms[0].periodicity != 2 {
            return Err(format!(
                "improper {:?}: Q needs one term of periodicity 2",
                t.atoms
            ));
        }
        let [a, b, c, d] = t.atoms;
        let _ = writeln!(
            prm,
            "{:<9} {:<9} {:<9} {:<9} {} {}",
            types[a],
            types[b],
            types[c],
            types[d],
            f(t.terms[0].k),
            f(t.terms[0].phase)
        );
    }

    let atoms: Vec<super::pdb::PdbAtom> = sys
        .atoms
        .iter()
        .zip(&sys.coords)
        .enumerate()
        .map(|(k, (a, x))| super::pdb::PdbAtom {
            serial: k as i64 + 1,
            name: names[k].clone(),
            res_name: res.clone(),
            chain: String::new(),
            res_seq: 1,
            insertion: ' ',
            x: *x,
            element: super::pdb::element_symbol(a.element).to_ascii_uppercase(),
            hetatm: true,
        })
        .collect();
    let pdb = super::pdb::write(&atoms, &[], None);
    Ok(QForceField {
        lib,
        prm,
        pdb,
        names,
    })
}
