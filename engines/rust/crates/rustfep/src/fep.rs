//! Q FEP files (`qatom.f90`, Q main `ebb00769`), new and legacy formats.
//!
//! [`load`] reproduces qdyn's loading sequence in `md.f90::get_fep` up to
//! and including `qatom_load_fep`. Its steps are:
//! 1. `qatom_load_atoms`;
//! 2. the Q-atom number checks;
//! 3. topology charges copied into the per-state charges;
//! 4. `qatom_load_fep`, including the soft-core lookup table.
//!
//! The later topology edits in `get_fep` are force-field setup, not
//! reading. Q's quirks are kept, for example:
//! - an unknown `offset_name` silently gives offset 0;
//! - library lines are indexed by their own leading number;
//! - `[change_atoms]` must list every Q atom.
//!
//! Wherever Q would continue with undefined values (gaps in type libraries,
//! out-of-range indices), rustFEP rejects the file instead.

use crate::fortran::{self, ReadError, Records};
use crate::prmfile::{PrmFile, fstr, upcase};
use crate::topology::{Boundary, Topology};
use std::fmt::Write as _;

pub const MAX_STATES: usize = 10;
const MAX_QAT: usize = 1000;
const MAX_ATOMS_IN_SPECIAL_GROUP: usize = 30;

/// Q's `pi = 4.0*atan(1.0)`, evaluated in default `REAL` (binary32).
pub const PI_F32: f32 = std::f32::consts::PI;

/// Q's `deg2rad = pi/180.0` (real(8) from the binary32 pi).
pub fn deg2rad() -> f64 {
    f64::from(PI_F32) / 180.0
}

#[derive(Debug, Clone, PartialEq)]
pub struct QAtomType {
    pub name: String,
    pub mass: f64,
    pub avdw: [f64; 3],
    pub bvdw: [f64; 3],
}

/// Q bond parameters: Morse (`dmz`, `amz`, `r0`, `fk = 0`) or harmonic
/// (`fk`, `r0`, `dmz = amz = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QBondType {
    pub dmz: f64,
    pub amz: f64,
    pub r0: f64,
    pub fk: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QAngleType {
    pub fk: f64,
    /// Radians.
    pub ang0: f64,
    pub ureyfk: f64,
    pub ureyr0: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QTorsionType {
    pub fk: f64,
    pub rmult: f64,
    /// Radians.
    pub deltor: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QImproperType {
    pub fk: f64,
    /// Radians.
    pub imp0: f64,
}

/// A Q bonded term: topology atoms (offset applied) and a type code per
/// state (0 = absent).
#[derive(Debug, Clone, PartialEq)]
pub struct QTerm {
    pub atoms: Vec<i32>,
    pub cod: Vec<i32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct OffDiagonal {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub l: i32,
    pub a: f64,
    pub mu: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Fep {
    pub new_format: bool,
    pub nstates: usize,
    pub offset: i32,
    /// Topology atom of each Q atom (1-based).
    pub iqseq: Vec<i32>,
    pub qq_use_library_charges: bool,
    pub softcore_use_max_potential: bool,
    pub qswitch: Option<i32>,
    /// `qcrg[q][state]`, default `REAL` as in Q.
    pub qcrg: Vec<Vec<f32>>,
    pub qvdw_flag: bool,
    /// `qiac[q][state]`: index into `atom_types` (1-based).
    pub qiac: Vec<Vec<i32>>,
    pub atom_types: Vec<QAtomType>,
    pub soft_pairs: Vec<(i32, i32)>,
    pub el_scale: Vec<(i32, i32, Vec<f64>)>,
    pub excluded_pairs: Vec<(i32, i32, Vec<bool>)>,
    pub bond_types: Vec<QBondType>,
    pub bonds: Vec<QTerm>,
    pub angle_types: Vec<QAngleType>,
    pub angles: Vec<QTerm>,
    pub torsion_types: Vec<QTorsionType>,
    pub torsions: Vec<QTerm>,
    pub improper_types: Vec<QImproperType>,
    pub impropers: Vec<QTerm>,
    pub angle_couplings: Vec<(i32, i32)>,
    pub torsion_couplings: Vec<(i32, i32)>,
    pub improper_couplings: Vec<(i32, i32, i32)>,
    pub shake: Vec<(i32, i32, Vec<f64>)>,
    pub off_diagonals: Vec<OffDiagonal>,
    /// Present when the file has a `[softcore]` section (new format).
    pub alpha_max: Option<Vec<Vec<f64>>>,
    /// `sc_lookup[(q * (natyps + nqat) + j) * nstates + state]`.
    pub sc_lookup: Vec<f64>,
    /// `softcore_method` (Q branch `feature/softcore-charge-changing`).
    pub softcore_method: SoftcoreMethod,
    /// rustFEP `[FEP] softcore_qsolute_offset atom_type`: Q-solute entries
    /// of the Q-Q list read `sc_lookup` at the partner's atom type (Q
    /// branch `26befc72`) instead of the last type's column (Q main).
    pub softcore_qsolute_atom_type: bool,
    /// Lines of `[monitor_group_pairs]`.
    pub monitor_group_pairs: usize,
}

/// `softcore_method`: Q's legacy r⁶ soft-core, or one of the nonlinear
/// methods of Q branch `feature/softcore-charge-changing` (`998f7498a4`)
/// with its parameters (Å; Beutler `alpha_c` in Å²).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SoftcoreMethod {
    #[default]
    Standard,
    Beutler {
        alpha_lj: f64,
        alpha_c: f64,
    },
    Gapsys {
        alpha_lj: f64,
        alpha_q: f64,
        sigma_q: f64,
    },
}

impl SoftcoreMethod {
    /// `lambda_dependent_softcore()`.
    pub fn nonlinear(&self) -> bool {
        !matches!(self, SoftcoreMethod::Standard)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FepError(pub String);

impl std::fmt::Display for FepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid FEP file: {}", self.0)
    }
}

impl std::error::Error for FepError {}

impl From<ReadError> for FepError {
    fn from(e: ReadError) -> Self {
        FepError(e.to_string())
    }
}

type R<T> = Result<T, FepError>;

fn err<T>(m: impl Into<String>) -> R<T> {
    Err(FepError(m.into()))
}

/// List-directed values from one line (an internal `read(line, *)`).
fn values(line: &str, n: usize) -> R<Vec<String>> {
    Ok(Records::single(line).list_exact(n)?)
}

fn int4(s: &str) -> R<i32> {
    Ok(fortran::int_kind(s, 4)?)
}

fn int2(s: &str) -> R<i32> {
    Ok(fortran::int_kind(s, 2)?)
}

fn r8(s: &str) -> R<f64> {
    Ok(fortran::real8(s)?)
}

fn add(a: i32, offset: i32) -> R<i32> {
    a.checked_add(offset)
        .ok_or_else(|| FepError("atom number overflow".into()))
}

/// 1-based index into a library of `n` entries.
fn slot(j: i64, n: usize, what: &str) -> R<usize> {
    if j >= 1 && (j as usize) <= n {
        Ok(j as usize - 1)
    } else {
        err(format!("{what} index {j} out of range 1..{n}"))
    }
}

/// Load a FEP file for a topology as qdyn does.
pub fn load(text: &str, top: &Topology) -> R<Fep> {
    if let Some(mut prm) = PrmFile::open(text)
        && prm.find_section("atoms")
    {
        return load_new(text, &mut prm, top);
    }
    load_legacy(text, top)
}

/// Q-atom selection (`qatom_load_atoms`, new format).
/// What `qatom_load_atoms` reads besides the Q atoms.
struct AtomsHeader {
    nstates: usize,
    offset: i32,
    qq_lib: bool,
    max_potential: bool,
    method: SoftcoreMethod,
    qsolute_atom_type: bool,
}

fn load_atoms(prm: &mut PrmFile, top: &Topology) -> R<(AtomsHeader, Vec<i32>)> {
    let nat_solute = top.nat_solute as i64;
    let nres_solute = top.nres_solute as i64;
    let res_start = |r: i64| i64::from(top.residues[r as usize - 1].start);
    let mut nstates = 1;
    let mut offset: i64 = 0;
    let mut qq_lib = false;
    let mut max_potential = false;
    let mut method = SoftcoreMethod::Standard;
    let mut qsolute_atom_type = false;
    if prm.find_section("FEP") {
        nstates = prm.integer_by_key("states").unwrap_or(1);
        qq_lib = prm
            .logical_by_key("qq_use_library_charges")
            .unwrap_or(None)
            .unwrap_or(false);
        max_potential = prm
            .logical_by_key("softcore_use_max_potential")
            .unwrap_or(None)
            .unwrap_or(false);
        // softcore_method: STANDARD, or the nonlinear BEUTLER and GAPSYS of
        // Q branch feature/softcore-charge-changing (998f7498a4). Q main's
        // BEUTLER_COUL (a different potential) is unknown there, as here.
        if let Some(word) = prm.string_by_key("softcore_method", 80) {
            method = match word.trim().to_ascii_uppercase().as_str() {
                "STANDARD" => SoftcoreMethod::Standard,
                "GAPSYS" => {
                    let mut get = |k: &str, d: f64| prm.real8_by_key(k).unwrap_or(d);
                    let alpha_lj = get("gapsys_scale_linpoint_lj", 0.85);
                    let alpha_q = get("gapsys_scale_linpoint_q", 3.0);
                    let sigma_q = get("gapsys_sigma_q", 1.0);
                    let finite = [alpha_lj, alpha_q, sigma_q].iter().all(|v| v.is_finite());
                    if !finite
                        || alpha_lj <= 0.0
                        || alpha_lj > 1.0
                        || alpha_q <= 0.0
                        || sigma_q < 0.0
                    {
                        return err("invalid nonlinear softcore parameters \
                             (require 0<alpha_lj<=1, alpha_q>0, sigma_q>=0)");
                    }
                    SoftcoreMethod::Gapsys {
                        alpha_lj,
                        alpha_q,
                        sigma_q,
                    }
                }
                "BEUTLER" => {
                    let alpha_lj = prm.real8_by_key("beutler_alpha_lj").unwrap_or(0.5);
                    let alpha_c = prm.real8_by_key("beutler_alpha_c").unwrap_or(100.0);
                    if !(alpha_lj.is_finite() && alpha_c.is_finite())
                        || alpha_lj <= 0.0
                        || alpha_c <= 0.0
                    {
                        return err("beutler requires positive finite alpha_lj and alpha_c (A^2)");
                    }
                    SoftcoreMethod::Beutler { alpha_lj, alpha_c }
                }
                m => return err(format!("Unknown softcore_method: {m}")),
            };
            if method.nonlinear() && max_potential {
                return err(
                    "nonlinear softcore requires softcore_use_max_potential off \
                     (activation flags)",
                );
            }
        }
        // rustFEP key (Q ignores unknown keys): which sc_lookup column a
        // Q-solute entry of the Q-Q list reads under STANDARD soft-core.
        if let Some(word) = prm.string_by_key("softcore_qsolute_offset", 80) {
            qsolute_atom_type = match word.trim().to_ascii_lowercase().as_str() {
                "atom_type" => true,
                "last_type" => false,
                w => {
                    return err(format!(
                        "softcore_qsolute_offset must be atom_type or last_type, not {w}"
                    ));
                }
            };
        }
        // `prm_get_integer_by_key` without a default sets its result to 0 on
        // failure, so an unknown offset_name leaves the offset at 0.
        if let Some(o) = prm.integer_by_key("offset") {
            if o < 1 || o > nat_solute {
                return err(format!("invalid offset {o}"));
            }
            offset = o;
        } else if let Some(name) = prm.string_by_key("offset_name", 4) {
            if let Some(r) = top.residues[..top.nres_solute.max(0) as usize]
                .iter()
                .find(|r| r.name == name)
            {
                offset = i64::from(r.start) - 1;
            }
        } else if let Some(r) = prm.integer_by_key("offset_residue") {
            if r < 1 || r > nres_solute {
                return err(format!("invalid offset_residue {r}"));
            }
            offset = res_start(r) - 1;
        }
    }
    if nstates == 0 {
        return err("number of states must be at least 1");
    }
    if !(1..=MAX_STATES as i64).contains(&nstates) {
        return err(format!("unsupported number of states {nstates}"));
    }
    let nstates = nstates as usize;
    prm.find_section("atoms");
    let type_count = prm.count("atoms");
    if type_count == 0 {
        let h = AtomsHeader {
            nstates,
            offset: offset as i32,
            qq_lib,
            max_potential,
            method,
            qsolute_atom_type,
        };
        return Ok((h, Vec::new()));
    }
    let first = fstr(&prm.get_line().unwrap_or_default(), 50);
    let mut r = Records::single(&first);
    let icase = match r.list_exact(2) {
        Ok(v) if fortran::int_kind(&v[1], 4).is_ok() => {
            if fortran::int_kind(&fstr(&v[0], 50), 4).is_ok() {
                1
            } else {
                2
            }
        }
        _ => 3,
    };
    // Atoms of solute residue `r` (1-based), as Q counts them.
    let residue_atoms = |r: i64| -> std::ops::Range<i64> {
        let end = if r < nres_solute {
            res_start(r + 1)
        } else {
            nat_solute + 1
        };
        res_start(r)..end
    };
    let iqseq: Vec<i64> = match icase {
        1 => {
            let (nqat, _) = prm.max_enum("atoms");
            let mut iqseq = vec![None; nqat.max(0) as usize];
            for _ in 0..type_count {
                let Some((s, topno)) = prm.int_int() else {
                    return err("failed to read a Q-atom");
                };
                let t = topno + offset;
                if t < 1 || t > nat_solute {
                    return err(format!("invalid topology atom number {t}"));
                }
                let n = iqseq.len();
                iqseq[slot(s, n, "Q-atom")?] = Some(t);
            }
            iqseq
                .into_iter()
                .enumerate()
                .map(|(k, v)| {
                    v.ok_or_else(|| FepError(format!("Q-atom {} has no topology atom", k + 1)))
                })
                .collect::<R<_>>()?
        }
        2 => {
            prm.find_section("atoms");
            let (max_res, _) = prm.max_enum2("atoms");
            if max_res > nres_solute {
                return err(format!("invalid solute residue number {max_res}"));
            }
            let mut atoms = Vec::new();
            for _ in 0..type_count {
                let Some((word, resno)) = prm.string_int(7) else {
                    return err("failed to read a Q-residue");
                };
                if !matches!(upcase(&word).as_str(), "RES" | "RESIDUE") {
                    return err("invalid selection syntax in [atoms]");
                }
                if resno < 1 || resno > nres_solute {
                    return err(format!("invalid residue number {resno}"));
                }
                atoms.extend(residue_atoms(resno));
            }
            atoms
        }
        _ => {
            prm.find_section("atoms");
            let mut names = Vec::new();
            for _ in 0..type_count {
                let Some((word, name)) = prm.get_strings(7, 4) else {
                    return err("invalid syntax in [atoms]");
                };
                if upcase(&word) != "ALL" {
                    return err(format!("invalid syntax in [atoms]: {word}"));
                }
                names.push(upcase(&name));
            }
            let mut atoms = Vec::new();
            for r in 1..=nres_solute {
                if names
                    .iter()
                    .any(|n| *n == top.residues[r as usize - 1].name)
                {
                    atoms.extend(residue_atoms(r));
                }
            }
            if atoms.is_empty() {
                return err("no matching residues in the topology");
            }
            atoms
        }
    };
    let offset = if icase == 1 { offset } else { 0 };
    let iqseq = iqseq.into_iter().map(|a| a as i32).collect();
    let h = AtomsHeader {
        nstates,
        offset: offset as i32,
        qq_lib,
        max_potential,
        method,
        qsolute_atom_type,
    };
    Ok((h, iqseq))
}

/// The `get_fep` checks and charge copy shared by both formats.
fn charges_from_topology(iqseq: &[i32], nstates: usize, top: &Topology) -> R<Vec<Vec<f32>>> {
    iqseq
        .iter()
        .map(|&a| {
            if a < 1 || a as usize > top.nat_solute {
                return err(format!("Q-atom has invalid topology number {a}"));
            }
            Ok(vec![top.crg[a as usize - 1]; nstates])
        })
        .collect()
}

/// Codes of a Q term must name defined library entries (`type_read`).
fn check_codes(cod: &[i32], defined: &[bool]) -> R<()> {
    for &c in cod {
        if c > 0 && !defined.get(c as usize - 1).copied().unwrap_or(false) {
            return err(format!("undefined type code {c}"));
        }
    }
    Ok(())
}

/// Read a type library section: lines indexed by their leading number.
fn library<T: Clone>(
    prm: &mut PrmFile,
    name: &str,
    mut parse: impl FnMut(&str) -> R<(i64, T)>,
) -> R<Vec<T>> {
    let (n, count) = prm.max_enum(name);
    if n <= 0 {
        return Ok(Vec::new());
    }
    let mut entries: Vec<Option<T>> = vec![None; n as usize];
    for _ in 0..count {
        let line = fstr(
            &prm.get_line()
                .ok_or_else(|| FepError(format!("short [{name}]")))?,
            200,
        );
        let (j, value) = parse(&line)?;
        entries[slot(j, n as usize, name)?] = Some(value);
    }
    entries
        .into_iter()
        .enumerate()
        .map(|(k, v)| v.ok_or_else(|| FepError(format!("[{name}] type {} is not defined", k + 1))))
        .collect()
}

fn terms(
    prm: &mut PrmFile,
    name: &str,
    natoms: usize,
    nstates: usize,
    offset: i32,
    defined: &[bool],
) -> R<Vec<QTerm>> {
    let n = prm.count(name);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let line = fstr(&prm.get_line().unwrap_or_default(), 200);
        let v = values(&line, natoms + nstates)?;
        let atoms = v[..natoms]
            .iter()
            .map(|s| add(int4(s)?, offset))
            .collect::<R<Vec<_>>>()?;
        let cod = v[natoms..].iter().map(|s| int2(s)).collect::<R<Vec<_>>>()?;
        check_codes(&cod, defined)?;
        out.push(QTerm { atoms, cod });
    }
    Ok(out)
}

fn load_new(text: &str, prm: &mut PrmFile, top: &Topology) -> R<Fep> {
    let (h, iqseq) = load_atoms(prm, top)?;
    let AtomsHeader {
        nstates,
        offset,
        qq_lib: qq_use_library_charges,
        max_potential: softcore_use_max_potential,
        method: softcore_method,
        qsolute_atom_type: softcore_qsolute_atom_type,
    } = h;
    let nqat = iqseq.len();
    let mut qcrg = charges_from_topology(&iqseq, nstates, top)?;
    let mut prm = PrmFile::open(text).ok_or_else(|| FepError("unreadable".into()))?;
    let q_index = |i: i64| -> R<usize> {
        if i < 1 || i as usize > nqat {
            return err(format!("invalid Q-atom number {i}"));
        }
        Ok(i as usize - 1)
    };

    let qswitch = if matches!(top.boundary, Boundary::Periodic { .. }) {
        if !prm.find_section("PBC") {
            return err("periodic topology needs a [PBC] section with switching_atom");
        }
        let s = prm
            .integer_by_key("switching_atom")
            .ok_or_else(|| FepError("no switching_atom".into()))?;
        Some(add(s as i32, offset)?)
    } else {
        None
    };

    for _ in 0..prm.count("change_charges") {
        let line = fstr(&prm.get_line().unwrap_or_default(), 200);
        let iat = q_index(i64::from(int4(&values(&line, 1)?[0])?))?;
        let v = values(&line, 1 + nstates)?;
        for s in 0..nstates {
            qcrg[iat][s] = fortran::real4(&v[1 + s])?;
        }
    }

    let nqlib = prm.count("atom_types");
    let mut atom_types: Vec<QAtomType> = Vec::with_capacity(nqlib);
    for _ in 0..nqlib {
        let line = fstr(&prm.get_line().unwrap_or_default(), 200);
        let v = values(&line, 8)?;
        let name = fstr(&v[0], 8);
        if atom_types.iter().any(|t| t.name == name) {
            return err(format!("atom type {name} defined twice"));
        }
        let x = v[1..].iter().map(|s| r8(s)).collect::<R<Vec<_>>>()?;
        atom_types.push(QAtomType {
            name,
            avdw: [x[0], x[2], x[4]],
            bvdw: [x[1], x[3], x[5]],
            mass: x[6],
        });
    }

    let (iat, type_count) = prm.max_enum("change_atoms");
    let qvdw_flag = iat != 0;
    let mut qiac = Vec::new();
    if qvdw_flag {
        if iat != nqat as i64 || type_count != nqat {
            return err("atom types must be given for every Q-atom");
        }
        let mut rows = vec![None; nqat];
        for _ in 0..nqat {
            let line = fstr(&prm.get_line().unwrap_or_default(), 200);
            let v = values(&line, 1 + nstates)?;
            let q = q_index(i64::from(int4(&v[0])?))?;
            let codes = v[1..]
                .iter()
                .map(|name| {
                    let name = fstr(name, 8);
                    atom_types
                        .iter()
                        .position(|t| t.name == name)
                        .map(|k| k as i32 + 1)
                        .ok_or_else(|| FepError(format!("unknown Q-atom type {name}")))
                })
                .collect::<R<Vec<_>>>()?;
            rows[q] = Some(codes);
        }
        qiac = rows
            .into_iter()
            .map(|r| r.ok_or_else(|| FepError("Q-atom without types".into())))
            .collect::<R<_>>()?;
    }

    let pair_line = |prm: &mut PrmFile, extra: usize| -> R<Vec<String>> {
        let line = fstr(&prm.get_line().unwrap_or_default(), 200);
        values(&line, 2 + extra)
    };
    let mut soft_pairs = Vec::new();
    let n = prm.count("soft_pairs");
    if n > nqat {
        return err("more soft pairs than Q-atoms");
    }
    for _ in 0..n {
        let v = pair_line(&mut prm, 0)?;
        let (j, k) = (int4(&v[0])?, int4(&v[1])?);
        q_index(i64::from(j))?;
        q_index(i64::from(k))?;
        soft_pairs.push((j, k));
    }
    let mut el_scale = Vec::new();
    for _ in 0..prm.count("el_scale") {
        let v = pair_line(&mut prm, nstates)?;
        let (j, k) = (int4(&v[0])?, int4(&v[1])?);
        let scale = v[2..].iter().map(|s| r8(s)).collect::<R<Vec<_>>>()?;
        q_index(i64::from(j))?;
        q_index(i64::from(k))?;
        el_scale.push((j, k, scale));
    }
    let mut excluded_pairs = Vec::new();
    for _ in 0..prm.count("excluded_pairs") {
        let v = pair_line(&mut prm, nstates)?;
        let (i, j) = (add(int4(&v[0])?, offset)?, add(int4(&v[1])?, offset)?);
        let flags = v[2..]
            .iter()
            .map(|s| match int4(s)? {
                0 => Ok(false),
                1 => Ok(true),
                f => err(format!("excluded pair flag {f}")),
            })
            .collect::<R<Vec<_>>>()?;
        excluded_pairs.push((i, j, flags));
    }

    let bond_types = library(&mut prm, "bond_types", |line| {
        if let Ok(v) = Records::single(line).list_exact(4)
            && let (Ok(j), Ok(d), Ok(a), Ok(r)) = (int4(&v[0]), r8(&v[1]), r8(&v[2]), r8(&v[3]))
        {
            return Ok((
                i64::from(j),
                QBondType {
                    dmz: d,
                    amz: a,
                    r0: r,
                    fk: 0.0,
                },
            ));
        }
        let v = values(line, 3)?;
        Ok((
            i64::from(int4(&v[0])?),
            QBondType {
                dmz: 0.0,
                amz: 0.0,
                r0: r8(&v[2])?,
                fk: r8(&v[1])?,
            },
        ))
    })?;
    let bonds = terms(
        &mut prm,
        "change_bonds",
        2,
        nstates,
        offset,
        &vec![true; bond_types.len()],
    )?;

    let d2r = deg2rad();
    let angle_types = library(&mut prm, "angle_types", |line| {
        let v = Records::single(line).list_upto(5)?;
        if v.len() < 3 {
            return err(format!("incomplete angle type {line:?}"));
        }
        let get = |k: usize| v.get(k).map_or(Ok(0.0), |s| r8(s));
        Ok((
            i64::from(int4(&v[0])?),
            QAngleType {
                fk: get(1)?,
                ang0: d2r * get(2)?,
                ureyfk: get(3)?,
                ureyr0: get(4)?,
            },
        ))
    })?;
    let angles = terms(
        &mut prm,
        "change_angles",
        3,
        nstates,
        offset,
        &vec![true; angle_types.len()],
    )?;

    let torsion_types = library(&mut prm, "torsion_types", |line| {
        let v = values(line, 4)?;
        Ok((
            i64::from(int4(&v[0])?),
            QTorsionType {
                fk: r8(&v[1])?,
                rmult: r8(&v[2])?,
                deltor: d2r * r8(&v[3])?,
            },
        ))
    })?;
    let torsions = terms(
        &mut prm,
        "change_torsions",
        4,
        nstates,
        offset,
        &vec![true; torsion_types.len()],
    )?;

    let improper_types = library(&mut prm, "improper_types", |line| {
        let v = values(line, 3)?;
        Ok((
            i64::from(int4(&v[0])?),
            QImproperType {
                fk: r8(&v[1])?,
                imp0: d2r * r8(&v[2])?,
            },
        ))
    })?;
    let impropers = terms(
        &mut prm,
        "change_impropers",
        4,
        nstates,
        offset,
        &vec![true; improper_types.len()],
    )?;

    // A coupled bond can be absent (code 0), but not harmonic.
    let morse_bond = |k: i32| -> R<()> {
        let bond = slot(i64::from(k), bonds.len(), "coupled bond")?;
        for &c in &bonds[bond].cod {
            if c != 0 {
                let t = slot(i64::from(c), bond_types.len(), "bond type")?;
                if bond_types[t].fk != 0.0 {
                    return err(format!("coupled bond {k} is harmonic"));
                }
            }
        }
        Ok(())
    };
    let mut angle_couplings = Vec::new();
    for _ in 0..prm.count("angle_couplings") {
        let (j, k) = prm
            .int_int()
            .ok_or_else(|| FepError("bad angle coupling".into()))?;
        slot(j, angles.len(), "coupled angle")?;
        morse_bond(k as i32)?;
        angle_couplings.push((j as i32, k as i32));
    }
    let mut torsion_couplings = Vec::new();
    for _ in 0..prm.count("torsion_couplings") {
        let (j, k) = prm
            .int_int()
            .ok_or_else(|| FepError("bad torsion coupling".into()))?;
        slot(j, torsions.len(), "coupled torsion")?;
        morse_bond(k as i32)?;
        torsion_couplings.push((j as i32, k as i32));
    }
    let mut improper_couplings = Vec::new();
    for _ in 0..prm.count("improper_couplings") {
        let line = fstr(&prm.get_line().unwrap_or_default(), 200);
        let three = Records::single(&line)
            .list_exact(3)
            .ok()
            .and_then(|v| Some((int4(&v[0]).ok()?, int4(&v[1]).ok()?, int4(&v[2]).ok()?)));
        let (j, k, l) = match three {
            Some(t) => t,
            None => {
                let v = values(&line, 2)?;
                (int4(&v[0])?, int4(&v[1])?, 0)
            }
        };
        slot(i64::from(j), impropers.len(), "coupled improper")?;
        morse_bond(k)?;
        improper_couplings.push((j, k, l));
    }
    if angle_couplings
        .len()
        .max(torsion_couplings.len())
        .max(improper_couplings.len())
        > MAX_QAT
    {
        return err("too many couplings");
    }

    let mut shake = Vec::new();
    let n = prm.count("shake_constraints");
    if n > MAX_QAT {
        return err("too many Q shake constraints");
    }
    for _ in 0..n {
        let v = pair_line(&mut prm, nstates)?;
        let (i, j) = (add(int4(&v[0])?, offset)?, add(int4(&v[1])?, offset)?);
        shake.push((i, j, v[2..].iter().map(|s| r8(s)).collect::<R<Vec<_>>>()?));
    }

    let mut off_diagonals = Vec::new();
    let n = prm.count("off_diagonals");
    if n > MAX_STATES {
        return err("too many off-diagonal functions");
    }
    for _ in 0..n {
        let line = fstr(&prm.get_line().unwrap_or_default(), 200);
        let v = values(&line, 6)?;
        let o = OffDiagonal {
            i: int4(&v[0])?,
            j: int4(&v[1])?,
            k: int4(&v[2])?,
            l: int4(&v[3])?,
            a: r8(&v[4])?,
            mu: r8(&v[5])?,
        };
        if o.i < 1 || o.i as usize > nstates || o.j < 1 || o.j as usize > nstates || o.i == o.j {
            return err("invalid off-diagonal states");
        }
        q_index(i64::from(o.k))?;
        q_index(i64::from(o.l))?;
        off_diagonals.push(o);
    }

    let natyps = top.atom_types.len();
    let width = natyps + nqat;
    let mut sc_lookup = vec![0.0; nqat * width * nstates];
    let mut alpha_max = None;
    if prm.find_section("softcore") {
        if !qvdw_flag {
            return err("softcore requires [change_atoms]");
        }
        if prm.count("softcore") != nqat {
            return err("softcore needs one line per Q-atom");
        }
        let mut rows = vec![None; nqat];
        for _ in 0..nqat {
            let line = fstr(&prm.get_line().unwrap_or_default(), 200);
            let v = values(&line, 1 + nstates)?;
            let q = q_index(i64::from(int4(&v[0])?))?;
            let alpha = v[1..].iter().map(|s| r8(s)).collect::<R<Vec<_>>>()?;
            // The branch's stricter [softcore] read (rustFEP applies it with
            // the nonlinear methods, which read the values as flags).
            if softcore_method.nonlinear()
                && (rows[q].is_some() || alpha.iter().any(|a| !a.is_finite()))
            {
                return err("erroneous softcore section (duplicate or non-finite entry)");
            }
            rows[q] = Some(alpha);
        }
        let alpha: Vec<Vec<f64>> = rows
            .into_iter()
            .map(|r| r.ok_or_else(|| FepError("missing softcore line".into())))
            .collect::<R<_>>()?;
        let top_lj: Vec<_> = top.atom_types.iter().map(|t| (t.avdw, t.bvdw)).collect();
        // The nonlinear methods leave the legacy table at zero.
        if !softcore_method.nonlinear() {
            fill_sc_lookup(
                &mut sc_lookup,
                &alpha,
                &qiac,
                &atom_types,
                top,
                &top_lj,
                softcore_use_max_potential,
                nstates,
            );
        }
        alpha_max = Some(alpha);
    }

    let groups = prm.count("monitor_groups");
    for _ in 0..groups {
        let line = prm.get_line().unwrap_or_default();
        let fields: Vec<&str> = line.split([' ', '\t']).filter(|f| !f.is_empty()).collect();
        if fields.len() > MAX_ATOMS_IN_SPECIAL_GROUP {
            return err("too many atoms in a monitor group");
        }
        for f in fields {
            values(f, 1).and_then(|v| int4(&v[0]))?;
        }
    }
    let monitor_group_pairs = prm.count("monitor_group_pairs");
    for _ in 0..monitor_group_pairs {
        prm.int_int()
            .ok_or_else(|| FepError("bad monitor group pair".into()))?;
    }

    Ok(Fep {
        new_format: true,
        nstates,
        offset,
        iqseq,
        qq_use_library_charges,
        softcore_use_max_potential,
        qswitch,
        qcrg,
        qvdw_flag,
        qiac,
        atom_types,
        soft_pairs,
        el_scale,
        excluded_pairs,
        bond_types,
        bonds,
        angle_types,
        angles,
        torsion_types,
        torsions,
        improper_types,
        impropers,
        angle_couplings,
        torsion_couplings,
        improper_couplings,
        shake,
        off_diagonals,
        alpha_max,
        sc_lookup,
        softcore_method,
        softcore_qsolute_atom_type,
        monitor_group_pairs,
    })
}

/// Q's `x**6` for real `x` (gfortran expands it as `x3 = x*x*x`,
/// `x3*x3`; checked against Q's own soft-core table).
fn pow6(x: f64) -> f64 {
    let x2 = x * x;
    let x3 = x2 * x;
    x3 * x3
}

/// The soft-core lookup table of `qatom_load_fep` (binary64, Q's order of
/// operations).
// Mirrors Q's loop over all inputs of the soft-core table; grouping them in a
// struct would only rename them.
#[allow(clippy::too_many_arguments)]
fn fill_sc_lookup(
    sc: &mut [f64],
    alpha: &[Vec<f64>],
    qiac: &[Vec<i32>],
    types: &[QAtomType],
    top: &Topology,
    top_lj: &[([f64; 3], [f64; 3])],
    max_potential: bool,
    nstates: usize,
) {
    let nqat = alpha.len();
    let natyps = top.atom_types.len();
    let width = natyps + nqat;
    let threshold = f64::from(1e-6f32);
    let geometric = top.ivdw_rule == 1;
    let at = |i: usize, j: usize, s: usize| (i * width + j) * nstates + s;
    let q = |i: usize, s: usize| &types[qiac[i][s] as usize - 1];
    for i in 0..nqat {
        for s in 0..nstates {
            let a_i = alpha[i][s];
            for j in 0..natyps {
                sc[at(i, j, s)] = if max_potential {
                    let (aq, bq) = (q(i, s).avdw[0], q(i, s).bvdw[0]);
                    let (aj, bj) = (top_lj[j].0[0], top_lj[j].1[0]);
                    if a_i != 0.0 {
                        if geometric {
                            (-(bq * bj) + (bq * bq * bj * bj + 4.0 * a_i * aq * aj).sqrt())
                                / (2.0 * a_i)
                        } else {
                            (-(2.0 * bq.sqrt() * bj)
                                + 2.0 * (bq * (bj * bj) + a_i * bq.sqrt() * bj).sqrt())
                                * pow6(aq + aj)
                                / (2.0 * a_i)
                        }
                    } else {
                        0.0
                    }
                } else {
                    a_i
                };
            }
            for j in 0..nqat {
                let a_j = alpha[j][s];
                if !(a_i > threshold || a_j > threshold) {
                    continue;
                }
                let (aq, bq) = (q(i, s).avdw[0], q(i, s).bvdw[0]);
                let (aj, bj) = (q(j, s).avdw[0], q(j, s).bvdw[0]);
                let tmp = if max_potential {
                    if a_i == 0.0 || a_j == 0.0 {
                        a_i.max(a_j)
                    } else {
                        a_i.min(a_j)
                    }
                } else {
                    a_i.max(a_j)
                };
                sc[at(i, natyps + j, s)] = if max_potential {
                    if geometric {
                        (-(bq * bj) + (bq * bq * bj * bj + 4.0 * tmp * aq * aj).sqrt())
                            / (2.0 * tmp)
                    } else {
                        (-(2.0 * (bq * bj).sqrt())
                            + 2.0 * (bq * bj + tmp * (bq * bj).sqrt()).sqrt())
                            * pow6(aq + aj)
                            / (2.0 * tmp)
                    }
                } else {
                    tmp
                };
            }
        }
    }
}

/// Legacy positional FEP format (`qatom_old_load_atoms`, `qatom_old_load_fep`).
fn load_legacy(text: &str, top: &Topology) -> R<Fep> {
    let mut r = Records::new(text);
    let ints = |r: &mut Records, n: usize, bytes: u32| -> R<Vec<i32>> {
        r.list_exact(n)?
            .iter()
            .map(|s| Ok(fortran::int_kind(s, bytes)?))
            .collect()
    };
    let head = ints(&mut r, 2, 4)?;
    let (nstates, nqat) = (head[0], head[1]);
    if !(1..=MAX_STATES as i32).contains(&nstates) || nqat < 0 {
        return err(format!("unsupported states/atoms {nstates} {nqat}"));
    }
    let (nstates, nqat) = (nstates as usize, nqat as usize);
    let iqseq = ints(&mut r, nqat, 4)?;
    let mut qcrg = charges_from_topology(&iqseq, nstates, top)?;
    let q_index = |i: i32| slot(i64::from(i), nqat, "Q-atom");

    let n = usize::try_from(ints(&mut r, 1, 4)?[0]).unwrap_or(0);
    for _ in 0..n {
        let v = r.list_exact(1 + nstates)?;
        let iat = q_index(int4(&v[0])?)?;
        for s in 0..nstates {
            qcrg[iat][s] = fortran::real4(&v[1 + s])?;
        }
    }
    let qvdw_flag = ints(&mut r, 1, 4)?[0] > 0;
    let (mut qiac, mut atom_types, mut soft_pairs) = (Vec::new(), Vec::new(), Vec::new());
    if qvdw_flag {
        let mut rows = vec![None; nqat];
        for _ in 0..nqat {
            let v = ints(&mut r, 1 + nstates, 4)?;
            rows[q_index(v[0])?] = Some(v[1..].to_vec());
        }
        qiac = rows
            .into_iter()
            .map(|x| x.ok_or_else(|| FepError("Q-atom without types".into())))
            .collect::<R<_>>()?;
        let nqlib = usize::try_from(ints(&mut r, 1, 4)?[0]).unwrap_or(0);
        r.skip()?;
        let mut lib = vec![None; nqlib];
        for _ in 0..nqlib {
            let v = r.list_exact(9)?;
            let j = slot(i64::from(int4(&v[0])?), nqlib, "Q-atom type")?;
            let x = v[2..].iter().map(|s| r8(s)).collect::<R<Vec<_>>>()?;
            lib[j] = Some(QAtomType {
                name: String::new(),
                avdw: [x[0], x[2], x[4]],
                bvdw: [x[1], x[3], x[5]],
                mass: x[6],
            });
        }
        atom_types = lib
            .into_iter()
            .map(|x| x.ok_or_else(|| FepError("undefined Q-atom type".into())))
            .collect::<R<_>>()?;
        let n = usize::try_from(ints(&mut r, 1, 4)?[0]).unwrap_or(0);
        if n > nqat {
            return err("more soft pairs than Q-atoms");
        }
        for _ in 0..n {
            let v = ints(&mut r, 2, 4)?;
            soft_pairs.push((v[0], v[1]));
        }
    }
    let count = |r: &mut Records| -> R<usize> {
        let v = r.list_exact(1)?;
        usize::try_from(int4(&v[0])?).map_err(|_| FepError("negative count".into()))
    };
    let legacy_terms = |r: &mut Records, natoms: usize| -> R<Vec<QTerm>> {
        let n = count(r)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let atoms = ints(r, natoms, 4)?;
            let flags = ints(r, nstates, 4)?;
            let mut cod = ints(r, nstates, 2)?;
            for s in 0..nstates {
                if flags[s] == 0 {
                    cod[s] = 0;
                }
            }
            out.push(QTerm { atoms, cod });
        }
        Ok(out)
    };
    let reals = |r: &mut Records, n: usize| -> R<Vec<f64>> {
        r.list_exact(n)?.iter().map(|s| r8(s)).collect()
    };
    let d2r = deg2rad();

    let bonds = legacy_terms(&mut r, 2)?;
    let n = count(&mut r)?;
    let bond_types = (0..n)
        .map(|_| {
            reals(&mut r, 3).map(|v| QBondType {
                dmz: v[0],
                amz: v[1],
                r0: v[2],
                fk: 0.0,
            })
        })
        .collect::<R<Vec<_>>>()?;
    let angles = legacy_terms(&mut r, 3)?;
    let n = count(&mut r)?;
    let angle_types = (0..n)
        .map(|_| {
            reals(&mut r, 2).map(|v| QAngleType {
                fk: v[0],
                ang0: d2r * v[1],
                ureyfk: 0.0,
                ureyr0: 0.0,
            })
        })
        .collect::<R<Vec<_>>>()?;
    let torsions = legacy_terms(&mut r, 4)?;
    let n = count(&mut r)?;
    let torsion_types = (0..n)
        .map(|_| {
            reals(&mut r, 3).map(|v| QTorsionType {
                fk: v[0],
                rmult: v[1],
                deltor: d2r * v[2],
            })
        })
        .collect::<R<Vec<_>>>()?;
    let impropers = legacy_terms(&mut r, 4)?;
    let n = count(&mut r)?;
    let improper_types = (0..n)
        .map(|_| {
            reals(&mut r, 2).map(|v| QImproperType {
                fk: v[0],
                imp0: d2r * v[1],
            })
        })
        .collect::<R<Vec<_>>>()?;
    for (terms, types) in [
        (&bonds, bond_types.len()),
        (&angles, angle_types.len()),
        (&torsions, torsion_types.len()),
        (&impropers, improper_types.len()),
    ] {
        for t in terms {
            check_codes(&t.cod, &vec![true; types])?;
        }
    }
    let pairs = |r: &mut Records| -> R<Vec<(i32, i32)>> {
        let n = count(r)?;
        if n > MAX_QAT {
            return err("too many couplings");
        }
        (0..n)
            .map(|_| ints(r, 2, 4).map(|v| (v[0], v[1])))
            .collect()
    };
    let angle_couplings = pairs(&mut r)?;
    let torsion_couplings = pairs(&mut r)?;
    let improper_couplings = pairs(&mut r)?.into_iter().map(|(a, b)| (a, b, 0)).collect();
    let n = count(&mut r)?;
    if n > MAX_QAT {
        return err("too many Q shake constraints");
    }
    let mut shake = Vec::with_capacity(n);
    for _ in 0..n {
        let v = r.list_exact(2 + nstates)?;
        shake.push((
            int4(&v[0])?,
            int4(&v[1])?,
            v[2..].iter().map(|s| r8(s)).collect::<R<Vec<_>>>()?,
        ));
    }
    let n = count(&mut r)?;
    if n > MAX_STATES {
        return err("too many off-diagonal functions");
    }
    let mut off_diagonals = Vec::with_capacity(n);
    for _ in 0..n {
        let v = r.list_exact(6)?;
        off_diagonals.push(OffDiagonal {
            i: int4(&v[0])?,
            j: int4(&v[1])?,
            k: int4(&v[2])?,
            l: int4(&v[3])?,
            a: r8(&v[4])?,
            mu: r8(&v[5])?,
        });
    }
    // `read(4, *, end=999, err=999) nexspec`: the excluded pairs are optional.
    let mut excluded_pairs = Vec::new();
    if let Ok(n) = r
        .list_exact(1)
        .map_err(FepError::from)
        .and_then(|v| int4(&v[0]))
    {
        for _ in 0..n.max(0) {
            let ij = ints(&mut r, 2, 4)?;
            let flags = ints(&mut r, nstates, 4)?
                .into_iter()
                .map(|f| match f {
                    0 => Ok(false),
                    1 => Ok(true),
                    _ => err(format!("excluded pair flag {f}")),
                })
                .collect::<R<Vec<_>>>()?;
            excluded_pairs.push((ij[0], ij[1], flags));
        }
    }
    let width = top.atom_types.len() + nqat;
    Ok(Fep {
        new_format: false,
        nstates,
        offset: 0,
        iqseq,
        qq_use_library_charges: false,
        softcore_use_max_potential: false,
        qswitch: None,
        qcrg,
        qvdw_flag,
        qiac,
        atom_types,
        soft_pairs,
        el_scale: Vec::new(),
        excluded_pairs,
        bond_types,
        bonds,
        angle_types,
        angles,
        torsion_types,
        torsions,
        improper_types,
        impropers,
        angle_couplings,
        torsion_couplings,
        improper_couplings,
        shake,
        off_diagonals,
        alpha_max: None,
        softcore_method: SoftcoreMethod::Standard,
        softcore_qsolute_atom_type: false,
        monitor_group_pairs: 0,
        sc_lookup: vec![0.0; nqat * width * nstates],
    })
}

fn h8(v: f64) -> String {
    format!("{:016X}", v.to_bits())
}

fn tf(v: bool) -> char {
    if v { 'T' } else { 'F' }
}

fn join<T>(items: &[T], f: impl Fn(&T) -> String) -> String {
    items.iter().map(|x| format!(" {}", f(x))).collect()
}

impl Fep {
    /// The soft-core table as qdyn holds it. qdyn reads the FEP file after
    /// `md.f90::topology`, which for the arithmetic rule has already
    /// replaced each topology `bvdw` by `sqrt(|bvdw|)`; the
    /// maximum-potential terms against topology atom types use those
    /// values. ([`load`] reproduces the file reader alone.)
    pub fn qdyn_sc_lookup(&self, top: &Topology) -> Vec<f64> {
        match &self.alpha_max {
            Some(alpha) if self.softcore_use_max_potential && top.ivdw_rule != 1 => {
                let top_lj: Vec<_> = top
                    .atom_types
                    .iter()
                    .map(|t| (t.avdw, t.bvdw.map(|b| b.abs().sqrt())))
                    .collect();
                let mut sc = vec![0.0; self.sc_lookup.len()];
                fill_sc_lookup(
                    &mut sc,
                    alpha,
                    &self.qiac,
                    &self.atom_types,
                    top,
                    &top_lj,
                    true,
                    self.nstates,
                );
                sc
            }
            _ => self.sc_lookup.clone(),
        }
    }

    /// `softcore_enabled(q, state)`: `[softcore]` value `|alpha| > 1e-6`.
    pub fn softcore_enabled(&self) -> Vec<Vec<bool>> {
        match &self.alpha_max {
            Some(a) => a
                .iter()
                .map(|r| r.iter().map(|v| v.abs() > 1.0e-6).collect())
                .collect(),
            None => vec![vec![false; self.nstates]; self.iqseq.len()],
        }
    }

    /// Canonical dump, identical in form to `reader_dump.f90 fep`.
    pub fn canonical_dump(&self, natyps: usize) -> String {
        let mut o = String::new();
        let w = &mut o;
        let nqat = self.iqseq.len();
        let _ = writeln!(w, "status ok");
        let _ = writeln!(w, "new_format {}", tf(self.new_format));
        let _ = writeln!(w, "nstates {}", self.nstates);
        let _ = writeln!(w, "nqat {nqat}");
        let _ = writeln!(w, "offset {}", self.offset);
        for a in &self.iqseq {
            let _ = writeln!(w, "iqseq {a}");
        }
        if self.new_format {
            let _ = writeln!(
                w,
                "qq_use_library_charges {}",
                tf(self.qq_use_library_charges)
            );
        }
        let _ = writeln!(
            w,
            "softcore_use_max_potential {}",
            tf(self.softcore_use_max_potential)
        );
        if let Some(s) = self.qswitch {
            let _ = writeln!(w, "qswitch {s}");
        }
        for row in &self.qcrg {
            let _ = writeln!(w, "qcrg{}", join(row, |c| format!("{:08X}", c.to_bits())));
        }
        let _ = writeln!(w, "qvdw_flag {}", tf(self.qvdw_flag));
        for row in &self.qiac {
            let _ = writeln!(w, "qiac{}", join(row, |c| c.to_string()));
        }
        let _ = writeln!(w, "nqlib {}", self.atom_types.len());
        for t in &self.atom_types {
            let _ = writeln!(
                w,
                "qatom_type |{}| {} {} {} {} {} {} {}",
                t.name,
                h8(t.mass),
                h8(t.avdw[0]),
                h8(t.avdw[1]),
                h8(t.avdw[2]),
                h8(t.bvdw[0]),
                h8(t.bvdw[1]),
                h8(t.bvdw[2])
            );
        }
        let _ = writeln!(w, "nqexpnb {}", self.soft_pairs.len());
        for (i, j) in &self.soft_pairs {
            let _ = writeln!(w, "soft_pair {i} {j}");
        }
        let _ = writeln!(w, "nel_scale {}", self.el_scale.len());
        for (i, j, s) in &self.el_scale {
            let _ = writeln!(w, "el_scale {i} {j}{}", join(s, |x| h8(*x)));
        }
        let _ = writeln!(w, "nexspec {}", self.excluded_pairs.len());
        for (i, j, f) in &self.excluded_pairs {
            let _ = writeln!(
                w,
                "excluded_pair {i} {j} {}",
                f.iter().map(|&x| tf(x)).collect::<String>()
            );
        }
        let term = |w: &mut String, tag: &str, t: &QTerm| {
            let _ = writeln!(
                w,
                "{tag}{}{}",
                join(&t.atoms, |a| a.to_string()),
                join(&t.cod, |c| c.to_string())
            );
        };
        let _ = writeln!(w, "nqbondlib {}", self.bond_types.len());
        for b in &self.bond_types {
            let _ = writeln!(
                w,
                "qbondlib {} {} {} {}",
                h8(b.dmz),
                h8(b.amz),
                h8(b.r0),
                h8(b.fk)
            );
        }
        let _ = writeln!(w, "nqbond {}", self.bonds.len());
        for t in &self.bonds {
            term(w, "qbnd", t);
        }
        let _ = writeln!(w, "nqanglib {}", self.angle_types.len());
        for a in &self.angle_types {
            let _ = writeln!(
                w,
                "qanglib {} {} {} {}",
                h8(a.fk),
                h8(a.ang0),
                h8(a.ureyfk),
                h8(a.ureyr0)
            );
        }
        let _ = writeln!(w, "nqangle {}", self.angles.len());
        for t in &self.angles {
            term(w, "qang", t);
        }
        let _ = writeln!(w, "nqtorlib {}", self.torsion_types.len());
        for t in &self.torsion_types {
            let _ = writeln!(w, "qtorlib {} {} {}", h8(t.fk), h8(t.rmult), h8(t.deltor));
        }
        let _ = writeln!(w, "nqtor {}", self.torsions.len());
        for t in &self.torsions {
            term(w, "qtor", t);
        }
        let _ = writeln!(w, "nqimplib {}", self.improper_types.len());
        for t in &self.improper_types {
            let _ = writeln!(w, "qimplib {} {}", h8(t.fk), h8(t.imp0));
        }
        let _ = writeln!(w, "nqimp {}", self.impropers.len());
        for t in &self.impropers {
            term(w, "qimp", t);
        }
        let _ = writeln!(w, "nang_coupl {}", self.angle_couplings.len());
        for (a, b) in &self.angle_couplings {
            let _ = writeln!(w, "ang_coupl {a} {b}");
        }
        let _ = writeln!(w, "ntor_coupl {}", self.torsion_couplings.len());
        for (a, b) in &self.torsion_couplings {
            let _ = writeln!(w, "tor_coupl {a} {b}");
        }
        let _ = writeln!(w, "nimp_coupl {}", self.improper_couplings.len());
        for (a, b, c) in &self.improper_couplings {
            let _ = writeln!(w, "imp_coupl {a} {b} {c}");
        }
        let _ = writeln!(w, "nqshake {}", self.shake.len());
        for (i, j, d) in &self.shake {
            let _ = writeln!(w, "qshake {i} {j}{}", join(d, |x| h8(*x)));
        }
        let _ = writeln!(w, "noffd {}", self.off_diagonals.len());
        for d in &self.off_diagonals {
            let _ = writeln!(
                w,
                "offd {} {} {} {} {} {}",
                d.i,
                d.j,
                d.k,
                d.l,
                h8(d.a),
                h8(d.mu)
            );
        }
        if let Some(alpha) = &self.alpha_max {
            for row in alpha {
                let _ = writeln!(w, "alpha_max{}", join(row, |x| h8(*x)));
            }
        }
        let width = natyps + nqat;
        for i in 0..nqat {
            for j in 0..width {
                let base = (i * width + j) * self.nstates;
                let _ = writeln!(
                    w,
                    "sc_lookup{}",
                    join(&self.sc_lookup[base..base + self.nstates], |x| h8(*x))
                );
            }
        }
        o
    }
}
