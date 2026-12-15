//! Q's coordinate trajectory (`trj.f90`) and atom masks (`mask.f90`),
//! Q main `ebb00769`.
//!
//! **Masks** (`mask_add`): each `[trajectory_atoms]` row (at most 80
//! characters) is split at blanks and tabs. Keywords (upcased) set filters:
//! `ALL`, `NOT`/`-` (negates the next filter), `RESIDUE`/`RES`/`RESI`
//! (the numbers are residues), `SOLUTE`, `EXCLUDED`/`EXCL`, `RESTRAINED`
//! (shell or excluded), `HEAVY` and `SYBYL name`. The first number starts
//! a range, the second ends it (default: that atom or residue only), and
//! anything after the range is ignored. An unknown word or an invalid range
//! adds nothing. Q quirks kept: the SYBYL name is compared as typed (not
//! upcased) with the upcased type name, so lowercase names never match; a
//! missing SYBYL name still applies the row with an empty name; numbers
//! are read list-directed (`3,` is 3; `/` and nulls keep the default).
//!
//! **File** (`trj_create`, `trj_write`): gfortran unformatted sequential
//! records with `int32` length markers. Header: `CORD` and 20 `int32`
//! (`frames = nsteps / interval`, `steps_before = interval`, `interval`,
//! `nsteps`, `ndegfree` at index 8; the rest 0); then `2 + rows`, the
//! title, the topology file name and the mask rows, each 80 characters;
//! then the atom count. Each frame is three records, the masked x, y and z
//! coordinates as `f32`.
//!
//! **When** (`md_run`): after the update of step `istep` when
//! `mod(istep, interval) == 0` and `istep > 0` (so the positions entering
//! step `istep + 1`), and once more after the loop when
//! `mod(nsteps, interval) == 0`.

use crate::fortran;
use crate::prmfile::upcase;
use crate::topology::Topology;
use std::io::{self, Write};

/// Q's `trj.f90` `MODULE_VERSION`.
const TITLE: &str = "Q DCD trajectory version 6.0.1";
const ROW: usize = 80;

/// Atom properties a mask row can select on.
pub struct MaskAtoms<'a> {
    pub nat_solute: usize,
    pub excl: &'a [bool],
    pub shell: &'a [bool],
    pub heavy: &'a [bool],
    /// 1-based atom type per atom.
    pub iac: &'a [i32],
    /// SYBYL name per atom type.
    pub sybyl: Vec<String>,
    /// 1-based first atom of each residue.
    pub residue_start: Vec<usize>,
}

impl<'a> MaskAtoms<'a> {
    pub fn new(top: &'a Topology, excl: &'a [bool], shell: &'a [bool]) -> MaskAtoms<'a> {
        MaskAtoms {
            nat_solute: top.nat_solute,
            excl,
            shell,
            heavy: &top.heavy,
            iac: &top.iac,
            sybyl: top.atom_types.iter().map(|t| t.sybyl.clone()).collect(),
            residue_start: top.residues.iter().map(|r| r.start as usize).collect(),
        }
    }

    fn natom(&self) -> usize {
        self.heavy.len()
    }
}

/// `mask_type`.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomMask {
    pub mask: Vec<bool>,
    pub included: usize,
}

/// One row's filters (`set`). Each property is matched when it equals
/// either flag; the defaults (`true`, `false`) match everything.
struct Set {
    first: i32,
    last: i32,
    residue_numbering: bool,
    solute: (bool, bool),
    excl: (bool, bool),
    restr: (bool, bool),
    heavy: (bool, bool),
    sybyl: (bool, bool),
    sybylcode: String,
}

/// List-directed read of one integer from a blank-free word. `Ok(None)`
/// keeps the variable unchanged (null value or `/`).
fn list_int(word: &str) -> Result<Option<i32>, ()> {
    let token = word.split([',', '/']).next().unwrap_or("");
    if token.is_empty() {
        return Ok(None);
    }
    let value = match token.split_once('*') {
        Some((count, value)) => {
            if fortran::int(count).map_or(true, |c| c < 1) {
                return Err(());
            }
            if value.is_empty() {
                return Ok(None);
            }
            value
        }
        None => token,
    };
    fortran::int_kind(value, 4).map(Some).map_err(|_| ())
}

/// Fortran `character(len)` assignment: truncate or pad, compared without
/// trailing blanks.
fn chars(s: &str, len: usize) -> String {
    s.chars()
        .take(len)
        .collect::<String>()
        .trim_end()
        .to_string()
}

impl AtomMask {
    pub fn new(natom: usize) -> AtomMask {
        AtomMask {
            mask: vec![false; natom],
            included: 0,
        }
    }

    /// `mask_add`: applies one row and returns the number of atoms added.
    pub fn add(&mut self, atoms: &MaskAtoms, line: &str) -> usize {
        let natom = atoms.natom() as i32;
        let nres = atoms.residue_start.len() as i32;
        let mut s = Set {
            first: 1,
            last: natom,
            residue_numbering: false,
            solute: (true, false),
            excl: (true, false),
            restr: (true, false),
            heavy: (true, false),
            sybyl: (true, false),
            sybylcode: String::new(),
        };
        let mut notflag = false;
        let mut empty = true;
        let line: String = line.chars().take(ROW).collect();
        let mut words = line
            .split([' ', '\t'])
            .filter(|w| !w.is_empty())
            .map(|w| chars(w, ROW));
        while let Some(word) = words.next() {
            let flag = !notflag;
            match upcase(&word).as_str() {
                "ALL" => {
                    notflag = false;
                    empty = false;
                }
                "NOT" | "-" => notflag = true,
                "RESIDUE" | "RES" | "RESI" => {
                    s.residue_numbering = true;
                    notflag = false;
                }
                key @ ("SOLUTE" | "EXCLUDED" | "EXCL" | "RESTRAINED" | "HEAVY") => {
                    let target = match key {
                        "SOLUTE" => &mut s.solute,
                        "RESTRAINED" => &mut s.restr,
                        "HEAVY" => &mut s.heavy,
                        _ => &mut s.excl,
                    };
                    *target = (flag, flag);
                    empty = false;
                    notflag = false;
                }
                "SYBYL" => {
                    s.sybyl = (flag, flag);
                    notflag = false;
                    let Some(name) = words.next() else { break };
                    s.sybylcode = chars(&name, 5);
                    empty = false;
                }
                _ => {
                    match list_int(&word) {
                        Err(()) => {
                            empty = true;
                            break;
                        }
                        Ok(v) => s.first = v.unwrap_or(s.first),
                    }
                    if (s.residue_numbering && (s.first < 1 || s.first > nres))
                        || s.first < 1
                        || s.first > natom
                    {
                        empty = true;
                        break;
                    }
                    empty = false;
                    let Some(word) = words.next() else {
                        s.last = s.first;
                        break;
                    };
                    let last = list_int(&word).map(|v| v.unwrap_or(s.last));
                    match last {
                        Ok(l) => s.last = l,
                        Err(()) => {
                            empty = true;
                            break;
                        }
                    }
                    if (s.residue_numbering && s.last > nres) || s.last < s.first || s.last > natom
                    {
                        empty = true;
                    }
                    break;
                }
            }
        }
        if empty { 0 } else { self.update(atoms, s) }
    }

    /// `update`.
    fn update(&mut self, atoms: &MaskAtoms, mut s: Set) -> usize {
        let natom = atoms.natom();
        if s.residue_numbering {
            let nres = atoms.residue_start.len() as i32;
            let first = atoms.residue_start[s.first as usize - 1] as i32;
            s.last = if s.last == nres {
                natom as i32
            } else {
                atoms.residue_start[s.last as usize] as i32 - 1
            };
            s.first = first;
        }
        let range = s.first.max(1) as usize - 1..(s.last.max(0) as usize).min(natom);
        let mut sybyl = vec![false; natom];
        if s.sybyl.0 == s.sybyl.1 {
            for i in range.clone() {
                let name = &atoms.sybyl[atoms.iac[i] as usize - 1];
                sybyl[i] = upcase(&chars(name, 5)) == s.sybylcode;
            }
        }
        let either = |v: bool, f: (bool, bool)| v == f.0 || v == f.1;
        let mut added = 0;
        for i in range {
            let solute = i < atoms.nat_solute;
            let restrained = atoms.shell[i] || atoms.excl[i];
            if either(solute, s.solute)
                && either(atoms.excl[i], s.excl)
                && either(restrained, s.restr)
                && either(atoms.heavy[i], s.heavy)
                && either(sybyl[i], s.sybyl)
                && !self.mask[i]
            {
                self.mask[i] = true;
                added += 1;
            }
        }
        self.included += added;
        added
    }
}

fn record(out: &mut impl Write, body: &[u8]) -> io::Result<()> {
    let n = i32::try_from(body.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "record too long"))?;
    out.write_all(&n.to_le_bytes())?;
    out.write_all(body)?;
    out.write_all(&n.to_le_bytes())
}

/// Fortran `character(80)`: truncated or blank-padded bytes.
fn row(s: &str) -> Vec<u8> {
    let mut b: Vec<u8> = s.bytes().take(ROW).collect();
    b.resize(ROW, b' ');
    b
}

/// Run parameters stored in the trajectory header (`trj_initialize`).
pub struct Header<'a> {
    pub nsteps: i32,
    pub interval: i32,
    pub ndegfree: i32,
    pub topology: &'a str,
    pub rows: &'a [String],
}

/// An open trajectory (`trj_create` .. `trj_write`).
pub struct Trajectory<W: Write> {
    out: W,
    mask: AtomMask,
}

impl<W: Write> Trajectory<W> {
    /// `trj_create` (write mode): writes the header for `mask`.
    pub fn create(mut out: W, header: &Header, mask: AtomMask) -> io::Result<Trajectory<W>> {
        let mut r1 = Vec::with_capacity(84);
        r1.extend_from_slice(b"CORD");
        let mut ints = [0i32; 20];
        ints[0] = header.nsteps / header.interval;
        ints[1] = header.interval;
        ints[2] = header.interval;
        ints[3] = header.nsteps;
        ints[7] = header.ndegfree;
        for v in ints {
            r1.extend_from_slice(&v.to_le_bytes());
        }
        record(&mut out, &r1)?;
        let mut r2 = (2 + header.rows.len() as i32).to_le_bytes().to_vec();
        r2.extend(row(TITLE));
        r2.extend(row(header.topology));
        for r in header.rows {
            r2.extend(row(r));
        }
        record(&mut out, &r2)?;
        record(&mut out, &(mask.included as i32).to_le_bytes())?;
        Ok(Trajectory { out, mask })
    }

    /// `trj_write`: the masked coordinates as `f32`, one record per axis.
    pub fn write(&mut self, x: &[f64]) -> io::Result<()> {
        for axis in 0..3 {
            let mut body = Vec::with_capacity(4 * self.mask.included);
            for (i, _) in self.mask.mask.iter().enumerate().filter(|(_, m)| **m) {
                body.extend_from_slice(&(x[3 * i + axis] as f32).to_le_bytes());
            }
            record(&mut self.out, &body)?;
        }
        Ok(())
    }

    /// Number of atoms per frame.
    pub fn included(&self) -> usize {
        self.mask.included
    }

    pub fn into_inner(self) -> W {
        self.out
    }
}

/// `trj_commit_mask`: the mask of all stored rows.
pub fn commit_mask(atoms: &MaskAtoms, rows: &[String]) -> AtomMask {
    let mut m = AtomMask::new(atoms.natom());
    for r in rows {
        m.add(atoms, r);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atoms<'a>(flags: &'a [bool], heavy: &'a [bool], iac: &'a [i32]) -> MaskAtoms<'a> {
        MaskAtoms {
            nat_solute: 4,
            excl: flags,
            shell: flags,
            heavy,
            iac,
            sybyl: vec!["C.ar".into(), String::new()],
            residue_start: vec![1, 3, 5],
        }
    }

    #[test]
    fn mask_rows_follow_q() {
        let none = [false; 6];
        let heavy = [true, false, true, false, true, false];
        let iac = [1, 2, 1, 2, 1, 2];
        let a = atoms(&none, &heavy, &iac);
        let count = |row: &str| AtomMask::new(6).add(&a, row);
        assert_eq!(count("all"), 6);
        assert_eq!(count("not solute"), 2);
        assert_eq!(count("heavy residue 2 3"), 2);
        assert_eq!(count("residue 3"), 2);
        assert_eq!(count("residue 4"), 0);
        assert_eq!(count("SYBYL C.AR"), 3);
        // The name is not upcased: lowercase never matches.
        assert_eq!(count("sybyl c.ar"), 0);
        // A missing name still applies the row, matching blank names.
        assert_eq!(count("heavy sybyl"), 0);
        assert_eq!(count("not heavy sybyl"), 3);
        assert_eq!(count("2 1"), 0);
        assert_eq!(count("5 9"), 0);
        assert_eq!(count("2 4 junk"), 3);
        assert_eq!(count("restrained"), 0);
        assert_eq!(count("not restrained 1,"), 1);
        assert_eq!(count("residue"), 0);
    }

    #[test]
    fn list_directed_integers() {
        assert_eq!(list_int("12"), Ok(Some(12)));
        assert_eq!(list_int("12,"), Ok(Some(12)));
        assert_eq!(list_int("/"), Ok(None));
        assert_eq!(list_int("2*7"), Ok(Some(7)));
        assert_eq!(list_int("x"), Err(()));
        assert_eq!(list_int("3.0"), Err(()));
    }
}
