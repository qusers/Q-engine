//! Q topology files (`topo.f90::topo_read`, Q main `ebb00769`).
//!
//! The reader follows Q statement by statement, so a file means the same to
//! both programs, including Q's quirks:
//! - library lines are stored in line order; their leading index is ignored;
//! - the charge-count line re-assigns the atom count;
//! - optional trailing counts fall back to defaults when unreadable;
//! - fields Q stores as default `REAL` (charges, torsion and improper
//!   parameters, the version) are `f32` here.
//!
//! Index fields are 1-based as in Q. Q requires version >= 4.15 (qdyn's
//! `require_version`), so the version-3/4 fallbacks in `topo_read` never
//! apply. One deliberate difference: Q treats a read error inside the
//! atom-type-name records as a successful early end of the file; rustFEP
//! rejects such a file.

use crate::fortran::{self, ReadError, ReadResult, Records};
use std::fmt::Write as _;
use std::path::Path;

/// Neighbour bit-list width (`max_nbr_range`).
pub const MAX_NBR_RANGE: usize = 25;
/// Lennard-Jones parameter sets per atom type (`nljtyp`).
pub const NLJTYP: usize = 3;
/// qdyn's minimum topology version.
pub const REQUIRE_VERSION: f32 = 4.15;

const AI: u32 = 4;
const TINY: u32 = 2;
const SHRT: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bond {
    pub i: i32,
    pub j: i32,
    pub cod: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BondType {
    pub fk: f64,
    pub bnd0: f64,
    pub sybyl: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Angle {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub cod: i32,
}

/// Angle parameters with optional Urey–Bradley terms (zero when absent).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AngleType {
    pub fk: f64,
    pub ang0: f64,
    pub ureyfk: f64,
    pub ureyr0: f64,
}

/// Torsion or improper (four atoms and a parameter code).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dihedral {
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub l: i32,
    pub cod: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorsionType {
    pub fk: f32,
    pub rmult: f32,
    pub deltor: f32,
    pub paths: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImproperType {
    pub fk: f32,
    pub imp0: f32,
}

/// Charge group: switching atom and its member range in `cgpatom`
/// (1-based, inclusive).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChargeGroup {
    pub iswitch: i32,
    pub first: i32,
    pub last: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AtomType {
    pub mass: f64,
    pub avdw: [f64; NLJTYP],
    pub bvdw: [f64; NLJTYP],
    pub name: String,
    pub sybyl: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Residue {
    pub start: i32,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Boundary {
    Sphere {
        rexcl_o: f64,
        /// Restrained-shell radius, only stored by version < 5.01 files.
        rexcl_i: Option<f64>,
        rwat: f64,
        xpcent: [f64; 3],
        xwcent: [f64; 3],
        nexats: i32,
        nexwat: i32,
        excl: Vec<bool>,
    },
    Periodic {
        boxlength: [f64; 3],
        boxcenter: [f64; 3],
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Topology {
    pub version: f32,
    pub title: String,
    pub date: String,
    pub pdb_file: String,
    pub lib_files: String,
    pub forcefield: String,
    pub prm_file: String,
    pub ff_type: i32,
    pub nat_pro: usize,
    pub nat_solute: usize,
    pub xtop: Vec<f64>,
    pub iac: Vec<i32>,
    pub bonds: Vec<Bond>,
    pub nbonds_solute: i32,
    pub bond_types: Vec<BondType>,
    pub angles: Vec<Angle>,
    pub nangles_solute: i32,
    pub angle_types: Vec<AngleType>,
    pub torsions: Vec<Dihedral>,
    pub ntors_solute: i32,
    pub torsion_types: Vec<TorsionType>,
    pub impropers: Vec<Dihedral>,
    pub nimps_solute: i32,
    /// 1 harmonic, 2 periodic.
    pub imp_type: i32,
    pub improper_types: Vec<ImproperType>,
    pub crg: Vec<f32>,
    pub charge_groups: Vec<ChargeGroup>,
    pub ncgp_solute: i32,
    pub iuse_switch_atom: i32,
    pub cgpatom: Vec<i32>,
    /// 1 geometric, 2 arithmetic.
    pub ivdw_rule: i32,
    pub el14_scale: f64,
    pub coulomb_constant: f64,
    pub atom_types: Vec<AtomType>,
    pub lj2: Vec<(i32, i32)>,
    pub heavy: Vec<bool>,
    pub n14nbrs: i32,
    /// `list14[atom][d - 1]`: atoms `atom` and `atom + d` are 1-4 neighbours.
    pub list14: Vec<[bool; MAX_NBR_RANGE]>,
    pub list14long: Vec<(i32, i32)>,
    pub nexnbrs: i32,
    pub listex: Vec<[bool; MAX_NBR_RANGE]>,
    pub listexlong: Vec<(i32, i32)>,
    pub residues: Vec<Residue>,
    pub nres_solute: i32,
    pub istart_mol: Vec<i32>,
    /// 0 SPC-type, 1 three-atom, 2 general.
    pub solvent_type: i32,
    pub boundary: Boundary,
}

/// Why a topology was rejected.
#[derive(Debug, Clone, PartialEq)]
pub enum TopologyError {
    Read(ReadError),
    Version(f32),
    Invalid(String),
}

impl std::fmt::Display for TopologyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TopologyError::Read(e) => write!(f, "could not read topology file: {e}"),
            TopologyError::Version(v) => write!(
                f,
                "incompatible topology version {v:.2}; version >= {REQUIRE_VERSION:.2} required"
            ),
            TopologyError::Invalid(m) => write!(f, "invalid topology: {m}"),
        }
    }
}

impl std::error::Error for TopologyError {}

impl From<ReadError> for TopologyError {
    fn from(e: ReadError) -> Self {
        TopologyError::Read(e)
    }
}

fn list_i(r: &mut Records, n: usize, bytes: u32) -> ReadResult<Vec<i32>> {
    r.list_exact(n)?
        .iter()
        .map(|v| fortran::int_kind(v, bytes))
        .collect()
}

fn list_r8(r: &mut Records, n: usize) -> ReadResult<Vec<f64>> {
    r.list_exact(n)?.iter().map(|v| fortran::real8(v)).collect()
}

/// Leading optional integers of one line: as many as Q's iostat-tolerant
/// re-reads succeed for. Returns `None` if all `n` cannot be read.
fn optional_ints(line: &str, n: usize) -> Option<Vec<i64>> {
    let values = Records::single(line).list_exact(n).ok()?;
    values.iter().map(|v| fortran::int(v).ok()).collect()
}

fn usize_count(v: i64, what: &str) -> Result<usize, TopologyError> {
    usize::try_from(v).map_err(|_| TopologyError::Invalid(format!("negative {what} count {v}")))
}

fn bits(r: &mut Records, rows: usize) -> ReadResult<Vec<[bool; MAX_NBR_RANGE]>> {
    let fields = r.fixed_fields(rows * MAX_NBR_RANGE, 1, 0, 80)?;
    let mut out = vec![[false; MAX_NBR_RANGE]; rows];
    for (k, field) in fields.iter().enumerate() {
        out[k / MAX_NBR_RANGE][k % MAX_NBR_RANGE] = fortran::i1(field)? == 1;
    }
    Ok(out)
}

fn pairs(r: &mut Records, n: usize) -> ReadResult<Vec<(i32, i32)>> {
    (0..n)
        .map(|_| list_i(r, 2, AI).map(|v| (v[0], v[1])))
        .collect()
}

/// Read a Q topology from text.
pub fn parse(text: &str) -> Result<Topology, TopologyError> {
    let mut r = Records::new(text);

    // 1. Header.
    let first: String = r.line()?.chars().take(80).collect();
    let mut t_title = first.trim_end().to_string();
    let (mut date, mut pdb_file, mut lib_files, mut forcefield, mut prm_file) = (
        String::new(),
        String::new(),
        String::new(),
        String::new(),
        String::new(),
    );
    let mut ff_type = 1; // FF_GROMOS, Q's default
    let version: f32 = if t_title == "Q topology file" {
        let mut version = None;
        loop {
            let line: String = r.line()?.chars().take(256).collect();
            let key_value = Records::single(&line).list_exact(1)?;
            let key = fortran::chars(&key_value[0], 10);
            let rest_start = line
                .char_indices()
                .nth(key.chars().count())
                .map_or(line.len(), |(k, _)| k);
            let rest = line[rest_start..].trim_start().trim_end().to_string();
            match key.to_ascii_uppercase().as_str() {
                "TITLE" => t_title = rest,
                "DATE" => date = rest,
                "VERSION" => {
                    version = Some(fortran::real4(&Records::single(&rest).list_exact(1)?[0])?)
                }
                "PDB_FILE" => pdb_file = rest,
                "LIB_FILES" => lib_files = rest,
                "FORCEFIELD" => forcefield = rest,
                "FF_TYPE" => {
                    ff_type = fortran::int_kind(&Records::single(&rest).list_exact(1)?[0], 4)?
                }
                "PRM_FILE" => prm_file = rest,
                "END" => break,
                _ => {}
            }
        }
        // Q leaves `version` unchanged when the header has no VERSION key;
        // it is then zero or stale, and rejected below.
        version.unwrap_or(0.0)
    } else {
        2.0
    };
    if version < REQUIRE_VERSION {
        return Err(TopologyError::Version(version));
    }

    // 2. Atom counts.
    let line = r.line()?.to_string();
    let nat_pro0 = fortran::int(&Records::single(&line).list_exact(1)?[0])?;
    let nat_solute = optional_ints(&line, 2).map_or(nat_pro0, |v| v[1]);
    let max_atom = usize_count(nat_pro0, "atom")?;
    let nat_solute = usize_count(nat_solute, "solute atom")?;
    if nat_solute > max_atom {
        return Err(TopologyError::Invalid(
            "more solute atoms than atoms".into(),
        ));
    }

    // 3-4. Coordinates and atom codes.
    let xtop = if max_atom > 0 {
        list_r8(&mut r, 3 * max_atom)?
    } else {
        Vec::new()
    };
    r.skip()?;
    let iac = if max_atom > 0 {
        list_i(&mut r, max_atom, TINY)?
    } else {
        Vec::new()
    };

    // 5. Bonds.
    let line = r.line()?.to_string();
    let nbonds = usize_count(
        fortran::int(&Records::single(&line).list_exact(1)?[0])?,
        "bond",
    )?;
    let nbonds_solute = optional_ints(&line, 2).map_or(nbonds as i64, |v| v[1]) as i32;
    let bonds = if nbonds > 0 {
        let v = r.list_exact(3 * nbonds)?;
        v.chunks(3)
            .map(|c| {
                Ok(Bond {
                    i: fortran::int_kind(&c[0], AI)?,
                    j: fortran::int_kind(&c[1], AI)?,
                    cod: fortran::int_kind(&c[2], SHRT)?,
                })
            })
            .collect::<ReadResult<_>>()?
    } else {
        Vec::new()
    };
    let nbndcod = usize_count(fortran::int(&r.list_exact(1)?[0])?, "bond type")?;
    let mut bond_types = Vec::with_capacity(nbndcod);
    for _ in 0..nbndcod {
        // Q: `read(line, *, end=700, err=700) j, fk, bnd0, sybyl`; a short or
        // malformed line leaves the entry partly undefined. rustFEP requires
        // index, force constant and length; the SYBYL type stays optional.
        let line = r.line()?.to_string();
        let v = Records::single(&line).list_upto(4)?;
        if v.len() < 3 {
            return Err(TopologyError::Invalid(format!(
                "incomplete bond type line {line:?}"
            )));
        }
        fortran::int(&v[0])?;
        bond_types.push(BondType {
            fk: fortran::real8(&v[1])?,
            bnd0: fortran::real8(&v[2])?,
            sybyl: v.get(3).map_or(String::new(), |s| fortran::chars(s, 3)),
        });
    }

    // 6. Angles.
    let line = r.line()?.to_string();
    let nangles = usize_count(
        fortran::int(&Records::single(&line).list_exact(1)?[0])?,
        "angle",
    )?;
    let nangles_solute = optional_ints(&line, 2).map_or(nangles as i64, |v| v[1]) as i32;
    let angles = if nangles > 0 {
        let v = r.list_exact(4 * nangles)?;
        v.chunks(4)
            .map(|c| {
                Ok(Angle {
                    i: fortran::int_kind(&c[0], AI)?,
                    j: fortran::int_kind(&c[1], AI)?,
                    k: fortran::int_kind(&c[2], AI)?,
                    cod: fortran::int_kind(&c[3], SHRT)?,
                })
            })
            .collect::<ReadResult<_>>()?
    } else {
        Vec::new()
    };
    let nangcod = usize_count(fortran::int(&r.list_exact(1)?[0])?, "angle type")?;
    let mut angle_types = Vec::with_capacity(nangcod);
    for _ in 0..nangcod {
        let line = r.line()?.to_string();
        // End of data is accepted (missing Urey-Bradley terms stay zero).
        let v = Records::single(&line).list_upto(5)?;
        if v.len() < 3 {
            return Err(TopologyError::Invalid(format!(
                "incomplete angle type line {line:?}"
            )));
        }
        fortran::int(&v[0])?;
        let get = |k: usize| v.get(k).map_or(Ok(0.0), |x| fortran::real8(x));
        angle_types.push(AngleType {
            fk: get(1)?,
            ang0: get(2)?,
            ureyfk: get(3)?,
            ureyr0: get(4)?,
        });
    }

    // 7. Torsions.
    let (torsions, ntors_solute) = dihedrals(&mut r)?;
    let ntorcod = usize_count(fortran::int(&r.list_exact(1)?[0])?, "torsion type")?;
    let mut torsion_types = Vec::with_capacity(ntorcod);
    for _ in 0..ntorcod {
        let v = r.list_exact(5)?;
        fortran::int(&v[0])?;
        torsion_types.push(TorsionType {
            fk: fortran::real4(&v[1])?,
            rmult: fortran::real4(&v[2])?,
            deltor: fortran::real4(&v[3])?,
            paths: fortran::real4(&v[4])?,
        });
    }

    // 8. Impropers.
    let (impropers, nimps_solute) = dihedrals(&mut r)?;
    // `read(u, *, iostat) nimpcod, imp_type`: without a readable kind (older
    // files), imp_type defaults to 1 (harmonic).
    let v = r.list_exact(2)?;
    let nimpcod = fortran::int(&v[0])?;
    let imp_type = fortran::int_kind(&v[1], 4).unwrap_or(1);
    let nimpcod = usize_count(nimpcod, "improper type")?;
    let mut improper_types = Vec::with_capacity(nimpcod);
    for _ in 0..nimpcod {
        let v = r.list_exact(3)?;
        fortran::int(&v[0])?;
        improper_types.push(ImproperType {
            fk: fortran::real4(&v[1])?,
            imp0: fortran::real4(&v[2])?,
        });
    }

    // 9. Charges. Q re-reads the atom count from this line.
    let line = r.line()?.to_string();
    let nat_pro = match Records::single(&line)
        .list_exact(1)
        .ok()
        .and_then(|v| fortran::int(&v[0]).ok())
    {
        Some(n) => usize_count(n, "charge")?,
        None => max_atom,
    };
    if nat_pro > max_atom {
        return Err(TopologyError::Invalid("more charges than atoms".into()));
    }
    let crg = if nat_pro > 0 {
        r.list_exact(nat_pro)?
            .iter()
            .map(|v| fortran::real4(v))
            .collect::<ReadResult<_>>()?
    } else {
        Vec::new()
    };

    // 10. Charge groups.
    let line = r.line()?.to_string();
    let ncgp = usize_count(
        fortran::int(&Records::single(&line).list_exact(1)?[0])?,
        "charge group",
    )?;
    let ncgp_solute = optional_ints(&line, 2).map_or(ncgp as i64, |v| v[1]) as i32;
    let iuse_switch_atom = optional_ints(&line, 3).map_or(1, |v| v[2]) as i32;
    let mut charge_groups = Vec::with_capacity(ncgp);
    let mut cgpatom = Vec::new();
    for _ in 0..ncgp {
        let v = r.list_exact(2)?;
        let n = usize_count(fortran::int(&v[0])?, "charge group member")?;
        let iswitch = fortran::int_kind(&v[1], AI)?;
        let first = cgpatom.len() as i32 + 1;
        if cgpatom.len() + n > max_atom {
            return Err(TopologyError::Invalid(
                "charge groups exceed the atom count".into(),
            ));
        }
        if n > 0 {
            cgpatom.extend(list_i(&mut r, n, AI)?);
        } else {
            r.skip()?;
        }
        charge_groups.push(ChargeGroup {
            iswitch,
            first,
            last: first + n as i32 - 1,
        });
    }

    // 11. Masses and van der Waals parameters.
    let natyps = usize_count(fortran::int(&r.list_exact(1)?[0])?, "atom type")?;
    let ivdw_rule = fortran::int_kind(&r.list_exact(1)?[0], 4)?;
    let line = r.line()?.to_string();
    let el14_scale = fortran::real8(&Records::single(&line).list_exact(1)?[0])?;
    let coulomb_constant = Records::single(&line)
        .list_exact(2)
        .ok()
        .and_then(|v| fortran::real8(&v[1]).ok())
        .filter(|&c| c > 0.0)
        .unwrap_or(332.0);
    r.skip()?;
    let masses = list_r8(&mut r, natyps)?;
    let mut avdw = [vec![], vec![], vec![]];
    let mut bvdw = [vec![], vec![], vec![]];
    for j in 0..NLJTYP {
        r.skip()?;
        avdw[j] = list_r8(&mut r, natyps)?;
        r.skip()?;
        bvdw[j] = list_r8(&mut r, natyps)?;
    }
    let nlj2 = usize_count(fortran::int(&r.list_exact(1)?[0])?, "LJ type-2 pair")?;
    let lj2 = (0..nlj2)
        .map(|_| list_i(&mut r, 2, TINY).map(|v| (v[0], v[1])))
        .collect::<ReadResult<Vec<_>>>()?;
    let heavy = (0..nat_pro)
        .map(|i| {
            let code = iac[i];
            usize::try_from(code - 1)
                .ok()
                .and_then(|t| masses.get(t))
                .map(|&m| m >= 4.0)
                .ok_or_else(|| {
                    TopologyError::Invalid(format!("atom {} has invalid type {code}", i + 1))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;

    // 12. Neighbour and exclusion lists.
    let n14nbrs = fortran::int_kind(&r.list_exact(1)?[0], 4)?;
    let list14 = if nat_solute > 0 {
        bits(&mut r, nat_solute)?
    } else {
        Vec::new()
    };
    let n14long = usize_count(fortran::int(&r.list_exact(1)?[0])?, "long 1-4")?;
    let list14long = pairs(&mut r, n14long)?;
    let nexnbrs = fortran::int_kind(&r.list_exact(1)?[0], 4)?;
    let listex = if nat_solute > 0 {
        bits(&mut r, nat_solute)?
    } else {
        Vec::new()
    };
    let nexlong = usize_count(fortran::int(&r.list_exact(1)?[0])?, "long exclusion")?;
    let listexlong = pairs(&mut r, nexlong)?;

    // Residues and molecules.
    let mut line = r.line()?.to_string();
    if line.trim().is_empty() {
        line = r.line()?.to_string();
    }
    let nres = usize_count(
        fortran::int(&Records::single(&line).list_exact(1)?[0])?,
        "residue",
    )?;
    let nres_solute = optional_ints(&line, 2).map_or(nres as i64, |v| v[1]) as i32;
    let starts = if nres > 0 {
        list_i(&mut r, nres, 4)?
    } else {
        Vec::new()
    };
    r.skip()?;
    let names = r.fixed_fields(nres, 4, 1, 16)?;
    let residues = starts
        .into_iter()
        .zip(names)
        .map(|(start, name)| Residue {
            start,
            name: name.trim_end().to_string(),
        })
        .collect();
    let nmol = usize_count(fortran::int(&r.list_exact(1)?[0])?, "molecule")?;
    let istart_mol = if nmol > 0 {
        list_i(&mut r, nmol, 4)?
    } else {
        Vec::new()
    };

    // Atom type names and SYBYL types (see the module note on errors here).
    r.skip()?;
    let tac = r.fixed_fields(natyps, 8, 1, 8)?;
    r.skip()?;
    let sybyl = r.fixed_fields(natyps, 5, 1, 13)?;
    let atom_types = (0..natyps)
        .map(|t| AtomType {
            mass: masses[t],
            avdw: [avdw[0][t], avdw[1][t], avdw[2][t]],
            bvdw: [bvdw[0][t], bvdw[1][t], bvdw[2][t]],
            name: tac[t].trim_end().to_string(),
            sybyl: sybyl[t].trim_end().to_string(),
        })
        .collect();

    // Solvent type and boundary (version >= 4).
    let solvent_type = fortran::int_kind(&r.list_exact(1)?[0], 4)?;
    let line = r.line()?.to_string();
    let kind = fortran::chars(&Records::single(&line).list_exact(1)?[0], 10);
    let boundary = if kind == "PBC" {
        let boxlength = list_r8(&mut r, 3)?;
        let boxcenter = list_r8(&mut r, 3)?;
        Boundary::Periodic {
            boxlength: [boxlength[0], boxlength[1], boxlength[2]],
            boxcenter: [boxcenter[0], boxcenter[1], boxcenter[2]],
        }
    } else {
        let (rexcl_o, rexcl_i, rwat) = if version < 5.01 {
            let v = list_r8(&mut Records::single(&line), 3)?;
            (v[0], Some(v[1]), v[2])
        } else {
            let v = list_r8(&mut Records::single(&line), 2)?;
            (v[0], None, v[1])
        };
        let xpcent = list_r8(&mut r, 3)?;
        let xwcent = list_r8(&mut r, 3)?;
        let counts = list_i(&mut r, 2, 4)?;
        let flags = r.fixed_fields(nat_pro, 1, 0, 80)?;
        let excl = flags
            .iter()
            .map(|f| fortran::l1(f))
            .collect::<ReadResult<Vec<_>>>()?;
        Boundary::Sphere {
            rexcl_o,
            rexcl_i,
            rwat,
            xpcent: [xpcent[0], xpcent[1], xpcent[2]],
            xwcent: [xwcent[0], xwcent[1], xwcent[2]],
            nexats: counts[0],
            nexwat: counts[1],
            excl,
        }
    };

    Ok(Topology {
        version,
        title: t_title,
        date,
        pdb_file,
        lib_files,
        forcefield,
        prm_file,
        ff_type,
        nat_pro,
        nat_solute,
        xtop,
        iac,
        bonds,
        nbonds_solute,
        bond_types,
        angles,
        nangles_solute,
        angle_types,
        torsions,
        ntors_solute,
        torsion_types,
        impropers,
        nimps_solute,
        imp_type,
        improper_types,
        crg,
        charge_groups,
        ncgp_solute,
        iuse_switch_atom,
        cgpatom,
        ivdw_rule,
        el14_scale,
        coulomb_constant,
        atom_types,
        lj2,
        heavy,
        n14nbrs,
        list14,
        list14long,
        nexnbrs,
        listex,
        listexlong,
        residues,
        nres_solute,
        istart_mol,
        solvent_type,
        boundary,
    })
}

fn dihedrals(r: &mut Records) -> Result<(Vec<Dihedral>, i32), TopologyError> {
    let line = r.line()?.to_string();
    let n = usize_count(
        fortran::int(&Records::single(&line).list_exact(1)?[0])?,
        "dihedral",
    )?;
    let n_solute = optional_ints(&line, 2).map_or(n as i64, |v| v[1]) as i32;
    let list = if n > 0 {
        let v = r.list_exact(5 * n)?;
        v.chunks(5)
            .map(|c| {
                Ok(Dihedral {
                    i: fortran::int_kind(&c[0], AI)?,
                    j: fortran::int_kind(&c[1], AI)?,
                    k: fortran::int_kind(&c[2], AI)?,
                    l: fortran::int_kind(&c[3], AI)?,
                    cod: fortran::int_kind(&c[4], SHRT)?,
                })
            })
            .collect::<ReadResult<_>>()?
    } else {
        Vec::new()
    };
    Ok((list, n_solute))
}

/// Read a Q topology file.
pub fn read(path: &Path) -> Result<Topology, TopologyError> {
    let text = std::fs::read(path)
        .map_err(|e| TopologyError::Invalid(format!("{}: {e}", path.display())))?;
    parse(&String::from_utf8_lossy(&text))
}

fn h8(v: f64) -> String {
    format!("{:016X}", v.to_bits())
}

fn h4(v: f32) -> String {
    format!("{:08X}", v.to_bits())
}

fn tf(v: bool) -> char {
    if v { 'T' } else { 'F' }
}

impl Topology {
    /// Canonical dump, identical in form to `scripts/reference/reader_dump.f90`.
    pub fn canonical_dump(&self) -> String {
        let mut o = String::new();
        let w = &mut o;
        let _ = writeln!(w, "status ok");
        let _ = writeln!(w, "version {}", h4(self.version));
        for (k, v) in [
            ("title", &self.title),
            ("date", &self.date),
            ("pdb_file", &self.pdb_file),
            ("lib_files", &self.lib_files),
            ("forcefield", &self.forcefield),
            ("prm_file", &self.prm_file),
        ] {
            let _ = writeln!(w, "{k} |{v}|");
        }
        let _ = writeln!(w, "ff_type {}", self.ff_type);
        let _ = writeln!(w, "nat_pro {}", self.nat_pro);
        let _ = writeln!(w, "nat_solute {}", self.nat_solute);
        for &x in &self.xtop[..3 * self.nat_pro] {
            let _ = writeln!(w, "xtop {}", h8(x));
        }
        for &c in &self.iac[..self.nat_pro] {
            let _ = writeln!(w, "iac {c}");
        }
        let _ = writeln!(w, "nbonds {}", self.bonds.len());
        let _ = writeln!(w, "nbonds_solute {}", self.nbonds_solute);
        for b in &self.bonds {
            let _ = writeln!(w, "bnd {} {} {}", b.i, b.j, b.cod);
        }
        let _ = writeln!(w, "nbndcod {}", self.bond_types.len());
        for b in &self.bond_types {
            let _ = writeln!(w, "bondlib {} {} |{}|", h8(b.fk), h8(b.bnd0), b.sybyl);
        }
        let _ = writeln!(w, "nangles {}", self.angles.len());
        let _ = writeln!(w, "nangles_solute {}", self.nangles_solute);
        for a in &self.angles {
            let _ = writeln!(w, "ang {} {} {} {}", a.i, a.j, a.k, a.cod);
        }
        let _ = writeln!(w, "nangcod {}", self.angle_types.len());
        for a in &self.angle_types {
            let _ = writeln!(
                w,
                "anglib {} {} {} {}",
                h8(a.fk),
                h8(a.ang0),
                h8(a.ureyfk),
                h8(a.ureyr0)
            );
        }
        let _ = writeln!(w, "ntors {}", self.torsions.len());
        let _ = writeln!(w, "ntors_solute {}", self.ntors_solute);
        for t in &self.torsions {
            let _ = writeln!(w, "tor {} {} {} {} {}", t.i, t.j, t.k, t.l, t.cod);
        }
        let _ = writeln!(w, "ntorcod {}", self.torsion_types.len());
        for t in &self.torsion_types {
            let _ = writeln!(
                w,
                "torlib {} {} {} {}",
                h4(t.fk),
                h4(t.rmult),
                h4(t.deltor),
                h4(t.paths)
            );
        }
        let _ = writeln!(w, "nimps {}", self.impropers.len());
        let _ = writeln!(w, "nimps_solute {}", self.nimps_solute);
        for t in &self.impropers {
            let _ = writeln!(w, "imp {} {} {} {} {}", t.i, t.j, t.k, t.l, t.cod);
        }
        let _ = writeln!(w, "nimpcod {}", self.improper_types.len());
        let _ = writeln!(w, "imp_type {}", self.imp_type);
        for t in &self.improper_types {
            let _ = writeln!(w, "implib {} {}", h4(t.fk), h4(t.imp0));
        }
        for &c in &self.crg {
            let _ = writeln!(w, "crg {}", h4(c));
        }
        let _ = writeln!(w, "ncgp {}", self.charge_groups.len());
        let _ = writeln!(w, "ncgp_solute {}", self.ncgp_solute);
        let _ = writeln!(w, "iuse_switch_atom {}", self.iuse_switch_atom);
        for g in &self.charge_groups {
            let _ = writeln!(w, "cgp {} {} {}", g.iswitch, g.first, g.last);
        }
        let last = self
            .charge_groups
            .iter()
            .map(|g| g.last)
            .max()
            .unwrap_or(0)
            .max(0) as usize;
        for &a in &self.cgpatom[..last] {
            let _ = writeln!(w, "cgpatom {a}");
        }
        let _ = writeln!(w, "natyps {}", self.atom_types.len());
        let _ = writeln!(w, "ivdw_rule {}", self.ivdw_rule);
        let _ = writeln!(w, "el14_scale {}", h8(self.el14_scale));
        let _ = writeln!(w, "coulomb_constant {}", h8(self.coulomb_constant));
        for t in &self.atom_types {
            let _ = writeln!(
                w,
                "iaclib {} {} {} {} {} {} {}",
                h8(t.mass),
                h8(t.avdw[0]),
                h8(t.avdw[1]),
                h8(t.avdw[2]),
                h8(t.bvdw[0]),
                h8(t.bvdw[1]),
                h8(t.bvdw[2])
            );
        }
        let _ = writeln!(w, "nlj2 {}", self.lj2.len());
        for (i, j) in &self.lj2 {
            let _ = writeln!(w, "lj2 {i} {j}");
        }
        for &h in &self.heavy {
            let _ = writeln!(w, "heavy {}", tf(h));
        }
        let row = |b: &[bool; MAX_NBR_RANGE]| b.iter().map(|&x| tf(x)).collect::<String>();
        let _ = writeln!(w, "n14nbrs {}", self.n14nbrs);
        for b in &self.list14 {
            let _ = writeln!(w, "list14 {}", row(b));
        }
        let _ = writeln!(w, "n14long {}", self.list14long.len());
        for (i, j) in &self.list14long {
            let _ = writeln!(w, "list14long {i} {j}");
        }
        let _ = writeln!(w, "nexnbrs {}", self.nexnbrs);
        for b in &self.listex {
            let _ = writeln!(w, "listex {}", row(b));
        }
        let _ = writeln!(w, "nexlong {}", self.listexlong.len());
        for (i, j) in &self.listexlong {
            let _ = writeln!(w, "listexlong {i} {j}");
        }
        let _ = writeln!(w, "nres {}", self.residues.len());
        let _ = writeln!(w, "nres_solute {}", self.nres_solute);
        for r in &self.residues {
            let _ = writeln!(w, "res {} |{}|", r.start, r.name);
        }
        let _ = writeln!(w, "nmol {}", self.istart_mol.len());
        for m in &self.istart_mol {
            let _ = writeln!(w, "istart_mol {m}");
        }
        for t in &self.atom_types {
            let _ = writeln!(w, "atom_type |{}| |{}|", t.name, t.sybyl);
        }
        let _ = writeln!(w, "solvent_type {}", self.solvent_type);
        match &self.boundary {
            Boundary::Periodic {
                boxlength,
                boxcenter,
            } => {
                let _ = writeln!(w, "use_pbc T");
                let _ = writeln!(
                    w,
                    "boxlength {} {} {}",
                    h8(boxlength[0]),
                    h8(boxlength[1]),
                    h8(boxlength[2])
                );
                let _ = writeln!(
                    w,
                    "boxcenter {} {} {}",
                    h8(boxcenter[0]),
                    h8(boxcenter[1]),
                    h8(boxcenter[2])
                );
            }
            Boundary::Sphere {
                rexcl_o,
                rexcl_i,
                rwat,
                xpcent,
                xwcent,
                nexats,
                nexwat,
                excl,
            } => {
                let _ = writeln!(w, "use_pbc F");
                let _ = writeln!(w, "rexcl_o {}", h8(*rexcl_o));
                if let Some(r) = rexcl_i {
                    let _ = writeln!(w, "rexcl_i {}", h8(*r));
                }
                let _ = writeln!(w, "rwat {}", h8(*rwat));
                let _ = writeln!(
                    w,
                    "xpcent {} {} {}",
                    h8(xpcent[0]),
                    h8(xpcent[1]),
                    h8(xpcent[2])
                );
                let _ = writeln!(
                    w,
                    "xwcent {} {} {}",
                    h8(xwcent[0]),
                    h8(xwcent[1]),
                    h8(xwcent[2])
                );
                let _ = writeln!(w, "nexats {nexats}");
                let _ = writeln!(w, "nexwat {nexwat}");
                for &e in &excl[..self.nat_pro] {
                    let _ = writeln!(w, "excl {}", tf(e));
                }
            }
        }
        o
    }
}

/// Real in round-trip form for list-directed reads (`1.5`, `-2e-7`).
fn r8(v: f64) -> String {
    let s = format!("{v:?}");
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
        s
    } else {
        format!("{s}.0")
    }
}

fn r4(v: f32) -> String {
    r8_text(format!("{v:?}"))
}

fn r8_text(s: String) -> String {
    if s.contains('.') || s.contains('e') {
        s
    } else {
        format!("{s}.0")
    }
}

/// `items` joined by spaces, `per` per line.
fn rows<T>(out: &mut String, items: &[T], per: usize, f: impl Fn(&T) -> String) {
    for chunk in items.chunks(per) {
        let line: Vec<String> = chunk.iter().map(&f).collect();
        let _ = writeln!(out, "{}", line.join(" "));
    }
}

/// Fixed-width fields (`n` characters, `sep` blanks after each), `per` per line.
fn fixed_rows(out: &mut String, items: &[String], width: usize, sep: usize, per: usize) {
    for chunk in items.chunks(per) {
        let mut line = String::new();
        for s in chunk {
            let s: String = s.chars().take(width).collect();
            let _ = write!(line, "{s:<width$}{:sep$}", "");
        }
        let _ = writeln!(out, "{}", line.trim_end());
    }
}

fn bit_rows(out: &mut String, list: &[[bool; MAX_NBR_RANGE]]) {
    let bits: Vec<char> = list
        .iter()
        .flat_map(|row| row.iter().map(|&b| if b { '1' } else { '0' }))
        .collect();
    for chunk in bits.chunks(80) {
        let _ = writeln!(out, "{}", chunk.iter().collect::<String>());
    }
}

impl Topology {
    /// Q topology text in the layout of `topo.f90::topo_save` (Q main
    /// `ebb00769`, version line 6.01 there; this writes `self.version`).
    /// Real numbers are written in round-trip precision instead of qprep's
    /// rounded fixed formats; Q reads these records list-directed, so the
    /// file means the same to Q and [`parse`] returns `self` unchanged.
    /// Fixed-format records (bit lists, names, exclusion flags) keep Q's
    /// widths.
    pub fn write(&self) -> String {
        let mut o = String::new();
        let w = &mut o;
        let _ = writeln!(w, "Q topology file");
        let hdr = |w: &mut String, k: &str, v: &str| {
            let _ = writeln!(w, "{k:<11}{v}");
        };
        if !self.title.is_empty() {
            hdr(w, "TITLE", &self.title);
        }
        hdr(w, "DATE", &self.date);
        hdr(w, "VERSION", &format!("{:5.2}", self.version));
        if !self.pdb_file.is_empty() {
            hdr(w, "PDB_FILE", &self.pdb_file);
        }
        if !self.lib_files.is_empty() {
            hdr(w, "LIB_FILES", &self.lib_files);
        }
        if !self.forcefield.is_empty() {
            hdr(w, "FORCEFIELD", &self.forcefield);
        }
        hdr(w, "FF_TYPE", &self.ff_type.to_string());
        hdr(w, "PRM_FILE", &self.prm_file);
        hdr(w, "END", "of header");
        let n = self.nat_pro;
        let _ = writeln!(
            w,
            "{n:8}{:8} = Total no. of atoms, no. of solute atoms. Coordinates: (2*3 per line)",
            self.nat_solute
        );
        rows(w, &self.xtop[..3 * n], 6, |&x| r8(x));
        let _ = writeln!(w, "{n:8} = No. of integer atom codes. iac's: ");
        rows(w, &self.iac[..n], 16, |c| c.to_string());
        let _ = writeln!(
            w,
            "{:8}{:8} = No. of bonds, no. of solute bonds. i - j - icode: (5 per line)",
            self.bonds.len(),
            self.nbonds_solute
        );
        rows(w, &self.bonds, 5, |b| format!("{} {} {}", b.i, b.j, b.cod));
        let _ = writeln!(
            w,
            "{:8} = No. of bond codes. Parameters: ",
            self.bond_types.len()
        );
        for (k, b) in self.bond_types.iter().enumerate() {
            let sybyl = if b.sybyl.is_empty() {
                String::new()
            } else {
                format!(" {}", b.sybyl)
            };
            let _ = writeln!(w, "{} {} {}{sybyl}", k + 1, r8(b.fk), r8(b.bnd0));
        }
        let _ = writeln!(
            w,
            "{:8}{:8} = No. of angles, no. of solute angles. i - j - k - icode: (3 per line)",
            self.angles.len(),
            self.nangles_solute
        );
        rows(w, &self.angles, 3, |a| {
            format!("{} {} {} {}", a.i, a.j, a.k, a.cod)
        });
        let _ = writeln!(
            w,
            "{:8} = No. of angle codes. Parameters:",
            self.angle_types.len()
        );
        for (k, a) in self.angle_types.iter().enumerate() {
            let _ = writeln!(
                w,
                "{} {} {} {} {}",
                k + 1,
                r8(a.fk),
                r8(a.ang0),
                r8(a.ureyfk),
                r8(a.ureyr0)
            );
        }
        let dihedral = |d: &Dihedral| format!("{} {} {} {} {}", d.i, d.j, d.k, d.l, d.cod);
        let _ = writeln!(
            w,
            "{:8}{:8} = No. of torsions, solute torsions. i - j - k - l - icode: (2 per line)",
            self.torsions.len(),
            self.ntors_solute
        );
        rows(w, &self.torsions, 2, dihedral);
        let _ = writeln!(
            w,
            "{:8} = No. of torsion codes. Parameters:",
            self.torsion_types.len()
        );
        for (k, t) in self.torsion_types.iter().enumerate() {
            let _ = writeln!(
                w,
                "{} {} {} {} {}",
                k + 1,
                r4(t.fk),
                r4(t.rmult),
                r4(t.deltor),
                r4(t.paths)
            );
        }
        let _ = writeln!(
            w,
            "{:8}{:8} = No. of impropers, solute impr. i - j - k - l - icode: (2 per line)",
            self.impropers.len(),
            self.nimps_solute
        );
        rows(w, &self.impropers, 2, dihedral);
        let _ = writeln!(
            w,
            "{:8}{:8} = No. of improper codes, type (1=harmonic,2=periodic). Parameters:",
            self.improper_types.len(),
            self.imp_type
        );
        for (k, t) in self.improper_types.iter().enumerate() {
            let _ = writeln!(w, "{} {} {}", k + 1, r4(t.fk), r4(t.imp0));
        }
        let _ = writeln!(w, "{n:8} = No. of atomic charges");
        rows(w, &self.crg[..n], 10, |&c| r4(c));
        let _ = writeln!(
            w,
            "{:8}{:8}{:8} = No. of charge groups, no of solvent cgps, switch atoms flag. nat_cgp, iswitch / atom list: ",
            self.charge_groups.len(),
            self.ncgp_solute,
            self.iuse_switch_atom
        );
        for g in &self.charge_groups {
            let members = &self.cgpatom[(g.first - 1) as usize..g.last as usize];
            let _ = writeln!(w, "{} {}", members.len(), g.iswitch);
            if members.is_empty() {
                let _ = writeln!(w);
            }
            rows(w, members, 13, |a| a.to_string());
        }
        let nt = self.atom_types.len();
        let _ = writeln!(w, "{nt:8} = No. of atom types");
        let _ = writeln!(
            w,
            "{:8} = vdW combination rule (1 = Geom. / 2 = Arit.)",
            self.ivdw_rule
        );
        let _ = writeln!(
            w,
            "{} {} = Electrostatic 1-4 scaling factor and  Coulomb constant",
            r8(self.el14_scale),
            r8(self.coulomb_constant)
        );
        let _ = writeln!(w, "Masses: ");
        rows(w, &self.atom_types, 10, |t| r8(t.mass));
        let labels = if self.ivdw_rule == 1 {
            ["sqrt (Aii)", "sqrt (Bii)"]
        } else {
            ["R*", "epsilon"]
        };
        for (j, kind) in ["normal", "polar", "1-4"].iter().enumerate() {
            let _ = writeln!(w, "{} {kind}:", labels[0]);
            rows(w, &self.atom_types, 8, |t| r8(t.avdw[j]));
            let _ = writeln!(w, "{} {kind}:", labels[1]);
            rows(w, &self.atom_types, 8, |t| r8(t.bvdw[j]));
        }
        let _ = writeln!(
            w,
            "{:8} = No. of type-2 vdW interactions. pairs: ",
            self.lj2.len()
        );
        for (a, b) in &self.lj2 {
            let _ = writeln!(w, "{a} {b}");
        }
        let ns = self.nat_solute;
        let _ = writeln!(
            w,
            "{:8} = No. of 1-4 neighbours. nborlist (range=max_nbr_range): ",
            self.n14nbrs
        );
        bit_rows(w, &self.list14[..ns]);
        let _ = writeln!(
            w,
            "{:8} = No. of long 1-4 nbrs (>max_nbr_range). pairlist: ",
            self.list14long.len()
        );
        for (a, b) in &self.list14long {
            let _ = writeln!(w, "{a} {b}");
        }
        let _ = writeln!(
            w,
            "{:8} = No. of exclusions. exclusion list (range=max_nbr_range): ",
            self.nexnbrs
        );
        bit_rows(w, &self.listex[..ns]);
        let _ = writeln!(
            w,
            "{:8} = No. of long exclusions (>max_nbr_range). pairlist: ",
            self.listexlong.len()
        );
        for (a, b) in &self.listexlong {
            let _ = writeln!(w, "{a} {b}");
        }
        let nres = self.residues.len();
        if (self.nres_solute as usize) < nres {
            let _ = writeln!(
                w,
                "{nres:8}{:8} = No. of residues, No of solute residues. start atoms: ",
                self.nres_solute
            );
        } else {
            let _ = writeln!(w, "{nres:8} = No. of residues. start atoms: ");
        }
        rows(w, &self.residues, 13, |r| r.start.to_string());
        let _ = writeln!(w, "Sequence: ");
        let names: Vec<String> = self.residues.iter().map(|r| r.name.clone()).collect();
        fixed_rows(w, &names, 4, 1, 16);
        let _ = writeln!(
            w,
            "{:8} = No. of separate molecules. start atoms:",
            self.istart_mol.len()
        );
        rows(w, &self.istart_mol, 13, |m| m.to_string());
        let _ = writeln!(w, "{nt:8} = No. of atom types:");
        let tac: Vec<String> = self.atom_types.iter().map(|t| t.name.clone()).collect();
        fixed_rows(w, &tac, 8, 1, 8);
        let _ = writeln!(w, "{nt:8} = No. of SYBYL atom types:");
        let syb: Vec<String> = self.atom_types.iter().map(|t| t.sybyl.clone()).collect();
        fixed_rows(w, &syb, 5, 1, 13);
        let _ = writeln!(
            w,
            "{:8} = solvent type (0=SPC,1=3-atom,2=general)",
            self.solvent_type
        );
        match &self.boundary {
            Boundary::Periodic {
                boxlength,
                boxcenter,
            } => {
                let _ = writeln!(w, "{:>8} = kind of boundary", "PBC");
                let _ = writeln!(
                    w,
                    "{} {} {} = Size of box, x y z",
                    r8(boxlength[0]),
                    r8(boxlength[1]),
                    r8(boxlength[2])
                );
                let _ = writeln!(
                    w,
                    "{} {} {} = Center coordinate of box",
                    r8(boxcenter[0]),
                    r8(boxcenter[1]),
                    r8(boxcenter[2])
                );
            }
            Boundary::Sphere {
                rexcl_o,
                rexcl_i,
                rwat,
                xpcent,
                xwcent,
                nexats,
                nexwat,
                excl,
            } => {
                match rexcl_i {
                    Some(ri) => {
                        let _ = writeln!(
                            w,
                            "{} {} {} = Exclusion, solvent radii",
                            r8(*rexcl_o),
                            r8(*ri),
                            r8(*rwat)
                        );
                    }
                    None => {
                        let _ = writeln!(
                            w,
                            "{} {} = Exclusion, solvent radii",
                            r8(*rexcl_o),
                            r8(*rwat)
                        );
                    }
                }
                let v3 = |v: &[f64; 3]| format!("{} {} {}", r8(v[0]), r8(v[1]), r8(v[2]));
                let _ = writeln!(w, "{} = Solute center", v3(xpcent));
                let _ = writeln!(w, "{} = Solvent center", v3(xwcent));
                let _ = writeln!(
                    w,
                    "{nexats:8}{nexwat:8} = No. of excluded atoms (incl. water), no. of excluded waters"
                );
                let flags: Vec<char> = excl[..n].iter().map(|&b| tf(b)).collect();
                for chunk in flags.chunks(80) {
                    let _ = writeln!(w, "{}", chunk.iter().collect::<String>());
                }
            }
        }
        o
    }
}
