//! Lowering a resolved [`System`] to a Q [`Topology`].
//!
//! Mapping (docs/forcefield-import.md, research brief §3):
//! - `ff_type = 2` (AMBER kernels): periodic torsions, periodic impropers
//!   with multiplicity 2 (`U = fk·(1 + cos(2φ − imp0))`); impropers of any
//!   other multiplicity are written as torsions, which use the same formula;
//! - one torsion record per Fourier term, `paths = 1`;
//! - bonds `½·fk·(r − r0)²` and angles `½·fk·(θ − θ0)²` take `k` directly;
//! - arithmetic LJ (`ivdw_rule = 2`): `R* = 2^(1/6)·σ/2`, `ε`; the 1-4 slot
//!   holds `ε·lj14_scale`; atoms with ε = 0 get R* = 0 (no effect on
//!   energies; lets Q recognise SPC-type water);
//! - exclusions and 1-4 pairs from the bond graph, written explicitly;
//! - trailing three-atom waters (O, H, H) become Q solvent, one molecule and
//!   one charge group each (switching atom O);
//! - solute charge groups are residues, switching atom the heavy atom closest
//!   to the residue centre (qprep makes one group per residue when a library
//!   defines none); in a sphere, groups outside the exclusion radius are
//!   excluded exactly as qprep's `set_cgp` does.

use super::energy::OPENMM_COULOMB;
use super::system::System;
use crate::topology::{
    AngleType, AtomType, Bond, BondType, Boundary, ChargeGroup, Dihedral, ImproperType,
    MAX_NBR_RANGE, Residue, Topology, TorsionType,
};
use std::collections::HashMap;

/// Q's topology module version at `ebb00769` (`topo.f90`).
pub const TOPOLOGY_VERSION: f32 = 6.01;

#[derive(Debug, Clone, PartialEq)]
pub enum BoundaryChoice {
    /// Simulation sphere: centre (Å; `None` = centre of the solute's heavy
    /// atoms) and radius (Å).
    Sphere {
        center: Option<[f64; 3]>,
        radius: f64,
    },
    /// Periodic box: edge lengths (Å; `None` = from the input's CRYST1) and
    /// centre (`None` = half the edges, as for a PDB box starting at 0).
    Periodic {
        lengths: Option<[f64; 3]>,
        center: Option<[f64; 3]>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    pub title: String,
    pub boundary: BoundaryChoice,
    pub coulomb_constant: f64,
    /// Treat trailing waters as Q solvent (default); `false` keeps every
    /// atom in the solute.
    pub solvent: bool,
    pub pdb_file: String,
    pub date: String,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            title: String::new(),
            boundary: BoundaryChoice::Sphere {
                center: None,
                radius: 99.0,
            },
            coulomb_constant: OPENMM_COULOMB,
            solvent: true,
            pdb_file: String::new(),
            date: String::new(),
        }
    }
}

/// Code of a parameter tuple in a deduplicated table (1-based).
struct Table<K, V> {
    index: HashMap<K, i32>,
    values: Vec<V>,
}

impl<K: std::hash::Hash + Eq, V> Table<K, V> {
    fn new() -> Self {
        Table {
            index: HashMap::new(),
            values: Vec::new(),
        }
    }
    fn code(&mut self, key: K, value: impl FnOnce() -> V) -> i32 {
        if let Some(&c) = self.index.get(&key) {
            return c;
        }
        self.values.push(value());
        let c = self.values.len() as i32;
        self.index.insert(key, c);
        c
    }
}

fn bits(v: f64) -> u64 {
    v.to_bits()
}

/// Is residue `r` (atoms `start..end`) a three-atom water O, H, H?
fn is_water(sys: &System, start: usize, end: usize) -> bool {
    end - start == 3
        && sys.atoms[start].element == 8
        && sys.atoms[start + 1].element == 1
        && sys.atoms[start + 2].element == 1
}

/// At most 240 characters (Q reads 256 per header line, key included).
fn header_field(s: &str) -> String {
    s.chars().take(240).collect()
}

pub fn to_topology(sys: &System, opts: &Options) -> Result<Topology, String> {
    let n = sys.atoms.len();
    if n == 0 {
        return Err("empty system".into());
    }
    let res_end = |r: usize| sys.residues.get(r + 1).map_or(n, |x| x.start);
    // Solvent: the trailing block of water residues.
    let mut nres_solute = sys.residues.len();
    if opts.solvent {
        while nres_solute > 0 {
            let r = nres_solute - 1;
            if !is_water(sys, sys.residues[r].start, res_end(r)) {
                break;
            }
            nres_solute -= 1;
        }
    }
    let nat_solute = sys.residues.get(nres_solute).map_or(n, |r| r.start);
    let nwat = sys.residues.len() - nres_solute;

    // Atom types.
    let mut types: Table<(String, u64, u64, u64), AtomType> = Table::new();
    let mut iac = Vec::with_capacity(n);
    let rstar = 2f64.powf(1.0 / 6.0) / 2.0;
    for a in &sys.atoms {
        let r = if a.epsilon == 0.0 {
            0.0
        } else {
            rstar * a.sigma
        };
        let name = if a.type_name.is_empty() {
            super::pdb::element_symbol(a.element).to_string()
        } else {
            a.type_name.clone()
        };
        let key = (name.clone(), bits(a.mass), bits(r), bits(a.epsilon));
        let lj14 = a.epsilon * sys.lj14_scale;
        iac.push(types.code(key, || AtomType {
            mass: a.mass,
            avdw: [r, r, r],
            bvdw: [a.epsilon, a.epsilon, lj14],
            name,
            sybyl: String::new(),
        }));
    }
    let mut atom_types = types.values;
    // Unique, at most 8-character type names.
    let mut used: HashMap<String, usize> = HashMap::new();
    for t in &mut atom_types {
        // OpenMM type names carry a file prefix ("protein-CT", "tip3p-O").
        let short = t.name.rsplit_once('-').map_or(t.name.as_str(), |(_, b)| {
            if b.is_empty() { t.name.as_str() } else { b }
        });
        let base: String = short.chars().take(8).collect();
        let k = used.entry(base.clone()).or_insert(0);
        *k += 1;
        t.name = if *k == 1 {
            base
        } else {
            let suffix = format!("_{k}");
            let keep = 8usize.saturating_sub(suffix.len());
            format!("{}{suffix}", base.chars().take(keep).collect::<String>())
        };
    }

    // Bonds (solute first: atoms are ordered, so sorting by atom keeps it).
    let mut bond_tab: Table<(u64, u64), BondType> = Table::new();
    let mut bonds: Vec<Bond> = sys
        .bonds
        .iter()
        .map(|b| {
            let cod = bond_tab.code((bits(b.k), bits(b.r0)), || BondType {
                fk: b.k,
                bnd0: b.r0,
                sybyl: String::new(),
            });
            Bond {
                i: b.i.min(b.j) as i32 + 1,
                j: b.i.max(b.j) as i32 + 1,
                cod,
            }
        })
        .collect();
    bonds.sort_by_key(|b| (b.i, b.j));
    let solute = |i: i32| (i as usize) <= nat_solute;
    let nbonds_solute = bonds.iter().filter(|b| solute(b.i)).count() as i32;

    let mut ang_tab: Table<(u64, u64), AngleType> = Table::new();
    let mut angles: Vec<crate::topology::Angle> = sys
        .angles
        .iter()
        .map(|a| {
            let cod = ang_tab.code((bits(a.k), bits(a.theta0)), || AngleType {
                fk: a.k,
                ang0: a.theta0,
                ureyfk: 0.0,
                ureyr0: 0.0,
            });
            crate::topology::Angle {
                i: a.i as i32 + 1,
                j: a.j as i32 + 1,
                k: a.k_atom as i32 + 1,
                cod,
            }
        })
        .collect();
    angles.sort_by_key(|a| (!solute(a.j), a.j, a.i, a.k));
    let nangles_solute = angles.iter().filter(|a| solute(a.j)).count() as i32;

    let mut tor_tab: Table<(u32, u32, u32), TorsionType> = Table::new();
    let mut imp_tab: Table<(u32, u32), ImproperType> = Table::new();
    let mut torsions = Vec::new();
    let mut impropers = Vec::new();
    let dih = |a: [usize; 4], cod: i32| Dihedral {
        i: a[0] as i32 + 1,
        j: a[1] as i32 + 1,
        k: a[2] as i32 + 1,
        l: a[3] as i32 + 1,
        cod,
    };
    let mut add_torsion =
        |atoms: [usize; 4], t: &super::system::TorsionTerm| -> Result<(), String> {
            if t.periodicity == 0 {
                return Err(format!("torsion {atoms:?} has periodicity 0"));
            }
            let fk = t.k as f32;
            let rmult = t.periodicity as f32;
            let deltor = t.phase as f32;
            let cod = tor_tab.code((fk.to_bits(), rmult.to_bits(), deltor.to_bits()), || {
                TorsionType {
                    fk,
                    rmult,
                    deltor,
                    paths: 1.0,
                }
            });
            torsions.push(dih(atoms, cod));
            Ok(())
        };
    for t in &sys.propers {
        for term in &t.terms {
            add_torsion(t.atoms, term)?;
        }
    }
    for t in &sys.impropers {
        for term in &t.terms {
            if term.periodicity == 2 {
                let fk = term.k as f32;
                let imp0 = term.phase as f32;
                let cod =
                    imp_tab.code((fk.to_bits(), imp0.to_bits()), || ImproperType { fk, imp0 });
                impropers.push(dih(t.atoms, cod));
            } else {
                add_torsion(t.atoms, term)?;
            }
        }
    }
    let solute_dih = |d: &Dihedral| solute(d.i) && solute(d.j) && solute(d.k) && solute(d.l);
    for list in [&mut torsions, &mut impropers] {
        if list.iter().any(|d| !solute_dih(d)) {
            return Err("torsions in the solvent are not supported".into());
        }
    }
    let ntors_solute = torsions.len() as i32;
    let nimps_solute = impropers.len() as i32;

    // Exclusion and 1-4 lists, solute rows only (Q excludes pairs within a
    // solvent molecule itself).
    let lists = sys.pair_lists();
    let pack = |pairs: &[(usize, usize)]| {
        let mut rows = vec![[false; MAX_NBR_RANGE]; nat_solute];
        let mut long = Vec::new();
        let mut count = 0;
        for &(i, j) in pairs {
            if i >= nat_solute || j >= nat_solute {
                continue;
            }
            let d = j - i;
            if d <= MAX_NBR_RANGE {
                rows[i][d - 1] = true;
                count += 1;
            } else {
                long.push((i as i32 + 1, j as i32 + 1));
            }
        }
        (rows, long, count)
    };
    let (list14, list14long, n14nbrs) = pack(&lists.pairs14);
    let (listex, listexlong, nexnbrs) = pack(&lists.excluded);

    // Residues and molecules.
    let residues: Vec<Residue> = sys
        .residues
        .iter()
        .map(|r| Residue {
            start: r.start as i32 + 1,
            name: r.name.chars().take(4).collect(),
        })
        .collect();
    let mut istart_mol: Vec<i32> = Vec::new();
    for &m in &sys.molecules {
        if m < nat_solute {
            istart_mol.push(m as i32 + 1);
        }
    }
    for r in &sys.residues[nres_solute..] {
        istart_mol.push(r.start as i32 + 1);
    }
    if istart_mol.is_empty() {
        istart_mol.push(1);
    }

    // Boundary and charge groups.
    let heavy = |a: usize| sys.atoms[a].mass >= 4.0;
    let mut groups: Vec<(usize, Vec<usize>, bool)> = Vec::new(); // (switch, atoms, solvent)
    for (r, res) in sys.residues.iter().enumerate() {
        let (s, e) = (res.start, res_end(r));
        if r >= nres_solute {
            groups.push((s, (s..e).collect(), true));
            continue;
        }
        let members: Vec<usize> = (s..e).collect();
        let mut c = [0.0; 3];
        for &a in &members {
            for k in 0..3 {
                c[k] += sys.coords[a][k] / members.len() as f64;
            }
        }
        let d2 = |a: usize| {
            (0..3)
                .map(|k| (sys.coords[a][k] - c[k]).powi(2))
                .sum::<f64>()
        };
        let switch = members
            .iter()
            .copied()
            .filter(|&a| heavy(a))
            .min_by(|&a, &b| d2(a).total_cmp(&d2(b)))
            .unwrap_or(s);
        groups.push((switch, members, false));
    }
    let mut excl = vec![false; n];
    let (boundary, kept): (Boundary, Vec<(usize, Vec<usize>, bool)>) = match &opts.boundary {
        BoundaryChoice::Periodic { lengths, center } => {
            let l = lengths
                .or(sys.box_lengths)
                .ok_or("a periodic boundary needs box lengths (CRYST1 or an option)")?;
            let c = center.unwrap_or([l[0] / 2.0, l[1] / 2.0, l[2] / 2.0]);
            (
                Boundary::Periodic {
                    boxlength: l,
                    boxcenter: c,
                },
                groups,
            )
        }
        BoundaryChoice::Sphere { center, radius } => {
            let c = match center {
                Some(c) => *c,
                None => {
                    let hv: Vec<usize> = (0..nat_solute).filter(|&a| heavy(a)).collect();
                    let hv = if hv.is_empty() { (0..n).collect() } else { hv };
                    let mut c = [0.0; 3];
                    for &a in &hv {
                        for k in 0..3 {
                            c[k] += sys.coords[a][k] / hv.len() as f64;
                        }
                    }
                    c
                }
            };
            let (mut nexats, mut nexwat) = (0, 0);
            let mut kept = Vec::new();
            for g in groups {
                let x = sys.coords[g.0];
                let r2: f64 = (0..3).map(|k| (x[k] - c[k]).powi(2)).sum();
                let inside = r2 < radius * radius || (g.2 && r2 < (radius + 2.0).powi(2));
                if inside {
                    kept.push(g);
                } else {
                    nexats += g.1.len() as i32;
                    if g.2 {
                        nexwat += 1;
                    }
                    for &a in &g.1 {
                        excl[a] = true;
                    }
                }
            }
            (
                Boundary::Sphere {
                    rexcl_o: *radius,
                    rexcl_i: None,
                    rwat: *radius,
                    xpcent: c,
                    xwcent: c,
                    nexats,
                    nexwat,
                    excl: excl.clone(),
                },
                kept,
            )
        }
    };
    let mut charge_groups = Vec::new();
    let mut cgpatom = Vec::new();
    let mut ncgp_solute = 0;
    for (switch, members, solvent) in &kept {
        let first = cgpatom.len() as i32 + 1;
        cgpatom.extend(members.iter().map(|&a| a as i32 + 1));
        charge_groups.push(ChargeGroup {
            iswitch: *switch as i32 + 1,
            first,
            last: cgpatom.len() as i32,
        });
        if !solvent {
            ncgp_solute += 1;
        }
    }

    let solvent_type = if nwat == 0 {
        2
    } else {
        let h = iac[nat_solute + 1] as usize - 1;
        let h2 = iac[nat_solute + 2] as usize - 1;
        let same = sys.residues[nres_solute..]
            .iter()
            .all(|r| (0..3).all(|k| iac[r.start + k] == iac[nat_solute + k]));
        let t = &atom_types[h];
        if !same {
            2
        } else if h == h2 && t.avdw.iter().chain(&t.bvdw).all(|&v| v == 0.0) {
            0
        } else {
            1
        }
    };

    let mut xtop = Vec::with_capacity(3 * n);
    for x in &sys.coords {
        xtop.extend_from_slice(x);
    }
    let heavy_flags = (0..n).map(heavy).collect();
    Ok(Topology {
        version: TOPOLOGY_VERSION,
        // Without a TITLE record Q (and `parse`) take "Q topology file".
        title: if opts.title.is_empty() {
            "Q topology file".into()
        } else {
            opts.title.chars().take(80).collect()
        },
        date: opts.date.clone(),
        pdb_file: header_field(&opts.pdb_file),
        lib_files: String::new(),
        // Q's header fields hold 256 characters including the key: record
        // file names only.
        forcefield: header_field(
            &sys.sources
                .iter()
                .map(|p| {
                    std::path::Path::new(p)
                        .file_name()
                        .map_or(p.clone(), |f| f.to_string_lossy().into_owned())
                })
                .collect::<Vec<_>>()
                .join(";"),
        ),
        prm_file: String::new(),
        ff_type: crate::bonded::FF_AMBER,
        nat_pro: n,
        nat_solute,
        xtop,
        iac,
        bonds,
        nbonds_solute,
        bond_types: bond_tab.values,
        angles,
        nangles_solute,
        angle_types: ang_tab.values,
        torsions,
        ntors_solute,
        torsion_types: tor_tab.values,
        impropers,
        nimps_solute,
        imp_type: 2,
        improper_types: imp_tab.values,
        crg: sys.atoms.iter().map(|a| a.charge as f32).collect(),
        charge_groups,
        ncgp_solute,
        iuse_switch_atom: 1,
        cgpatom,
        ivdw_rule: 2,
        el14_scale: sys.coulomb14_scale,
        coulomb_constant: opts.coulomb_constant,
        atom_types,
        lj2: Vec::new(),
        heavy: heavy_flags,
        n14nbrs,
        list14,
        list14long,
        nexnbrs,
        listex,
        listexlong,
        residues,
        nres_solute: nres_solute as i32,
        istart_mol,
        solvent_type,
        boundary,
    })
}
