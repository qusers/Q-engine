//! Q–Q and Q–ordinary nonbonded pairs (`md.f90`: `make_qconn`,
//! `nbqqlist`, `nbqplist`, `nonbond_qq`, `nonbon2_qq`, their
//! library-charge variants, `nonbond_qp`, `nonbond_qp_qvdw`,
//! `nonbon2_qp`; simulation sphere), Q main `ebb00769`.
//!
//! Q-specific behaviour reproduced exactly:
//! - **Connectivity.** `qconn` holds the bond distance (1 = self, up to 4)
//!   from each Q atom, per state. It is built from the solute bonds not
//!   redefined by the FEP file, plus that state's Q bonds, and special
//!   exclusions set it to 0. Pairs at distance ≥ 4 are in the Q–Q list,
//!   ordinary atoms within three bonds of a Q atom included; distance 4
//!   means 1-4 (LJ code 3).
//! - **Q–ordinary list.** Groups are selected by the switching atom's
//!   distance from the sphere centre (`rcq`). Atoms within three bonds of
//!   any Q atom are skipped, and 1-4 status comes from state 1 only.
//! - **Charge products.** `nonbond_qq` multiplies charges in f64 (`real(8)`
//!   locals); the Q–ordinary kernels multiply default `REAL` charges in f32.
//! - **Soft-core.** For a Q atom paired with an ordinary atom in the Q–Q
//!   list, the lookup column is `natyps + jq` with `jq = 0`, i.e. the last
//!   topology atom type's column, not the partner's type.
//! - **Arithmetic rule.** `get_fep` takes `sqrt` of Q-type epsilons for LJ
//!   sets 1 and 3 only.

use std::cell::RefCell;

use crate::fep::Fep;
use crate::md::RestScale;
use crate::nonbonded::{AtomParams, SolutePairs, mixed_lj};
use crate::par::{Buffers, Rows, Update};
use crate::pbc::PbcBox;
use crate::topology::{Boundary, Topology};

/// A Q–Q list entry (`nbqq`): Q atom, partner atom, partner Q index if
/// any, LJ code and electrostatic scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QQPair {
    pub iq: usize,
    pub j: usize,
    pub jq: Option<usize>,
    pub ljcod: u8,
    pub el_scale: f64,
}

/// A Q–ordinary list entry (`nbqp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QPPair {
    pub iq: usize,
    pub j: usize,
    pub ljcod: u8,
    pub qljcod: u8,
    /// Periodic box: index of the group's reference atom (`nbqp_cgp`).
    pub cgp: usize,
}

/// Per-state Q nonbonded energies (`EQ%qq`, `EQ%qp`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct QEnergies {
    pub qq_el: f64,
    pub qq_vdw: f64,
    pub qp_el: f64,
    pub qp_vdw: f64,
}

/// Precomputed flat SoA tables for active Q atoms in one FEP state
/// (either hardcore `sc == 0` or softcore `sc > 0`).
#[derive(Debug, Clone, Default)]
struct FastQpGroup {
    /// Atom indices `i` (length `n`).
    atoms: Vec<usize>,
    /// Scaled FEP charges `f32` (length `n`).
    crg: Vec<f32>,
    /// Transposed flat SoA LJ tables, row `tj` is `[tj * n .. (tj + 1) * n]`.
    lj_a: Vec<f64>,
    lj_b: Vec<f64>,
    /// Softcore lookup values (`natyps * n` for softcore, empty for hardcore).
    lj_sc: Vec<f64>,
}

/// Thread-local scratch buffers reused across `QPairs::qp_energy_fast` calls
/// to avoid per-block heap allocations.
#[derive(Default)]
struct QpScratch {
    qx: Vec<f64>,
    qy: Vec<f64>,
    qz: Vec<f64>,
    dqx: Vec<f64>,
    dqy: Vec<f64>,
    dqz: Vec<f64>,
    /// `(hc_start, hc_len, sc_start, sc_len)` per state.
    ranges: Vec<(usize, usize, usize, usize)>,
    el: Vec<f64>,
    vdw: Vec<f64>,
}

thread_local! {
    static QP_SCRATCH: RefCell<QpScratch> = RefCell::new(QpScratch::default());
}

/// One active Q atom in a given FEP state for the fast-mode SPC/TIP3P Q–water
/// kernel (water hydrogens have zero LJ).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ActiveQw {
    pub(crate) i: usize,
    pub(crate) crg: f32,
    pub(crate) a_o: f64,
    pub(crate) b_o: f64,
    pub(crate) sc_o: f64,
}

#[derive(Debug, Clone)]
pub struct QPairs {
    pub nstates: usize,
    pub iqseq: Vec<usize>,
    /// Scaled FEP charges `[q][state]`, default `REAL`.
    pub qcrg: Vec<Vec<f32>>,
    pub qvdw_flag: bool,
    /// 0-based Q atom type per `[q][state]`.
    pub qiac: Vec<Vec<usize>>,
    pub qavdw: Vec<[f64; 3]>,
    pub qbvdw: Vec<[f64; 3]>,
    pub sc_lookup: Vec<f64>,
    pub natyps: usize,
    pub lib_charges: bool,
    /// `qconn[(state * nat_solute + atom) * nqat + q]`.
    pub qconn: Vec<u8>,
    pub nat_solute: usize,
    pub qq: Vec<Vec<QQPair>>,
    xpcent: [f64; 3],
    // Q type in states with change_atoms, topology type otherwise.
    qstate: Vec<AtomParams>,
    // Q–ordinary and Q–Q LJ coefficients by ordered types and code.
    qlj: Vec<[f64; 2]>,
    pub(crate) qq_lj: Vec<[f64; 2]>,
    // Three solvent sites per Q atom and state. Each stores both LJ
    // factors and Q's corresponding soft-core lookup value.
    water: Vec<[[f64; 3]; 3]>,
    // Fast-mode pre-classified active Q-atom tables (skipping dummy states
    // where crg == 0 and a == b == 0, and splitting hardcore vs softcore).
    pub(crate) has_q14: Vec<bool>,
    fast_qp_hc: Vec<FastQpGroup>,
    fast_qp_sc: Vec<FastQpGroup>,
    pub(crate) fast_qw_hc: Vec<Vec<ActiveQw>>,
    pub(crate) fast_qw_sc: Vec<Vec<ActiveQw>>,
    pub(crate) fast_qw_spc: bool,
    /// STANDARD soft-core: Q-solute entries of the Q-Q list read
    /// `sc_lookup` at the partner's type (Q branch `26befc72`) instead of
    /// column `natyps` (Q main).
    pub qsolute_atom_type: bool,
    /// Nonlinear soft-core (Gapsys, Beutler); set by `System` with the λ.
    pub nonlinear: Option<Box<crate::softcore::Nonlinear>>,
}

impl QPairs {
    /// `sp` supplies the scaled charges, atom types and LJ tables shared
    /// with the solute pairs.
    pub fn new(top: &Topology, fep: &Fep, sp: &SolutePairs) -> QPairs {
        let nstates = fep.nstates;
        let nqat = fep.iqseq.len();
        let iqseq: Vec<usize> = fep.iqseq.iter().map(|&a| a as usize - 1).collect();
        let scale = top.coulomb_constant.sqrt();
        let geometric = top.ivdw_rule == 1;
        let qbvdw = fep
            .atom_types
            .iter()
            .map(|t| {
                if geometric || !fep.qvdw_flag {
                    t.bvdw
                } else {
                    [t.bvdw[0].sqrt(), t.bvdw[1], t.bvdw[2].sqrt()]
                }
            })
            .collect();
        let ns = top.nat_solute;
        let mut iqatom = vec![None; top.nat_pro];
        for (q, &a) in iqseq.iter().enumerate() {
            iqatom[a] = Some(q);
        }

        // Solute bonds as at make_qconn: FEP-redefined bonds have code 0.
        let mut bonds: Vec<(usize, usize, i32)> = top.bonds[..top.nbonds_solute as usize]
            .iter()
            .map(|b| (b.i as usize - 1, b.j as usize - 1, b.cod))
            .collect();
        for b in &mut bonds {
            for t in &fep.bonds {
                let (i, j) = (t.atoms[0] as usize - 1, t.atoms[1] as usize - 1);
                if (b.0 == i && b.1 == j) || (b.0 == j && b.1 == i) {
                    b.2 = 0;
                }
            }
        }
        let mut qconn = vec![9u8; nstates * ns * nqat];
        let at = |s: usize, a: usize, q: usize| (s * ns + a) * nqat + q;
        for (q, &a) in iqseq.iter().enumerate() {
            for s in 0..nstates {
                qconn[at(s, a, q)] = 1;
            }
        }
        for (q, &origin) in iqseq.iter().enumerate() {
            for s in 0..nstates {
                find_bonded(&mut qconn, &bonds, fep, s, origin, 1, &|a| at(s, a, q));
            }
        }
        for (i, j, flags) in &fep.excluded_pairs {
            let (i, j) = (*i as usize - 1, *j as usize - 1);
            for (a, b) in [(i, j), (j, i)] {
                if let Some(q) = iqatom[a] {
                    for s in 0..nstates {
                        if flags[s] {
                            qconn[at(s, b, q)] = 0;
                        }
                    }
                }
            }
        }

        let soft = |a: usize, b: usize| {
            fep.soft_pairs.iter().any(|&(p, r)| {
                let (p, r) = (p as usize - 1, r as usize - 1);
                (a == p && b == r) || (b == p && a == r)
            })
        };
        let el_scale = |a: usize, b: usize, s: usize| {
            fep.el_scale
                .iter()
                .find(|(p, r, _)| {
                    let (p, r) = (*p as usize - 1, *r as usize - 1);
                    (a == p && b == r) || (a == r && b == p)
                })
                .map_or(1.0, |(_, _, v)| v[s])
        };
        let mut qq = vec![Vec::new(); nstates];
        for iq in 0..nqat.saturating_sub(1) {
            for jq in iq + 1..nqat {
                let j = iqseq[jq];
                for s in 0..nstates {
                    let c = qconn[at(s, j, iq)];
                    if c > 3 {
                        let ljcod = if c == 4 {
                            3
                        } else if !fep.qvdw_flag {
                            sp.ljcod[sp.iac[iqseq[iq]]][sp.iac[j]]
                        } else if soft(iq, jq) {
                            2
                        } else {
                            1
                        };
                        qq[s].push(QQPair {
                            iq,
                            j,
                            jq: Some(jq),
                            ljcod,
                            el_scale: el_scale(iq, jq, s),
                        });
                    }
                }
            }
        }
        for j in 0..ns {
            if iqatom[j].is_some() {
                continue;
            }
            let near = (0..nstates).any(|s| (0..nqat).any(|q| qconn[at(s, j, q)] <= 3));
            if near {
                for iq in 0..nqat {
                    for s in 0..nstates {
                        let c = qconn[at(s, j, iq)];
                        if c >= 4 {
                            let ljcod = if c == 4 {
                                3
                            } else if fep.qvdw_flag {
                                1
                            } else {
                                sp.ljcod[sp.iac[iqseq[iq]]][sp.iac[j]]
                            };
                            qq[s].push(QQPair {
                                iq,
                                j,
                                jq: None,
                                ljcod,
                                el_scale: 1.0,
                            });
                        }
                    }
                }
            }
        }
        let xpcent = match &top.boundary {
            Boundary::Sphere { xpcent, .. } => *xpcent,
            Boundary::Periodic { .. } => [0.0; 3],
        };
        let mut qp = QPairs {
            qsolute_atom_type: fep.softcore_qsolute_atom_type,
            nonlinear: None,
            qstate: Vec::new(),
            qlj: Vec::new(),
            qq_lj: Vec::new(),
            water: Vec::new(),
            has_q14: vec![false; ns],
            fast_qp_hc: vec![FastQpGroup::default(); nstates],
            fast_qp_sc: vec![FastQpGroup::default(); nstates],
            fast_qw_hc: vec![Vec::new(); nstates],
            fast_qw_sc: vec![Vec::new(); nstates],
            fast_qw_spc: true,
            nstates,
            qcrg: fep
                .qcrg
                .iter()
                .map(|row| row.iter().map(|&c| (f64::from(c) * scale) as f32).collect())
                .collect(),
            qvdw_flag: fep.qvdw_flag,
            qiac: fep
                .qiac
                .iter()
                .map(|row| row.iter().map(|&t| t as usize - 1).collect())
                .collect(),
            qavdw: fep.atom_types.iter().map(|t| t.avdw).collect(),
            qbvdw,
            sc_lookup: fep.qdyn_sc_lookup(top),
            natyps: top.atom_types.len(),
            lib_charges: fep.qq_use_library_charges,
            qconn,
            nat_solute: ns,
            qq,
            iqseq,
            xpcent,
        };
        for (iq, &i) in qp.iqseq.iter().enumerate() {
            for s in 0..nstates {
                let typ = if qp.qvdw_flag {
                    qp.qiac[iq][s] as u32
                } else {
                    sp.atoms[i].typ
                };
                qp.qstate.push(AtomParams {
                    crg: qp.qcrg[iq][s],
                    typ,
                });
            }
        }
        if qp.qvdw_flag {
            let has_qq = qp.qq.iter().flatten().any(|p| p.jq.is_some());
            for qt in 0..qp.qavdw.len() {
                for tj in 0..qp.natyps {
                    for lj in 0..3 {
                        let col = if lj == 1 { 0 } else { lj };
                        qp.qlj.push(mixed_lj(
                            geometric,
                            qp.qavdw[qt][col],
                            sp.avdw[tj][lj],
                            qp.qbvdw[qt][col],
                            sp.bvdw[tj][lj],
                        ));
                    }
                }
                if has_qq {
                    for qu in 0..qp.qavdw.len() {
                        for lj in 0..3 {
                            // Q–Q code 2 is exponential even for the arithmetic rule.
                            qp.qq_lj.push(mixed_lj(
                                geometric || lj == 1,
                                qp.qavdw[qt][lj],
                                qp.qavdw[qu][lj],
                                qp.qbvdw[qt][lj],
                                qp.qbvdw[qu][lj],
                            ));
                        }
                    }
                }
            }
        }
        if top.nat_pro >= ns + 3 {
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                let ti = sp.atoms[i].typ;
                for s in 0..nstates {
                    let state = qp.state(iq, s);
                    let water = std::array::from_fn(|site| {
                        let tj = sp.atoms[ns + site].typ;
                        let code = sp.ljcod[tj as usize][ti as usize];
                        // Water LJ codes are 1 or 2. Both select Q column 1.
                        let ([a, b], sc) = if qp.qvdw_flag {
                            (qp.q_lj(state.typ, tj, code), qp.sc(iq, tj as usize, s))
                        } else {
                            (sp.mixed(ti, tj, code), 0.0)
                        };
                        [a, b, sc]
                    });
                    qp.water.push(water);
                }
            }
        }
        // Pre-classify solute 1-4 membership and active Q-atom tables for fast mode.
        for j in 0..ns {
            qp.has_q14[j] = (0..nqat).any(|iq| qp.qconn(0, j, iq) == 4);
        }
        let natyps = qp.natyps;
        let mut raw_lj: Vec<[f64; 3]> = Vec::new();
        for s in 0..nstates {
            let mut hc_entries: Vec<(usize, f32, usize)> = Vec::new();
            let mut sc_entries: Vec<(usize, f32, usize)> = Vec::new();
            for (iq, &i) in qp.iqseq.iter().enumerate() {
                let state = qp.state(iq, s);
                let ti = sp.atoms[i].typ as usize;
                let mut any_lj = false;
                let mut any_sc = false;
                let base = raw_lj.len();
                for tj in 0..natyps {
                    let code = sp.ljcod[tj][ti];
                    let ([a, b], sc) = if qp.qvdw_flag {
                        (qp.q_lj(state.typ, tj as u32, code), qp.sc(iq, tj, s))
                    } else {
                        (sp.mixed(state.typ, tj as u32, code), 0.0)
                    };
                    if a != 0.0 || b != 0.0 {
                        any_lj = true;
                        if sc != 0.0 {
                            any_sc = true;
                        }
                    }
                    raw_lj.push([a, b, sc]);
                }
                if state.crg == 0.0 && !any_lj {
                    raw_lj.truncate(base);
                } else if any_sc {
                    sc_entries.push((i, state.crg, base));
                } else {
                    hc_entries.push((i, state.crg, base));
                }
                if top.nat_pro >= ns + 3 {
                    let w = qp.water_params(iq, s);
                    let [a_o, b_o, sc_o] = w[0];
                    let [a_h, b_h, _] = w[1];
                    if a_h != 0.0 || b_h != 0.0 {
                        qp.fast_qw_spc = false;
                    }
                    if state.crg != 0.0 || a_o != 0.0 || b_o != 0.0 || a_h != 0.0 || b_h != 0.0 {
                        let entry = ActiveQw {
                            i,
                            crg: state.crg,
                            a_o,
                            b_o,
                            sc_o,
                        };
                        if qp.qvdw_flag && (a_o != 0.0 || b_o != 0.0) && sc_o != 0.0 {
                            qp.fast_qw_sc[s].push(entry);
                        } else {
                            qp.fast_qw_hc[s].push(entry);
                        }
                    }
                }
            }

            let n_hc = hc_entries.len();
            let mut hc = FastQpGroup {
                atoms: Vec::with_capacity(n_hc),
                crg: Vec::with_capacity(n_hc),
                lj_a: Vec::with_capacity(natyps * n_hc),
                lj_b: Vec::with_capacity(natyps * n_hc),
                lj_sc: Vec::new(),
            };
            for &(i, crg, _) in &hc_entries {
                hc.atoms.push(i);
                hc.crg.push(crg);
            }
            for tj in 0..natyps {
                for &(_, _, base) in &hc_entries {
                    let [a, b, _] = raw_lj[base + tj];
                    hc.lj_a.push(a);
                    hc.lj_b.push(b);
                }
            }
            qp.fast_qp_hc[s] = hc;

            let n_sc = sc_entries.len();
            let mut sc = FastQpGroup {
                atoms: Vec::with_capacity(n_sc),
                crg: Vec::with_capacity(n_sc),
                lj_a: Vec::with_capacity(natyps * n_sc),
                lj_b: Vec::with_capacity(natyps * n_sc),
                lj_sc: Vec::with_capacity(natyps * n_sc),
            };
            for &(i, crg, _) in &sc_entries {
                sc.atoms.push(i);
                sc.crg.push(crg);
            }
            for tj in 0..natyps {
                for &(_, _, base) in &sc_entries {
                    let [a, b, scv] = raw_lj[base + tj];
                    sc.lj_a.push(a);
                    sc.lj_b.push(b);
                    sc.lj_sc.push(scv);
                }
            }
            qp.fast_qp_sc[s] = sc;
        }
        qp
    }

    #[inline]
    pub(crate) fn state(&self, iq: usize, s: usize) -> AtomParams {
        self.qstate[iq * self.nstates + s]
    }

    #[inline]
    pub(crate) fn water_params(&self, iq: usize, s: usize) -> &[[f64; 3]; 3] {
        &self.water[iq * self.nstates + s]
    }

    #[inline]
    pub(crate) fn q_lj(&self, qt: u32, tj: u32, code: u8) -> [f64; 2] {
        self.qlj[(qt as usize * self.natyps + tj as usize) * 3 + usize::from(code - 1)]
    }

    fn qconn(&self, s: usize, a: usize, q: usize) -> u8 {
        self.qconn[(s * self.nat_solute + a) * self.iqseq.len() + q]
    }

    pub(crate) fn sc(&self, q: usize, column: usize, s: usize) -> f64 {
        let width = self.natyps + self.iqseq.len();
        self.sc_lookup[(q * width + column) * self.nstates + s]
    }

    /// `nbqplist` (sphere, switching atoms: the group's switching atom is
    /// tested) or `nbqplis2` (without: any group atom within `rcq`), with
    /// cut-off `rcq` around the solute centre.
    pub fn qp_list(&self, sp: &SolutePairs, x: &[f64], rcq: f64) -> Vec<QPPair> {
        self.qp_list_pbc(sp, x, rcq, None).0
    }

    /// `nbqplist`/`nbqplis2`, or in a box `nbqplist_box`/`nbqplis2_box`:
    /// distances to the Q switching atom (minimum image) instead of the
    /// sphere centre, no excluded atoms, and each group's reference atom
    /// (switching atom, or first atom within `rcq`) for the kernel shift.
    pub fn qp_list_pbc(
        &self,
        sp: &SolutePairs,
        x: &[f64],
        rcq: f64,
        pbc: Option<(&PbcBox, usize)>,
    ) -> (Vec<QPPair>, Vec<usize>) {
        let mut out = Vec::new();
        let mut refs = Vec::new();
        let nqat = self.iqseq.len();
        if nqat == 0 {
            return (out, refs);
        }
        let rcut2 = rcq * rcq;
        for (s, members) in &sp.groups[..sp.ncgp_solute] {
            if pbc.is_none() && sp.excl[*s] {
                continue;
            }
            let r2 = |a: usize| {
                if let Some((b0, qs)) = pbc {
                    return b0.d2(x, a, qs);
                }
                let c = &x[3 * a..3 * a + 3];
                let (dx, dy, dz) = (
                    c[0] - self.xpcent[0],
                    c[1] - self.xpcent[1],
                    c[2] - self.xpcent[2],
                );
                dx * dx + dy * dy + dz * dz
            };
            let reference = if sp.switch_atoms {
                // nbqplist: `if (r2 > rcut2) cycle` (NaN stays inside).
                (r2(*s) <= rcut2 || r2(*s).is_nan()).then_some(*s)
            } else {
                // nbqplis2: first group atom with r2 <= rcut2.
                members.iter().copied().find(|&a| r2(a) <= rcut2)
            };
            let Some(reference) = reference else {
                continue;
            };
            refs.push(reference);
            let cgp = refs.len() - 1;
            for &i in members {
                if (0..self.nstates).any(|st| (0..nqat).any(|q| self.qconn(st, i, q) <= 3)) {
                    continue;
                }
                for iq in 0..nqat {
                    let mut ljcod = sp.ljcod[sp.iac[i]][sp.iac[self.iqseq[iq]]];
                    if self.qconn(0, i, iq) == 4 {
                        ljcod = 3;
                    }
                    let qljcod = if ljcod == 2 { 1 } else { ljcod };
                    out.push(QPPair {
                        iq,
                        j: i,
                        ljcod,
                        qljcod,
                        cgp,
                    });
                }
            }
        }
        (out, refs)
    }

    /// Coverage diagnostic of [`Self::qp_energy_fast`] over a whole list:
    /// `None` if the fast kernel delegates the call entirely (nonlinear
    /// soft-core, geometric rule), else the numbers of full non-1-4 runs it
    /// evaluates itself and of runs it hands to [`Self::qp_energy`] (1-4
    /// partners, partial runs). Block boundaries can split more runs.
    pub(crate) fn fast_qp_runs(&self, sp: &SolutePairs, list: &[QPPair]) -> Option<(usize, usize)> {
        let nonlinear_fast = self.nonlinear.as_ref().is_some_and(|nl| !nl.general);
        if !nonlinear_fast && (self.nonlinear.is_some() || sp.geometric) {
            return None;
        }
        let nqat = self.iqseq.len();
        let (mut fast, mut fallback) = (0, 0);
        let mut idx = 0;
        while idx < list.len() {
            let j = list[idx].j;
            if idx + nqat <= list.len()
                && list[idx].iq == 0
                && list[idx + nqat - 1].j == j
                && list[idx + nqat - 1].iq == nqat - 1
                && !self.has_q14[j]
                && (!nonlinear_fast || self.nonlinear.as_ref().unwrap().fast_qp_type_ok(sp.iac[j]))
            {
                fast += 1;
                idx += nqat;
            } else {
                fallback += 1;
                while idx < list.len() && list[idx].j == j {
                    idx += 1;
                }
            }
        }
        Some((fast, fallback))
    }

    /// Fast-mode arithmetic sphere Q–ordinary kernel: for each full non-1-4
    /// solute-atom `j`-run (99%+ of `qp_list`), skips reading `QPPair` entries
    /// and loops directly over the pre-classified active hardcore/softcore Q
    /// atoms per state in unit-stride flat SoA layout (zero dummy evaluations,
    /// shared reciprocal `1 / (rr * (rr^3 + sc))` on softcore atoms so each
    /// pair needs only one division and one square root, reused thread-local
    /// scratch buffers, `x[j]` and `d[j]` held in registers). Partial or 1-4
    /// runs fall back to [`Self::qp_energy`].
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energy_fast(
        &self,
        sp: &SolutePairs,
        list: &[QPPair],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        if let Some(nl) = &self.nonlinear
            && !nl.general
            && eq.len() >= self.nstates
        {
            return nl.qp_energy_fast(self, sp, list, &self.has_q14, lambdas, x, d, eq);
        }
        if self.nonlinear.is_some() || sp.geometric || eq.len() < self.nstates {
            return self.qp_energy(sp, list, None, lambdas, x, d, eq);
        }
        let nqat = self.iqseq.len();
        if nqat == 0 || list.is_empty() {
            return;
        }
        let x_chunks = x.as_chunks::<3>().0;
        let d_chunks = d.as_chunks_mut::<3>().0;
        let ns = self.nstates;
        #[cfg(target_arch = "x86_64")]
        let avx = std::arch::is_x86_feature_detected!("avx");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;

        QP_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let s_buf = &mut *scratch;
            s_buf.qx.clear();
            s_buf.qy.clear();
            s_buf.qz.clear();
            s_buf.ranges.clear();
            s_buf.el.resize(ns, 0.0);
            s_buf.vdw.resize(ns, 0.0);
            for s in 0..ns {
                s_buf.el[s] = eq[s].qp_el;
                s_buf.vdw[s] = eq[s].qp_vdw;
                let hc_start = s_buf.qx.len();
                for &i in &self.fast_qp_hc[s].atoms {
                    let xi = x_chunks[i];
                    s_buf.qx.push(xi[0]);
                    s_buf.qy.push(xi[1]);
                    s_buf.qz.push(xi[2]);
                }
                let hc_len = s_buf.qx.len() - hc_start;
                let sc_start = s_buf.qx.len();
                for &i in &self.fast_qp_sc[s].atoms {
                    let xi = x_chunks[i];
                    s_buf.qx.push(xi[0]);
                    s_buf.qy.push(xi[1]);
                    s_buf.qz.push(xi[2]);
                }
                let sc_len = s_buf.qx.len() - sc_start;
                s_buf.ranges.push((hc_start, hc_len, sc_start, sc_len));
            }
            let total = s_buf.qx.len();
            s_buf.dqx.resize(total, 0.0);
            s_buf.dqy.resize(total, 0.0);
            s_buf.dqz.resize(total, 0.0);
            s_buf.dqx[..total].fill(0.0);
            s_buf.dqy[..total].fill(0.0);
            s_buf.dqz[..total].fill(0.0);

            let qx_all = &s_buf.qx[..total];
            let qy_all = &s_buf.qy[..total];
            let qz_all = &s_buf.qz[..total];
            let dqx_all = &mut s_buf.dqx[..total];
            let dqy_all = &mut s_buf.dqy[..total];
            let dqz_all = &mut s_buf.dqz[..total];
            let ranges = &s_buf.ranges[..ns];
            let el_acc = &mut s_buf.el[..ns];
            let vdw_acc = &mut s_buf.vdw[..ns];

            let mut idx = 0;
            while idx < list.len() {
                let j = list[idx].j;
                // Fast path: full standard run `iq = 0..nqat` for solute atom `j` with no 1-4.
                if idx + nqat <= list.len()
                    && list[idx].iq == 0
                    && list[idx + nqat - 1].j == j
                    && list[idx + nqat - 1].iq == nqat - 1
                    && !self.has_q14[j]
                {
                    let xj = x_chunks[j];
                    let pj = sp.atoms[j];
                    let tj = pj.typ as usize;
                    let cj = pj.crg;
                    let mut djx = 0.0;
                    let mut djy = 0.0;
                    let mut djz = 0.0;

                    for s in 0..ns {
                        let lam = lambdas[s];
                        let (hc_start, hc_len, sc_start, sc_len) = ranges[s];
                        let mut els = el_acc[s];
                        let mut vdws = vdw_acc[s];

                        // Hardcore active Q atoms (sc == 0, unit-stride flat SoA).
                        if hc_len > 0 {
                            let hc = &self.fast_qp_hc[s];
                            let row = tj * hc_len..(tj + 1) * hc_len;
                            let r = hc_start..hc_start + hc_len;
                            let qx = &qx_all[r.clone()];
                            let qy = &qy_all[r.clone()];
                            let qz = &qz_all[r.clone()];
                            let crg = &hc.crg[..hc_len];
                            let a_row = &hc.lj_a[row.clone()];
                            let b_row = &hc.lj_b[row];
                            let dqx = &mut dqx_all[r.clone()];
                            let dqy = &mut dqy_all[r.clone()];
                            let dqz = &mut dqz_all[r];

                            let seg = QpSeg {
                                qx,
                                qy,
                                qz,
                                crg,
                                a: a_row,
                                b: b_row,
                                sc: None,
                            };
                            let (e, v, f) = qp_segment(avx, xj, cj, lam, &seg, dqx, dqy, dqz);
                            els += e;
                            vdws += v;
                            djx += f[0];
                            djy += f[1];
                            djz += f[2];
                        }

                        // Softcore active Q atoms (sc > 0, unit-stride flat SoA,
                        // shared reciprocal `1 / (rr * (rr^3 + sc))`).
                        if sc_len > 0 {
                            let sc = &self.fast_qp_sc[s];
                            let row = tj * sc_len..(tj + 1) * sc_len;
                            let r = sc_start..sc_start + sc_len;
                            let qx = &qx_all[r.clone()];
                            let qy = &qy_all[r.clone()];
                            let qz = &qz_all[r.clone()];
                            let crg = &sc.crg[..sc_len];
                            let a_row = &sc.lj_a[row.clone()];
                            let b_row = &sc.lj_b[row.clone()];
                            let sc_row = &sc.lj_sc[row];
                            let dqx = &mut dqx_all[r.clone()];
                            let dqy = &mut dqy_all[r.clone()];
                            let dqz = &mut dqz_all[r];

                            let seg = QpSeg {
                                qx,
                                qy,
                                qz,
                                crg,
                                a: a_row,
                                b: b_row,
                                sc: Some(sc_row),
                            };
                            let (e, v, f) = qp_segment(avx, xj, cj, lam, &seg, dqx, dqy, dqz);
                            els += e;
                            vdws += v;
                            djx += f[0];
                            djy += f[1];
                            djz += f[2];
                        }

                        el_acc[s] = els;
                        vdw_acc[s] = vdws;
                    }
                    d_chunks[j][0] += djx;
                    d_chunks[j][1] += djy;
                    d_chunks[j][2] += djz;
                    idx += nqat;
                } else {
                    // Fallback for partial block-boundary runs or solute atoms with 1-4 Q pairs.
                    let mut end = idx + 1;
                    while end < list.len() && list[end].j == j {
                        end += 1;
                    }
                    for s in 0..ns {
                        eq[s].qp_el = el_acc[s];
                        eq[s].qp_vdw = vdw_acc[s];
                    }
                    self.qp_energy(
                        sp,
                        &list[idx..end],
                        None,
                        lambdas,
                        x,
                        d_chunks.as_flattened_mut(),
                        eq,
                    );
                    for s in 0..ns {
                        el_acc[s] = eq[s].qp_el;
                        vdw_acc[s] = eq[s].qp_vdw;
                    }
                    idx = end;
                }
            }
            for s in 0..ns {
                let (hc_start, hc_len, sc_start, sc_len) = ranges[s];
                for (p, &i) in self.fast_qp_hc[s].atoms.iter().enumerate() {
                    let k = hc_start + p;
                    d_chunks[i][0] += dqx_all[k];
                    d_chunks[i][1] += dqy_all[k];
                    d_chunks[i][2] += dqz_all[k];
                }
                debug_assert_eq!(hc_len, self.fast_qp_hc[s].atoms.len());
                for (p, &i) in self.fast_qp_sc[s].atoms.iter().enumerate() {
                    let k = sc_start + p;
                    d_chunks[i][0] += dqx_all[k];
                    d_chunks[i][1] += dqy_all[k];
                    d_chunks[i][2] += dqz_all[k];
                }
                debug_assert_eq!(sc_len, self.fast_qp_sc[s].atoms.len());
                eq[s].qp_el = el_acc[s];
                eq[s].qp_vdw = vdw_acc[s];
            }
        });
    }

    /// Energy-only fast-mode linear Q–ordinary evaluation across all `nb`
    /// parallel blocks: hoists Q-atom SoA packing once per step and skips all
    /// gradient calculations and writes while preserving exact bit-identical
    /// per-block summation order with [`Self::qp_energy_fast`].
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energies_only_fast_blocks(
        &self,
        sp: &SolutePairs,
        full_list: &[QPPair],
        nb: usize,
        lambdas: &[f64],
        x: &[f64],
        eq: &mut [QEnergies],
    ) {
        #[cfg(target_arch = "x86_64")]
        let avx = std::arch::is_x86_feature_detected!("avx");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        if avx || self.nonlinear.is_some() || sp.geometric || eq.len() < self.nstates {
            let mut scratch_d = vec![0.0; x.len()];
            let ns = self.nstates;
            for k in 0..nb {
                let mut o_q = vec![QEnergies::default(); ns];
                let range = crate::par::block_range(full_list.len(), k);
                self.qp_energy_fast(sp, &full_list[range], lambdas, x, &mut scratch_d, &mut o_q);
                for s in 0..ns {
                    eq[s].qp_el += o_q[s].qp_el;
                    eq[s].qp_vdw += o_q[s].qp_vdw;
                }
            }
            return;
        }
        let nqat = self.iqseq.len();
        if nqat == 0 || full_list.is_empty() {
            return;
        }
        let x_chunks = x.as_chunks::<3>().0;
        let ns = self.nstates;
        let mut fallback_d = Vec::new();
        QP_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let s_buf = &mut *scratch;
            s_buf.qx.clear();
            s_buf.qy.clear();
            s_buf.qz.clear();
            s_buf.ranges.clear();
            for s in 0..ns {
                let hc_start = s_buf.qx.len();
                for &i in &self.fast_qp_hc[s].atoms {
                    let xi = x_chunks[i];
                    s_buf.qx.push(xi[0]);
                    s_buf.qy.push(xi[1]);
                    s_buf.qz.push(xi[2]);
                }
                let hc_len = s_buf.qx.len() - hc_start;
                let sc_start = s_buf.qx.len();
                for &i in &self.fast_qp_sc[s].atoms {
                    let xi = x_chunks[i];
                    s_buf.qx.push(xi[0]);
                    s_buf.qy.push(xi[1]);
                    s_buf.qz.push(xi[2]);
                }
                let sc_len = s_buf.qx.len() - sc_start;
                s_buf.ranges.push((hc_start, hc_len, sc_start, sc_len));
            }
            let total = s_buf.qx.len();
            let qx_all = &s_buf.qx[..total];
            let qy_all = &s_buf.qy[..total];
            let qz_all = &s_buf.qz[..total];
            let ranges = &s_buf.ranges[..ns];

            for k in 0..nb {
                let list = &full_list[crate::par::block_range(full_list.len(), k)];
                if list.is_empty() {
                    continue;
                }
                let mut el_acc = [0.0f64; 2];
                let mut vdw_acc = [0.0f64; 2];
                debug_assert!(ns <= 2);
                let mut idx = 0;
                while idx < list.len() {
                    let j = list[idx].j;
                    if idx + nqat <= list.len()
                        && list[idx].iq == 0
                        && list[idx + nqat - 1].j == j
                        && list[idx + nqat - 1].iq == nqat - 1
                        && !self.has_q14[j]
                    {
                        let xj = x_chunks[j];
                        let pj = sp.atoms[j];
                        let tj = pj.typ as usize;
                        let cj = pj.crg;
                        for s in 0..ns {
                            let (hc_start, hc_len, sc_start, sc_len) = ranges[s];
                            let mut els = el_acc[s];
                            let mut vdws = vdw_acc[s];
                            if hc_len > 0 {
                                let hc = &self.fast_qp_hc[s];
                                let row = tj * hc_len..(tj + 1) * hc_len;
                                let r = hc_start..hc_start + hc_len;
                                let (e, v) = qp_segment_energy_only(
                                    xj,
                                    cj,
                                    &qx_all[r.clone()],
                                    &qy_all[r.clone()],
                                    &qz_all[r],
                                    &hc.crg[..hc_len],
                                    &hc.lj_a[row.clone()],
                                    &hc.lj_b[row],
                                    None,
                                );
                                els += e;
                                vdws += v;
                            }
                            if sc_len > 0 {
                                let sc = &self.fast_qp_sc[s];
                                let row = tj * sc_len..(tj + 1) * sc_len;
                                let r = sc_start..sc_start + sc_len;
                                let (e, v) = qp_segment_energy_only(
                                    xj,
                                    cj,
                                    &qx_all[r.clone()],
                                    &qy_all[r.clone()],
                                    &qz_all[r],
                                    &sc.crg[..sc_len],
                                    &sc.lj_a[row.clone()],
                                    &sc.lj_b[row.clone()],
                                    Some(&sc.lj_sc[row]),
                                );
                                els += e;
                                vdws += v;
                            }
                            el_acc[s] = els;
                            vdw_acc[s] = vdws;
                        }
                        idx += nqat;
                    } else {
                        let mut end = idx + 1;
                        while end < list.len() && list[end].j == j {
                            end += 1;
                        }
                        if fallback_d.len() < x.len() {
                            fallback_d.resize(x.len(), 0.0);
                        }
                        let mut o_q = [QEnergies::default(); 2];
                        for s in 0..ns {
                            o_q[s].qp_el = el_acc[s];
                            o_q[s].qp_vdw = vdw_acc[s];
                        }
                        self.qp_energy(
                            sp,
                            &list[idx..end],
                            None,
                            lambdas,
                            x,
                            &mut fallback_d,
                            &mut o_q[..ns],
                        );
                        for s in 0..ns {
                            el_acc[s] = o_q[s].qp_el;
                            vdw_acc[s] = o_q[s].qp_vdw;
                        }
                        idx = end;
                    }
                }
                for s in 0..ns {
                    eq[s].qp_el += el_acc[s];
                    eq[s].qp_vdw += vdw_acc[s];
                }
            }
        });
    }

    /// REST2-aware [`Self::qp_energy_fast`]: scales Q–P forces by `rest_half`
    /// while leaving per-state energies raw.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qp_energy_fast_rest(
        &self,
        sp: &SolutePairs,
        list: &[QPPair],
        lambdas: &[f64],
        rest_half: f64,
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        if rest_half == 1.0 {
            return self.qp_energy_fast(sp, list, lambdas, x, d, eq);
        }
        if let Some(nl) = &self.nonlinear {
            if !nl.general && eq.len() >= self.nstates {
                nl.qp_energy_fast_rest(self, sp, list, &self.has_q14, lambdas, rest_half, x, d, eq);
            } else {
                nl.qp_energy_rest(self, sp, list, lambdas, rest_half, x, d, eq);
            }
            return;
        }
        let eff: Vec<f64> = lambdas.iter().map(|&l| l * rest_half).collect();
        self.qp_energy_fast(sp, list, &eff, x, d, eq);
    }

    /// Q–ordinary kernel for the topology's rule (`nonbond_qp`,
    /// `nonbond_qp_qvdw` or `nonbon2_qp`), accumulating into `eq`.
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energy(
        &self,
        sp: &SolutePairs,
        list: &[QPPair],
        shifts: Option<&[[f64; 3]]>,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        if let Some(nl) = &self.nonlinear {
            assert!(shifts.is_none(), "nonlinear softcore is sphere-only");
            return nl.qp_energy(self, sp, list, lambdas, x, d, eq);
        }
        // Kernel variant (rule and Q-atom LJ) and box shift fixed per call.
        const GEO_LIB: u8 = 0;
        const GEO_Q: u8 = 1;
        const ARITH: u8 = 2;
        let variant = if sp.geometric && !self.qvdw_flag {
            GEO_LIB
        } else if sp.geometric {
            GEO_Q
        } else {
            ARITH
        };
        match (variant, shifts) {
            (GEO_LIB, None) => self.qp_at::<GEO_LIB, false>(sp, list, &[], lambdas, x, d, eq),
            (GEO_LIB, Some(sh)) => self.qp_at::<GEO_LIB, true>(sp, list, sh, lambdas, x, d, eq),
            (GEO_Q, None) => self.qp_at::<GEO_Q, false>(sp, list, &[], lambdas, x, d, eq),
            (GEO_Q, Some(sh)) => self.qp_at::<GEO_Q, true>(sp, list, sh, lambdas, x, d, eq),
            (_, None) => self.qp_at::<ARITH, false>(sp, list, &[], lambdas, x, d, eq),
            (_, Some(sh)) => self.qp_at::<ARITH, true>(sp, list, sh, lambdas, x, d, eq),
        }
    }

    /// REST2-aware [`Self::qp_energy`]: scales Q–P forces by `rest_half`
    /// while keeping returned per-state energies raw.
    #[allow(clippy::too_many_arguments)]
    pub fn qp_energy_rest(
        &self,
        sp: &SolutePairs,
        list: &[QPPair],
        shifts: Option<&[[f64; 3]]>,
        lambdas: &[f64],
        rest_half: f64,
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        if rest_half == 1.0 {
            return self.qp_energy(sp, list, shifts, lambdas, x, d, eq);
        }
        if let Some(nl) = &self.nonlinear {
            assert!(shifts.is_none(), "nonlinear softcore is sphere-only");
            return nl.qp_energy_rest(self, sp, list, lambdas, rest_half, x, d, eq);
        }
        let eff: Vec<f64> = lambdas.iter().map(|&l| l * rest_half).collect();
        self.qp_energy(sp, list, shifts, &eff, x, d, eq);
    }

    /// One Q-ordinary pair in state `s` (`nonbond_qp`, `nonbond_qp_qvdw`
    /// or `nonbon2_qp` body): `(dv, Vel, V_a, V_b)`, with `rr = |dx|²`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn qp_terms<const VARIANT: u8>(
        &self,
        sp: &SolutePairs,
        p: &QPPair,
        rr: f64,
        s: usize,
        lambdas: &[f64],
    ) -> (f64, f64, f64, f64) {
        let pj = sp.atoms[p.j];
        let state = self.state(p.iq, s);
        let [a, b] = if VARIANT == 1 && p.qljcod != (if p.ljcod == 2 { 1 } else { p.ljcod }) {
            // Explicitly constructed pairs can override the list builder's Q column.
            let qcol = usize::from(p.qljcod - 1);
            let col = usize::from(p.ljcod - 1);
            mixed_lj(
                true,
                self.qavdw[state.typ as usize][qcol],
                sp.avdw[pj.typ as usize][col],
                self.qbvdw[state.typ as usize][qcol],
                sp.bvdw[pj.typ as usize][col],
            )
        } else if self.qvdw_flag {
            self.q_lj(state.typ, pj.typ, p.ljcod)
        } else {
            sp.mixed(state.typ, pj.typ, p.ljcod)
        };
        let r2 = 1.0 / rr;
        let r = r2.sqrt();
        let mut vel = f64::from(state.crg * pj.crg) * r;
        if p.ljcod == 3 {
            vel *= sp.el14_scale;
        }
        let (va, vb, dv);
        if VARIANT == 0 {
            let r6 = r2 * r2 * r2;
            va = a * r6 * r6;
            vb = b * r6;
            dv = r2 * (-vel - 12.0 * va + 6.0 * vb) * lambdas[s];
        } else if VARIANT == 1 {
            let r6 = rr * rr * rr;
            let r6_sc = r6 + self.sc(p.iq, pj.typ as usize, s);
            va = a / (r6_sc * r6_sc);
            vb = b / r6_sc;
            dv = r2 * (-vel - (12.0 * va - 6.0 * vb) * (r6 / r6_sc)) * lambdas[s];
        } else {
            let r6_hc = rr * rr * rr;
            let r6 = if self.qvdw_flag {
                1.0 / (r6_hc + self.sc(p.iq, pj.typ as usize, s))
            } else {
                1.0 / r6_hc
            };
            va = a * r6 * r6;
            vb = b * r6;
            dv = r2 * (-vel - (12.0 * va - 6.0 * vb) * r6 * r6_hc) * lambdas[s];
        }
        (dv, vel, va, vb)
    }

    /// Q's gradient update order in [`Self::qp_energy`]: per pair, per
    /// state, the Q atom then the partner. Units are `pair · nstates + s`.
    pub fn qp_rows(&self, natom: usize, list: &[QPPair]) -> Rows {
        let ns = self.nstates;
        let mut serial = Vec::with_capacity(2 * ns * list.len());
        for (k, p) in list.iter().enumerate() {
            let (i, j) = (self.iqseq[p.iq] as u32, p.j as u32);
            for s in 0..ns {
                let unit = (k * ns + s) as u32;
                serial.push(Update {
                    atom: i,
                    other: j,
                    unit,
                });
                serial.push(Update {
                    atom: j,
                    other: i,
                    unit,
                });
            }
        }
        Rows::new(natom, ns * list.len(), &serial)
    }

    /// The gradient part of [`Self::qp_energy`] without a box shift on the
    /// thread pool, bit-identical to the serial loop (`par`); the terms
    /// stay in `buf.terms` for [`Self::qp_sums`].
    #[allow(clippy::too_many_arguments)]
    pub fn qp_forces(
        &self,
        sp: &SolutePairs,
        list: &[QPPair],
        rows: &Rows,
        buf: &mut Buffers<[f64; 3]>,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) {
        self.qp_forces_with::<true>(sp, list, rows, buf, lambdas, x, d);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qp_forces_with<const RECORD: bool>(
        &self,
        sp: &SolutePairs,
        list: &[QPPair],
        rows: &Rows,
        buf: &mut Buffers<[f64; 3]>,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) {
        if sp.geometric && !self.qvdw_flag {
            self.qp_forces_at::<0, RECORD>(sp, list, rows, buf, lambdas, x, d)
        } else if sp.geometric {
            self.qp_forces_at::<1, RECORD>(sp, list, rows, buf, lambdas, x, d)
        } else {
            self.qp_forces_at::<2, RECORD>(sp, list, rows, buf, lambdas, x, d)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn qp_forces_at<const VARIANT: u8, const RECORD: bool>(
        &self,
        sp: &SolutePairs,
        list: &[QPPair],
        rows: &Rows,
        buf: &mut Buffers<[f64; 3]>,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
    ) {
        // One task per pair: its distance once, then every state (as the
        // serial loop), into the units `pair · nstates + s`.
        let ns = self.nstates;
        let compute = |k: usize, terms: &mut [[f64; 3]], dv: &mut [f64]| {
            let p = &list[k];
            let i = self.iqseq[p.iq];
            let x = x.as_chunks::<3>().0;
            let (xi, xj) = (x[i], x[p.j]);
            let dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
            let rr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            for s in 0..ns {
                let (v, vel, va, vb) = self.qp_terms::<VARIANT>(sp, p, rr, s, lambdas);
                dv[s] = v;
                if RECORD {
                    terms[s] = [vel, va, vb];
                }
            }
        };
        if RECORD {
            rows.compute_groups(ns, &mut buf.terms, &mut buf.dv, compute);
        } else {
            rows.compute_groups(ns, &mut Vec::<()>::new(), &mut buf.dv, |k, _, dv| {
                compute(k, &mut [], dv);
            });
        }
        rows.apply(&buf.dv, x, d);
    }

    /// Per state `(EQ(s)%qp%el, %vdw)` in Q's order in one pass, from
    /// `start`, over the terms of [`Self::qp_forces`].
    pub fn qp_sums(&self, terms: &[[f64; 3]], start: &[[f64; 2]]) -> Vec<[f64; 2]> {
        let ns = self.nstates;
        if ns == 2 {
            // Accumulators in registers (the common two-state case).
            let [mut a, mut b] = [start[0], start[1]];
            for t in terms.as_chunks::<2>().0 {
                a[0] += t[0][0];
                a[1] = a[1] + t[0][1] - t[0][2];
                b[0] += t[1][0];
                b[1] = b[1] + t[1][1] - t[1][2];
            }
            return vec![a, b];
        }
        let mut acc = start.to_vec();
        for (k, t) in terms.iter().enumerate() {
            let a = &mut acc[k % ns];
            a[0] += t[0];
            a[1] = a[1] + t[1] - t[2];
        }
        acc
    }

    /// [`Self::qp_energy`] for one kernel variant (0: geometric with
    /// library LJ, 1: geometric with Q-atom LJ, 2: arithmetic) and box
    /// shift (none in a sphere; `v − 0.0 == v`, so the result is the same).
    #[allow(clippy::too_many_arguments)]
    fn qp_at<const VARIANT: u8, const SHIFT: bool>(
        &self,
        sp: &SolutePairs,
        list: &[QPPair],
        shifts: &[[f64; 3]],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        // The arithmetic sphere benchmark has two FEP states. A fixed
        // inner trip count lets LLVM schedule both independent state terms.
        if VARIANT == 2 && !SHIFT && self.nstates == 2 && eq.len() >= 2 {
            self.qp_states::<VARIANT, SHIFT, 2>(sp, list, shifts, lambdas, x, d, eq);
        } else {
            self.qp_states::<VARIANT, SHIFT, 0>(sp, list, shifts, lambdas, x, d, eq);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn qp_states<const VARIANT: u8, const SHIFT: bool, const STATES: usize>(
        &self,
        sp: &SolutePairs,
        list: &[QPPair],
        shifts: &[[f64; 3]],
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        // Zero selects the variable-length slice used by the general kernel.
        let ns = if STATES == 0 {
            self.nstates.min(eq.len())
        } else {
            STATES
        };
        let eq = &mut eq[..ns];
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        for p in list {
            let i = self.iqseq[p.iq];
            let (xi, xj) = (x[i], x[p.j]);
            let mut dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
            if SHIFT {
                let s = shifts[p.cgp];
                dx = [dx[0] - s[0], dx[1] - s[1], dx[2] - s[2]];
            }
            let rr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            for (s, q) in eq.iter_mut().enumerate() {
                let (dv, vel, va, vb) = self.qp_terms::<VARIANT>(sp, p, rr, s, lambdas);
                for c in 0..3 {
                    d[i][c] -= dv * dx[c];
                }
                for c in 0..3 {
                    d[p.j][c] += dv * dx[c];
                }
                q.qp_el += vel;
                q.qp_vdw = q.qp_vdw + va - vb;
            }
        }
    }

    /// Q–Q kernel (`nonbond_qq`, `nonbon2_qq` or the library-charge
    /// variants), accumulating into `eq`.
    pub fn qq_energy(
        &self,
        sp: &SolutePairs,
        lambdas: &[f64],
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        self.qq_energy_rest(sp, lambdas, RestScale::default(), x, d, eq);
    }

    /// REST2-aware [`Self::qq_energy`]: Q–Q pairs (`p.jq.is_some()`) scale
    /// forces by `rest.full`; near-Q–ordinary pairs (`p.jq.is_none()`) scale
    /// forces by `rest.half`. Returned per-state energies remain raw.
    pub fn qq_energy_rest(
        &self,
        sp: &SolutePairs,
        lambdas: &[f64],
        rest: RestScale,
        x: &[f64],
        d: &mut [f64],
        eq: &mut [QEnergies],
    ) {
        if let Some(nl) = &self.nonlinear {
            return nl.qq_energy_rest(self, sp, lambdas, rest, x, d, eq);
        }
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
        let scaled = rest.is_scaled();
        for s in 0..self.nstates {
            for p in &self.qq[s] {
                let i = self.iqseq[p.iq];
                let qi = self.state(p.iq, s);
                let pj = sp.atoms[p.j];
                let qj = p.jq.map(|jq| self.state(jq, s));
                let (ci, cj) = if self.lib_charges {
                    let ci = if sp.geometric && p.jq.is_none() {
                        qi.crg
                    } else {
                        sp.atoms[i].crg
                    };
                    (ci, pj.crg)
                } else {
                    (qi.crg, qj.unwrap_or(pj).crg)
                };
                let [a, b] = if !self.qvdw_flag {
                    sp.mixed(qi.typ, pj.typ, p.ljcod)
                } else if let Some(qu) = qj {
                    self.qq_lj[(qi.typ as usize * self.qavdw.len() + qu.typ as usize) * 3
                        + usize::from(p.ljcod - 1)]
                } else {
                    self.q_lj(qi.typ, pj.typ, p.ljcod)
                };
                let (xi, xj) = (x[i], x[p.j]);
                let dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
                let rr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
                let r6_hc = rr * rr * rr;
                let column = match p.jq {
                    Some(q) => self.natyps + q,
                    // Q branch 26befc72 (arithmetic kernels only): the
                    // partner's type; Q main: column natyps (the last type).
                    None if self.qsolute_atom_type && !sp.geometric => pj.typ as usize,
                    None => self.natyps - 1,
                };
                let r6 = 1.0 / (r6_hc + self.sc(p.iq, column, s));
                let r12 = r6 * r6;
                let r2 = 1.0 / rr;
                let r = r2.sqrt();
                let mut vel = f64::from(ci) * f64::from(cj) * r * p.el_scale;
                if p.ljcod == 3 {
                    vel *= sp.el14_scale;
                }
                let (va, vb, mut dv);
                if let Some(qu) = qj
                    && self.qvdw_flag
                    && p.ljcod == 2
                {
                    va = a * (-b / r).exp();
                    if self.lib_charges && !sp.geometric {
                        vb = self.qbvdw[qi.typ as usize][0] * self.qbvdw[qu.typ as usize][0] * r6;
                        dv = r2 * (-vel - b * va / r + 6.0 * vb) * lambdas[s];
                    } else {
                        vb = 0.0;
                        dv = r2 * (-vel - b * va / r) * lambdas[s];
                    }
                } else if sp.geometric {
                    va = a * r12;
                    vb = b * r6;
                    dv = r2 * (-vel - (12.0 * va - 6.0 * vb) * r6_hc * r6) * lambdas[s];
                } else {
                    va = a * r12;
                    vb = b * r6;
                    dv = r2 * (-vel - (12.0 * va - 6.0 * vb) * r6 * r6_hc) * lambdas[s];
                }
                if scaled {
                    dv *= if p.jq.is_some() { rest.full } else { rest.half };
                }
                for c in 0..3 {
                    d[i][c] -= dv * dx[c];
                }
                for c in 0..3 {
                    d[p.j][c] += dv * dx[c];
                }
                if p.jq.is_some() {
                    eq[s].qq_el += vel;
                    eq[s].qq_vdw = eq[s].qq_vdw + va - vb;
                } else {
                    eq[s].qp_el += vel;
                    eq[s].qp_vdw = eq[s].qp_vdw + va - vb;
                }
            }
        }
    }
}

/// `find_bonded`: depth-first bond walk from `origin`, keeping the
/// shortest distance up to 4.
fn find_bonded(
    qconn: &mut [u8],
    bonds: &[(usize, usize, i32)],
    fep: &Fep,
    state: usize,
    current: usize,
    level: u8,
    at: &dyn Fn(usize) -> usize,
) {
    for &(i, j, cod) in bonds {
        if cod == 0 {
            continue;
        }
        let next = if i == current {
            j
        } else if j == current {
            i
        } else {
            continue;
        };
        let new = level + 1;
        if qconn[at(next)] > new {
            qconn[at(next)] = new;
            if new < 4 {
                find_bonded(qconn, bonds, fep, state, next, new, at);
            }
        }
    }
    for t in &fep.bonds {
        if t.cod[state] > 0 {
            let (i, j) = (t.atoms[0] as usize - 1, t.atoms[1] as usize - 1);
            let next = if i == current {
                j
            } else if j == current {
                i
            } else {
                continue;
            };
            let new = level + 1;
            if qconn[at(next)] > new {
                qconn[at(next)] = new;
                if new < 4 {
                    find_bonded(qconn, bonds, fep, state, next, new, at);
                }
            }
        }
    }
}

/// One state's hardcore (`sc: None`) or soft-core (`sc: Some`) run of
/// active Q atoms against one solute atom, in the fast Q–ordinary kernel.
struct QpSeg<'a> {
    qx: &'a [f64],
    qy: &'a [f64],
    qz: &'a [f64],
    crg: &'a [f32],
    a: &'a [f64],
    b: &'a [f64],
    sc: Option<&'a [f64]>,
}

/// Energies `(el, vdw)` of one run (no gradient writes).
#[inline]
#[allow(clippy::too_many_arguments)]
fn qp_segment_energy_only(
    xj: [f64; 3],
    cj: f32,
    qx: &[f64],
    qy: &[f64],
    qz: &[f64],
    crg: &[f32],
    a: &[f64],
    b: &[f64],
    sc: Option<&[f64]>,
) -> (f64, f64) {
    let (mut els, mut vdws) = (0.0, 0.0);
    match sc {
        None => {
            for p in 0..qx.len() {
                let dx = xj[0] - qx[p];
                let dy = xj[1] - qy[p];
                let dz = xj[2] - qz[p];
                let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                let r = r2.sqrt();
                let r6 = r2 * r2 * r2;
                let vel = f64::from(crg[p] * cj) * r;
                let va = a[p] * r6 * r6;
                let vb = b[p] * r6;
                els += vel;
                vdws += va - vb;
            }
        }
        Some(sc) => {
            for p in 0..qx.len() {
                let dx = xj[0] - qx[p];
                let dy = xj[1] - qy[p];
                let dz = xj[2] - qz[p];
                let rr = dx * dx + dy * dy + dz * dz;
                let rr2 = rr * rr;
                let rr3 = rr2 * rr;
                let d_lj = rr3 + sc[p];
                let inv = 1.0 / (rr * d_lj);
                let r2 = d_lj * inv;
                let r6 = rr * inv;
                let r = r2.sqrt();
                let vel = f64::from(crg[p] * cj) * r;
                let va = a[p] * r6 * r6;
                let vb = b[p] * r6;
                els += vel;
                vdws += va - vb;
            }
        }
    }
    (els, vdws)
}

/// Energies `(el, vdw)` and the solute atom's gradient of one run; each Q
/// atom's gradient goes to `dq*[p]`. With AVX the run is evaluated four Q
/// atoms at a time with lane accumulators (fast mode: sums reordered,
/// every operation binary64); otherwise in list order.
#[allow(clippy::too_many_arguments)]
#[inline]
fn qp_segment(
    avx: bool,
    xj: [f64; 3],
    cj: f32,
    lam: f64,
    seg: &QpSeg,
    dqx: &mut [f64],
    dqy: &mut [f64],
    dqz: &mut [f64],
) -> (f64, f64, [f64; 3]) {
    #[cfg(target_arch = "x86_64")]
    if avx {
        // SAFETY: `avx` is true only where the CPU and OS support AVX.
        #[allow(unsafe_code)]
        return unsafe { qp_segment_avx4(xj, cj, lam, seg, dqx, dqy, dqz) };
    }
    let _ = avx;
    qp_segment_scalar(xj, cj, lam, seg, 0, dqx, dqy, dqz)
}

/// The scalar run from Q atom `from` on (the pre-SIMD fast kernel's
/// arithmetic, in list order).
#[allow(clippy::too_many_arguments)]
fn qp_segment_scalar(
    xj: [f64; 3],
    cj: f32,
    lam: f64,
    seg: &QpSeg,
    from: usize,
    dqx: &mut [f64],
    dqy: &mut [f64],
    dqz: &mut [f64],
) -> (f64, f64, [f64; 3]) {
    let (mut els, mut vdws) = (0.0, 0.0);
    let (mut djx, mut djy, mut djz) = (0.0, 0.0, 0.0);
    let QpSeg {
        qx,
        qy,
        qz,
        crg,
        a,
        b,
        sc,
    } = *seg;
    for p in from..qx.len() {
        let dx = xj[0] - qx[p];
        let dy = xj[1] - qy[p];
        let dz = xj[2] - qz[p];
        let (vel, va, vb, dv) = match sc {
            None => {
                let r2 = 1.0 / (dx * dx + dy * dy + dz * dz);
                let r = r2.sqrt();
                let r6 = r2 * r2 * r2;
                let vel = f64::from(crg[p] * cj) * r;
                let va = a[p] * r6 * r6;
                let vb = b[p] * r6;
                (vel, va, vb, r2 * (-vel - (12.0 * va - 6.0 * vb)) * lam)
            }
            Some(sc) => {
                let rr = dx * dx + dy * dy + dz * dz;
                let rr2 = rr * rr;
                let rr3 = rr2 * rr;
                let d_lj = rr3 + sc[p];
                let inv = 1.0 / (rr * d_lj);
                let r2 = d_lj * inv;
                let r6 = rr * inv;
                let r = r2.sqrt();
                let vel = f64::from(crg[p] * cj) * r;
                let va = a[p] * r6 * r6;
                let vb = b[p] * r6;
                let dv = (-vel * r2 - (12.0 * va - 6.0 * vb) * (r6 * rr2)) * lam;
                (vel, va, vb, dv)
            }
        };
        els += vel;
        vdws += va - vb;
        let fx = dv * dx;
        let fy = dv * dy;
        let fz = dv * dz;
        dqx[p] -= fx;
        dqy[p] -= fy;
        dqz[p] -= fz;
        djx += fx;
        djy += fy;
        djz += fz;
    }
    (els, vdws, [djx, djy, djz])
}

/// [`qp_segment_scalar`] four Q atoms at a time (packed binary64 AVX, no
/// FMA). Lane sums are reduced as `(l0 + l1) + (l2 + l3)`, then the scalar
/// tail is added, so the result depends only on the run, not on threads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
#[inline(never)]
fn qp_segment_avx4(
    xj: [f64; 3],
    cj: f32,
    lam: f64,
    seg: &QpSeg,
    dqx: &mut [f64],
    dqy: &mut [f64],
    dqz: &mut [f64],
) -> (f64, f64, [f64; 3]) {
    use std::arch::x86_64::*;

    let n = seg.qx.len();
    let tiles = n / 4;
    let ld = |v: &[f64], p: usize| _mm256_setr_pd(v[p], v[p + 1], v[p + 2], v[p + 3]);
    let unpack = |v: __m256d| {
        let mut out = [0.0; 4];
        // SAFETY: exactly four initialized, writable f64 slots; the
        // unaligned store needs no alignment beyond f64's.
        #[allow(unsafe_code)]
        unsafe {
            _mm256_storeu_pd(out.as_mut_ptr(), v);
        }
        out
    };
    let reduce = |v: __m256d| {
        let [a, b, c, d] = unpack(v);
        (a + b) + (c + d)
    };
    let zero = _mm256_setzero_pd();
    let (mut el, mut vdw) = (zero, zero);
    let mut dj = [zero; 3];
    let xjv = xj.map(|v| _mm256_set1_pd(v));
    let lamv = _mm256_set1_pd(lam);
    let one = _mm256_set1_pd(1.0);
    let twelve = _mm256_set1_pd(12.0);
    let six = _mm256_set1_pd(6.0);
    let sign = _mm256_set1_pd(-0.0);
    for t in 0..tiles {
        let p = 4 * t;
        let dx = _mm256_sub_pd(xjv[0], ld(seg.qx, p));
        let dy = _mm256_sub_pd(xjv[1], ld(seg.qy, p));
        let dz = _mm256_sub_pd(xjv[2], ld(seg.qz, p));
        let rr = _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
            _mm256_mul_pd(dz, dz),
        );
        // Q's REAL charges: the f32 product, then widened, as in the scalar code.
        let qq = _mm256_setr_pd(
            f64::from(seg.crg[p] * cj),
            f64::from(seg.crg[p + 1] * cj),
            f64::from(seg.crg[p + 2] * cj),
            f64::from(seg.crg[p + 3] * cj),
        );
        let (a, b) = (ld(seg.a, p), ld(seg.b, p));
        let (vel, va, vb, dv) = match seg.sc {
            None => {
                let r2 = _mm256_div_pd(one, rr);
                let r6 = _mm256_mul_pd(_mm256_mul_pd(r2, r2), r2);
                let vel = _mm256_mul_pd(qq, _mm256_sqrt_pd(r2));
                let va = _mm256_mul_pd(_mm256_mul_pd(a, r6), r6);
                let vb = _mm256_mul_pd(b, r6);
                let lj = _mm256_sub_pd(_mm256_mul_pd(twelve, va), _mm256_mul_pd(six, vb));
                let inner = _mm256_sub_pd(_mm256_xor_pd(vel, sign), lj);
                (vel, va, vb, _mm256_mul_pd(_mm256_mul_pd(r2, inner), lamv))
            }
            Some(sc) => {
                let rr2 = _mm256_mul_pd(rr, rr);
                let rr3 = _mm256_mul_pd(rr2, rr);
                let d_lj = _mm256_add_pd(rr3, ld(sc, p));
                let inv = _mm256_div_pd(one, _mm256_mul_pd(rr, d_lj));
                let r2 = _mm256_mul_pd(d_lj, inv);
                let r6 = _mm256_mul_pd(rr, inv);
                let vel = _mm256_mul_pd(qq, _mm256_sqrt_pd(r2));
                let va = _mm256_mul_pd(_mm256_mul_pd(a, r6), r6);
                let vb = _mm256_mul_pd(b, r6);
                let lj = _mm256_sub_pd(_mm256_mul_pd(twelve, va), _mm256_mul_pd(six, vb));
                let inner = _mm256_sub_pd(
                    _mm256_mul_pd(_mm256_xor_pd(vel, sign), r2),
                    _mm256_mul_pd(lj, _mm256_mul_pd(r6, rr2)),
                );
                (vel, va, vb, _mm256_mul_pd(inner, lamv))
            }
        };
        el = _mm256_add_pd(el, vel);
        vdw = _mm256_add_pd(vdw, _mm256_sub_pd(va, vb));
        for (c, (delta, dq)) in [(dx, &mut *dqx), (dy, &mut *dqy), (dz, &mut *dqz)]
            .into_iter()
            .enumerate()
        {
            let f = _mm256_mul_pd(dv, delta);
            dj[c] = _mm256_add_pd(dj[c], f);
            let f = unpack(f);
            for k in 0..4 {
                dq[p + k] -= f[k];
            }
        }
    }
    let (e, v, f) = qp_segment_scalar(xj, cj, lam, seg, 4 * tiles, dqx, dqy, dqz);
    (
        reduce(el) + e,
        reduce(vdw) + v,
        [
            reduce(dj[0]) + f[0],
            reduce(dj[1]) + f[1],
            reduce(dj[2]) + f[2],
        ],
    )
}

#[cfg(test)]
mod qp_segment_tests {
    use super::*;

    /// A deterministic pseudo-random sequence in [0, 1).
    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 53) as f64
    }

    struct Case {
        qx: Vec<f64>,
        qy: Vec<f64>,
        qz: Vec<f64>,
        crg: Vec<f32>,
        a: Vec<f64>,
        b: Vec<f64>,
        sc: Vec<f64>,
    }

    fn case(n: usize, seed: u64) -> Case {
        let mut s = seed;
        let mut v = |lo: f64, hi: f64| lo + (hi - lo) * lcg(&mut s);
        let mut c = Case {
            qx: vec![],
            qy: vec![],
            qz: vec![],
            crg: vec![],
            a: vec![],
            b: vec![],
            sc: vec![],
        };
        for _ in 0..n {
            // Partners 2.5-9 Å from the solute atom at the origin-ish point below.
            let (r, th, ph) = (v(2.5, 9.0), v(0.0, 3.1), v(0.0, 6.2));
            c.qx.push(1.0 + r * th.sin() * ph.cos());
            c.qy.push(-2.0 + r * th.sin() * ph.sin());
            c.qz.push(0.5 + r * th.cos());
            c.crg.push(v(-0.9, 0.9) as f32);
            c.a.push(v(1.0e5, 2.0e6));
            c.b.push(v(100.0, 1500.0));
            c.sc.push(v(0.0, 20.0));
        }
        c
    }

    fn eval(c: &Case, soft: bool, simd: bool) -> (f64, f64, [f64; 3], Vec<f64>) {
        let seg = QpSeg {
            qx: &c.qx,
            qy: &c.qy,
            qz: &c.qz,
            crg: &c.crg,
            a: &c.a,
            b: &c.b,
            sc: soft.then_some(&c.sc[..]),
        };
        let n = c.qx.len();
        let (mut dx, mut dy, mut dz) = (vec![0.25; n], vec![-0.5; n], vec![0.0; n]);
        let (e, v, f) = if simd {
            qp_segment(
                true,
                [1.0, -2.0, 0.5],
                -0.417,
                0.37,
                &seg,
                &mut dx,
                &mut dy,
                &mut dz,
            )
        } else {
            qp_segment_scalar(
                [1.0, -2.0, 0.5],
                -0.417,
                0.37,
                &seg,
                0,
                &mut dx,
                &mut dy,
                &mut dz,
            )
        };
        let mut dq = dx;
        dq.extend(dy);
        dq.extend(dz);
        (e, v, f, dq)
    }

    fn close(a: f64, b: f64, scale: f64) -> bool {
        (a - b).abs() <= 1e-13 * scale.max(1.0)
    }

    #[test]
    fn avx4_matches_scalar_runs() {
        // Without AVX (or off x86_64) `qp_segment` is the scalar run itself.
        #[cfg(target_arch = "x86_64")]
        let avx = std::arch::is_x86_feature_detected!("avx");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        if !avx {
            return;
        }
        for n in [0, 1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 61] {
            for soft in [false, true] {
                let c = case(n, 7 + n as u64);
                let (e0, v0, f0, d0) = eval(&c, soft, false);
                let (e1, v1, f1, d1) = eval(&c, soft, true);
                // Sums of n terms of magnitude <= max|term|: reordering
                // changes them by at most ~n·eps·Σ|t|; 1e-13 relative to the
                // largest of 1 and |sum| is generous for n <= 61 here.
                assert!(
                    close(e0, e1, e0.abs() * n as f64),
                    "el n={n} soft={soft}: {e0} {e1}"
                );
                assert!(
                    close(v0, v1, v0.abs() * n as f64),
                    "vdw n={n} soft={soft}: {v0} {v1}"
                );
                for c3 in 0..3 {
                    assert!(close(f0[c3], f1[c3], f0[c3].abs() * n as f64), "dj n={n}");
                }
                // Each Q atom's gradient is a single term: identical bits.
                assert_eq!(
                    d0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    d1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "dq n={n} soft={soft}"
                );
            }
        }
    }

    #[test]
    fn segment_gradient_matches_finite_differences() {
        // The run's energy as a function of the solute atom's position.
        #[cfg(target_arch = "x86_64")]
        let avx = std::arch::is_x86_feature_detected!("avx");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        let c = case(13, 99);
        for soft in [false, true] {
            let energy = |xj: [f64; 3]| {
                let seg = QpSeg {
                    qx: &c.qx,
                    qy: &c.qy,
                    qz: &c.qz,
                    crg: &c.crg,
                    a: &c.a,
                    b: &c.b,
                    sc: soft.then_some(&c.sc[..]),
                };
                let n = c.qx.len();
                let (mut dx, mut dy, mut dz) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                let (e, v, f) = qp_segment(avx, xj, -0.417, 1.0, &seg, &mut dx, &mut dy, &mut dz);
                (e + v, f)
            };
            let x0 = [1.0, -2.0, 0.5];
            let (_, g) = energy(x0);
            let h = 1e-4;
            for k in 0..3 {
                let at = |s: f64| {
                    let mut x = x0;
                    x[k] += s * h;
                    energy(x).0
                };
                let fd = (-at(2.0) + 8.0 * at(1.0) - 8.0 * at(-1.0) + at(-2.0)) / (12.0 * h);
                let ok = (fd - g[k]).abs() <= 1e-6 + 1e-6 * g[k].abs();
                assert!(ok, "k={k} soft={soft}: {fd} {}", g[k]);
            }
        }
    }
}
