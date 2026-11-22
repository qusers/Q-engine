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

use crate::fep::Fep;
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
    qq_lj: Vec<[f64; 2]>,
    // Three solvent sites per Q atom and state. Each stores both LJ
    // factors and Q's corresponding soft-core lookup value.
    water: Vec<[[f64; 3]; 3]>,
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
    fn q_lj(&self, qt: u32, tj: u32, code: u8) -> [f64; 2] {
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
        if sp.geometric && !self.qvdw_flag {
            self.qp_forces_at::<0>(sp, list, rows, buf, lambdas, x, d)
        } else if sp.geometric {
            self.qp_forces_at::<1>(sp, list, rows, buf, lambdas, x, d)
        } else {
            self.qp_forces_at::<2>(sp, list, rows, buf, lambdas, x, d)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn qp_forces_at<const VARIANT: u8>(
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
        rows.compute_groups(ns, &mut buf.terms, &mut buf.dv, |k, terms, dv| {
            let p = &list[k];
            let i = self.iqseq[p.iq];
            let x = x.as_chunks::<3>().0;
            let (xi, xj) = (x[i], x[p.j]);
            let dx = [xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]];
            let rr = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            for s in 0..ns {
                let (v, vel, va, vb) = self.qp_terms::<VARIANT>(sp, p, rr, s, lambdas);
                dv[s] = v;
                terms[s] = [vel, va, vb];
            }
        });
        rows.apply(&buf.dv, x, d);
        buf.terms.truncate(rows.units());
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
        if let Some(nl) = &self.nonlinear {
            return nl.qq_energy(self, sp, lambdas, x, d, eq);
        }
        let x = x.as_chunks::<3>().0;
        let d = d.as_chunks_mut::<3>().0;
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
                let (va, vb, dv);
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
