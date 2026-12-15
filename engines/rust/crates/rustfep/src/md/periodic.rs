//! Periodic box: `put_back_in_box`, constant pressure (`MC_volume`,
//! `new_potential`) and box changes.

use super::*;

/// `MC_volume` settings (Q's internal units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Npt {
    pub max_vol_displ: f64,
    pub pressure_seed: i32,
    /// `pressure` (input × 1.43836e-5, default `REAL` literal).
    pub pressure: f64,
    /// `volume_change` interval.
    pub ivolume_cycle: usize,
}

/// One `MC_volume` attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct VolumeMove {
    pub old_box: [f64; 3],
    /// The box tried (kept when accepted).
    pub new_box: [f64; 3],
    /// `E%potential` of the first and second `new_potential`.
    pub old_potential: f64,
    pub new_potential: f64,
    pub delta_v: f64,
    pub delta_w: f64,
    pub accepted: bool,
    pub box_center: [f64; 3],
}

/// Periodic-box settings used by `put_back_in_box`.
#[derive(Debug, Clone, Default)]
pub(super) struct PbcOptions {
    pub(super) qswitch: usize,
    pub(super) rigid_box_center: bool,
    pub(super) put_solute: bool,
    pub(super) put_solvent: bool,
    /// Q's `mass = 1.0/winv` (default `REAL`) and `mol_mass = 1/Σ mass`.
    pub(super) mass: Vec<f64>,
    pub(super) mol_mass: Vec<f64>,
    /// 0-based first atom of each molecule, plus `natom`.
    pub(super) istart_mol: Vec<usize>,
}

impl System {
    /// `put_back_in_box`: with `rigid_box_center` off the box centre
    /// becomes the solute's geometric centre (all atoms without solute);
    /// each selected molecule whose mass centre (`Σ x·mass · mol_mass`) is
    /// outside the box along an axis is moved by one box length.
    pub fn put_back_in_box(&mut self, x: &mut [f64]) {
        if let Some(b) = self.pbc.as_mut() {
            put_back(b, &self.pbc_opts, self.nat_solute, self.natom, x);
        }
    }

    /// `put_back_in_box` on `x` without changing this system's box centre
    /// (for comparing with Q's dumped frames).
    pub fn clone_put_back(&self, x: &mut [f64]) {
        if let Some(mut b) = self.pbc {
            put_back(&mut b, &self.pbc_opts, self.nat_solute, self.natom, x);
        }
    }
}

impl System {
    /// `new_potential(old)`: the nonbonded terms, LRF (`lrf_taylor`), input
    /// restraints (`p_restrain`) and Q–Q pairs at `x` with the current
    /// lists; bonded and Q-bonded energies are taken from `old`. Returns the
    /// energies (Q's `E`/`EQ` after the call) and `E%potential`.
    pub fn new_potential(&mut self, x: &[f64], old: &Energies) -> (Energies, f64) {
        let ns = self.lambdas.len();
        let mut e = Energies {
            q: vec![QEnergies::default(); ns],
            qw: vec![(0.0, 0.0); ns],
            rest_scale: self.rest_scale,
            ..old.clone()
        };
        e.pp_el = 0.0;
        e.pp_vdw = 0.0;
        e.pw_el = 0.0;
        e.pw_vdw = 0.0;
        e.ww_el = 0.0;
        e.ww_vdw = 0.0;
        e.lrf = 0.0;
        let mut d = vec![0.0; x.len()];
        self.nonbonded_terms(x, &mut d, &mut e);
        e.restraints = self.input_restraints.energy(&self.lambdas, x, &mut d);
        if let Some((qp, _)) = &self.q {
            qp.qq_energy_rest(
                &self.sp,
                &self.lambdas,
                self.rest_scale,
                x,
                &mut d,
                &mut e.q,
            );
        }
        let t = e.totals(&self.lambdas);
        let oq = old.totals(&self.lambdas).q;
        let potential = old.bond
            + old.w_bond
            + old.angle
            + old.w_angle
            + old.torsion
            + old.improper
            + e.pp_el
            + e.pp_vdw
            + e.pw_el
            + e.pw_vdw
            + e.ww_el
            + e.ww_vdw
            + oq[0]
            + oq[1]
            + oq[2]
            + oq[3]
            + t.qx.0
            + t.qx.1
            + t.protein
            + e.lrf;
        (e, potential)
    }

    /// Whether `md_run` calls `MC_volume` after step `istep`.
    pub fn volume_step(&self, istep: usize) -> bool {
        self.pbc.is_some()
            && self
                .npt
                .is_some_and(|n| istep > 0 && istep.is_multiple_of(n.ivolume_cycle))
    }

    /// `MC_volume` after the update of a step whose `pot_energy` gave `e`:
    /// a Metropolis volume move at constant pressure. `e` becomes Q's `E`/
    /// `EQ` after the call (from the second `new_potential` if accepted,
    /// else from the first); `x` and the box are restored on rejection.
    // Negated comparisons mirror Q's `.not. (a .gt. b)` (NaN-safe as in Q).
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn mc_volume(&mut self, x: &mut [f64], e: &mut Energies) -> Result<VolumeMove, String> {
        let npt = self.npt.ok_or("constant pressure is off")?;
        let old_box = self.pbc.ok_or("constant pressure needs a periodic box")?;
        let old_x = x.to_vec();
        let old_lrf = self.lrf.clone();
        let (e1, pot1) = self.new_potential(x, e);
        let l = old_box.len;
        let old_v = l[0] * l[1] * l[2];
        let r = self
            .randm
            .get_or_insert_with(|| Randm::new(npt.pressure_seed))
            .uniform();
        let r = r * 2.0 - 1.0;
        let delta_v = r * npt.max_vol_displ;
        let new_v = delta_v + old_v;
        let ratio = (new_v / old_v).powf(f64::from(1.0f32 / 3.0f32));
        let len = l.map(|a| a * ratio);
        let mut b = PbcBox::new(len, old_box.center);
        let box_min = len[0].min(len[1]).min(len[2]);
        let rc_lrf = self.rc_lrf.unwrap_or(0.0);
        for (rc, what) in [
            (self.rcpp, "Solute-solute"),
            (self.rcww, "Solvent-solvent"),
            (self.rcpw, "Solute-solvent"),
            (self.rcq, "Q-atom"),
            (rc_lrf, "LRF"),
        ] {
            if !(box_min > rc * 2.0) {
                return Err(format!("{what} cut-off radii too large"));
            }
        }
        // Each molecule's mass centre moves with the box (the last molecule
        // runs to natom).
        let o = &self.pbc_opts;
        let bc = b.center;
        for m in 0..o.istart_mol.len() - 1 {
            let atoms = o.istart_mol[m]..o.istart_mol[m + 1];
            let mut cm = [0.0; 3];
            for j in atoms.clone() {
                for k in 0..3 {
                    cm[k] += x[3 * j + k] * o.mass[j];
                }
            }
            let mv: [f64; 3] = std::array::from_fn(|k| {
                let c = cm[k] * o.mol_mass[m];
                ((c - bc[k]) * len[k] / l[k] + bc[k]) - c
            });
            for j in atoms {
                for k in 0..3 {
                    x[3 * j + k] += mv[k];
                }
            }
        }
        b.center = bc;
        self.pbc = Some(b);
        // With LRF Q rebuilds the group centres and the pp, pw and ww box
        // lists with their LRF fields (not the Q lists); a rejection restores
        // only the LRF fields, so the rebuilt lists stay in use.
        if let Some(rc) = self.rc_lrf {
            (self.pairs, self.pp_refs) = self.sp.list_pbc(x, self.rcpp, Some(&b));
            self.par.pp = self.par.on.then(|| self.sp.rows(&self.pairs));
            (self.par.pw, self.par.ww) = (None, None);
            (self.pw, self.pw_refs) = self.sv.pw_list_pbc(&self.sp, x, self.rcpw, Some(&b));
            self.ww = self.sv.ww_list_pbc(&self.sp, x, self.rcww, Some(&b));
            self.lrf = Some(Lrf::build_pbc(
                &self.sp,
                &self.sv,
                x,
                self.rcpp,
                self.rcpw,
                self.rcww,
                rc,
                Some(&b),
            ));
        }
        let (e2, pot2) = self.new_potential(x, &e1);
        let delta_e = pot2 - pot1;
        let nmol = (o_len(&self.pbc_opts) as f32) * BOLTZ;
        let delta_w =
            delta_e + npt.pressure * delta_v - f64::from(nmol) * self.temp0 * (new_v / old_v).ln();
        let accepted = if delta_w <= 0.0 {
            true
        } else {
            let r = self.randm.as_mut().expect("seeded above").uniform();
            !(r > (-delta_w / f64::from(BOLTZ) / self.temp0).exp())
        };
        if accepted {
            *e = e2;
        } else {
            x.copy_from_slice(&old_x);
            *e = e1;
            self.pbc = Some(old_box);
            self.lrf = old_lrf;
        }
        Ok(VolumeMove {
            old_box: l,
            new_box: len,
            old_potential: pot1,
            new_potential: pot2,
            delta_v,
            delta_w,
            accepted,
            box_center: bc,
        })
    }

    /// `control_box` in `prep_sim`: the box lengths become `len` while
    /// `inv_boxl` keeps the topology's inverse (Q does not update it). Q
    /// main then calls `put_back_in_box` before its masses exist and
    /// crashes, so put-back with `control_box` is refused.
    pub fn control_box(&mut self, len: [f64; 3]) -> Result<(), String> {
        let b = self
            .pbc
            .as_mut()
            .ok_or("control_box needs a periodic box")?;
        if self.pbc_opts.put_solute || self.pbc_opts.put_solvent {
            return Err(
                "control_box with put_solute/solvent_back_in_box crashes Q main's qdyn \
                        (put_back_in_box before the molecule masses are allocated)"
                    .into(),
            );
        }
        b.len = len;
        Ok(())
    }

    /// `prep_coord` with a periodic restart file: the box lengths and centre
    /// are read, while `inv_boxl` keeps the topology's inverse.
    pub fn restart_box(&mut self, len: [f64; 3], center: [f64; 3]) {
        if let Some(b) = self.pbc.as_mut() {
            b.len = len;
            b.center = center;
        }
    }
}

/// Q's `nmol`.
fn o_len(o: &PbcOptions) -> usize {
    o.istart_mol.len() - 1
}

/// `put_back_in_box` (see [`System::put_back_in_box`]).
fn put_back(b: &mut PbcBox, o: &PbcOptions, nat_solute: usize, natom: usize, x: &mut [f64]) {
    let mut boxc = [0.0; 3];
    if !o.rigid_box_center {
        let slutet = if nat_solute > 0 { nat_solute } else { natom };
        for i in 0..slutet {
            for k in 0..3 {
                boxc[k] += x[3 * i + k];
            }
        }
        boxc = boxc.map(|c| c / slutet as f64);
        b.center = boxc;
    } else {
        boxc = b.center;
    }
    let lo: [f64; 3] = std::array::from_fn(|k| boxc[k] - b.len[k] / 2.0);
    let hi: [f64; 3] = std::array::from_fn(|k| boxc[k] + b.len[k] / 2.0);
    let nmol = o.istart_mol.len() - 1;
    // Waters: solvent atoms over the size of the last molecule.
    let size = o.istart_mol[nmol] - o.istart_mol[nmol - 1];
    let nw = (natom - nat_solute) / size;
    let start = if o.put_solute { 0 } else { nmol - nw };
    let stop = if o.put_solvent { nmol } else { nmol - nw };
    for m in start..stop {
        let mut cm = [0.0; 3];
        for j in o.istart_mol[m]..o.istart_mol[m + 1] {
            for k in 0..3 {
                cm[k] += x[3 * j + k] * o.mass[j];
            }
        }
        for k in 0..3 {
            cm[k] *= o.mol_mass[m];
            let delta = if cm[k] > hi[k] {
                -b.len[k]
            } else if cm[k] < lo[k] {
                b.len[k]
            } else {
                continue;
            };
            for j in o.istart_mol[m]..o.istart_mol[m + 1] {
                x[3 * j + k] += delta;
            }
        }
    }
}
