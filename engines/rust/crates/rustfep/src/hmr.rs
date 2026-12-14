//! Hydrogen mass repartitioning (QGPU PRs #126 and #153; `Context::init_masses`).
//!
//! Each solute hydrogen (`!top.heavy[i]`) bonded to a solute heavy atom
//! (`top.heavy[j]`) takes the target mass (default `3.024` amu), and its
//! parent heavy atom gives up the difference. Solvent atoms (`>= nat_solute`)
//! are untouched. A hydrogen bonded to more than one heavy atom is an error.
//!
//! In a two-state hybrid topology with a `[softcore]` section (QGPU PR #153),
//! an atom whose `[softcore]` flags differ between states (`|alpha| > 1e-6` in
//! one state only) is treated as real in that state only; every other atom is
//! real in both states. A one-state heavy atom gives up mass for its own
//! state's hydrogens, and a two-state heavy atom gives up the smaller of the
//! two per-state amounts so it keeps its heavier per-state mass.
//!
//! All repartitioning arithmetic is carried out in `f64` from the topology's
//! atom-type masses. Every mass consumer in `System` (integrator, SHAKE,
//! LINCS, SETTLE, temperature, initial velocities, sequence restraints,
//! periodic box centres of mass, minimisers) reads the vector returned here.

use crate::fep::Fep;
use crate::input::QdynInput;
use crate::topology::Topology;

/// Default target mass for solute hydrogens (amu; QGPU PR #126).
pub const DEFAULT_TARGET_MASS: f64 = 3.024;

/// A heavy atom kept at its heavier per-state mass in a hybrid topology
/// (QGPU PR #153).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KeptHeavier {
    /// 1-based topology atom index.
    pub atom: usize,
    /// Repartitioned mass assigned to the atom (amu).
    pub mass: f64,
    /// Mass the atom would have had if it gave mass to all bonded hydrogens (amu).
    pub naive_mass: f64,
}

/// Summary of hydrogen mass repartitioning for the run log.
#[derive(Debug, Clone, PartialEq)]
pub struct HmrReport {
    pub target_mass: f64,
    pub repartitioned_hydrogens: usize,
    pub kept_heavier: Vec<KeptHeavier>,
}

/// Unmodified atomic masses (amu) read from the topology's atom-type table.
pub fn raw_masses(top: &Topology) -> Vec<f64> {
    top.iac
        .iter()
        .map(|&t| top.atom_types[t as usize - 1].mass)
        .collect()
}

/// Atomic masses for a run: raw topology masses when `inp.hmr` is off, or
/// repartitioned masses with their log report when `inp.hmr` is on.
pub fn atom_masses(
    top: &Topology,
    fep: Option<&Fep>,
    inp: &QdynInput,
) -> Result<(Vec<f64>, Option<HmrReport>), String> {
    if !inp.hmr {
        return Ok((raw_masses(top), None));
    }
    let (masses, report) = repartition_masses(top, fep, inp.hmr_target_mass)?;
    Ok((masses, Some(report)))
}

/// Computes HMR atomic masses and the run-log report (QGPU `Context::init_masses`).
pub fn repartition_masses(
    top: &Topology,
    fep: Option<&Fep>,
    target: f64,
) -> Result<(Vec<f64>, HmrReport), String> {
    if !target.is_finite() || target <= 0.0 {
        return Err(format!(
            "hmr_target_mass must be finite and > 0, got {target}"
        ));
    }
    let natom = top.nat_pro;
    let nsol = top.nat_solute;
    let mut atom_masses = raw_masses(top);
    let atom = |index: i32, kind: &str| {
        usize::try_from(index)
            .ok()
            .filter(|&n| (1..=natom).contains(&n))
            .map(|n| n - 1)
            .ok_or_else(|| format!("HMR {kind} atom {index} outside 1..={natom}"))
    };

    // Bit 0 = real in state 1, bit 1 = real in state 2.
    // A hybrid topology marks a one-state atom with a [softcore] flag in its
    // real state only; every other atom is real in both states.
    let mut real_in = vec![3u8; natom];
    if let Some(f) = fep {
        let hybrid = f
            .alpha_max
            .as_ref()
            .filter(|alpha| f.nstates == 2 && alpha.len() == f.iqseq.len());
        for (q, &i) in f.iqseq.iter().enumerate() {
            let index = atom(i, "FEP")?;
            let Some(row) = hybrid.map(|alpha| &alpha[q]).filter(|row| row.len() == 2) else {
                continue;
            };
            let flag1 = row[0].abs() > 1.0e-6;
            let flag2 = row[1].abs() > 1.0e-6;
            if flag1 != flag2 {
                real_in[index] = if flag1 { 1 } else { 2 };
            }
        }
    }

    // Mass each heavy atom would give to its hydrogens in state 1, state 2, and all.
    let mut hydrogen_parent: Vec<Option<usize>> = vec![None; natom];
    let mut given = vec![[0.0f64; 3]; natom];
    let mut repartitioned_hydrogens = 0usize;

    for bond in &top.bonds {
        let i = atom(bond.i, "bond")?;
        let j = atom(bond.j, "bond")?;
        // Solute-only HMR: ignore solvent bonds.
        if i >= nsol || j >= nsol {
            continue;
        }
        let ih = top.heavy[i];
        let jh = top.heavy[j];
        if ih == jh {
            continue;
        }
        let (hydrogen, parent) = if ih { (j, i) } else { (i, j) };
        if let Some(prev) = hydrogen_parent[hydrogen] {
            if prev != parent {
                return Err(format!(
                    "HMR hydrogen {} is bonded to multiple heavy atoms ({} and {})",
                    hydrogen + 1,
                    prev + 1,
                    parent + 1
                ));
            }
            continue;
        }
        hydrogen_parent[hydrogen] = Some(parent);
        let needed = target - atom_masses[hydrogen];
        atom_masses[hydrogen] = target;
        if real_in[hydrogen] & 1 != 0 {
            given[parent][0] += needed;
        }
        if real_in[hydrogen] & 2 != 0 {
            given[parent][1] += needed;
        }
        given[parent][2] += needed;
        repartitioned_hydrogens += 1;
    }

    let mut kept_heavier = Vec::new();
    for (i, mass) in atom_masses[..nsol].iter_mut().enumerate() {
        // An atom that exists in one state only takes the mass of that state;
        // an atom real in both states keeps its heavier per-state mass.
        let give = match real_in[i] {
            1 => given[i][0],
            2 => given[i][1],
            _ => given[i][0].min(given[i][1]),
        };
        let new_mass = *mass - give;
        if !new_mass.is_finite() || new_mass <= 0.0 {
            return Err(format!(
                "HMR left heavy atom {} with non-positive mass {new_mass:.6} amu \
                 (target hydrogen mass {target})",
                i + 1
            ));
        }
        if given[i][2] - give > 1.0e-9 {
            kept_heavier.push(KeptHeavier {
                atom: i + 1,
                mass: new_mass,
                naive_mass: *mass - given[i][2],
            });
        }
        *mass = new_mass;
    }

    Ok((
        atom_masses,
        HmrReport {
            target_mass: target,
            repartitioned_hydrogens,
            kept_heavier,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fep::SoftcoreMethod;
    use crate::topology::{AtomType, Bond, Boundary, MAX_NBR_RANGE};

    /// Minimal in-memory topology with specified type masses, atom type codes
    /// (1-based), solute atom count and bonds (1-based).
    fn make_top(
        type_masses: &[f64],
        iac: &[i32],
        nat_solute: usize,
        bonds: &[(i32, i32)],
        excl: Option<Vec<bool>>,
    ) -> Topology {
        let nat_pro = iac.len();
        let atom_types: Vec<AtomType> = type_masses
            .iter()
            .enumerate()
            .map(|(k, &mass)| AtomType {
                mass,
                avdw: [0.0; 3],
                bvdw: [0.0; 3],
                name: format!("T{}", k + 1),
                sybyl: format!("T{}", k + 1),
            })
            .collect();
        let heavy: Vec<bool> = iac
            .iter()
            .map(|&c| type_masses[c as usize - 1] >= 4.0)
            .collect();
        let nbonds_solute = bonds
            .iter()
            .filter(|&&(i, j)| (i as usize) <= nat_solute && (j as usize) <= nat_solute)
            .count() as i32;
        let bonds: Vec<Bond> = bonds.iter().map(|&(i, j)| Bond { i, j, cod: 1 }).collect();
        Topology {
            version: 5.01,
            title: "hmr-test".into(),
            date: String::new(),
            pdb_file: String::new(),
            lib_files: String::new(),
            forcefield: String::new(),
            prm_file: String::new(),
            ff_type: 1,
            nat_pro,
            nat_solute,
            xtop: vec![0.0; 3 * nat_pro],
            iac: iac.to_vec(),
            bonds,
            nbonds_solute,
            bond_types: Vec::new(),
            angles: Vec::new(),
            nangles_solute: 0,
            angle_types: Vec::new(),
            torsions: Vec::new(),
            ntors_solute: 0,
            torsion_types: Vec::new(),
            impropers: Vec::new(),
            nimps_solute: 0,
            imp_type: 1,
            improper_types: Vec::new(),
            crg: vec![0.0; nat_pro],
            charge_groups: Vec::new(),
            ncgp_solute: 0,
            iuse_switch_atom: 1,
            cgpatom: Vec::new(),
            ivdw_rule: 2,
            el14_scale: 1.0,
            coulomb_constant: 332.0,
            atom_types,
            lj2: Vec::new(),
            heavy,
            n14nbrs: 0,
            list14: vec![[false; MAX_NBR_RANGE]; nat_solute],
            list14long: Vec::new(),
            nexnbrs: 0,
            listex: vec![[false; MAX_NBR_RANGE]; nat_solute],
            listexlong: Vec::new(),
            residues: Vec::new(),
            nres_solute: 0,
            istart_mol: vec![1],
            solvent_type: 0,
            boundary: Boundary::Sphere {
                rexcl_o: 20.0,
                rexcl_i: None,
                rwat: 20.0,
                xpcent: [0.0; 3],
                xwcent: [0.0; 3],
                nexats: excl
                    .as_ref()
                    .map_or(0, |e| e.iter().filter(|&&b| b).count() as i32),
                nexwat: 0,
                excl: excl.unwrap_or_else(|| vec![false; nat_pro]),
            },
        }
    }

    /// Minimal two-state FEP with the given Q-atom topology indices (1-based)
    /// and `[softcore]` activation rows `[state1, state2]`.
    fn make_fep(iqseq: Vec<i32>, alpha: Vec<[f64; 2]>) -> Fep {
        let nqat = iqseq.len();
        Fep {
            new_format: true,
            nstates: 2,
            offset: 0,
            iqseq,
            qq_use_library_charges: false,
            softcore_use_max_potential: false,
            qswitch: None,
            qcrg: vec![vec![0.0; 2]; nqat],
            qvdw_flag: true,
            qiac: vec![vec![1, 1]; nqat],
            atom_types: Vec::new(),
            soft_pairs: Vec::new(),
            el_scale: Vec::new(),
            excluded_pairs: Vec::new(),
            bond_types: Vec::new(),
            bonds: Vec::new(),
            angle_types: Vec::new(),
            angles: Vec::new(),
            torsion_types: Vec::new(),
            torsions: Vec::new(),
            improper_types: Vec::new(),
            impropers: Vec::new(),
            angle_couplings: Vec::new(),
            torsion_couplings: Vec::new(),
            improper_couplings: Vec::new(),
            shake: Vec::new(),
            off_diagonals: Vec::new(),
            alpha_max: Some(alpha.into_iter().map(|r| r.to_vec()).collect()),
            sc_lookup: Vec::new(),
            softcore_method: SoftcoreMethod::Standard,
            softcore_qsolute_atom_type: false,
            monitor_group_pairs: 0,
        }
    }

    fn assert_close(got: f64, want: f64, label: &str) {
        assert!((got - want).abs() <= 1.0e-12, "{label}: {got} vs {want}");
    }

    /// H1 & H2: Methane (CH4) + one TIP3P water (non-FEP).
    ///
    /// Hand calculation at target = 3.024 amu:
    ///   delta per H = 3.024 - 1.008 = 2.016 amu
    ///   C mass      = 12.011 - 4 * 2.016 = 12.011 - 8.064 = 3.947 amu
    ///   solute H    = 3.024 amu (each of 4 hydrogens)
    ///   solute sum  = 3.947 + 4 * 3.024 = 16.043 == 12.011 + 4 * 1.008
    ///   water O     = 15.9994 amu (unchanged; solvent excluded from HMR)
    ///   water H     = 1.008 amu (unchanged)
    ///
    /// At custom target = 2.500 amu:
    ///   delta per H = 2.500 - 1.008 = 1.492 amu
    ///   C mass      = 12.011 - 4 * 1.492 = 6.043 amu
    #[test]
    fn methane_non_fep_and_water_untouched() {
        // Types: 1 = C (12.011), 2 = H (1.008), 3 = OW (15.9994).
        // Atoms 1..=5: CH4 (solute); atoms 6..=8: HOH (solvent).
        let top = make_top(
            &[12.011, 1.008, 15.9994],
            &[1, 2, 2, 2, 2, 3, 2, 2],
            5,
            &[(1, 2), (1, 3), (1, 4), (1, 5), (6, 7), (6, 8), (7, 8)],
            None,
        );
        let (masses, report) = repartition_masses(&top, None, DEFAULT_TARGET_MASS).unwrap();
        assert_eq!(report.repartitioned_hydrogens, 4);
        assert!(report.kept_heavier.is_empty());
        assert_close(masses[0], 3.947, "CH4 carbon");
        for (k, &m) in masses[1..5].iter().enumerate() {
            assert_close(m, 3.024, &format!("CH4 H{}", k + 1));
        }
        assert_close(masses[5], 15.9994, "water O");
        assert_close(masses[6], 1.008, "water H1");
        assert_close(masses[7], 1.008, "water H2");

        // Total solute and solvent mass conservation (H2).
        let raw = raw_masses(&top);
        let raw_solute: f64 = raw[..5].iter().sum();
        let hmr_solute: f64 = masses[..5].iter().sum();
        assert_close(hmr_solute, raw_solute, "solute total mass");
        assert_close(
            masses[5..].iter().sum(),
            raw[5..].iter().sum(),
            "solvent total mass",
        );

        // Custom target mass.
        let (custom, _) = repartition_masses(&top, None, 2.5).unwrap();
        assert_close(custom[0], 6.043, "CH4 carbon at target 2.5");
        for &m in &custom[1..5] {
            assert_close(m, 2.5, "CH4 H at target 2.5");
        }
        assert_close(
            custom[..5].iter().sum(),
            raw_solute,
            "solute total mass at 2.5",
        );
    }

    /// H1 & H2: Hybrid topology reproducing QGPU PR #153 (both commits).
    ///
    /// Solute atoms (all Q atoms, target = 3.024 amu, delta = 3.024 - 1.008 = 2.016):
    ///   Group A (CH3 <-> C#N on a two-state carbon):
    ///     1: C_hyb  (12.011, real in both:   softcore [0, 0])
    ///     2..=4: H1..H3 (1.008, state 1 only: softcore [1, 0])
    ///     5: N      (14.007, state 2 only:   softcore [0, 1])
    ///     -> given[C_hyb] = [3 * 2.016 = 6.048, 0.0, 6.048]
    ///     -> give = min(6.048, 0.0) = 0.0
    ///     -> C_hyb mass = 12.011 (PR #153: kept heavier instead of 5.963!)
    ///     -> H1..H3 = 3.024 each, N = 14.007
    ///
    ///   Group B (one-state methyl -CH3 in state 1 only, PR #153 commit 2):
    ///     6: C_me   (12.011, state 1 only:   softcore [1, 0])
    ///     7..=9: Hm1..Hm3 (1.008, state 1 only: softcore [1, 0])
    ///     -> given[C_me] = [6.048, 0.0, 6.048]
    ///     -> real_in[C_me] == 1 => give = given[C_me][0] = 6.048
    ///     -> C_me mass = 12.011 - 6.048 = 5.963, Hm1..Hm3 = 3.024 each
    ///
    ///   Group C (two-state carbon with 2 state-1 H's and 1 state-2 H):
    ///     10: C_mix (12.011, real in both:   softcore [0, 0])
    ///     11, 12: Ha, Hb (1.008, state 1 only: softcore [1, 0])
    ///     13: Hc    (1.008, state 2 only:    softcore [0, 1])
    ///     -> given[C_mix] = [2 * 2.016 = 4.032, 1 * 2.016 = 2.016, 6.048]
    ///     -> give = min(4.032, 2.016) = 2.016
    ///     -> C_mix mass = 12.011 - 2.016 = 9.995 (kept heavier instead of 5.963)
    ///
    /// Mass conservation (H2) and its PR #153 exception:
    ///   - One-state group B: state-1 real mass 5.963 + 3*3.024 = 15.035 == raw 15.035
    ///     (conserved); state-2 has no atoms (0 == 0).
    ///   - Group A (CH3 <-> C#N): state-2 real mass (C_hyb + N) = 26.018 == raw 26.018
    ///     (conserved). State-1 real mass (C_hyb + 3*H) = 12.011 + 3*3.024 = 21.083 vs
    ///     raw 15.035: excess = +6.048 = given_1 - given_2, because C_hyb retains its
    ///     heavier state-2 mass by design of PR #153.
    ///   - Group C: state-2 real mass (C_mix + Hc) = 9.995 + 3.024 = 13.019 == raw 13.019
    ///     (conserved). State-1 real mass (C_mix + Ha + Hb) = 9.995 + 2*3.024 = 16.043 vs
    ///     raw 14.027: excess = +2.016 = given_1 - given_2, by the same rule.
    #[test]
    fn hybrid_ch3_to_cn_and_one_state_methyl() {
        // Types: 1 = C (12.011), 2 = H (1.008), 3 = N (14.007).
        let top = make_top(
            &[12.011, 1.008, 14.007],
            &[1, 2, 2, 2, 3, 1, 2, 2, 2, 1, 2, 2, 2],
            13,
            &[
                (1, 2),
                (1, 3),
                (1, 4),
                (1, 5),
                (6, 7),
                (6, 8),
                (6, 9),
                (10, 11),
                (10, 12),
                (10, 13),
            ],
            None,
        );
        let fep = make_fep(
            (1..=13).collect(),
            vec![
                [0.0, 0.0], // 1: C_hyb (both)
                [1.0, 0.0], // 2: H1 (state 1)
                [1.0, 0.0], // 3: H2 (state 1)
                [1.0, 0.0], // 4: H3 (state 1)
                [0.0, 1.0], // 5: N (state 2)
                [1.0, 0.0], // 6: C_me (state 1)
                [1.0, 0.0], // 7: Hm1 (state 1)
                [1.0, 0.0], // 8: Hm2 (state 1)
                [1.0, 0.0], // 9: Hm3 (state 1)
                [0.0, 0.0], // 10: C_mix (both)
                [1.0, 0.0], // 11: Ha (state 1)
                [1.0, 0.0], // 12: Hb (state 1)
                [0.0, 1.0], // 13: Hc (state 2)
            ],
        );

        let (m, report) = repartition_masses(&top, Some(&fep), DEFAULT_TARGET_MASS).unwrap();
        assert_eq!(report.repartitioned_hydrogens, 9);
        assert_eq!(report.kept_heavier.len(), 2);
        assert_eq!(report.kept_heavier[0].atom, 1);
        assert_close(report.kept_heavier[0].mass, 12.011, "C_hyb report mass");
        assert_close(
            report.kept_heavier[0].naive_mass,
            5.963,
            "C_hyb report naive mass",
        );
        assert_eq!(report.kept_heavier[1].atom, 10);
        assert_close(report.kept_heavier[1].mass, 9.995, "C_mix report mass");
        assert_close(
            report.kept_heavier[1].naive_mass,
            5.963,
            "C_mix report naive mass",
        );

        // Group A (CH3 <-> C#N):
        assert_close(m[0], 12.011, "C_hyb");
        assert_close(m[1], 3.024, "H1");
        assert_close(m[2], 3.024, "H2");
        assert_close(m[3], 3.024, "H3");
        assert_close(m[4], 14.007, "N");

        // Group B (one-state methyl):
        assert_close(m[5], 5.963, "C_me");
        assert_close(m[6], 3.024, "Hm1");
        assert_close(m[7], 3.024, "Hm2");
        assert_close(m[8], 3.024, "Hm3");

        // Group C (two-state carbon with asymmetric H counts):
        assert_close(m[9], 9.995, "C_mix");
        assert_close(m[10], 3.024, "Ha");
        assert_close(m[11], 3.024, "Hb");
        assert_close(m[12], 3.024, "Hc");

        // Per-state real-atom mass accounting (H2):
        let raw = raw_masses(&top);
        let sum = |vals: &[f64], atoms: &[usize]| -> f64 { atoms.iter().map(|&a| vals[a]).sum() };

        // Group B: strictly conserved in state 1 (absent in state 2).
        let b_s1 = [5, 6, 7, 8];
        assert_close(sum(&m, &b_s1), sum(&raw, &b_s1), "Group B state 1");

        // Group A: conserved in state 2; state 1 exceeds raw by 3 * (3.024 - 1.008) = 6.048.
        let a_s2 = [0, 4];
        let a_s1 = [0, 1, 2, 3];
        assert_close(sum(&m, &a_s2), sum(&raw, &a_s2), "Group A state 2");
        assert_close(
            sum(&m, &a_s1) - sum(&raw, &a_s1),
            6.048,
            "Group A state 1 PR #153 excess",
        );

        // Group C: conserved in state 2; state 1 exceeds raw by 1 * (3.024 - 1.008) = 2.016.
        let c_s2 = [9, 12];
        let c_s1 = [9, 10, 11];
        assert_close(sum(&m, &c_s2), sum(&raw, &c_s2), "Group C state 2");
        assert_close(
            sum(&m, &c_s1) - sum(&raw, &c_s1),
            2.016,
            "Group C state 1 PR #153 excess",
        );
    }

    #[test]
    fn invalid_programmatic_indices_are_rejected() {
        let top = make_top(&[12.011, 1.008], &[1, 2], 2, &[(1, 2)], None);
        for bad in [0, -1, i32::MIN, 3] {
            let mut f = make_fep(vec![bad], vec![[1.0, 0.0]]);
            for _ in 0..2 {
                let err = repartition_masses(&top, Some(&f), DEFAULT_TARGET_MASS).unwrap_err();
                assert!(err.contains("HMR FEP atom"), "{err}");
                f.alpha_max = None;
            }
            for pair in [(bad, 2), (1, bad)] {
                let t = make_top(&[12.011, 1.008], &[1, 2], 2, &[pair], None);
                let err = repartition_masses(&t, None, DEFAULT_TARGET_MASS).unwrap_err();
                assert!(err.contains("HMR bond atom"), "{err}");
            }
        }
    }

    /// H1: A solute hydrogen bonded to two heavy atoms is rejected with an error.
    #[test]
    fn hydrogen_bonded_to_two_heavy_atoms_is_error() {
        // Atoms: 1 = C, 2 = C, 3 = H bonded to both 1 and 2.
        let top = make_top(&[12.011, 1.008], &[1, 1, 2], 3, &[(1, 3), (2, 3)], None);
        let err = repartition_masses(&top, None, DEFAULT_TARGET_MASS).unwrap_err();
        assert!(err.contains("multiple heavy atoms"), "{err}");
        assert!(err.contains("hydrogen 3"), "{err}");
    }

    /// Safety: a target mass large enough to make a parent heavy atom mass <= 0 is an error.
    #[test]
    fn non_positive_heavy_atom_mass_is_error() {
        // CH4 with target = 5.0 -> C mass = 12.011 - 4 * (5.0 - 1.008) = -3.957 <= 0.
        let top = make_top(
            &[12.011, 1.008],
            &[1, 2, 2, 2, 2],
            5,
            &[(1, 2), (1, 3), (1, 4), (1, 5)],
            None,
        );
        let err = repartition_masses(&top, None, 5.0).unwrap_err();
        assert!(err.contains("non-positive mass"), "{err}");
    }

    /// H2: Total solute mass is conserved without FEP (including excluded solute
    /// atoms) and in both states of a symmetric hybrid FEP topology.
    #[test]
    fn total_mass_conservation_without_fep_and_symmetric_fep() {
        // Ethane (8 atoms, atoms 1..=4 excluded) + 1 isolated heavy Na+ (atom 9) + 1 water (10..=12).
        let excl = vec![
            true, true, true, true, false, false, false, false, false, false, false, false,
        ];
        let top = make_top(
            &[12.011, 1.008, 22.9898, 15.9994],
            &[1, 2, 2, 2, 1, 2, 2, 2, 3, 4, 2, 2],
            9,
            &[
                (1, 5),
                (1, 2),
                (1, 3),
                (1, 4),
                (5, 6),
                (5, 7),
                (5, 8),
                (10, 11),
                (10, 12),
                (11, 12),
            ],
            Some(excl),
        );
        let raw = raw_masses(&top);
        let (m, report) = repartition_masses(&top, None, DEFAULT_TARGET_MASS).unwrap();
        assert_eq!(report.repartitioned_hydrogens, 6);
        // Excluded solute atoms ARE repartitioned (matches QGPU):
        // C1 = 12.011 - 3 * 2.016 = 5.963, H = 3.024.
        assert_close(m[0], 5.963, "excluded solute C");
        assert_close(m[1], 3.024, "excluded solute H");
        assert_close(m[8], 22.9898, "unbonded Na+");
        assert_close(
            m[..9].iter().sum(),
            raw[..9].iter().sum(),
            "ethane + Na total solute mass",
        );
        assert_close(
            m[9..].iter().sum(),
            raw[9..].iter().sum(),
            "water total solvent mass",
        );

        // Symmetric two-state FEP: C (both) bonded to H_s1 (state 1 only) and H_s2 (state 2 only).
        // given = [2.016, 2.016, 4.032], give = min(2.016, 2.016) = 2.016 -> C = 9.995.
        // State 1 real atoms {C, H_s1}: 9.995 + 3.024 = 13.019 == 12.011 + 1.008.
        // State 2 real atoms {C, H_s2}: 9.995 + 3.024 = 13.019 == 12.011 + 1.008.
        let sym_top = make_top(&[12.011, 1.008], &[1, 2, 2], 3, &[(1, 2), (1, 3)], None);
        let sym_fep = make_fep(vec![1, 2, 3], vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]);
        let sym_raw = raw_masses(&sym_top);
        let (sm, _) = repartition_masses(&sym_top, Some(&sym_fep), DEFAULT_TARGET_MASS).unwrap();
        assert_close(sm[0], 9.995, "symmetric hybrid C");
        assert_close(sm[0] + sm[1], sym_raw[0] + sym_raw[1], "symmetric state 1");
        assert_close(sm[0] + sm[2], sym_raw[0] + sym_raw[2], "symmetric state 2");
    }
}
