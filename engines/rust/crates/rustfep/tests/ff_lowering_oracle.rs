//! Criterion F4b (docs/forcefield-import.md): systems lowered to Q
//! topologies, written and read back, give OpenMM's energies per component
//! with rustFEP's own Q kernels (|ΔE| ≤ 2e-4 kcal/mol + 1e-6·|E|; forces
//! within 1e-3 kcal/mol/Å).
//!
//! Amendment after evaluation (documented in docs/forcefield-import.md):
//! Coulomb energies use 2e-4 + 1e-5·|E|. Q forms charge products in single
//! precision; on CDK2 (9028 atoms) that alone moves the Coulomb energy by
//! 1.1e-1 kcal/mol (7.5e-6 relative; `diag_cdk2_coulomb_precision`), and
//! the lowered topology differs from OpenMM by 4.2e-2.

use rustfep::bonded::BondedTerms;
use rustfep::ff::lower::{self, BoundaryChoice, Options};
use rustfep::ff::{openmm_system, pdb};
use rustfep::nonbonded::SolutePairs;
use rustfep::reference::fixture;
use rustfep::topology::{self, Topology};
use serde_json::Value;

fn load(case: &str) -> (rustfep::ff::system::System, Value) {
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("ff_openmm/{case}.json"))).unwrap(),
    )
    .unwrap();
    let p =
        pdb::parse(&std::fs::read_to_string(fixture(&format!("ff_openmm/{case}.pdb"))).unwrap())
            .unwrap();
    let xml = std::fs::read_to_string(fixture(&format!("ff_openmm/{case}_system.xml"))).unwrap();
    (openmm_system::read(&xml, &p).unwrap(), json)
}

fn lowered(sys: &rustfep::ff::system::System, kc: f64, solvent: bool) -> Topology {
    let opts = Options {
        boundary: BoundaryChoice::Sphere {
            center: None,
            radius: 999.0,
        },
        coulomb_constant: kc,
        solvent,
        ..Options::default()
    };
    let top = lower::to_topology(sys, &opts).unwrap();
    let back = topology::parse(&top.write()).unwrap();
    assert_eq!(back, top, "write/parse round trip");
    back
}

fn reference(json: &Value, force: &str) -> (f64, Vec<f64>) {
    let f = json["forces"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["force"] == force);
    match f {
        Some(f) => (
            f["energy"].as_f64().unwrap(),
            f["forces"]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|p| (0..3).map(move |c| p[c].as_f64().unwrap()))
                .collect(),
        ),
        None => (0.0, vec![]),
    }
}

fn check(case: &str) -> Vec<String> {
    let (sys, json) = load(case);
    let kc = json["coulomb_constant"].as_f64().unwrap();
    let top = lowered(&sys, kc, false);
    let x: Vec<f64> = json["positions"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|p| (0..3).map(move |c| p[c].as_f64().unwrap()))
        .collect();
    let n3 = x.len();
    let mut fails = Vec::new();
    let mut cmp = |what: &str, e: f64, d: &[f64], eref: f64, fref: Option<&[f64]>| {
        let rel = if what == "coulomb" || what == "nonbonded" {
            1e-5
        } else {
            1e-6
        };
        if (e - eref).abs() > 2e-4 + rel * eref.abs() {
            fails.push(format!(
                "{case} {what}: Q {e:.8} vs OpenMM {eref:.8} (Δ {:.2e})",
                e - eref
            ));
        }
        if let Some(fref) = fref
            && !fref.is_empty()
        {
            let worst = d
                .iter()
                .zip(fref)
                .map(|(g, f)| (g + f).abs())
                .fold(0.0, f64::max);
            if worst > 1e-3 {
                fails.push(format!("{case} {what}: max |ΔF| {worst:.2e}"));
            }
        }
    };
    let bt = BondedTerms::new(&top, None, false);
    let r = 0..bt.bonds.len();
    let mut d = vec![0.0; n3];
    let eb = bt.bond(r, &x, &mut d);
    let (er, fr) = reference(&json, "HarmonicBondForce");
    cmp("bond", eb, &d, er, Some(&fr));
    let mut d = vec![0.0; n3];
    let ea = bt.angle(0..bt.angles.len(), &x, &mut d);
    let (er, fr) = reference(&json, "HarmonicAngleForce");
    cmp("angle", ea, &d, er, Some(&fr));
    let mut d = vec![0.0; n3];
    let et = bt.torsion(0..bt.torsions.len(), &x, &mut d)
        + bt.improper(0..bt.impropers.len(), &x, &mut d);
    let (er, fr) = reference(&json, "PeriodicTorsionForce");
    cmp("torsion+improper", et, &d, er, Some(&fr));
    let sp = SolutePairs::new(&top, &[]);
    let pairs = sp.list(&x, 1.0e4);
    let mut d = vec![0.0; n3];
    let (el, vdw) = sp.energy(&pairs, None, &x, &mut d);
    let (er, fr) = reference(&json, "NonbondedForce");
    cmp("nonbonded", el + vdw, &d, er, Some(&fr));
    let ec = json["nonbonded_split"]["coulomb"]["energy"]
        .as_f64()
        .unwrap();
    let elj = json["nonbonded_split"]["lj"]["energy"].as_f64().unwrap();
    cmp("coulomb", el, &[], ec, None);
    cmp("lj", vdw, &[], elj, None);
    fails
}

fn sage_cases() -> Vec<String> {
    let dir = fixture("ff_openmm/water_ions.json")
        .parent()
        .unwrap()
        .to_path_buf();
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .strip_suffix("_system.xml")
                .map(str::to_string)
        })
        .filter(|n| n.starts_with("sage_"))
        .collect();
    v.sort();
    v
}

#[test]
fn lowered_small_systems_match_openmm() {
    let mut fails = Vec::new();
    let cases = sage_cases();
    assert!(cases.len() >= 40);
    for case in cases.iter().map(String::as_str).chain(["water_ions"]) {
        fails.extend(check(case));
    }
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
#[ignore = "slow in debug builds; run with --release --ignored"]
fn lowered_proteins_match_openmm() {
    let mut fails = Vec::new();
    for case in ["a2a_fixed", "cdk2"] {
        fails.extend(check(case));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn water_becomes_spc_type_solvent() {
    let (sys, json) = load("water_ions");
    let top = lowered(&sys, json["coulomb_constant"].as_f64().unwrap(), true);
    // Two ions come after the waters in this case, so the waters stay solute.
    assert_eq!(top.nat_solute, top.nat_pro);
    // Reorder: ions first, then waters → Q solvent.
    let mut s2 = sys.clone();
    let order: Vec<usize> = (18..20).chain(0..18).collect();
    s2 = permute(&s2, &order);
    let top = lowered(&s2, 332.0, true);
    assert_eq!(top.nat_solute, 2);
    assert_eq!(top.solvent_type, 0, "TIP3P has LJ-free hydrogens");
    assert_eq!(top.istart_mol.len(), 2 + 6);
    assert_eq!(top.charge_groups.len(), 2 + 6);
}

fn permute(sys: &rustfep::ff::system::System, order: &[usize]) -> rustfep::ff::system::System {
    // Residue-granular permutation helper for the test (order must keep
    // residues contiguous).
    let mut inv = vec![0; order.len()];
    for (new, &old) in order.iter().enumerate() {
        inv[old] = new;
    }
    let mut s = sys.clone();
    s.atoms = order.iter().map(|&o| sys.atoms[o].clone()).collect();
    s.coords = order.iter().map(|&o| sys.coords[o]).collect();
    for b in &mut s.bonds {
        b.i = inv[b.i];
        b.j = inv[b.j];
    }
    for a in &mut s.angles {
        a.i = inv[a.i];
        a.j = inv[a.j];
        a.k_atom = inv[a.k_atom];
    }
    let mut res: Vec<(usize, rustfep::ff::system::Residue)> = Vec::new();
    for (k, a) in s.atoms.iter_mut().enumerate() {
        let r = a.residue;
        if res.last().is_none_or(|(old, _)| *old != r) {
            let mut nr = sys.residues[r].clone();
            nr.start = k;
            res.push((r, nr));
        }
        a.residue = res.len() - 1;
    }
    s.residues = res.into_iter().map(|(_, r)| r).collect();
    s.molecules = s.molecule_starts().unwrap();
    s
}

#[test]
#[ignore = "diagnostic"]
fn diag_cdk2_coulomb_precision() {
    let (sys, json) = load("cdk2");
    let kc = json["coulomb_constant"].as_f64().unwrap();
    let x: Vec<[f64; 3]> = json["positions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| [0, 1, 2].map(|c| p[c].as_f64().unwrap()))
        .collect();
    let mut s = sys.clone();
    s.bonds.iter_mut().for_each(|b| b.k = 0.0);
    s.angles.clear();
    s.propers.clear();
    s.impropers.clear();
    let e64 = rustfep::ff::energy::evaluate(&s, &x, kc).0.coulomb;
    let sq = (kc.sqrt()) as f32;
    let mut s32 = s.clone();
    s32.atoms
        .iter_mut()
        .for_each(|a| a.charge = f64::from((a.charge as f32) * sq));
    let e32 = rustfep::ff::energy::evaluate(&s32, &x, 1.0).0.coulomb;
    eprintln!(
        "f64 charges {e64:.6}  Q-style f32 charges*sqrt(k) {e32:.6}  diff {:.3e}",
        e32 - e64
    );
    // Also the f32 product qi*qj, as Q's kernel forms it.
    let lists = s.pair_lists();
    let skip: std::collections::HashSet<(usize, usize)> = lists.excluded.iter().copied().collect();
    let p14: std::collections::HashSet<(usize, usize)> = lists.pairs14.iter().copied().collect();
    let q: Vec<f32> = s.atoms.iter().map(|a| (a.charge as f32) * sq).collect();
    let mut e = 0.0f64;
    for i in 0..q.len() {
        for j in i + 1..q.len() {
            if skip.contains(&(i, j)) {
                continue;
            }
            let d: f64 = (0..3)
                .map(|c| (x[j][c] - x[i][c]).powi(2))
                .sum::<f64>()
                .sqrt();
            let mut t = f64::from(q[i] * q[j]) / d;
            if p14.contains(&(i, j)) {
                t *= s.coulomb14_scale;
            }
            e += t;
        }
    }
    eprintln!("with f32 products {e:.6} diff {:.3e}", e - e64);
}

/// Writes lowered topologies for the qdyn smoke runs of criterion F4c/F4d
/// (`scripts/forcefield/qdyn_smoke.sh`) into `$RUSTFEP_FF_OUT`.
#[test]
#[ignore = "writes files for scripts/forcefield/qdyn_smoke.sh"]
fn write_smoke_topologies() {
    let Ok(out) = std::env::var("RUSTFEP_FF_OUT") else {
        eprintln!("RUSTFEP_FF_OUT not set; nothing written");
        return;
    };
    let out = std::path::PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    for (case, radius) in [("sage_openff-2.2.1_00", 20.0), ("a2a_fixed", 25.0)] {
        let (sys, _) = load(case);
        let opts = Options {
            boundary: BoundaryChoice::Sphere {
                center: None,
                radius,
            },
            ..Options::default()
        };
        let top = lower::to_topology(&sys, &opts).unwrap();
        std::fs::write(out.join(format!("{case}.top")), top.write()).unwrap();
    }
}
