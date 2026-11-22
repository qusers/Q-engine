//! Criterion F3 (docs/forcefield-import.md): systems imported from OpenMM
//! System XML reproduce OpenMM Reference energies and forces per component,
//! and the evaluator's forces match finite differences.
//! Fixtures: `scripts/forcefield/openmm_reference.py` → `reference/system/ff_openmm`.

use rustfep::ff::energy::{self, Energies};
use rustfep::ff::{openmm_system, pdb};
use rustfep::reference::fixture;
use serde_json::Value;

pub fn load_case(case: &str) -> (rustfep::ff::system::System, Value) {
    let json: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("ff_openmm/{case}.json"))).unwrap(),
    )
    .unwrap();
    let p =
        pdb::parse(&std::fs::read_to_string(fixture(&format!("ff_openmm/{case}.pdb"))).unwrap())
            .unwrap();
    let xml = std::fs::read_to_string(fixture(&format!("ff_openmm/{case}_system.xml"))).unwrap();
    let sys = openmm_system::read(&xml, &p).unwrap_or_else(|e| panic!("{case}: {e}"));
    (sys, json)
}

fn positions(json: &Value) -> Vec<[f64; 3]> {
    json["positions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| [0, 1, 2].map(|c| p[c].as_f64().unwrap()))
        .collect()
}

fn reference(json: &Value, force: &str) -> (f64, Vec<[f64; 3]>) {
    let f = json["forces"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["force"] == force);
    match f {
        Some(f) => (f["energy"].as_f64().unwrap(), vecs(&f["forces"])),
        None => (0.0, vec![]),
    }
}

fn vecs(v: &Value) -> Vec<[f64; 3]> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| [0, 1, 2].map(|c| p[c].as_f64().unwrap()))
        .collect()
}

/// Our forces for one component: evaluate with only that component's terms.
fn component(
    sys: &rustfep::ff::system::System,
    x: &[[f64; 3]],
    which: &str,
    kc: f64,
) -> (f64, Vec<[f64; 3]>) {
    let mut s = sys.clone();
    match which {
        "HarmonicBondForce" => {
            s.angles.clear();
            s.propers.clear();
            s.impropers.clear();
        }
        "HarmonicAngleForce" => {
            s.bonds.iter_mut().for_each(|b| b.k = 0.0);
            s.propers.clear();
            s.impropers.clear();
        }
        "PeriodicTorsionForce" => {
            s.bonds.iter_mut().for_each(|b| b.k = 0.0);
            s.angles.clear();
        }
        _ => {
            s.bonds.iter_mut().for_each(|b| b.k = 0.0);
            s.angles.clear();
            s.propers.clear();
            s.impropers.clear();
        }
    }
    let nonbonded = which == "NonbondedForce";
    if !nonbonded {
        s.atoms.iter_mut().for_each(|a| {
            a.charge = 0.0;
            a.epsilon = 0.0;
        });
    }
    let (e, f) = energy::evaluate(&s, x, kc);
    let total = match which {
        "HarmonicBondForce" => e.bond,
        "HarmonicAngleForce" => e.angle,
        "PeriodicTorsionForce" => e.proper + e.improper,
        _ => e.coulomb + e.lj,
    };
    (total, f)
}

pub fn check_case(case: &str) -> Vec<String> {
    let (sys, json) = load_case(case);
    let x = positions(&json);
    let kc = json["coulomb_constant"].as_f64().unwrap();
    let mut fails = Vec::new();
    for which in [
        "HarmonicBondForce",
        "HarmonicAngleForce",
        "PeriodicTorsionForce",
        "NonbondedForce",
    ] {
        let (eref, fref) = reference(&json, which);
        let (e, f) = component(&sys, &x, which, kc);
        let tol = 1e-6 + 1e-9 * eref.abs();
        if (e - eref).abs() > tol {
            fails.push(format!(
                "{case} {which}: E {e:.10} vs OpenMM {eref:.10} (Δ {:.3e})",
                e - eref
            ));
        }
        let mut worst = (0.0f64, 0usize);
        for (k, (a, b)) in f.iter().zip(&fref).enumerate() {
            for c in 0..3 {
                let d = (a[c] - b[c]).abs();
                if d > worst.0 {
                    worst = (d, k);
                }
            }
        }
        if worst.0 > 1e-5 {
            fails.push(format!(
                "{case} {which}: max |ΔF| {:.3e} at atom {}",
                worst.0,
                worst.1 + 1
            ));
        }
    }
    // Coulomb and LJ separately.
    let full = energy::evaluate(&sys, &x, kc).0;
    for (part, ours) in [("coulomb", full.coulomb), ("lj", full.lj)] {
        let r = json["nonbonded_split"][part]["energy"].as_f64().unwrap();
        if (ours - r).abs() > 1e-6 + 1e-9 * r.abs() {
            fails.push(format!("{case} {part}: {ours:.10} vs {r:.10}"));
        }
    }
    fails
}

fn cases(prefix: &str) -> Vec<String> {
    let dir = fixture("ff_openmm/water_ions.json")
        .parent()
        .unwrap()
        .to_path_buf();
    let mut v: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| {
            panic!(
                "{}: {e} (run scripts/forcefield/openmm_reference.py)",
                dir.display()
            )
        })
        .filter_map(|e| {
            let n = e.unwrap().file_name().to_string_lossy().into_owned();
            n.strip_suffix("_system.xml").map(str::to_string)
        })
        .filter(|n| n.starts_with(prefix))
        .collect();
    v.sort();
    v
}

#[test]
fn small_systems_match_openmm() {
    let mut fails = Vec::new();
    let mut n = 0;
    for case in cases("sage_").into_iter().chain(["water_ions".to_string()]) {
        fails.extend(check_case(&case));
        n += 1;
    }
    assert!(n >= 41, "only {n} cases");
    assert!(
        fails.is_empty(),
        "{} failures:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

#[test]
#[ignore = "slow in debug builds; run with --release --ignored"]
fn proteins_match_openmm() {
    let mut fails = Vec::new();
    for case in ["a2a_fixed", "cdk2"] {
        fails.extend(check_case(case));
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

#[test]
fn evaluator_forces_match_finite_differences() {
    let (sys, json) = load_case("sage_openff-2.2.1_00");
    let x = positions(&json);
    let (_, f) = energy::evaluate(&sys, &x, energy::OPENMM_COULOMB);
    let h = 1e-5;
    let mut worst = 0.0f64;
    for a in 0..x.len() {
        for c in 0..3 {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[a][c] += h;
            xm[a][c] -= h;
            let ep: Energies = energy::evaluate(&sys, &xp, energy::OPENMM_COULOMB).0;
            let em: Energies = energy::evaluate(&sys, &xm, energy::OPENMM_COULOMB).0;
            let fd = -(ep.total() - em.total()) / (2.0 * h);
            worst = worst.max((fd - f[a][c]).abs());
        }
    }
    assert!(worst < 1e-5, "max |F − FD| = {worst:e}");
}

#[test]
fn torsion_sign_convention() {
    // Research brief: k = 1 kcal/mol, n = 1, δ = 60°, OpenMM gives 1.8660254038
    // for the +z endpoint and 0.1339745962 for −z.
    use rustfep::ff::system::{Atom, System, Torsion, TorsionTerm};
    let atom = Atom {
        name: "C".into(),
        element: 6,
        mass: 12.0,
        charge: 0.0,
        sigma: 1.0,
        epsilon: 0.0,
        type_name: String::new(),
        residue: 0,
    };
    for (z, want) in [(1.0, 1.8660254037844386), (-1.0, 0.13397459621556151)] {
        let sys = System {
            atoms: vec![atom.clone(); 4],
            propers: vec![Torsion {
                atoms: [0, 1, 2, 3],
                terms: vec![TorsionTerm {
                    periodicity: 1,
                    phase: 60.0,
                    k: 1.0,
                }],
                id: String::new(),
            }],
            ..System::default()
        };
        let x = [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, z],
        ];
        let (e, _) = energy::evaluate(&sys, &x, 0.0);
        assert!((e.proper - want).abs() < 1e-12, "z={z}: {}", e.proper);
    }
}
