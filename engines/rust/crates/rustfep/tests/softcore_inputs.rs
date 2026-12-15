//! Criterion C2 (specifications/softcore-nonlinear.md): the nonlinear soft-core
//! inputs are read as Q branch `feature/softcore-charge-changing`
//! (`998f7498a4`) reads them, and each of its refusals is a rustFEP error
//! naming the same condition.

use rustfep::fep::{self, SoftcoreMethod};
use rustfep::input::{self, ForeignMode, LambdaScaling, QdynInput};
use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::topology::{self, Boundary, Topology};
use serde_json::Value;

fn meta(case: &str) -> Value {
    serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("softcore/{case}.json"))).unwrap(),
    )
    .unwrap()
}

struct Base {
    top: Topology,
    fep: String,
    inp: String,
}

fn base(case: &str) -> Base {
    let m = meta(case);
    Base {
        top: topology::read(&fixture(&format!(
            "softcore/{}",
            m["topology"].as_str().unwrap()
        )))
        .unwrap(),
        fep: m["fep"].as_str().unwrap().to_string(),
        inp: m["input"].as_str().unwrap().to_string(),
    }
}

fn fep_err(top: &Topology, text: &str, want: &str) {
    match fep::load(text, top) {
        Ok(_) => panic!("FEP file accepted; expected: {want}"),
        Err(e) => assert!(e.0.contains(want), "FEP error {:?}, expected {want:?}", e.0),
    }
}

fn sys_err(top: &Topology, fep_text: &str, inp: &QdynInput, want: &str) {
    let f = fep::load(fep_text, top).unwrap();
    match System::try_new(top, Some(&f), inp) {
        Ok(_) => panic!("accepted; expected: {want}"),
        Err(e) => assert!(e.contains(want), "error {e:?}, expected {want:?}"),
    }
}

fn input_err(text: &str, want: &str) {
    match input::parse(text) {
        Ok(_) => panic!("input accepted; expected: {want}"),
        Err(e) => assert!(
            e.0.contains(want),
            "input error {:?}, expected {want:?}",
            e.0
        ),
    }
}

fn set_key(fep: &str, line: &str) -> String {
    fep.replacen(
        "softcore_use_max_potential off\n",
        &format!("softcore_use_max_potential off\n{line}\n"),
        1,
    )
}

#[test]
fn parameters_and_defaults_are_read_as_the_branch() {
    let b = base("gapsys_arithmetic_l050");
    let f = fep::load(&b.fep, &b.top).unwrap();
    assert_eq!(
        f.softcore_method,
        SoftcoreMethod::Gapsys {
            alpha_lj: 0.85,
            alpha_q: 3.0,
            sigma_q: 1.0
        }
    );
    let text = set_key(
        &b.fep,
        "gapsys_scale_linpoint_lj 0.7\ngapsys_scale_linpoint_q 2.5\ngapsys_sigma_q 0",
    );
    let f = fep::load(&text, &b.top).unwrap();
    assert_eq!(
        f.softcore_method,
        SoftcoreMethod::Gapsys {
            alpha_lj: 0.7,
            alpha_q: 2.5,
            sigma_q: 0.0
        }
    );
    let text = b
        .fep
        .replace("softcore_method gapsys", "softcore_method BEUTLER");
    let f = fep::load(&text, &b.top).unwrap();
    assert_eq!(
        f.softcore_method,
        SoftcoreMethod::Beutler {
            alpha_lj: 0.5,
            alpha_c: 100.0
        }
    );
    // [softcore] values are flags: magnitude ignored, |alpha| > 1e-6.
    let text = b.fep.replace("1 1 0\n", "1 7.5 0\n");
    let f = fep::load(&text, &b.top).unwrap();
    assert!(f.softcore_enabled()[0][0] && !f.softcore_enabled()[0][1]);
    // qdyn keys.
    let inp = input::parse(&b.inp).unwrap();
    assert_eq!(inp.foreign_mode, ForeignMode::Correction);
    assert!(inp.foreign_lambdas.is_empty() && !inp.perstate_born && !inp.wpol_frozen);
    let c = input::parse(
        &std::fs::read_to_string(fixture("softcore/drv_gapsys_arithmetic_charge.inp")).unwrap(),
    )
    .unwrap();
    assert_eq!(c.foreign_mode, ForeignMode::Validate);
    assert_eq!(c.foreign_lambdas, vec![0.0, 0.0001, 0.5, 0.9999, 1.0]);
    assert!(c.perstate_born && c.wpol_frozen && c.wpol_zero_offsets);
    assert_eq!(c.born_eps, Some(80.0));
}

#[test]
fn fep_file_refusals() {
    let b = base("gapsys_arithmetic_l050");
    let (top, fep) = (&b.top, &b.fep);
    for line in [
        "gapsys_scale_linpoint_lj 1.5",
        "gapsys_scale_linpoint_lj 0",
        "gapsys_scale_linpoint_q 0",
        "gapsys_sigma_q -1",
    ] {
        fep_err(
            top,
            &set_key(fep, line),
            "invalid nonlinear softcore parameters",
        );
    }
    let beutler = fep.replace("softcore_method gapsys", "softcore_method beutler");
    for line in ["beutler_alpha_lj 0", "beutler_alpha_c -2"] {
        fep_err(
            top,
            &set_key(&beutler, line),
            "beutler requires positive finite alpha_lj and alpha_c",
        );
    }
    fep_err(
        top,
        &fep.replace(
            "softcore_use_max_potential off",
            "softcore_use_max_potential on",
        ),
        "nonlinear softcore requires softcore_use_max_potential off",
    );
    fep_err(
        top,
        &fep.replace("softcore_method gapsys", "softcore_method BEUTLER_COUL"),
        "Unknown softcore_method: BEUTLER_COUL",
    );
    fep_err(
        top,
        &fep.replace("2 1 0\n", "1 1 0\n"),
        "erroneous softcore section",
    );
    fep_err(
        top,
        &fep.replace("2 1 0\n", "2 nan 0\n"),
        "erroneous softcore section",
    );
}

#[test]
fn get_fep_refusals() {
    let b = base("gapsys_arithmetic_l050");
    let (top, fep) = (&b.top, &b.fep);
    let inp = input::parse(&b.inp).unwrap();
    let with = |f: &dyn Fn(&mut QdynInput)| {
        let mut i = inp.clone();
        f(&mut i);
        i
    };
    let two = "nonlinear softcore requires two FEP states and two lambda weights";
    sys_err(top, fep, &with(&|i| i.lambdas = vec![1.0]), two);
    sys_err(
        top,
        fep,
        &with(&|i| i.lambdas = vec![f64::NAN, 0.5]),
        "requires finite lambda weights",
    );
    sys_err(
        top,
        fep,
        &with(&|i| i.lambdas = vec![0.6, 0.6]),
        "must be in [0,1] and sum to one",
    );
    sys_err(
        top,
        fep,
        &with(&|i| i.lambdas = vec![1.5, -0.5]),
        "must be in [0,1] and sum to one",
    );
    // Linear (STANDARD) soft-core with foreign targets is allowed since G5
    // (exact algebraic recombination for HREX/REST2); verify it is accepted.
    let standard = fep.replace("softcore_method gapsys", "softcore_method STANDARD");
    let f_std = fep::load(&standard, top).unwrap();
    assert!(
        System::try_new(top, Some(&f_std), &with(&|i| i.foreign_lambdas = vec![0.5])).is_ok(),
        "STANDARD FEP with [foreign_lambdas] should be accepted (G5)"
    );
    // No [change_atoms] (and no [softcore], which needs it).
    let cut = |t: &str, from: &str, to: &str| {
        let (a, rest) = t.split_once(from).unwrap();
        let (_, c) = rest.split_once(to).unwrap();
        format!("{a}{to}{c}")
    };
    let no_types = cut(fep, "[change_atoms]", "[change_charges]");
    let no_types = no_types.split("[softcore]").next().unwrap().to_string();
    sys_err(
        top,
        &no_types,
        &inp,
        "requires [atom_types] and [change_atoms]",
    );
    // Periodic boundary.
    let mut boxed = top.clone();
    boxed.boundary = Boundary::Periodic {
        boxlength: [40.0; 3],
        boxcenter: [0.0; 3],
    };
    let f = fep::load(fep, top).unwrap();
    let e = System::try_new(&boxed, Some(&f), &inp)
        .err()
        .expect("box accepted");
    assert!(
        e.contains("does not yet support periodic boundaries"),
        "{e}"
    );
    // NEQ: Gapsys is a rustFEP extension (docs/neq.md, "Gapsys NEQ");
    // Beutler and foreign targets stay refused.
    let neq = |i: &mut QdynInput| {
        i.lambda_scaling = Some(LambdaScaling {
            scaling_parameter: "linear".into(),
            l_sigmoid: 1.0,
            ..LambdaScaling::default()
        })
    };
    let beutler = fep.replace("softcore_method gapsys", "softcore_method beutler");
    sys_err(
        top,
        &beutler,
        &with(&|i| neq(i)),
        "NEQ lambda scaling is implemented for GAPSYS only",
    );
    sys_err(
        top,
        fep,
        &with(&|i| {
            neq(i);
            i.foreign_lambdas = vec![i.lambdas[1]];
        }),
        "NEQ lambda scaling does not support [foreign_lambdas]",
    );
    let offd = format!("{fep}[off_diagonals]\n1 2 1 2 1.0 0.5\n");
    sys_err(
        top,
        &offd,
        &inp,
        "does not yet support EVB off-diagonal elements",
    );
    let monitor = format!("{fep}[monitor_groups]\n1 2\n3 4\n[monitor_group_pairs]\n1 2\n");
    sys_err(
        top,
        &monitor,
        &inp,
        "does not yet support nonbonded monitor groups",
    );
    sys_err(
        top,
        fep,
        &with(&|i| i.iene_cycle = 5),
        "production energy output requires [foreign_lambdas] direct-H targets",
    );
    // G7 I1/I3: QGPU allows [foreign_lambdas] without listing the source state-2 weight.
    let f_nl = fep::load(fep, top).unwrap();
    assert!(
        System::try_new(
            top,
            Some(&f_nl),
            &with(&|i| i.foreign_lambdas = vec![0.0, 1.0])
        )
        .is_ok(),
        "[foreign_lambdas] without source weight should be accepted (G7)"
    );
    sys_err(
        top,
        &set_key(fep, "qq_use_library_charges on"),
        &inp,
        "does not yet support qq_use_library_charges",
    );
    let off = fep.replace(
        "1 1 0\n2 1 0\n3 1 0\n4 1 0\n",
        "1 0 0\n2 0 0\n3 0 0\n4 0 0\n",
    );
    sys_err(top, &off, &inp, "no [softcore] activation flags are set");
    sys_err(
        top,
        &fep.replace("2 1 0\n", "2 1 1\n"),
        &inp,
        "incorrectly enables a state-2 DUM atom",
    );
    // Atoms 2 and 4 appear instead of vanishing (the net charge stays 0).
    let reversed = fep
        .replace("2 C DUM", "2 DUM C")
        .replace("2 -0.115 0", "2 0 -0.115")
        .replace("4 H DUM", "4 DUM H")
        .replace("4 0.115 0", "4 0 0.115");
    sys_err(
        top,
        &reversed,
        &inp,
        "incorrectly enables a state-1 DUM atom",
    );
    sys_err(
        top,
        &fep.replace("2 1 0\n", "2 0 0\n"),
        &inp,
        "missing real-state activation for a real->DUM atom",
    );
    sys_err(
        top,
        &reversed
            .replace("2 1 0\n", "2 0 0\n")
            .replace("4 1 0\n", "4 0 1\n"),
        &inp,
        "missing real-state activation for a DUM->real atom",
    );
    // Charge-changing perturbations (charges sum to -0.115*2+0.23 -> -1).
    let c = base("gapsys_arithmetic_charge_l050");
    let cin = input::parse(&c.inp).unwrap();
    assert!(cin.perstate_born && !cin.wpol_born);
    sys_err(
        top,
        &c.fep,
        &{
            let mut i = cin.clone();
            i.wpol_born = true;
            i
        },
        "charge-changing nonlinear softcore requires charge_correction off",
    );
    sys_err(
        top,
        &c.fep,
        &{
            let mut i = cin.clone();
            i.perstate_born = false;
            i
        },
        "charge-changing nonlinear softcore requires perstate_born_correction on",
    );
    // An atom that keeps its charge but loses its wall needs activation.
    sys_err(
        top,
        &c.fep.replace("1 1 0\n", "1 0 0\n"),
        &cin,
        "missing state-1 activation for an atom whose LJ vanishes in state 2",
    );
    let back = c
        .fep
        .replace("1 C DUM", "1 DUM C")
        .replace("1 -0.115 -0.5", "1 -0.5 -0.115")
        .replace("1 1 0\n", "1 0 0\n");
    sys_err(
        top,
        &back,
        &cin,
        "missing state-2 activation for an atom whose LJ vanishes in state 1",
    );
}

#[test]
fn qdyn_input_refusals() {
    let text =
        std::fs::read_to_string(fixture("softcore/drv_gapsys_arithmetic_charge.inp")).unwrap();
    assert!(input::parse(&text).is_ok());
    input_err(
        &text.replace(
            "foreign_hamiltonian_mode validate",
            "foreign_hamiltonian_mode exact",
        ),
        "unknown foreign_hamiltonian_mode: EXACT",
    );
    input_err(
        &text.replace(
            "polarization_adaptation off",
            "polarization_adaptation maybe",
        ),
        "polarization_adaptation must be on or off",
    );
    input_err(
        &text.replace("polarization_adaptation off", "polarization_adaptation on"),
        "polarization_zero_offsets on requires polarization_adaptation off",
    );
    input_err(
        &text.replace("polarization on", "polarization off"),
        "polarization_zero_offsets on requires polarization on",
    );
    input_err(
        &text.replace("born_dielectric 80.0", "born_dielectric 1.0"),
        "born_dielectric must be > 1 for perstate_born_correction",
    );
    input_err(
        &text.replace("\n0.9999\n", "\n1.5\n"),
        "invalid [foreign_lambdas] entry 4",
    );
    input_err(
        &text.replace("\n0.9999\n", "\n0.5\n"),
        "duplicate [foreign_lambdas] entry 4",
    );
    // G7 I1/I3: QGPU allows [foreign_lambdas] with energy=0 (final_foreign_work only).
    assert!(
        input::parse(
            &text
                .replace("energy 5\n", "energy 0\n")
                .replace("energy run.en\n", ""),
        )
        .is_ok(),
        "[foreign_lambdas] with energy=0 should be accepted (G7)"
    );
}
