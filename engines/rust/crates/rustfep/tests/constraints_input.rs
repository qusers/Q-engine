//! Criterion C1 of specifications/lincs-settle.md: which constraint rules an input
//! selects, and the inputs Q `dev` `74f4739c` rejects (`initialize`,
//! `init_settle`) end in an error, not a panic.

use rustfep::input::{self, ConstraintAlgorithm as A, ConstraintRules, QdynInput};
use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::topology;

fn md(keys: &str) -> String {
    format!(
        "[MD]
steps                     10
stepsize                  1.0
temperature               300.0
bath_coupling             100.0
random_seed               1
initial_temperature       300.0
{keys}
[files]
topology                  system.top
final                     final.re
"
    )
}

fn parse(keys: &str) -> Result<QdynInput, String> {
    input::parse(&md(keys)).map_err(|e| e.to_string())
}

fn rejected(keys: &str, why: &str) {
    match parse(keys) {
        Ok(_) => panic!("accepted: {keys}"),
        Err(e) => assert!(e.contains(why), "{keys}: {e}"),
    }
}

#[test]
fn rules_and_algorithms() {
    // No constraint keys or only Q main's keys: Q main.
    for keys in [
        "",
        "shake_solvent             on\nshake_hydrogens           on\n",
    ] {
        let q = parse(keys).unwrap();
        assert_eq!(q.constraint_rules, ConstraintRules::Main, "{keys}");
    }
    // A dev-only key: dev rules, default LINCS SETTLE.
    let q = parse("constrain_hydrogens       on\n").unwrap();
    assert_eq!(q.constraint_rules, ConstraintRules::Dev);
    assert_eq!(
        (q.solute_constraint, q.solvent_constraint),
        (A::Lincs, A::Settle)
    );
    assert!(q.shake_solvent && !q.shake_solute && q.shake_hydrogens);
    // Legacy keys under dev rules: SHAKE SHAKE.
    let q = parse("constraint_rules          dev\nshake_solute              on\n").unwrap();
    assert_eq!(
        (q.solute_constraint, q.solvent_constraint),
        (A::Shake, A::Shake)
    );
    assert!(q.shake_solute && q.shake_solvent);
    // dev rules with no keys at all: LINCS SETTLE.
    let q = parse("constraint_rules          dev\n").unwrap();
    assert_eq!(
        (q.solute_constraint, q.solvent_constraint),
        (A::Lincs, A::Settle)
    );
    // Case-insensitive algorithm names.
    let q = parse("constraint_algorithm      lincs Lincs\n").unwrap();
    assert_eq!(
        (q.solute_constraint, q.solvent_constraint),
        (A::Lincs, A::Lincs)
    );
}

#[test]
fn dev_rejections() {
    rejected(
        "constrain_solvent         on\nshake_solvent             on\n",
        "specify only constrain_solvent",
    );
    rejected(
        "constraint_algorithm      LINCS\n",
        "requires solute and solvent",
    );
    rejected(
        "constraint_algorithm      SETTLE SHAKE\n",
        "unsupported solute",
    );
    rejected(
        "constraint_algorithm      SHAKE RATTLE\n",
        "unsupported solvent",
    );
    rejected("constrain_solute          maybe\n", "must be on or off");
    rejected(
        "constraint_rules          main\nconstrain_solute          on\n",
        "needs constraint_rules dev",
    );
    rejected("constraint_rules          q7\n", "must be main or dev");
    rejected(
        "constrain_solute          on\nexcluded_thermostat       frozen\n",
        "excluded_thermostat",
    );
}

/// Minimisation under dev rules (docs/minimise-constraints.md, decision 1):
/// accepted; FIRE is the default there, as in Q dev, and Q main's steepest
/// descent stays the default under main rules.
#[test]
fn dev_minimisation_defaults_to_fire() {
    use rustfep::input::MinMethod;
    let q = parse("constrain_solute          on\nminimize                  on\n").unwrap();
    assert_eq!(q.min_method, Some(MinMethod::Fire));
    let q = parse("constrain_solute          on\nminimize                  on\nminimize_method           sd\n")
        .unwrap();
    assert_eq!(q.min_method, Some(MinMethod::SteepestDescent));
    let q = parse("shake_solvent             on\nminimize                  on\n").unwrap();
    assert_eq!(q.min_method, None);
}

#[test]
fn settle_needs_hoh() {
    let mut top = topology::read(&fixture("sphere/na_water_shake_constraints.top")).unwrap();
    let inp = parse("constraint_algorithm      SHAKE SETTLE\n").unwrap();
    assert!(System::try_new(&top, None, &inp).is_ok());
    let last = top.residues.len() - 1;
    top.residues[last].name = "WAT".into();
    let e = System::try_new(&top, None, &inp).err().unwrap();
    assert!(e.contains("HOH"), "{e}");
    // Q main's rules do not care about the solvent's name. Neither
    // implicit solvent SHAKE nor explicit main rules restore ready bits.
    for keys in [
        "",
        "constraint_rules main\n",
        "shake_solvent on\n",
        "constraint_rules dev\nshake_solvent on\n",
    ] {
        let inp = parse(keys).unwrap();
        let sys = System::try_new(&top, None, &inp).unwrap();
        assert!(sys.shake.strict && sys.shake.constraints() > 0, "{keys}");
        assert_eq!(sys.shake.constraints(), sys.constraint_count(), "{keys}");
    }
}
