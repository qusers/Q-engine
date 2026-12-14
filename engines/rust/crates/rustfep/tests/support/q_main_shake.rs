//! Restore Q main's ready bits and original molecule boundaries only
//! for tests that replay its unpatched SHAKE results (#51).
use rustfep::fep::Fep;
use rustfep::input::{ConstraintRules, QdynInput};
use rustfep::md::System;
use rustfep::shake::{Shake, ShakeFlags, ShakeOwners};
use rustfep::topology::Topology;
use serde_json::Value;

pub fn replay(sys: &mut System, top: &Topology, fep: &Fep, inp: &QdynInput, meta: &Value) {
    assert_eq!(meta["q_revision"], rustfep::Q_REVISION);
    assert_eq!(inp.constraint_rules, ConstraintRules::Main);
    assert!(sys.shake.strict && sys.shake.constraints() > 0);
    let old = Shake::with_owners(
        top,
        Some(fep),
        &inp.lambdas,
        ShakeFlags {
            solvent: inp.shake_solvent,
            solute: inp.shake_solute,
            hydrogens: inp.shake_hydrogens,
        },
        &sys.sp.excl,
        ShakeOwners {
            strict: false,
            ..ShakeOwners::main()
        },
        &sys.mass,
    );
    assert_eq!(sys.shake.constraints(), old.constraints());
    assert_eq!(sys.shake.removed_bonds, old.removed_bonds);
    assert_eq!(sys.shake.cleared_angles, old.cleared_angles);
    assert_eq!(sys.shake.ndegf, old.ndegf);
    assert_eq!(sys.shake.ndegfree, old.ndegfree);
    sys.shake = old;
}
