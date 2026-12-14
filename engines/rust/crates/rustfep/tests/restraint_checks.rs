//! #42: Q ebb00769, md.f90::initialize / prep_coord / p_restrain.
//! Synthetic sphere: atom 1 is the solute; residue 2 contains atoms 2..=4.

use rustfep::prestrain::{InputRestraints, RestraintEnergies};
use rustfep::{input, topology};

fn top() -> topology::Topology {
    topology::parse(
        "Q topology file
VERSION 5.06
END
4 1
1 0 0  2 0 0  3 0 0  4 0 0
atom codes
1 1 1 1
0 0 bonds
0 bond codes
0 0 angles
0 angle codes
0 0 torsions
0 torsion codes
0 0 impropers
0 1 improper codes
4 charges
0 0 0 0
2 1 1 charge groups
1 1
1
3 2
2 3 4
1 atom type
2 arithmetic
0.5 332
masses
12
A1
1
B1
1
A2
1
B2
1
A3
1
B3
1
0 type-2 pairs
0 neighbours
0000000000000000000000000
0 long neighbours
0 exclusions
0000000000000000000000000
0 long exclusions
2 1 residues
1 2
residue names
SOL  WAT
2 molecules
1 2
atom type names
C
sybyl types
C.3
0
20 20
0 0 0
0 0 0
0 0
FFFF
",
    )
    .unwrap()
}

fn parse(extra: &str) -> input::QdynInput {
    input::parse(&format!(
        "[MD]
steps 1
stepsize 1
temperature 300
initial_temperature 300
[files]
topology sys.top
final final.re
{extra}\n"
    ))
    .unwrap()
}

#[test]
fn raw_reader_keeps_q_record_width_and_optional_center() {
    // The second state digit and the optional center mode are in column 81.
    let inp = parse(&format!(
        "[atom_restraints]\n{:<79}10\n[sequence_restraints]\n{:<80}2\n1 2 4 1",
        "1 0 0 0 1 1 1", "1 2 4 1"
    ));
    assert_eq!(inp.atom_restraints[0].ipsi, 1);
    assert!(inp.sequence_restraints.iter().all(|r| r.to_center == 0));
    assert!(
        parse("[PBC]\n[wall_restraints]\nignored")
            .wall_restraints
            .is_none()
    );
}

#[test]
fn reject_bad_indices_at_construction_not_in_the_historical_reader() {
    let top = top();
    for row in [
        "[sequence_restraints]\n0 4 5 1",
        "[sequence_restraints]\n1 5 5 1",
        "[atom_restraints]\n-1 0 0 0 1 1 1 0",
        "[atom_restraints]\n4 0 0 0 1 1 1 1", // no FEP states
        "[angle_restraints]\n1 2 0 90 2 0",
        "[angle_restraints]\n1 2 4 90 2 -1",
        "[wall_restraints]\n0 4 1 2 3 4 1",
        "[wall_restraints]\n1 5 1 2 3 4 1",
        "[distance_restraints]\n1 0 0 2 2 0",
        "[distance_restraints]\n1 4 0 2 2 -1",
        "[distance_restraints]\n0 2:3 0 2 2 0",
        "[distance_restraints]\n1:1 5 0 2 2 0",
        "[distance_restraints]\n0:1 4 0 2 2 0",
        "[distance_restraints]\n1 3:1 0 2 2 0",
        "[distance_restraints]\n1 2:0 0 2 2 0", // would select the preceding residue
        "[distance_restraints]\n1:2 4 0 2 2 0",
        "[distance_restraints]\n1 2:4 0 2 2 0",
    ] {
        let err = InputRestraints::new(&top, &parse(row)).unwrap_err();
        assert!(err.contains("restraint"), "{row}: {err}");
    }
}

fn evaluate(extra: &str) -> (RestraintEnergies, [f64; 12]) {
    let top = top();
    let inp = parse(extra);
    let terms = InputRestraints::new(&top, &inp).unwrap();
    let mut x = top.xtop.clone();
    x[6] += 1.0;
    x[9] += 1.0;
    let mut d = [0.0; 12];
    let e = terms.energy(&inp.lambdas, &x, &mut d);
    (e, d)
}

#[test]
fn ranges_include_the_last_atom_and_keep_q_loop_order() {
    let (e, d) = evaluate(
        "[sequence_restraints]\n3 4 2 1\n4 4 4 1\n4 3 100 1\n[wall_restraints]\n4 4 2 2 1 0 1",
    );
    // Sequence displacements 1 and 1, plus atom 4 at 3 beyond the wall.
    assert_eq!(e.protein, 2.0 + 2.0 + 9.0);
    assert_eq!((d[6], d[9]), (2.0, 2.0 + 4.0 + 6.0));
}

#[test]
fn mixed_distance_labels_resolve_to_absolute_atoms() {
    let (e, d) = evaluate("[distance_restraints]\n1 4 0 2 2 0");
    assert_eq!((e.protein, d[0], d[9]), (4.0, -4.0, 4.0));
    for atoms in ["1:1 4", "1 2:3", "1:1 2:3"] {
        let row = format!("[distance_restraints]\n{atoms} 0 2 2 0");
        assert_eq!(evaluate(&row), (e.clone(), d));
    }
}

#[test]
fn zero_is_unweighted_and_the_last_state_uses_its_lambda() {
    let all = "[atom_restraints]\n4 4 0 0 2 2 2 0";
    let (e, d) = evaluate(all);
    assert_eq!((e.protein, d[9]), (1.0, 2.0));
    assert!(e.states.is_empty());
    let (e, d) = evaluate(&format!(
        "fep sys.fep\n[lambdas]\n0.75 0.25\n{all}\n4 4 0 0 4 4 4 2"
    ));
    assert_eq!(e.protein, 0.0);
    assert_eq!(e.states, [1.0, 3.0]);
    assert_eq!(d[9], 2.0 + 0.25 * 4.0);
}
