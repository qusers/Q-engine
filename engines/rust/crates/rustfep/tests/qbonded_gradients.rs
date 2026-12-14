//! Q bonded derivatives independent of the Fortran gradient (#46, #47).
use rustfep::fep::{QAngleType, QBondType, QImproperType, QTorsionType};
use rustfep::qbonded::{Coupling, MorseState, QBonded, Term};

// Keep the Morse pair separate so neither factor of the product rule
// can mask the other. The 0–2 distance is 2.5 Å.
fn positions(length: f64) -> [f64; 18] {
    [
        0., 0., 0., 1., -0.5, 0.3, 1.5, 2., 0., 0.7, 2.4, 1.1, 3., 1., 0., 3., 1., length,
    ]
}

fn coupled_term() -> Coupling {
    Coupling {
        term: 0,
        bond: 0,
        flag: 0,
    }
}

fn spring(coupled: bool) -> QBonded {
    let mut q = QBonded {
        bonds: vec![],
        bond_types: vec![],
        angles: vec![Term {
            atoms: vec![0, 1, 2],
            cod: vec![1, 0],
        }],
        angle_types: vec![QAngleType {
            fk: 0.,
            ang0: 1.5,
            ureyfk: 7.,
            ureyr0: 2.,
        }],
        torsions: vec![],
        torsion_types: vec![],
        impropers: vec![],
        improper_types: vec![],
        angle_couplings: vec![],
        torsion_couplings: vec![],
        improper_couplings: vec![],
        charmm: true,
        qgpu_singularity: false,
    };
    if coupled {
        q.bonds.push(Term {
            atoms: vec![4, 5],
            cod: vec![1, 1],
        });
        q.bond_types.push(QBondType {
            dmz: 4.,
            amz: 1.5,
            r0: 1.25,
            fk: 0.,
        });
        q.angle_couplings.push(coupled_term());
    }
    q
}

fn evaluate(
    q: &QBonded,
    x: &[f64],
    s: usize,
    lambda: f64,
    m: &mut MorseState,
) -> ([f64; 4], Vec<f64>) {
    let mut d = vec![0.; x.len()];
    let energies = q.state(s, lambda, x, &mut d, m);
    (energies, d)
}

fn check_derivative(q: &QBonded, x: &[f64], lambda: f64) {
    let at = |x: &[f64]| evaluate(q, x, 0, lambda, &mut MorseState::new(q.bonds.len()));
    let (_, d) = at(x);
    let h = 1e-4;
    for (i, &g) in d.iter().enumerate() {
        let energy = |scale: f64| {
            let mut y = x.to_vec();
            y[i] += scale * h;
            lambda * at(&y).0.iter().sum::<f64>()
        };
        let fd = (energy(-2.) - 8. * energy(-1.) + 8. * energy(1.) - energy(2.)) / (12. * h);
        assert!(
            (fd - g).abs() <= 1e-6 * (1. + g.abs()),
            "λ={lambda} component {i}: FD {fd} vs {g}"
        );
    }
}

fn morse_terms(flag: i32) -> QBonded {
    let mut q = spring(true);
    q.angle_types[0].fk = 6.0;
    q.angles[0].cod[1] = 1;
    let term = Term {
        atoms: vec![0, 1, 2, 3],
        cod: vec![1, 1],
    };
    q.torsions.push(term.clone());
    q.torsion_types.push(QTorsionType {
        fk: 1.7,
        rmult: 2.,
        deltor: 0.,
    });
    q.torsion_couplings.push(coupled_term());
    q.impropers.push(term);
    q.improper_types.push(QImproperType { fk: 5., imp0: 0.1 });
    q.improper_couplings.push(Coupling {
        flag,
        ..coupled_term()
    });
    q
}

#[test]
fn morse_product_rule() {
    for flag in [0, 1] {
        let q = morse_terms(flag);
        for length in [1., 1.75] {
            for lambda in [0., 0.25, 1.] {
                check_derivative(&q, &positions(length), lambda);
            }
        }
    }
}

#[test]
fn rest_torsion_morse_product_rule() {
    let scale = 0.5;
    let lambda = 0.375;
    let q = morse_terms(0);
    let mut reference = q.clone();
    reference.torsion_types[0].fk *= scale;
    let x = positions(1.75);
    let mut d = [0.; 18];
    let e = q.state_rest(0, lambda, scale, &x, &mut d, &mut MorseState::new(1));
    let (want, expected) = evaluate(&reference, &x, 0, lambda, &mut MorseState::new(1));
    assert_ne!(want[2], 0.);
    assert_eq!([e[0], e[1], scale * e[2], e[3]], want);
    // The Morse pair is separate from the torsion; compare both factors.
    for (&g, r) in d.iter().zip(expected) {
        assert!((g - r).abs() <= 1e-12 * (1. + r.abs()));
    }
    check_derivative(&reference, &x, lambda);
}

#[test]
fn absent_morse_bond_is_dissociated() {
    for flag in [0, 1] {
        let mut q = morse_terms(flag);
        q.bonds[0].cod[1] = 0;
        // An absent bond turns off every ordinary coupling; with
        // flag 1 only the uncoupled improper survives.
        let mut limit = q.clone();
        limit.angles[0].cod[1] = 0;
        limit.torsions[0].cod[1] = 0;
        limit.impropers[0].cod[1] = flag;
        limit.improper_couplings.clear();
        let x = positions(1.75);
        let mut cache = MorseState::new(1);
        let expected = evaluate(&limit, &x, 1, 0.25, &mut cache);
        assert_eq!(expected.0[3] > 0., flag == 1);
        assert_eq!(evaluate(&q, &x, 1, 0.25, &mut cache), expected);

        // A previous state at a different geometry and λ must not
        // change the energy or feed its weighted gradient into state 2.
        evaluate(&q, &positions(1.5), 0, 0.75, &mut cache);
        assert!(cache.e_morse_d[0] > 0.);
        let got = evaluate(&q, &x, 1, 0.25, &mut cache);
        assert_eq!(got.0, expected.0, "flag {flag}: stale coupling energy");
        assert_eq!(got.1, expected.1, "flag {flag}: stale coupling gradient");
        assert_eq!(cache, MorseState::new(1));
    }
}

#[test]
fn urey_bradley_distance_gradient() {
    for coupled in [false, true] {
        let q = spring(coupled);
        for length in [1., 1.75] {
            let x = positions(length);
            for lambda in [0., 0.25, 1.] {
                check_derivative(&q, &x, lambda);
                let (e, d) = evaluate(&q, &x, 0, lambda, &mut MorseState::new(q.bonds.len()));
                let gamma = if coupled && length > 1.25 {
                    let t = (-1.5 * (length - 1.25)).exp();
                    t * (2. - t)
                } else {
                    1.
                };
                assert!((e[1] - gamma * 1.75).abs() < 1e-12);
                for (i, component) in [0.6, 0.8, 0.].into_iter().enumerate() {
                    let want = lambda * gamma * 7. * component;
                    assert!((d[i] + want).abs() < 1e-12);
                    assert_eq!(d[3 + i], 0.);
                    assert!((d[6 + i] - want).abs() < 1e-12);
                }
            }
        }
    }
}
