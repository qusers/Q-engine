//! Independent planar limits for Q dihedrals (#49).
use rustfep::fep::{QImproperType, QTorsionType};
use rustfep::qbonded::{MorseState, QBonded, Term};
use std::f64::consts::{PI, TAU};

const K: f64 = 6.0;
const LAMBDA: f64 = 0.375;

fn term(torsion: bool, phase: f64, nonlinear: bool) -> QBonded {
    let t = Term {
        atoms: vec![0, 1, 2, 3],
        cod: vec![1],
    };
    QBonded {
        bonds: vec![],
        bond_types: vec![],
        angles: vec![],
        angle_types: vec![],
        torsions: if torsion { vec![t.clone()] } else { vec![] },
        torsion_types: vec![QTorsionType {
            fk: K,
            rmult: -2.,
            deltor: phase,
        }],
        impropers: if torsion { vec![] } else { vec![t] },
        improper_types: vec![QImproperType { fk: K, imp0: phase }],
        angle_couplings: vec![],
        torsion_couplings: vec![],
        improper_couplings: vec![],
        charmm: false,
        qgpu_singularity: nonlinear,
    }
}

fn evaluate(q: &QBonded, x: &[f64; 12]) -> (f64, [f64; 12]) {
    let mut d = [0.; 12];
    let e = q.state(0, LAMBDA, x, &mut d, &mut MorseState::new(0));
    (e.iter().sum(), d)
}

// The j-k axis is +x. At the trans plane use a literal zero, not sin(π).
fn chain(trans: bool, offset: f64) -> [f64; 12] {
    let (s, c) = offset.sin_cos();
    [
        0.,
        1.,
        0.,
        0.,
        0.,
        0.,
        1.,
        0.,
        0.,
        1.,
        if trans { -c } else { c },
        s,
    ]
}

fn limits(torsion: bool, nonlinear: bool) {
    for phase in [0.4, 0.] {
        let q = term(torsion, phase, nonlinear);
        for trans in [false, true] {
            for offset in [1e-8, -1e-8, 1e-13, -1e-13, 0., 1e-4, -1e-4, 2e-4, -2e-4] {
                let x = chain(trans, offset);
                let phi = if trans {
                    (PI - offset.abs()).copysign(offset)
                } else {
                    offset
                };
                let (e, dv) = if torsion {
                    let arg = -2. * phi - phase;
                    (K * (1. + arg.cos()), 2. * K * arg.sin())
                } else {
                    let mut arg = phi - phase;
                    if arg < -PI {
                        arg += TAU;
                    }
                    (0.5 * K * arg * arg, K * arg)
                };
                let (energy, d) = evaluate(&q, &x);
                let context = format!(
                    "torsion={torsion} nonlinear={nonlinear} phase={phase} trans={trans} offset={offset:e}"
                );
                assert!(
                    (energy - e).abs() <= 1e-7 * (1. + e.abs()),
                    "{context}: energy {energy} vs {e}"
                );
                let cusp = !torsion && phase == 0. && trans && offset == 0.;
                // For this chain both outer bonds are perpendicular to j-k.
                // Thus j and k receive the negatives of i and l respectively.
                let a = LAMBDA * dv;
                let expected = [
                    0.,
                    0.,
                    -a,
                    0.,
                    0.,
                    a,
                    0.,
                    a * x[11],
                    -a * x[10],
                    0.,
                    -a * x[11],
                    a * x[10],
                ];
                for (i, (&g, want)) in d.iter().zip(expected).enumerate() {
                    if cusp {
                        assert!(
                            g.is_finite() && g.abs() <= LAMBDA * K * PI + 1e-12,
                            "{context}: {g}"
                        );
                    } else {
                        assert!(
                            (g - want).abs() <= 1e-7 * (1. + want.abs()),
                            "{context}: gradient {i} {g} vs {want}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn planar_torsion_linear() {
    limits(true, false);
}

#[test]
fn planar_torsion_nonlinear() {
    limits(true, true);
}

#[test]
fn planar_improper() {
    for nonlinear in [false, true] {
        limits(false, nonlinear);
    }
}

#[test]
fn rest_planar_torsion_gradient() {
    let scale = 0.5;
    let h = 1e-4;
    for nonlinear in [false, true] {
        let q = term(true, 0.4, nonlinear);
        for trans in [false, true] {
            for offset in [0., 1e-8, -1e-8] {
                let x = chain(trans, offset);
                let (raw, unit) = evaluate(&q, &x);
                let mut d = [0.; 12];
                let e = q.state_rest(0, LAMBDA, scale, &x, &mut d, &mut MorseState::new(0));
                assert_eq!(e[2], raw);
                assert!(d[2].abs() > 0.5);
                for (i, &g) in d.iter().enumerate() {
                    let scaled = scale * unit[i];
                    assert!((g - scaled).abs() <= 1e-12 * (1. + scaled.abs()));
                    let energy = |step: f64| {
                        let mut y = x;
                        y[i] += step * h;
                        LAMBDA * scale * evaluate(&q, &y).0
                    };
                    let fd =
                        (energy(-2.) - 8. * energy(-1.) + 8. * energy(1.) - energy(2.)) / (12. * h);
                    assert!(
                        (fd - g).abs() <= 1e-6 * (1. + g.abs()),
                        "nonlinear={nonlinear} trans={trans} offset={offset:e}: {i} FD {fd} vs {g}"
                    );
                }
            }
        }
    }
}

#[test]
fn planar_cartesian_derivatives() {
    for nonlinear in [false, true] {
        for torsion in [true, false] {
            let q = term(torsion, 0.4, nonlinear);
            for trans in [false, true] {
                for offset in [0., 1e-8, -1e-8, 1e-4, -1e-4] {
                    let mut x = chain(trans, offset);
                    // Skew the outer bonds and rotate around z. No zero
                    // projections along j-k to mask centre-atom errors.
                    x[0] += 0.3;
                    x[9] -= 0.2;
                    for p in x.as_chunks_mut::<3>().0 {
                        (p[0], p[1]) = (0.6 * p[0] - 0.8 * p[1], 0.8 * p[0] + 0.6 * p[1]);
                    }
                    let (_, d) = evaluate(&q, &x);
                    for c in 0..3 {
                        let net = d[c..].iter().step_by(3).sum::<f64>();
                        assert!(net.abs() < 1e-10, "net gradient {net}");
                    }
                    let h = 1e-4;
                    for (i, &g) in d.iter().enumerate() {
                        let energy = |scale: f64| {
                            let mut y = x;
                            y[i] += scale * h;
                            LAMBDA * evaluate(&q, &y).0
                        };
                        let fd = (energy(-2.) - 8. * energy(-1.) + 8. * energy(1.) - energy(2.))
                            / (12. * h);
                        assert!(
                            (fd - g).abs() <= 1e-6 * (1. + g.abs()),
                            "torsion={torsion} nonlinear={nonlinear} trans={trans} offset={offset:e}: component {i} FD {fd} vs {g}"
                        );
                    }
                }
            }
        }
    }
}
