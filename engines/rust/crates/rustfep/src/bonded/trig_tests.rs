use super::*;

const TERM: DihedralTerm = DihedralTerm {
    i: 0,
    j: 1,
    k: 2,
    l: 3,
    cod: 1,
};

fn terms(rmult: f32, delta: f32) -> BondedTerms {
    BondedTerms {
        ff_type: FF_AMBER,
        qgpu_singularity: false,
        bonds: vec![],
        nbonds_solute: 0,
        bond_params: vec![],
        angles: vec![AngleTerm {
            i: 0,
            j: 1,
            k: 2,
            cod: 1,
        }],
        nangles_solute: 1,
        angle_params: vec![AngleParams {
            fk: 2.5,
            ang0: 1.9,
            ureyfk: 0.0,
            ureyr0: 0.0,
        }],
        torsions: vec![TERM],
        ntors_solute: 1,
        rest_torsions: vec![false],
        torsion_params: vec![TorsionParams::new(0.75, rmult, delta, 0.5)],
        impropers: vec![TERM],
        nimps_solute: 1,
        improper_params: vec![ImproperParams::new(0.75, delta)],
    }
}

type Routine = fn(&BondedTerms, Range<usize>, &[f64], &mut [f64]) -> f64;

const TORSION: (Routine, Routine) = (BondedTerms::torsion, BondedTerms::torsion_mode::<true>);
const ANGLE: (Routine, Routine) = (BondedTerms::angle, BondedTerms::angle_mode::<true>);
const IMPROPER: (Routine, Routine) = (BondedTerms::improper, BondedTerms::improper_mode::<true>);

fn compare(
    b: &BondedTerms,
    x: &[f64],
    (exact, fast): (Routine, Routine),
    range: Range<usize>,
    s: f64,
) {
    let mut a = [0.0; 13];
    let mut z = [0.0; 13];
    a[12] = exact(b, range.clone(), x, &mut a[..12]);
    z[12] = fast(b, range, x, &mut z[..12]);
    for (v, r) in z.into_iter().zip(a) {
        if s == 0.0 {
            assert_eq!(v.to_bits(), r.to_bits());
        } else {
            // Six rotation steps plus phase and force products; the force
            // denominator near an endpoint conditions the libm comparison.
            let tol = 64.0 * f64::EPSILON * (1.0 + r.abs()) / s;
            assert!((v - r).abs() <= tol, "{v} vs {r}, tol {tol}");
        }
    }
}

#[test]
fn signed_dihedrals_and_angles_match_libm() {
    let mut seed = 4321_u64;
    let mut sample = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64) * (1.0 / (1_u64 << 53) as f64)
    };
    for _ in 0..28 {
        let phi = 6.2 * sample() - 3.1;
        let theta = 0.1 + 2.9 * sample();
        let x = [
            theta.cos(),
            theta.sin(),
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            1.3,
            phi.cos(),
            phi.sin(),
        ];
        for n in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 2.5, 0.0, -2.0, 7.0] {
            for delta in [0.0, PI_F32, -0.37] {
                let mut b = terms(n, delta);
                for branch in [false, true] {
                    b.qgpu_singularity = branch;
                    let s = phi.sin().abs();
                    let eligible = (1.0..=6.0).contains(&n) && n == n.round();
                    compare(&b, &x, TORSION, 0..1, if eligible { s } else { 0.0 });
                    compare(&b, &x, ANGLE, 0..1, theta.sin());
                    for ff in [FF_GROMOS, FF_AMBER] {
                        b.ff_type = ff;
                        compare(&b, &x, IMPROPER, 0..1, s);
                    }
                }
            }
        }
    }
}

#[test]
fn planar_and_clamped_dihedrals_keep_libm_bits() {
    let mut b = terms(3.0, PI_F32);
    for direction in [-1.0, 1.0] {
        for z in [0.0, 1.0] {
            // z=0: raw cosine ±1; z=1: ±2*sqrt(0.5)^2, one ulp outside.
            let x = [
                0.0,
                1.0,
                z,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                1.0,
                direction,
                direction * z,
            ];
            let g = Geometry::new(&TERM, &x, true, true);
            let expected = if direction > 0.0 {
                0.0
            } else if z == 1.0 {
                pi()
            } else {
                std::f64::consts::PI
            };
            assert_eq!(g.phi().to_bits(), expected.to_bits());
            for branch in [false, true] {
                b.qgpu_singularity = branch;
                compare(&b, &x, TORSION, 0..1, 0.0);
                compare(&b, &x, IMPROPER, 0..1, 0.0);
            }
        }
    }
    let nan = Geometry::new(&TERM, &[0.0; 12], true, true);
    assert!(matches!(nan.azimuth, Azimuth::Libm(phi) if phi.is_nan()));
}

#[test]
fn near_planar_periodic_impropers_keep_libm_grouping() {
    let b = terms(2.0, PI_F32);
    let phase = b.improper_params[0].phase;
    // The central bond is the x axis. Normals (0,0,-1) and (0,z,-y)
    // give a signed dihedral on either side of 0 or ±π.
    for y in [-1.0, 1.0] {
        for sign in [-1.0, 1.0] {
            for (height, near) in [
                (1.0 / 1024.0, true),
                (1.0 / 128.0, true),
                (1.0 / 32.0, false),
            ] {
                let z: f64 = sign * height;
                let x = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, y, z];
                let inv = (1.0 / (1.0 + z * z)).sqrt();
                let c = y * inv;
                let (s, sin_arg) = if near {
                    let phi = c.acos().copysign(z);
                    (phi.sin(), (2.0 * phi - f64::from(PI_F32)).sin())
                } else {
                    // Nonplanar control: keep the fast double-angle rotation.
                    let s = ((1.0 - c) * (1.0 + c)).sqrt().copysign(z);
                    (s, (2.0 * s * c) * phase.cos - (c * c - s * s) * phase.sin)
                };
                // Q improper2 specialised to atom i: di_y = -z * inv / sin φ.
                let expected = (-1.5 * sin_arg) * ((-1.0 / s) * (z * inv));
                let mut d = [0.0; 12];
                b.improper_mode::<true>(0..1, &x, &mut d);
                assert_eq!(d[2].to_bits(), expected.to_bits(), "y={y} z={z}");
                if near {
                    compare(&b, &x, IMPROPER, 0..1, 0.0);
                }
            }
        }
    }
}

#[test]
fn qgpu_near_planar_limit_both_sides() {
    let mut b = terms(3.0, -0.37);
    b.qgpu_singularity = true;
    for c in [-1.0, 1.0] {
        for z in [-2.0e-6, -0.5e-6, 0.5e-6, 2.0e-6] {
            let x = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, c, z];
            compare(&b, &x, TORSION, 0..1, z.abs());
            compare(&b, &x, IMPROPER, 0..1, z.abs());
        }
    }
}

#[test]
fn near_linear_angles_use_energy_cosine_for_sine() {
    let mut b = terms(1.0, 0.0);
    for c in [1.0, -1.0] {
        for y in [0.0, 1.0e-5] {
            let x = [c, y, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
            for branch in [false, true] {
                b.qgpu_singularity = branch;
                let s = if branch {
                    sine_abs(ANGLE_COSINE_LIMIT)
                } else {
                    y
                };
                compare(&b, &x, ANGLE, 0..1, s);
            }
        }
    }
}

#[test]
fn mixed_multiplicities_and_torsion_finite_difference() {
    let mut b = terms(3.0, -0.37);
    let mut x = [
        0.2, 1.1, 0.3, -0.3, 0.4, -0.1, 1.0, 0.2, 0.1, 1.4, -0.5, 0.9,
    ];
    b.torsions.extend([DihedralTerm { cod: 2, ..TERM }, TERM]);
    b.torsion_params.push(TorsionParams {
        rmult: 2.5,
        ..b.torsion_params[0]
    });
    for range in [0..0, 0..1, 0..3] {
        compare(&b, &x, TORSION, range, 1.0);
    }
    let mut grad = [0.0; 12];
    b.torsion_mode::<true>(0..3, &x, &mut grad);
    let h = 1.0e-5;
    for (i, analytic) in grad.into_iter().enumerate() {
        let old = x[i];
        x[i] = old + h;
        let ep = b.torsion_mode::<true>(0..3, &x, &mut [0.0; 12]);
        x[i] = old - h;
        let em = b.torsion_mode::<true>(0..3, &x, &mut [0.0; 12]);
        x[i] = old;
        let fd = (ep - em) / (2.0 * h);
        assert!((analytic - fd).abs() < 2.0e-8 * (1.0 + analytic.abs()));
    }
}
