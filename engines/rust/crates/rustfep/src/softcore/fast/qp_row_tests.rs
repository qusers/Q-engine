use super::*;
use crate::softcore::lj_pair;

const CJ: f32 = -3.147;
const CC_ROOT: f64 = 18.22;
const SIGMA_Q: f64 = 1.3;

struct Case {
    method: SoftcoreMethod,
    atoms: Vec<QpAtom>,
    lj: Vec<[f64; 4]>,
    x: Vec<[f64; 3]>,
    lam: f64,
}

impl Case {
    fn new<const B: bool>(n: usize, geom: bool, lam: f64) -> Self {
        let method = if B {
            SoftcoreMethod::Beutler {
                alpha_lj: 0.5,
                alpha_c: 8.0,
            }
        } else {
            SoftcoreMethod::Gapsys {
                alpha_lj: 0.9,
                alpha_q: 2.0,
                sigma_q: SIGMA_Q,
            }
        };
        let mut c = Case {
            method,
            atoms: vec![],
            lj: vec![],
            x: vec![],
            lam,
        };
        for i in 0..n {
            let crg = if i % 2 == 0 { 4.7123 } else { -5.2145 };
            let qi_abs = f64::from(crg).abs() / CC_ROOT;
            let qf = method.coulomb_radius(0.0, 0.0, 1.0 - lam);
            let rq = qf * method.charge_factor(qi_abs, f64::from(CJ).abs() / CC_ROOT);
            let (c12, c6, sigma) = if geom {
                lj_pair(true, 380.0, 19.0, 560.0, 24.0)
            } else {
                lj_pair(false, 1.45, 0.39, 1.63, 0.33)
            };
            let rlj = method.lj_radius(sigma, 1.0 - lam);
            // First tile: both inside, only LJ inside, neither, only Q inside
            // (disabled LJ radius). Second tile: on and one ulp either side
            // of each switch. Include a plain lane with no soft length.
            let r = match i % 12 {
                0 => 0.75 * rq.min(rlj),
                1 => 0.5 * (rq + rlj),
                2 | 10 => 4.25,
                3 => 0.95 * rq,
                4 => rlj.next_down(),
                5 => rlj,
                6 => rlj.next_up(),
                7 => rq.next_down(),
                8 => rq,
                9 => rq.next_up(),
                _ => 3.75,
            };
            let rlj = if matches!(i % 12, 3 | 10) { 0.0 } else { rlj };
            let qf = if i % 12 == 10 { 0.0 } else { qf };
            c.atoms.push(QpAtom { i, crg, qi_abs, qf });
            c.lj.push([c12, c6, rlj, if B { pow6(rlj) } else { rlj * rlj }]);
            c.x.push(match i % 3 {
                0 => [r, 0.0, 0.0],
                1 => [0.0, -r, 0.0],
                _ => [0.0, 0.0, r],
            });
        }
        c
    }

    // Per-state energies, all Q gradients, then the solute gradient.
    fn row<const B: bool>(&self, xj: [f64; 3]) -> ([f64; 2], Vec<[f64; 3]>) {
        let (qt, tail) = self.atoms.as_chunks::<4>();
        let (lt, lj_tail) = self.lj.as_chunks::<4>();
        let q: Vec<_> = qt.iter().map(|t| Q4::new(t, &self.x)).collect();
        let lj: Vec<_> = lt.iter().map(Lj4::new).collect();
        let mut dq = vec![[[0.0; 4]; 3]; q.len()];
        let mut dt = [[0.0; 3]; 3];
        let (mut el, mut vdw, mut dj) = ([0.0; 4], [0.0; 4], [[0.0; 4]; 3]);
        let partner = Partner {
            xj,
            cj: CJ,
            qj_abs: f64::from(CJ).abs() / CC_ROOT,
            sigma_q: SIGMA_Q,
        };
        qp_row::<B, true>(
            &self.method,
            &q,
            &lj,
            &mut dq,
            tail,
            lj_tail,
            &self.x,
            &mut dt,
            partner,
            self.lam,
            &mut el,
            &mut vdw,
            &mut dj,
        );
        let mut d = Vec::new();
        for tile in dq {
            for i in 0..4 {
                d.push(tile.map(|v| v[i]));
            }
        }
        d.extend_from_slice(&dt[..tail.len()]);
        d.push(dj.map(|v| v.iter().sum()));
        ([el.iter().sum(), vdw.iter().sum()], d)
    }

    fn scalar(&self, xj: [f64; 3]) -> ([f64; 2], Vec<[f64; 3]>) {
        let mut e = [0.0; 2];
        let mut d = Vec::new();
        let mut dj = [0.0; 3];
        for (a, l) in self.atoms.iter().zip(&self.lj) {
            let dx: [_; 3] = std::array::from_fn(|k| xj[k] - self.x[a.i][k]);
            let rr = dx.iter().map(|v| v * v).sum();
            let rq = a.qf
                * self
                    .method
                    .charge_factor(a.qi_abs, f64::from(CJ).abs() / CC_ROOT);
            let (el, vdw, dv) = pair_general(
                &self.method,
                l[0],
                l[1],
                l[2],
                f64::from(a.crg * CJ),
                rq,
                rr,
                self.lam,
            );
            e[0] += el;
            e[1] += vdw;
            let f = dx.map(|v| dv * v);
            for k in 0..3 {
                dj[k] += f[k];
            }
            d.push(f.map(|v| -v));
        }
        d.push(dj);
        (e, d)
    }

    fn compare<const B: bool>(&self, xj: [f64; 3]) {
        let (e, d) = self.row::<B>(xj);
        let (es, ds) = self.scalar(xj);
        assert_eq!(d.len(), ds.len());
        let gradients = d.into_iter().flatten().zip(ds.into_iter().flatten());
        for (v, s) in e.into_iter().zip(es).chain(gradients) {
            // Mixed-order sums and reciprocals, including cancellation in
            // the Gapsys quadratic near the switch; no trajectory tolerance.
            assert!((v - s).abs() <= 2e-12 * (1.0 + s.abs()), "{v} vs {s}");
        }
    }
}

fn check<const B: bool>() {
    for geom in [false, true] {
        for lam in [0.37, 0.63] {
            for n in [0, 1, 2, 3, 4, 5, 6, 7, 8, 13] {
                Case::new::<B>(n, geom, lam).compare::<B>([0.0; 3]);
            }
            let c = Case::new::<B>(13, geom, lam);
            let x = [0.13, -0.07, 0.09];
            c.compare::<B>(x);
            let (_, d) = c.row::<B>(x);
            for (k, &g) in d.last().unwrap().iter().enumerate() {
                let energy = |offset| {
                    let mut y = x;
                    y[k] += offset;
                    let (e, _) = c.row::<B>(y);
                    lam * (e[0] + e[1])
                };
                let h = 1e-5;
                let fd = (energy(h) - energy(-h)) / (2.0 * h);
                assert!((g - fd).abs() <= 1e-6 * (1.0 + g.abs()), "{g} vs FD {fd}");
            }
        }
    }
    if !B {
        // Plain LJ overflows in one lane. Its interior quadratic must be
        // selected before reducing either energy or gradient.
        let mut c = Case::new::<B>(4, false, 0.37);
        c.x[0] = [1e-50, 0.0, 0.0];
        c.compare::<B>([0.0; 3]);
    }
    // Contact with soft lengths (Beutler remains regular), then only a
    // zero uncharged Coulomb denominator. Zero weight permits either case.
    let mut c = Case::new::<B>(5, false, 0.0);
    c.x[0] = [0.0; 3];
    c.compare::<B>([0.0; 3]);
    c.atoms[0].qf = 0.0;
    c.atoms[0].crg = 0.0;
    c.compare::<B>([0.0; 3]);
}

#[test]
fn gapsys_rows_match_scalar_and_finite_differences() {
    check::<false>();
}

#[test]
fn beutler_rows_match_scalar_and_finite_differences() {
    check::<true>();
}

#[test]
#[should_panic(expected = "exact overlap in an active Q-protein pair")]
fn beutler_nonpositive_lj_denominator_refuses_active_overlap() {
    let mut c = Case::new::<true>(4, true, 0.37);
    // Last lane has a Coulomb soft core but no LJ soft core.
    c.x[3] = [0.0; 3];
    c.row::<true>([0.0; 3]);
}

#[test]
#[should_panic(expected = "exact overlap in an active Q-protein pair")]
fn gapsys_refuses_active_overlap_even_with_soft_radii() {
    let mut c = Case::new::<false>(4, false, 0.37);
    c.x[0] = [0.0; 3];
    c.row::<false>([0.0; 3]);
}
