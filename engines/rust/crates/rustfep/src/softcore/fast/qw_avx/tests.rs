use super::*;
use crate::softcore::{lj_pair, pow6};

const LAM: [f64; 2] = [0.37, 0.63];
type Result = ([(f64, f64); 2], Vec<[f64; 3]>);

struct Case {
    method: SoftcoreMethod,
    sites: [[QwSite1; 2]; 2],
    x: Vec<[f64; 3]>, // Q, followed by O/H1/H2 triples
    list: Vec<usize>,
}

impl Case {
    fn new<const MODE: u8, const H_LJ: bool>(geom: bool) -> Self {
        let method = match MODE {
            GAPSYS => SoftcoreMethod::Gapsys {
                alpha_lj: 0.9,
                alpha_q: 2.3,
                sigma_q: 1.0,
            },
            BEUTLER => SoftcoreMethod::Beutler {
                alpha_lj: 0.5,
                alpha_c: 12.0,
            },
            _ => SoftcoreMethod::Standard,
        };
        let sites = std::array::from_fn(|s| {
            std::array::from_fn(|j| {
                let (mut c12, mut c6, sigma) = if geom {
                    lj_pair(true, 450.0, 17.0, 560.0, 23.0)
                } else {
                    lj_pair(false, 1.45, 0.4, 1.6, 0.35)
                };
                if j != 0 && !H_LJ {
                    (c12, c6) = (0.0, 0.0);
                }
                let qq = f64::from([5.19f32, -3.27][s] * [-15.19f32, 7.595][j]);
                let (rlj, rq) = if MODE >= GAPSYS {
                    (
                        method.lj_radius(sigma, 1.0 - LAM[s]),
                        method.coulomb_radius(0.35, 0.8, 1.0 - LAM[s]),
                    )
                } else {
                    (0.0, 0.0)
                };
                let rq2 = rq * rq;
                let aux = match MODE {
                    BEUTLER => pow6(rlj),
                    GAPSYS => (rlj * rlj).max(rq2).max(f64::MIN_POSITIVE),
                    SHIFT => 20.0,
                    _ => 0.0,
                };
                QwSite1 {
                    c12,
                    c6,
                    rlj,
                    rq,
                    rq2,
                    qq,
                    aux,
                }
            })
        });
        let o = sites[0][0];
        let (a, b) = if MODE == GAPSYS {
            (o.rlj, o.rq)
        } else {
            (3.0, 2.8)
        };
        let mut x = vec![[0.0; 3]];
        let mut list = Vec::new();
        for r in [
            a.next_down(),
            a,
            a.next_up(),
            4.1,
            b.next_up(),
            b.next_down(),
            b,
            2.4,
        ] {
            list.push(x.len());
            x.extend([[r, 0.0, 0.0], [r + 0.7, 0.6, -0.2], [r - 0.1, -0.8, 0.5]]);
        }
        list.push(list[1]); // nonmonotone repeated scatter, and a one-lane tail
        Self {
            method,
            sites,
            x,
            list,
        }
    }

    #[target_feature(enable = "avx")]
    fn simd<const MODE: u8, const H_LJ: bool>(&self, n: usize) -> Result {
        let mut e = [(0.0, 0.0); 2];
        let mut d = vec![[0.0; 3]; self.x.len()];
        let list = &self.list[..n];
        let mut t = waters(list, &self.x);
        for (s, &lam) in LAM.iter().enumerate() {
            atom::<MODE, H_LJ>(
                &mut t,
                self.x[0],
                &mut d[0],
                &self.sites[s],
                &self.method,
                lam,
                &mut e[s],
            );
        }
        scatter(&t, list, &mut d);
        (e, d)
    }

    fn scalar<const MODE: u8>(&self, n: usize) -> Result {
        let mut e = [(0.0, 0.0); 2];
        let mut d = vec![[0.0; 3]; self.x.len()];
        for &j in &self.list[..n] {
            for k in 0..3 {
                let dx: [_; 3] = std::array::from_fn(|a| self.x[j + k][a] - self.x[0][a]);
                let rr: f64 = dx.iter().map(|v| v * v).sum();
                for (s, &lam) in LAM.iter().enumerate() {
                    let p = self.sites[s][usize::from(k != 0)];
                    let (ve, vl, dv) = if MODE >= GAPSYS {
                        water_general(
                            &self.method,
                            p.c12,
                            p.c6,
                            p.rlj,
                            p.qq,
                            p.rq,
                            rr,
                            lam,
                            k == 0,
                        )
                    } else {
                        // nonbon2_qw scalar arithmetic: unshifted inverse sixth
                        // power supplies the derivative factor for shifted LJ.
                        let r2 = 1.0 / rr;
                        let hc = r2 * r2 * r2;
                        let r6 = 1.0 / (1.0 / hc + p.aux);
                        let (va, vb) = (p.c12 * r6 * r6, p.c6 * r6);
                        let ve = p.qq * r2.sqrt();
                        (
                            ve,
                            va - vb,
                            r2 * (-ve - (12.0 * va - 6.0 * vb) * r6 / hc) * lam,
                        )
                    };
                    e[s].0 += ve;
                    e[s].1 += vl;
                    for (a, delta) in dx.iter().enumerate() {
                        d[j + k][a] += dv * delta;
                        d[0][a] -= dv * delta;
                    }
                }
            }
        }
        (e, d)
    }
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol * (1.0 + b.abs()), "{a} vs {b}");
}

#[target_feature(enable = "avx")]
fn check<const MODE: u8, const H_LJ: bool>(geom: bool) {
    let mut c = Case::new::<MODE, H_LJ>(geom);
    for n in 0..=c.list.len() {
        let (e, d) = c.simd::<MODE, H_LJ>(n);
        let (es, ds) = c.scalar::<MODE>(n);
        // Binary64 row/lane sums, including switch-polynomial cancellation.
        for (v, s) in e.into_iter().zip(es) {
            near(v.0, s.0, 2e-12);
            near(v.1, s.1, 2e-12);
        }
        for (v, s) in d.into_iter().flatten().zip(ds.into_iter().flatten()) {
            near(v, s, 2e-12);
        }
    }
    // Off the switching surface, differentiate the actual two-state weighted
    // energy on both sides of the gradient scatter (Q, O, H1, H2).
    c.x[0] = [0.21, -0.1, 0.07];
    let n = c.list.len();
    let d = c.simd::<MODE, H_LJ>(n).1;
    for i in [0, 1, 2, 3] {
        for (k, &g) in d[i].iter().enumerate() {
            let x = c.x[i][k];
            let mut energy = |offset| {
                c.x[i][k] = x + offset;
                let (e, _) = c.simd::<MODE, H_LJ>(n);
                e.into_iter()
                    .zip(LAM)
                    .map(|((a, b), l)| l * (a + b))
                    .sum::<f64>()
            };
            let h = 1e-5;
            near((energy(h) - energy(-h)) / (2.0 * h), g, 1e-6);
            c.x[i][k] = x;
        }
    }
}

#[test]
fn qw_avx_rows_match_scalar_and_finite_differences() {
    if !std::arch::is_x86_feature_detected!("avx") {
        return;
    }
    // SAFETY: feature-checked as in production dispatch.
    #[allow(unsafe_code)]
    unsafe {
        check::<HARD, false>(false);
        check::<SHIFT, false>(false);
        for geom in [false, true] {
            check::<GAPSYS, false>(geom);
            check::<BEUTLER, false>(geom);
            check::<GAPSYS, true>(geom);
            check::<BEUTLER, true>(geom);
        }
    }
}

#[target_feature(enable = "avx")]
fn exceptional<const MODE: u8>() {
    let mut c = Case::new::<MODE, false>(false);
    // The last real oxygen of a partial tile is duplicated in padding. Its
    // plain LJ overflows for Gapsys; only its quadratic must survive.
    let n = 5;
    c.x[c.list[n - 1]] = [1e-50, 0.0, 0.0];
    let (e, d) = c.simd::<MODE, false>(n);
    let (es, ds) = c.scalar::<MODE>(n);
    for (a, b) in e.into_iter().zip(es) {
        near(a.0, b.0, 2e-12);
        near(a.1, b.1, 2e-12);
    }
    for (v, s) in d.into_iter().flatten().zip(ds.into_iter().flatten()) {
        near(v, s, 2e-12);
    }

    // With no soft length, both methods go to the scalar overlap rule.
    // Weight zero permits a singular contact, preserving its unweighted
    // energy sentinel, but neither gradients nor extra padding copies.
    c.x[c.list[n - 1]] = [0.0; 3];
    let list = &c.list[..n];
    let mut tiles = waters(list, &c.x);
    let p = QwSite1 {
        rlj: 0.0,
        aux: 0.0,
        rq: 0.0,
        rq2: 0.0,
        ..c.sites[0][0]
    };
    let mut g = [0.0; 3];
    let mut e = (0.0, 0.0);
    row::<MODE, true>(
        &mut tiles[0],
        c.x[0],
        &mut g,
        &p,
        &c.method,
        true,
        0.0,
        &mut e,
    );
    let (ve, vl, _) = water_general(&c.method, p.c12, p.c6, p.rlj, p.qq, p.rq, 0.0, 0.0, true);
    assert_eq!(e, (ve, vl));
    assert_eq!(g, [0.0; 3]);
    let mut d = vec![[0.0; 3]; c.x.len()];
    scatter(&tiles, list, &mut d);
    assert!(d.iter().flatten().all(|&v| v == 0.0));
    let active = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        row::<MODE, true>(
            &mut tiles[0],
            c.x[0],
            &mut g,
            &p,
            &c.method,
            true,
            1.0,
            &mut e,
        );
    }));
    assert!(active.is_err());
}

#[test]
fn qw_avx_singular_lanes_match_overlap_rules() {
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: feature-checked as in production dispatch.
        #[allow(unsafe_code)]
        unsafe {
            exceptional::<GAPSYS>();
            exceptional::<BEUTLER>();
        }
    }
}

// Full dispatch/parameter-table oracle, using the same regenerated Q fixtures
// as md::qw_replay_tests. The row and singular-lane tests need no fixtures.
#[test]
fn qw_avx_fixture_dispatch_and_foreign_work() {
    use crate::nonbonded::SolutePairs;
    use crate::reference::fixture;

    if !std::arch::is_x86_feature_detected!("avx") {
        return;
    }
    for (method, rule) in [
        ("standard", "arithmetic"),
        ("gapsys", "arithmetic"),
        ("beutler", "arithmetic"),
        ("gapsys", "geometric"),
        ("beutler", "geometric"),
    ] {
        let prefix = "softcore-constraints";
        let top = crate::topology::read(&fixture(&format!("{prefix}/{rule}.top"))).unwrap();
        let tag = if rule == "geometric" {
            "_geometric"
        } else {
            ""
        };
        let source = if method == "standard" {
            "gapsys"
        } else {
            method
        };
        let text = std::fs::read_to_string(fixture(&format!(
            "{prefix}/{source}{tag}_lincs_settle_l050/system.fep"
        )))
        .unwrap()
        .replace(
            &format!("softcore_method {source}"),
            &format!("softcore_method {method}"),
        );
        let fep = crate::fep::load(&text, &top).unwrap();
        let indices: Vec<_> = fep.iqseq.iter().map(|&i| i as usize - 1).collect();
        let sp = SolutePairs::new(&top, &indices);
        let sv = Solvent::new(&top);
        let mut qp = QPairs::new(&top, &fep, &sp);
        if method != "standard" {
            let nl = Nonlinear::new(&fep, &qp, &sp, &LAM, top.coulomb_constant);
            qp.nonlinear = Some(Box::new(nl));
        } else {
            assert_eq!(fep.softcore_method, SoftcoreMethod::Standard);
            assert!(qp.fast_qw_spc && !sp.geometric);
        }
        let w = sv.nat_solute;
        let list = [w + 6, w, w + 3, w, w + 9];
        let x = &top.xtop;
        let mut d = vec![0.3125; x.len()];
        let mut ds = d.clone();
        let e = sv.qw_energy_fast(&sp, &qp, &list, &LAM, x, &mut d);
        let es = sv.qw_energy(&sp, &qp, &list, None, &LAM, x, &mut ds);
        for (a, b) in e.iter().zip(&es) {
            near(a.0, b.0, 2e-12);
            near(a.1, b.1, 2e-12);
        }
        for (a, b) in d.into_iter().zip(ds) {
            near(a, b, 2e-12);
        }
        if let Some(nl) = &qp.nonlinear {
            let work = |e: &[(f64, f64)]| {
                let totals = e.iter().map(|&(a, b)| a + b).collect::<Vec<_>>();
                nl.correction_work(
                    &qp,
                    &sp,
                    &sv,
                    &[],
                    &list,
                    &LAM,
                    &totals,
                    &[0.2, 0.8],
                    x,
                    false,
                    None,
                )
            };
            for (a, b) in work(&e).into_iter().zip(work(&es)) {
                near(a, b, 2e-12);
            }
        }
    }
}
