//! Gapsys soft-core with NEQ switching (docs/neq.md, "Gapsys NEQ"): the
//! work increment `H(λ_{i+1}, x_i) − H(λ_i, x_i)` accumulated per step is
//! checked against the direct Hamiltonian and a central finite difference
//! of H in λ at fixed x (a), against the integral of dH/dλ along a short
//! switch (b), and against Q's linear dU/dλ·Δλ when the soft-core radii
//! are zero, so H is linear in λ (c). Beutler and `[foreign_lambdas]` stay
//! refused with NEQ (d). Fixtures: the Na⁺–benzene–water sphere of
//! `reference/system/softcore/` (specifications/softcore-nonlinear.md).

use rustfep::fep::SoftcoreMethod;
use rustfep::input::{LambdaScaling, QdynInput};
use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, topology};

struct Case {
    top: topology::Topology,
    fep: fep::Fep,
    inp: QdynInput,
    /// Frame 0: positions and velocities.
    x: Vec<f64>,
    v: Vec<f64>,
}

/// A soft-core case as an NEQ switch of `nsteps` steps from state 1
/// (λ = 1, 0) to state 2, without energy output or foreign targets. Built
/// from the renderable driver inputs of `reference/system/softcore/`
/// (`scripts/bench/render_softcore_test_inputs.py`: Q's topology, pinned
/// FEP and input text; no Q run needed), starting from the topology
/// coordinates at rest.
fn case(method: &str, rule: &str, nsteps: i32, schedule: &str) -> Case {
    let driver = match (method, rule) {
        ("gapsys", "arithmetic") => "drv_gapsys_arithmetic_correction",
        ("gapsys", "geometric") => "drv_gapsys_geometric_direct",
        ("beutler", "arithmetic") => "drv_beutler_arithmetic_validate",
        _ => panic!("no driver input for {method} {rule}"),
    };
    let top = topology::read(&fixture(&format!("softcore/na_benzene_water_{rule}.top"))).unwrap();
    let fep_text = std::fs::read_to_string(fixture(&format!("softcore/{driver}.fep"))).unwrap();
    let fep = fep::load(&fep_text, &top).unwrap();
    let text = std::fs::read_to_string(fixture(&format!("softcore/{driver}.inp"))).unwrap();
    let mut inp = input::parse(&text).unwrap();
    inp.lambdas = vec![1.0, 0.0];
    inp.nsteps = nsteps;
    inp.iene_cycle = 0;
    inp.foreign_lambdas.clear();
    inp.lambda_scaling = Some(LambdaScaling {
        scaling_parameter: schedule.into(),
        l_sigmoid: 8.0,
        ..LambdaScaling::default()
    });
    let n = 3 * top.nat_pro;
    Case {
        x: top.xtop[..n].to_vec(),
        v: vec![0.0; n],
        top,
        fep,
        inp,
    }
}

/// Central difference of H in the state-2 weight `t` at fixed x.
fn dh_dt(sys: &mut System, istep: usize, x: &[f64], t: f64, h: f64) -> f64 {
    (sys.hamiltonian_at(istep, x, t + h) - sys.hamiltonian_at(istep, x, t - h)) / (2.0 * h)
}

/// (a) At fixed x, for a tiny Δλ (10⁶-step linear schedule), the work
/// increment of one NEQ force call equals the direct H(λ_{i+1}) − H(λ_i)
/// within the foreign validate tolerance (1e-7·(1+|W|), as Q's
/// correction/direct check), and its slope equals a central difference of
/// H in λ (h = 1e-4) within 1e-4·max(1, |dH/dλ|). Truncation of the
/// central difference, h²·H'''/6, and the forward-vs-midpoint offset,
/// Δλ·H''/2, are both below that at interior λ. The soft-core part is
/// nonzero on the fixture frame (benzene 1-4 and Q–water pairs inside the
/// soft radii), so the increment differs from Q's linear dU/dλ·Δλ there.
#[test]
fn gapsys_neq_increment_matches_finite_difference() {
    let n = 1_000_000usize;
    for rule in ["arithmetic", "geometric"] {
        let c = case("gapsys", rule, n as i32, "linear");
        let mut sys = System::try_new(&c.top, Some(&c.fep), &c.inp).unwrap();
        sys.make_pair_lists(&c.x);
        let mut nonlinear = false;
        for frac in [0.25, 0.5, 0.75] {
            let istep = (frac * n as f64) as usize;
            let _ = sys.pot_energy(istep, &c.x);
            let neq = sys.neq.unwrap();
            let (lam, next) = (neq.schedule(istep, 1.0), neq.schedule(istep + 1, 1.0));
            let dw = sys.dwork;
            let tag = format!("{rule} step {istep} lambda2 {}", lam[1]);
            // Exact: the direct Hamiltonian at both λ.
            let direct =
                sys.hamiltonian_at(istep, &c.x, next[1]) - sys.hamiltonian_at(istep, &c.x, lam[1]);
            assert!(
                (dw - direct).abs() <= 1.0e-7 * (1.0 + direct.abs()),
                "{tag}: increment {dw:e} vs direct {direct:e}"
            );
            // Slope against a central difference at the interval midpoint.
            let dt = next[1] - lam[1];
            let slope = dw / dt;
            let fd = dh_dt(&mut sys, istep, &c.x, 0.5 * (lam[1] + next[1]), 1.0e-4);
            assert!(
                (slope - fd).abs() <= 1.0e-4 * fd.abs().max(1.0),
                "{tag}: slope {slope:e} vs central difference {fd:e}"
            );
            let linear = sys.du_dlambda_linear * sys.dlambda;
            nonlinear |= (dw - linear).abs() > 1.0e-6 * dw.abs().max(1.0e-12);
            println!(
                "{tag}: dH/dlambda2 {slope:e}, FD {fd:e}, linear {:e}",
                linear / dt
            );
        }
        assert!(
            nonlinear,
            "{rule}: the frame exercises no soft-core λ-dependence"
        );
    }
}

/// (b) Along a 1000-step linear switch from Q's frame 0 (x, v), the
/// per-step work increments summed over the steps with λ₂ in [0.05, 0.95]
/// reproduce the midpoint-rule integral of dH/dλ (central differences,
/// h = 1e-5, at each step's x and with the step's pair lists) within
/// 1e-4·(1 + Σ|ΔW|): the midpoint rule's local error Δλ³·H'''/24 is far
/// below that away from the endpoints. The accumulated work equals the sum
/// of the increments over the work window (`Neq::in_window`).
#[test]
fn gapsys_neq_switch_reproduces_integral() {
    let n = 1000usize;
    let c = case("gapsys", "arithmetic", n as i32, "linear");
    let nb = c.inp.nb_cycle.max(1) as usize;
    let mut sys = System::try_new(&c.top, Some(&c.fep), &c.inp).unwrap();
    let (mut x, mut v) = (c.x.clone(), c.v.clone());
    sys.temperature(&mut v);
    let neq = sys.neq.unwrap();
    let (mut sum_w, mut sum_abs, mut integral, mut window) = (0.0, 0.0, 0.0, 0.0);
    for istep in 0..n {
        let (lam, next) = (neq.schedule(istep, 1.0), neq.schedule(istep + 1, 1.0));
        let interior = lam[1] >= 0.05 && next[1] <= 0.95;
        let mut g = 0.0;
        if interior {
            // The lists the step uses for this x.
            if istep.is_multiple_of(nb) {
                sys.make_pair_lists(&x);
            }
            g = dh_dt(&mut sys, istep, &x, 0.5 * (lam[1] + next[1]), 1.0e-5);
        }
        sys.step(istep, &mut x, &mut v).unwrap();
        if interior {
            sum_w += sys.dwork;
            sum_abs += sys.dwork.abs();
            integral += g * (next[1] - lam[1]);
        }
        if sys.neq.unwrap().in_window(istep) {
            window += sys.dwork;
        }
    }
    println!("work {sum_w:e} vs integral {integral:e}");
    assert!(
        (sum_w - integral).abs() <= 1.0e-4 * (1.0 + sum_abs),
        "summed increments {sum_w:e} vs integral of dH/dlambda {integral:e}"
    );
    assert!(
        (sys.work - window).abs() <= 1.0e-12 * (1.0 + window.abs()),
        "work {:e} vs sum of increments {window:e}",
        sys.work
    );
}

/// (c) With zero soft-core lengths (`α_LJ = α_Q = 0`: plain LJ and
/// Coulomb for every pair) H is linear in λ, and every step's increment
/// equals Q's dU/dλ·Δλ from the same energies within rounding
/// (1e-10 + 1e-9·|dU/dλ·Δλ|), along a 50-step sigmoidal switch; so does the
/// accumulated work.
#[test]
fn gapsys_neq_linear_limit_equals_linear_path() {
    for rule in ["arithmetic", "geometric"] {
        let n = 50usize;
        let mut c = case("gapsys", rule, n as i32, "sigmoidal");
        let SoftcoreMethod::Gapsys { sigma_q, .. } = c.fep.softcore_method else {
            panic!("not a Gapsys case");
        };
        c.fep.softcore_method = SoftcoreMethod::Gapsys {
            alpha_lj: 0.0,
            alpha_q: 0.0,
            sigma_q,
        };
        let mut sys = System::try_new(&c.top, Some(&c.fep), &c.inp).unwrap();
        let (mut x, mut v) = (c.x.clone(), c.v.clone());
        sys.temperature(&mut v);
        let mut linear_work = 0.0;
        for istep in 0..n {
            sys.step(istep, &mut x, &mut v).unwrap();
            let linear = sys.du_dlambda_linear * sys.dlambda;
            assert!(
                (sys.dwork - linear).abs() <= 1.0e-10 + 1.0e-9 * linear.abs(),
                "{rule} step {istep}: increment {:e} vs linear {linear:e}",
                sys.dwork
            );
            if sys.neq.unwrap().in_window(istep) {
                linear_work += linear;
            }
        }
        assert!(
            (sys.work - linear_work).abs() <= 1.0e-9 * (1.0 + linear_work.abs()),
            "{rule}: work {:e} vs linear path {linear_work:e}",
            sys.work
        );
    }
}

/// (d) Refusals: Beutler with NEQ, and `[foreign_lambdas]` with NEQ.
#[test]
fn nonlinear_neq_refusals() {
    let c = case("beutler", "arithmetic", 10, "linear");
    let Err(err) = System::try_new(&c.top, Some(&c.fep), &c.inp) else {
        panic!("NEQ input accepted")
    };
    assert!(err.contains("GAPSYS only"), "{err}");
    let mut c = case("gapsys", "arithmetic", 10, "linear");
    c.inp.foreign_lambdas = vec![0.0, 1.0];
    let Err(err) = System::try_new(&c.top, Some(&c.fep), &c.inp) else {
        panic!("NEQ input accepted")
    };
    assert!(err.contains("[foreign_lambdas]"), "{err}");
}
