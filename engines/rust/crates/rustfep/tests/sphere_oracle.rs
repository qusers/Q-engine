//! Criteria T8.2–T8.3 (docs/overnight-plan.md), spherical boundary,
//! against Q main (scripts/reference/sphere_cases.py): `exclude_bonded` on
//! thrombin, FEP `[shake_constraints]` and `implicit_rstr_from_file` on the
//! Na⁺–benzene–water sphere. Every dumped frame: list sizes and energy
//! components equal Q's, total gradient within policy A (bit-identical
//! expected on the small system); the trajectory criterion from Q's frame
//! 0; the driver's `run.en` and `final.re` byte-identical.

#[path = "support/q_main_shake.rs"]
mod q_main_shake;

use rustfep::md::System;
use rustfep::reference::fixture;
use rustfep::{fep, input, qdyn, restart, topology};
use serde_json::Value;
use std::path::Path;

const CASES: [&str; 4] = [
    "thrombin_exclude_bonded",
    "na_water_shake_constraints",
    "na_water_implicit_rstr",
    "na_water_force_rms",
];

/// T8.5: non-equilibrium switching.
const NEQ_CASES: [&str; 3] = [
    "na_water_neq_sigmoidal",
    "na_water_neq_sigmoid_l4",
    "na_water_neq_linear",
];

fn bits(v: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(v.as_str().unwrap(), 16).unwrap())
}

/// λ, dλ and dU/dλ of every `pot_energy` call and the work after every
/// step equal Q's records; the trajectory criterion holds.
#[allow(clippy::needless_range_loop)]
fn neq(case: &str) {
    let c = load(case);
    let frames = c.meta["frames"].as_array().unwrap();
    let calls = c.meta["neq"]["calls"].as_array().unwrap();
    let work = c.meta["neq"]["work"].as_array().unwrap();
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    let mut x = block(&c, 0, 0).to_vec();
    let mut v = block(&c, 0, 1).to_vec();
    sys.temperature(&mut v);
    let nsteps = c.inp.nsteps as usize;
    let check = |sys: &System, k: usize, istep: usize| {
        let q = &calls[k];
        let tag = format!("{case} call at step {istep}");
        assert_eq!(q["step"].as_u64().unwrap() as usize, istep, "{tag}");
        let n = sys.neq.unwrap();
        let lam = n.schedule(istep, sys.lambdas[0]);
        for s in 0..2 {
            assert!(same(lam[s], bits(&q["lambda"][s])), "{tag}: lambda {s}");
        }
        assert!(same(sys.dlambda, bits(&q["dlambda"])), "{tag}: dlambda");
        let (ours, want) = (sys.du_dlambda, bits(&q["du_dlambda"]));
        assert!(same(ours, want), "{tag}: dU/dlambda {ours:e} vs {want:e}");
    };
    let mut worst: f64 = 0.0;
    for istep in 0..nsteps {
        sys.step(istep, &mut x, &mut v).unwrap();
        check(&sys, istep, istep);
        let w = &work[istep];
        assert_eq!(w["step"].as_u64().unwrap() as usize, istep);
        assert!(
            same(sys.work, bits(&w["work"])),
            "{case} step {istep}: work {:e} vs {:e}",
            sys.work,
            bits(&w["work"])
        );
        if let Some(k) = frames
            .iter()
            .position(|f| f["step"].as_u64().unwrap() as usize == istep + 1)
        {
            let (qx, qv) = (block(&c, k, 0), block(&c, k, 1));
            for i in 0..c.n {
                worst = worst.max((x[i] - qx[i]).abs()).max((v[i] - qv[i]).abs());
            }
        }
    }
    // qdyn's final pot_energy at step nsteps.
    sys.make_pair_lists(&x);
    sys.pot_energy(nsteps, &x);
    check(&sys, nsteps, nsteps);
    assert_eq!(calls.len(), nsteps + 1, "{case}: calls");
    println!(
        "{case}: λ, dλ, dU/dλ and work bit-identical over {nsteps} steps; worst x/v {worst:e}"
    );
    assert!(worst <= 1e-9, "{case}: trajectory diverges: {worst:e}");
}

/// T8.4: energy minimisation before MD.
const MIN_CASES: [&str; 4] = [
    "na_water_minimize",
    "na_water_minimize_converge",
    "na_water_minimize_phase1",
    "thrombin_minimize",
];

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

struct Case {
    name: String,
    meta: Value,
    all: Vec<f64>,
    top: topology::Topology,
    fep: fep::Fep,
    inp: input::QdynInput,
    n: usize,
}

fn load(case: &str) -> Case {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("sphere/{case}.json"))).unwrap(),
    )
    .unwrap();
    let raw = std::fs::read(fixture(&format!("sphere/{case}.f64"))).unwrap();
    let all = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let mut top = topology::read(&fixture(&format!("sphere/{case}.top"))).unwrap();
    let mut inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    // The Q oracle compares against unpatched Q: its NEQ window and schedule.
    if let Some(l) = &mut inp.lambda_scaling {
        l.q_compat = true;
    }
    if inp.implicit_rstr_from_file {
        // qdyn: the restraint file's coordinates replace the topology's.
        let name = inp.exrstr_file.clone().unwrap();
        let data = std::fs::read(fixture(&format!("sphere/{case}.{name}"))).unwrap();
        let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
        top.xtop.copy_from_slice(&r.x);
    }
    let fep = fep::load(
        &std::fs::read_to_string(fixture(&format!("sphere/{case}.fep"))).unwrap(),
        &top,
    )
    .unwrap();
    let n = 3 * top.nat_pro;
    Case {
        name: case.into(),
        meta,
        all,
        top,
        fep,
        inp,
        n,
    }
}

fn block(c: &Case, k: usize, part: usize) -> &[f64] {
    let per = 5 * c.n;
    &c.all[k * per + part * c.n..k * per + (part + 1) * c.n]
}

fn static_terms(case: &str) {
    let c = load(case);
    let frames = c.meta["frames"].as_array().unwrap();
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    let (mut worst, mut differing) = (0.0f64, 0usize);
    for (k, f) in frames.iter().enumerate() {
        let (x, v, dq) = (block(&c, k, 0), block(&c, k, 1), block(&c, k, 2));
        let step = f["step"].as_u64().unwrap() as usize;
        let tag = format!("{case} step {step}");
        let mut vv = v.to_vec();
        sys.temperature(&mut vv);
        sys.make_pair_lists(x);
        let counts = &f["pair_counts"];
        for (key, ours) in ["nbpp", "nbpw", "nbww", "nbww_true", "nbqp", "nbqw"]
            .iter()
            .zip(sys.list_sizes())
        {
            assert_eq!(ours as u64, counts[*key].as_u64().unwrap(), "{tag} {key}");
        }
        let (e, d) = sys.pot_energy(step, x);
        let qe = &f["energies"];
        let t = e.totals(&sys.lambdas);
        for (key, val) in [
            ("w_angle", e.w_angle),
            ("w_torsion", e.w_torsion),
            ("w_improper", e.w_improper),
            ("r_fix", e.fix),
            ("r_shell", e.shell),
            ("r_protein", t.protein),
            ("r_solvent_radial", e.radial),
            ("r_water_pol", e.water_pol),
            ("restraint", t.restraint),
            ("potential", t.potential),
            ("pp_el", e.pp_el),
            ("pp_vdw", e.pp_vdw),
            ("pw_el", e.pw_el),
            ("pw_vdw", e.pw_vdw),
            ("ww_el", e.ww_el),
            ("ww_vdw", e.ww_vdw),
            ("bond", e.bond),
            ("angle", e.angle),
            ("torsion", e.torsion),
            ("improper", e.improper),
            ("w_bond", e.w_bond),
            ("lrf", e.lrf),
        ] {
            let Some(want) = qe[key].as_f64() else {
                continue;
            };
            assert!(same(val, want), "{tag} {key}: {val:e} vs {want:e}");
        }
        for i in 0..c.n {
            if !same(d[i], dq[i]) {
                differing += 1;
                worst = worst.max((d[i] - dq[i]).abs() / (1.0 + dq[i].abs()));
            }
        }
    }
    println!(
        "{}: lists and energies bit-identical on {} frames; {differing} gradient components differ, worst relative {worst:e}",
        c.name,
        frames.len()
    );
    // Policy A bound for the summed gradient (T2.1: Q's torsion gradient
    // differs by rounding on thrombin); the small system is bit-identical.
    if case.starts_with("na_") {
        assert_eq!(differing, 0, "{case}: gradient differs");
    } else {
        assert!(
            worst <= 1e-12,
            "{case}: gradient beyond rounding: {worst:e}"
        );
    }
}

fn trajectory(case: &str) {
    let c = load(case);
    let frames = c.meta["frames"].as_array().unwrap();
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    if case == "na_water_shake_constraints" {
        q_main_shake::replay(&mut sys, &c.top, &c.fep, &c.inp, &c.meta);
    }
    let mut x = block(&c, 0, 0).to_vec();
    let mut v = block(&c, 0, 1).to_vec();
    sys.temperature(&mut v);
    let last = frames.last().unwrap()["step"].as_u64().unwrap() as usize;
    let mut worst: f64 = 0.0;
    for istep in 0..last {
        sys.step(istep, &mut x, &mut v).unwrap();
        if let Some(k) = frames
            .iter()
            .position(|f| f["step"].as_u64().unwrap() as usize == istep + 1)
        {
            let (qx, qv) = (block(&c, k, 0), block(&c, k, 1));
            for i in 0..c.n {
                worst = worst.max((x[i] - qx[i]).abs()).max((v[i] - qv[i]).abs());
            }
        }
    }
    println!("{case}: {last} steps, worst x/v {worst:e}");
    assert!(worst <= 1e-9, "{case}: trajectory diverges: {worst:e}");
}

/// Every minimisation `pot_energy` call (Q dumps them all at step 0) has
/// Q's positions, potential and raw gradient; the MD frames after it meet
/// the trajectory criterion; the log lines equal Q's.
fn minimization(case: &str) {
    let c = load(case);
    let frames = c.meta["frames"].as_array().unwrap();
    let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
    let mut x = block(&c, 0, 0).to_vec();
    let mut v = block(&c, 0, 1).to_vec();
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let m = rustfep::md::Minimize {
        max_steps: c.inp.max_min_steps.unwrap() as usize,
        tolerance: c.inp.min_tol.unwrap(),
        step: c.inp.min_step.unwrap(),
        q_dev: false,
    };
    let lambdas = sys.lambdas.clone();
    let mut k = 0;
    let mut lines = Vec::new();
    sys.minimize(
        &mut x,
        &m,
        |xs, e, d| {
            let f = &frames[k];
            let tag = format!("{case} minimisation call {}", k + 1);
            assert_eq!(f["step"].as_u64(), Some(0), "{tag}: step");
            let (qx, qd) = (block(&c, k, 0), block(&c, k, 2));
            assert!(
                (0..c.n).all(|i| same(xs[i], qx[i])),
                "{tag}: positions differ"
            );
            let want = f["energies"]["potential"].as_f64().unwrap();
            let pot = e.totals(&lambdas).potential;
            assert!(same(pot, want), "{tag}: potential {pot:e} vs {want:e}");
            let bad = (0..c.n).filter(|&i| !same(d[i], qd[i])).count();
            assert_eq!(bad, 0, "{tag}: {bad} gradient components differ");
            k += 1;
        },
        &mut lines,
    );
    let q_lines: Vec<&str> = c.meta["minimize_log"]
        .as_array()
        .unwrap()
        .iter()
        .map(|l| l.as_str().unwrap())
        .collect();
    assert_eq!(&lines[..q_lines.len()], &q_lines[..], "{case}: log lines");
    // MD from the minimised coordinates: frames after the minimisation.
    let md: Vec<usize> = (k..frames.len()).collect();
    let last = frames[*md.last().unwrap()]["step"].as_u64().unwrap() as usize;
    let mut worst: f64 = 0.0;
    for istep in 0..last {
        sys.step(istep, &mut x, &mut v).unwrap();
        if let Some(&j) = md
            .iter()
            .find(|&&j| frames[j]["step"].as_u64().unwrap() as usize == istep + 1)
        {
            let (qx, qv) = (block(&c, j, 0), block(&c, j, 1));
            for i in 0..c.n {
                worst = worst.max((x[i] - qx[i]).abs()).max((v[i] - qv[i]).abs());
            }
        }
    }
    println!(
        "{case}: {k} minimisation calls bit-identical, log equal; {last} MD steps, worst x/v {worst:e}"
    );
    assert!(worst <= 1e-9, "{case}: trajectory diverges: {worst:e}");
}

/// The input with `q_compat on` in its `[lambda_scaling]` section.
fn q_compat(text: &str) -> String {
    assert_eq!(text.matches("[lambda_scaling]").count(), 1);
    text.replace("[lambda_scaling]", "[lambda_scaling]\nq_compat on")
}

fn driver(case: &str) {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("sphere_{case}"));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        fixture(&format!("sphere/{case}.top")),
        dir.join("system.top"),
    )
    .unwrap();
    std::fs::copy(
        fixture(&format!("sphere/{case}.fep")),
        dir.join("system.fep"),
    )
    .unwrap();
    let meta = load(case).meta;
    for f in meta["files"].as_array().into_iter().flatten() {
        let name = f.as_str().unwrap();
        std::fs::copy(fixture(&format!("sphere/{case}.{name}")), dir.join(name)).unwrap();
    }
    let mut text = std::fs::read_to_string(fixture(&format!("sphere/{case}_driver.inp"))).unwrap();
    if meta["driver_work_lines"].is_array() {
        text = q_compat(&text);
    }
    let mut log = Vec::new();
    let summary = if case == "na_water_shake_constraints" {
        let inp = input::parse(&text).unwrap();
        assert!(!inp.restart && inp.trj_file.is_none() && inp.iene_cycle > 0);
        let loaded = qdyn::load(&inp, &dir).unwrap();
        let outputs = qdyn::Outputs {
            energy: Some(dir.join(inp.ene_file.as_ref().unwrap())),
            trajectory: None,
            restart: Some(dir.join(&inp.xfin_file)),
        };
        qdyn::run_loaded_configured(
            &inp,
            &loaded,
            qdyn::Start::Topology,
            &outputs,
            |_| {},
            &mut log,
            |sys| {
                q_main_shake::replay(sys, &loaded.top, loaded.fep.as_ref().unwrap(), &inp, &meta);
                Ok(())
            },
        )
        .unwrap()
        .summary
    } else {
        qdyn::run(&text, &dir, &mut log).unwrap()
    };
    if let Some(want) = meta["driver_work_lines"].as_array() {
        let log = String::from_utf8(log.clone()).unwrap();
        let ours: Vec<&str> = log.lines().filter(|l| l.starts_with("At step ")).collect();
        let want: Vec<&str> = want.iter().map(|l| l.as_str().unwrap()).collect();
        assert_eq!(ours, want, "{case}: work lines");
        // Summary::neq_work is the work of Q's final NEQ line.
        let work = summary.neq_work.expect("NEQ run reports its work");
        let fin = rustfep::fortran::e_edit(24, 16, work);
        assert!(
            want.last().unwrap().contains(fin.as_str()),
            "{case}: neq_work {fin} not in Q's last work line"
        );
    } else {
        assert!(summary.neq_work.is_none(), "{case}: neq_work without NEQ");
    }
    if let Some(want) = meta["driver_sum_lines"].as_array() {
        let log = String::from_utf8(log.clone()).unwrap();
        let ours: Vec<&str> = log.lines().filter(|l| l.starts_with("SUM ")).collect();
        let want: Vec<&str> = want.iter().map(|l| l.as_str().unwrap()).collect();
        assert_eq!(ours, want, "{case}: SUM lines (RMS force)");
        println!(
            "{case}: {} SUM lines with the RMS force equal Q's",
            ours.len()
        );
    }
    for (ours, want) in [("run.en", "driver.en"), ("final.re", "driver.re")] {
        let a = std::fs::read(dir.join(ours)).unwrap();
        let b = std::fs::read(fixture(&format!("sphere/{case}_{want}"))).unwrap();
        assert!(
            a == b,
            "{case}: {ours} differs ({} vs {} bytes)",
            a.len(),
            b.len()
        );
    }
    println!("{case}: driver run.en and final.re identical");
}

#[test]
fn sphere_static_terms_match_q() {
    for case in CASES {
        static_terms(case);
    }
}

/// `Summary::neq_work` is the work of the run's own final NEQ log line,
/// and absent without `[lambda_scaling]`. The energy table's NEQ columns
/// (specifications/energy-table.md) at every frame equal the log's NEQ line at the
/// same step (work and dU/dλ), the last frame's work included, and the λ
/// is the schedule's at that step; without NEQ the frames carry none.
/// Platform-independent (the Q bit-identity tests above hold only on the
/// fixtures' platform, macOS ARM; on Linux x86 they differ in the last
/// bit, docs/neq.md).
#[test]
#[ignore = "needs the sphere fixtures: cargo test --release --test sphere_oracle -- --ignored"]
fn sphere_neq_work_reported() {
    for case in NEQ_CASES.iter().chain(&["na_water_minimize"]) {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("work_{case}"));
        std::fs::create_dir_all(&dir).unwrap();
        for (src, dst) in [("top", "system.top"), ("fep", "system.fep")] {
            std::fs::copy(fixture(&format!("sphere/{case}.{src}")), dir.join(dst)).unwrap();
        }
        let meta = load(case).meta;
        for f in meta["files"].as_array().into_iter().flatten() {
            let name = f.as_str().unwrap();
            std::fs::copy(fixture(&format!("sphere/{case}.{name}")), dir.join(name)).unwrap();
        }
        let text = std::fs::read_to_string(fixture(&format!("sphere/{case}_driver.inp"))).unwrap();
        let mut log = Vec::new();
        let opts = qdyn::Options {
            energy_table: true,
            table: None,
        };
        let summary = qdyn::run_with(&text, &dir, &mut log, opts).unwrap();
        let log = String::from_utf8(log).unwrap();
        let frames = &summary.energy_table;
        assert!(!frames.is_empty(), "{case}: no energy frames");
        match log.lines().rfind(|l| l.starts_with("At step ")) {
            Some(last) => {
                let work = summary.neq_work.expect("NEQ run reports its work");
                let fin = rustfep::fortran::e_edit(24, 16, work);
                assert!(last.contains(fin.as_str()), "{case}: {fin} not in {last}");
                println!("{case}: neq_work {work:e} equals the final work line");
                // The table's NEQ columns against the log line of each
                // frame's step ("At step S, work accumulated was W and dU
                // and dlambda were D DL", E24.16 edits).
                let inp = input::parse(&text).unwrap();
                let ls = inp.lambda_scaling.as_ref().expect("NEQ input");
                let schedule = rustfep::md::Neq {
                    sigmoidal: ls.sigmoidal(),
                    l_sigmoid: ls.l_sigmoid,
                    nsteps: inp.nsteps as usize,
                    q_compat: ls.q_compat,
                };
                for f in frames {
                    let n = f.neq.unwrap_or_else(|| panic!("{case}: frame without NEQ"));
                    let head = format!("At step {}, ", f.step);
                    let line = log
                        .lines()
                        .find(|l| l.starts_with(&head))
                        .unwrap_or_else(|| panic!("{case}: no work line at step {}", f.step));
                    let want = format!(
                        "{head}work accumulated was {} and dU and dlambda were {}",
                        rustfep::fortran::e_edit(24, 16, n.work),
                        rustfep::fortran::e_edit(24, 16, n.du_dlambda)
                    );
                    assert!(
                        line.starts_with(&want),
                        "{case} step {}: table {want:?} vs log {line:?}",
                        f.step
                    );
                    let lam = schedule.schedule(f.step, inp.lambdas[0])[0];
                    assert_eq!(n.lambda, lam, "{case} step {}: neq_lambda", f.step);
                    // The table's lambda_k columns stay the input λ.
                    assert_eq!(f.lambdas, inp.lambdas, "{case}: lambda columns");
                }
                // The last frame's work is the work of the log line at its
                // step, and no frame after the run's last step exists.
                let lastf = frames.last().unwrap();
                assert!(lastf.step < inp.nsteps as usize);
                println!(
                    "{case}: {} table frames carry the log's work and dU/dλ; last work {:e} \
                     at step {}",
                    frames.len(),
                    lastf.neq.unwrap().work,
                    lastf.step
                );
            }
            None => {
                assert!(summary.neq_work.is_none(), "{case}: neq_work without NEQ");
                assert!(
                    frames.iter().all(|f| f.neq.is_none()),
                    "{case}: NEQ columns without NEQ"
                );
            }
        }
    }
}

/// docs/neq.md repairs: by default the work sums dU/dλ·Δλ over every step
/// (Σ Δλ is the whole path) with a binary64 schedule; `q_compat` keeps Q's
/// window. Checked step by step on the NEQ fixtures (platform-independent).
#[test]
#[ignore = "needs the sphere fixtures: cargo test --release --test sphere_oracle -- --ignored"]
fn sphere_neq_default_work_is_the_full_integral() {
    for case in NEQ_CASES {
        let mut c = load(case);
        c.inp.lambda_scaling.as_mut().unwrap().q_compat = false;
        let mut sys = System::new(&c.top, Some(&c.fep), &c.inp);
        let mut x = block(&c, 0, 0).to_vec();
        let mut v = block(&c, 0, 1).to_vec();
        sys.temperature(&mut v);
        let n = sys.neq.unwrap();
        assert!(!n.q_compat);
        let nsteps = c.inp.nsteps as usize;
        let (mut sum, mut dl) = (0.0, 0.0);
        let start = sys.lambdas[0];
        for istep in 0..nsteps {
            sys.step(istep, &mut x, &mut v).unwrap();
            sum += sys.du_dlambda * sys.dlambda;
            dl += sys.dlambda;
            assert!(
                (sys.work - sum).abs() <= 1e-12 * (1.0 + sum.abs()),
                "{case} step {istep}"
            );
        }
        // Σ Δλ telescopes to the whole switch: from the start to its complement.
        let end = n.schedule(nsteps, start)[0];
        assert!(
            (end - (1.0 - start)).abs() < 1e-15,
            "{case}: schedule end {end}"
        );
        assert!(
            (dl - (end - start)).abs() < 1e-12,
            "{case}: sum dlambda {dl}"
        );
        println!(
            "{case}: default work {:e} over all {nsteps} steps",
            sys.work
        );
    }
}

#[test]
fn neq_schedule_default_is_binary64_and_q_compat_is_q() {
    use rustfep::md::{Neq, sigmoid_rescale, sigmoid_rescale_f64};
    for sigmoidal in [false, true] {
        let mut n = Neq {
            sigmoidal,
            l_sigmoid: 8.0,
            nsteps: 50_000,
            q_compat: false,
        };
        assert_eq!(n.schedule(0, 1.0), [1.0, 0.0]);
        assert_eq!(n.schedule(50_000, 1.0)[0].abs(), 0.0);
        let mid = n.schedule(12_345, 1.0)[0];
        let r = 12_345.0 / 50_000.0;
        let want = 1.0
            - if sigmoidal {
                sigmoid_rescale_f64(r, 8.0)
            } else {
                r
            };
        assert!((mid - want).abs() < 1e-15);
        assert!(n.in_window(0) && n.in_window(49_999) && !n.in_window(50_000));
        n.q_compat = true;
        let q = n.schedule(12_345, 1.0)[0];
        let mut rq = 12_345f32 / 50_000f32;
        if sigmoidal {
            rq = sigmoid_rescale(rq, 8.0);
        }
        assert_eq!(q, f64::from(1.0f32 - rq));
        assert!(!n.in_window(1) && n.in_window(2) && n.in_window(49_998) && !n.in_window(49_999));
    }
    // The binary64 sigmoid agrees with Q's to single precision.
    for k in 0..=100 {
        let u = k as f64 / 100.0;
        assert!(
            (sigmoid_rescale_f64(u, 8.0) - f64::from(sigmoid_rescale(u as f32, 8.0))).abs() < 1e-6
        );
    }
}

// T8.5.
#[test]
#[ignore = "long: cargo test --release --test sphere_oracle -- --ignored"]
fn sphere_neq_matches_q() {
    for case in NEQ_CASES {
        neq(case);
        driver(case);
    }
}

// T8.4. About a minute in release mode (thrombin).
#[test]
#[ignore = "long: cargo test --release --test sphere_oracle -- --ignored"]
fn sphere_minimization_matches_q() {
    for case in MIN_CASES {
        minimization(case);
        driver(case);
    }
}

// About a minute in release mode (thrombin).
#[test]
#[ignore = "long: cargo test --release --test sphere_oracle -- --ignored"]
fn sphere_dynamics_match_q() {
    for case in CASES {
        trajectory(case);
        driver(case);
    }
}

/// Audit (2026-11-18): Q's own Tfree, Tfree_solute and Tfree_solvent
/// (dumped at full precision every step) equal rustFEP's bit for bit over
/// 31 thrombin steps with solvent SHAKE and separate scaling. Older thrombin
/// fixtures compare against a Python `fsum` recomputation, which differs
/// from Q's ordered sum by rounding.
#[test]
#[ignore = "long: cargo test --release --test sphere_oracle -- --ignored"]
fn thrombin_temperatures_bit_identical() {
    let c = load_tfree();
    let (meta, top, fep, inp, xv) = (&c.0, &c.1, &c.2, &c.3, &c.4);
    let n = 3 * top.nat_pro;
    let temps = meta["temperatures"].as_array().unwrap();
    let mut sys = System::new(top, Some(fep), inp);
    q_main_shake::replay(&mut sys, top, fep, inp, meta);
    let (mut x, mut v) = (xv[..n].to_vec(), xv[n..2 * n].to_vec());
    sys.begin_md_run(&mut v);
    let check = |k: usize, t: &rustfep::md::Temperatures| {
        let q = &temps[k];
        for (key, ours) in [
            ("Tfree", t.tfree),
            ("Tfree_solute", t.tfree_solute),
            ("Tfree_solvent", t.tfree_solvent),
        ] {
            let want = q[key].as_f64().unwrap();
            assert!(same(ours, want), "record {k} {key}: {ours:e} vs {want:e}");
        }
    };
    let t = sys.temperature(&mut v);
    check(0, &t);
    let nsteps = inp.nsteps as usize;
    for istep in 0..nsteps {
        let (_, t) = sys.step(istep, &mut x, &mut v).unwrap();
        check(istep + 1, &t);
    }
    println!(
        "thrombin_tfree: {} temperature records bit-identical",
        nsteps + 1
    );
}

fn load_tfree() -> (
    Value,
    topology::Topology,
    fep::Fep,
    input::QdynInput,
    Vec<f64>,
) {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("sphere/thrombin_tfree.json")).unwrap(),
    )
    .unwrap();
    let top = topology::read(&fixture("sphere/thrombin_tfree.top")).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("sphere/thrombin_tfree.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let raw = std::fs::read(fixture("sphere/thrombin_tfree.f64")).unwrap();
    let xv = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    (meta, top, fep, inp, xv)
}
